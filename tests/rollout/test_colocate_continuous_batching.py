# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import time
import torch.distributed as dist
import torch.multiprocessing as mp
import unittest
from concurrent.futures import CancelledError
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from swift.rlhf_trainers.colocate_rollout import (ColocateRolloutCleanupError, ColocateRolloutDriver,
                                                  ColocateRolloutError)


@dataclass
class _Config:
    seed: int = 0
    max_tokens: int = 32
    stop: tuple = ()
    n: int = 1
    num_beams: int = 1
    stream: bool = False
    best_of: int = None


class _Stepper:

    def __init__(self, capacity=2, tp_group=None, inject_failure=False, fail_cleanup=False):
        self.capacity = capacity
        self.max_model_len = 512
        self.tp_group = tp_group
        self.inject_failure = inject_failure
        self.fail_cleanup = fail_cleanup
        self.requests = {}
        self.needs_cleanup = False
        self.scheduled = []
        self.aborted = []
        self.admitted = {}
        self.prompts = {}
        self.a_decoding = Event()
        self.queued_admitted = Event()

    def add(self, request_id, request, config, prompt_token_ids=None):
        assert len(self.requests) < self.capacity
        self.requests[request_id] = (request, config, [])
        self.admitted[request_id] = config
        self.prompts[request_id] = prompt_token_ids
        if request_id == '0:queued':
            self.queued_admitted.set()

    def abort(self, request_ids):
        for request_id in request_ids:
            self.aborted.append(request_id)
            self.needs_cleanup |= self.requests.pop(request_id, None) is not None

    def abort_all(self):
        if self.fail_cleanup:
            raise RuntimeError('injected abort failure')
        self.abort(list(self.requests))

    def state(self):
        return len(self.requests), bool(self.requests) or self.needs_cleanup

    def step(self):
        scheduled = tuple(self.requests)
        if self.tp_group is not None:
            copies = [None] * dist.get_world_size(self.tp_group)
            dist.all_gather_object(copies, scheduled, group=self.tp_group)
            assert all(replica == scheduled for replica in copies)
        if self.inject_failure and self.requests:
            raise RuntimeError('injected step failure')
        self.scheduled.append(scheduled)
        self.needs_cleanup = False
        results = {}
        for request_id in scheduled:
            prompt, config, tokens = self.requests[request_id]
            tokens.append(config.seed + len(tokens))
            if request_id == '0:A' and len(tokens) == 2:
                self.a_decoding.set()
            stopped = tokens[-1] in config.stop
            if stopped or len(tokens) >= config.max_tokens:
                results[request_id] = (prompt, tokens, [-token / 100 for token in tokens], stopped)
                self.needs_cleanup = True
                del self.requests[request_id]
        time.sleep(0.003)
        return results


def _dist_worker(rank, filename):
    dist.init_process_group(
        'gloo', rank=rank, world_size=4, store=dist.FileStore(filename, 4), timeout=timedelta(seconds=30))
    try:
        groups = [dist.new_group([0, 1], backend='gloo'), dist.new_group([2, 3], backend='gloo')]
        control_group = dist.new_group(backend='gloo')

        def exchange(value):
            reports = [None] * 4
            dist.all_gather_object(reports, value, group=control_group)
            return reports

        stepper = _Stepper(tp_group=groups[rank // 2])

        def caller(session):
            if rank == 0:
                work = [('A', 32), ('A2', 32), ('B', 20), ('B2', 4), ('queued', 2), ('cancel-queued', 4)]
                for request_id, length in work:
                    session.submit(request_id, f'rank 0: {request_id}', _Config(max_tokens=length), session_id='agent')
                assert session.cancel('cancel-queued')
                with unittest.TestCase().assertRaises(CancelledError):
                    session.result('cancel-queued', timeout=10)
                assert session.result('queued', timeout=10)[0] == 'rank 0: queued'
                # The previous turn used instance 1. The new turn prefers it even with a free slot on instance 0.
                session.result('A2', timeout=10)
                session.submit('next-turn', 'second turn', _Config(max_tokens=2), session_id='agent')
                assert session.result('next-turn', timeout=10)[0] == 'second turn'
                return 'origin 0'
            if rank == 3:
                assert stepper.queued_admitted.wait(10)
                session.submit('queued', 'rank 3: queued', _Config(max_tokens=2))
                assert session.result('queued', timeout=10)[0] == 'rank 3: queued'
                return 'origin 3'

        driver = ColocateRolloutDriver(rank, 2, exchange, stepper, _Config())
        assert driver.run(caller) == {0: 'origin 0', 3: 'origin 3'}.get(rank)
        assert stepper.state() == (0, False)
        if rank < 2:
            assert set(stepper.admitted) == {'0:A', '0:A2'}
        else:
            assert set(stepper.admitted) == {'0:B', '0:B2', '0:queued', '3:queued', '0:next-turn'}
            assert next(ids for ids in stepper.scheduled if '0:queued' in ids) == ('0:B', '0:queued')

        failed = _Stepper(tp_group=groups[rank // 2], inject_failure=rank == 1)

        def failing_caller(session):
            if rank == 0:
                session.result(session.submit('failure', 'prompt'), timeout=10)

        driver = ColocateRolloutDriver(rank, 2, exchange, failed, _Config())
        with unittest.TestCase().assertRaisesRegex(ColocateRolloutError, 'rank 1: vLLM step failed'):
            driver.run(failing_caller)
        assert failed.state() == (0, False)

        # The same communication groups can start another round after a coordinated abort.
        failed.inject_failure = False

        def retry_caller(session):
            if rank == 0:
                return session.result(session.submit('retry', 'new round', _Config(max_tokens=1)), timeout=10)

        driver = ColocateRolloutDriver(rank, 2, exchange, failed, _Config())
        result = driver.run(retry_caller)
        assert result == (('new round', [0], [0.0], False) if rank == 0 else None)
    finally:
        dist.destroy_process_group()


class TestColocateContinuousBatching(unittest.TestCase):

    def test_late_request_joins_decode_and_finishes_first(self):
        stepper = _Stepper()
        driver = ColocateRolloutDriver(0, 1, lambda value: [value], stepper, _Config())
        completion_order = []

        def caller(session):

            async def run():

                async def agent_a():
                    request_id = session.submit('A', 'first agent', _Config(seed=11, max_tokens=24))
                    result = await session.result_async(request_id)
                    completion_order.append(request_id)
                    return result

                async def agent_b():
                    assert await asyncio.get_running_loop().run_in_executor(None, stepper.a_decoding.wait, 5)
                    prompt = [8, 6, 7]
                    request_id = session.submit(
                        'B', 'second agent', _Config(seed=51, max_tokens=8, stop=(53, )), prompt_token_ids=prompt)
                    prompt.clear()
                    result = await session.result_async(request_id)
                    completion_order.append(request_id)
                    return result

                outputs = await asyncio.gather(agent_a(), agent_b())
                session.finish()
                return outputs

            return asyncio.run(run())

        a, b = driver.run(caller)
        self.assertIn(('0:A', '0:B'), stepper.scheduled)
        self.assertEqual(stepper.scheduled[:2], [('0:A', ), ('0:A', )])
        self.assertEqual(stepper.prompts, {'0:A': None, '0:B': [8, 6, 7]})
        self.assertEqual(completion_order, ['B', 'A'])
        self.assertEqual(a, ('first agent', list(range(11, 35)), [-token / 100 for token in range(11, 35)], False))
        self.assertEqual(b, ('second agent', [51, 52, 53], [-0.51, -0.52, -0.53], True))
        self.assertEqual(stepper.state(), (0, False))

    def test_active_abort_and_queue_timeout(self):
        stepper = _Stepper(capacity=1)
        driver = ColocateRolloutDriver(0, 1, lambda value: [value], stepper, _Config())

        def caller(session):
            session.submit('A', 'long', _Config(max_tokens=100))
            session.submit('timeout', 'waiting', timeout=0.02)
            self.assertTrue(stepper.a_decoding.wait(5))
            with self.assertRaisesRegex(TimeoutError, 'timed out'):
                session.result('timeout', timeout=5)
            self.assertTrue(session.cancel('A'))
            session.finish()
            with self.assertRaises(CancelledError):
                session.result('A', timeout=5)

        driver.run(caller)
        self.assertEqual(set(stepper.admitted), {'0:A'})
        self.assertEqual(stepper.aborted, ['0:A'])
        self.assertEqual(stepper.state(), (0, False))

    def test_cleanup_failure_is_reported(self):
        stepper = _Stepper(inject_failure=True, fail_cleanup=True)
        driver = ColocateRolloutDriver(0, 1, lambda value: [value], stepper, _Config())
        with self.assertRaisesRegex(ColocateRolloutCleanupError, 'Unable to confirm'):
            driver.run(lambda session: session.submit('A', 'request'))

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), 'Gloo is required')
    def test_two_instances_and_tp_collective_order(self):
        with TemporaryDirectory() as directory:
            mp.spawn(_dist_worker, args=(str(Path(directory) / 'store'), ), nprocs=4)
