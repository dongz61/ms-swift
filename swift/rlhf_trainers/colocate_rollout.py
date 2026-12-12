# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import math
import pickle
import time
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass, field, replace
from hashlib import blake2b
from threading import Lock, Thread
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from swift.infer_engine.protocol import InferRequest, RequestConfig, RolloutOutput


class ColocateRolloutError(RuntimeError):
    """A caller or engine failed during a colocate rollout."""


class ColocateRolloutCleanupError(ColocateRolloutError):
    """The engine could not be confirmed idle on every rank."""


@dataclass
class _Submission:
    engine_id: str
    session_id: str | None
    payload: bytes


@dataclass
class _Updates:
    submissions: list = field(default_factory=list)
    cancellations: dict = field(default_factory=dict)
    caller_done: bool = False
    caller_error: str | None = None


@dataclass
class _Step:
    finished: tuple = ()
    pending: bool = False
    results: dict = field(default_factory=dict)
    error: str | None = None


class ColocateRollout:
    """Thread-safe request handle for one rollout, local to the calling rank."""

    def __init__(self, rank, default_config, max_model_len):
        self._rank = rank
        self._default_config = default_config
        self._max_model_len = max_model_len
        self._lock = Lock()
        self._closed = False
        self._updates = _Updates()
        self._futures = {}
        self._deadlines = {}
        self._cancel_requested = set()
        self._caller = Future()

    def submit(self,
               request_id: str,
               request: InferRequest,
               request_config: RequestConfig | None = None,
               *,
               prompt_token_ids: list[int] | None = None,
               session_id: str | None = None,
               timeout: float | None = None) -> str:
        """Enqueue one completion and return its ID. Timeout includes queue time.

        A complete text prompt in `prompt_token_ids` bypasses template encoding.
        The request supplies metadata for response decoding and tool parsing.
        """
        if not isinstance(request_id, str) or not request_id:
            raise ValueError('request_id must be a nonempty string.')
        if session_id is not None and not isinstance(session_id, str):
            raise ValueError('session_id must be a string.')
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError('timeout must be positive and finite.')
        config = self._default_config if request_config is None else request_config
        if config.n != 1 or config.stream or config.num_beams != 1 or config.best_of not in (None, 1):
            raise ValueError('Colocate submission requires one non-streaming completion per request.')
        if prompt_token_ids is not None:
            if not isinstance(prompt_token_ids, list) or not prompt_token_ids or any(
                    type(token_id) is not int or token_id < 0 for token_id in prompt_token_ids):
                raise ValueError('prompt_token_ids must be a nonempty list of nonnegative integers.')
            remaining = self._max_model_len - len(prompt_token_ids)
            if remaining <= 0:
                raise ValueError(f'Prompt length ({len(prompt_token_ids)}) leaves no room for generation '
                                 f'with max_model_len ({self._max_model_len}).')
            max_tokens = config.max_tokens
            if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
                raise ValueError('max_tokens must be a positive integer or None.')
            config = replace(config, max_tokens=remaining if max_tokens is None else min(max_tokens, remaining))
        engine_id = self._engine_id(request_id)
        if request_config is None or config.seed is None:
            # Keep sampling independent of process RNG state left by the training ranks.
            digest = blake2b(f'{self._default_config.seed}:{engine_id}'.encode(), digest_size=8).digest()
            config = replace(config, seed=int.from_bytes(digest, 'big') % (1 << 63))
        # Snapshot inputs on the producer. A serialization failure stays local to submit().
        payload = pickle.dumps((request, config, prompt_token_ids), protocol=pickle.HIGHEST_PROTOCOL)
        with self._lock:
            if self._closed:
                raise RuntimeError('This colocate rollout is closed to submissions.')
            if request_id in self._futures:
                raise ValueError(f'Duplicate colocate request ID: {request_id!r}.')
            self._futures[request_id] = Future()
            if timeout is not None:
                self._deadlines[request_id] = time.monotonic() + timeout
            self._updates.submissions.append(_Submission(engine_id, session_id, payload))
        return request_id

    def result(self, request_id: str, timeout: float | None = None) -> RolloutOutput:
        """Retrieve this request's RolloutOutput. The wait timeout leaves the request running."""
        return self._future(request_id).result(timeout=timeout)

    async def result_async(self, request_id: str) -> RolloutOutput:
        """Await a result without blocking another caller. Task cancellation requests an abort."""
        try:
            return await asyncio.shield(asyncio.wrap_future(self._future(request_id)))
        except asyncio.CancelledError:
            self.cancel(request_id)
            raise

    def cancel(self, request_id: str) -> bool:
        """Request cancellation at the next engine boundary, including while queued."""
        with self._lock:
            if self._futures[request_id].done() or request_id in self._cancel_requested:
                return False
            self._cancel_requested.add(request_id)
            self._updates.cancellations[self._engine_id(request_id)] = 'cancelled'
            return True

    def finish(self) -> None:
        """Close submissions on this rank and allow accepted requests to drain."""
        with self._lock:
            self._closed = True

    def _future(self, request_id):
        with self._lock:
            return self._futures[request_id]

    def _engine_id(self, request_id):
        return f'{self._rank}:{request_id}'

    def _run_caller(self, caller):
        try:
            self._caller.set_result(caller(self))
        except BaseException as error:
            self._caller.set_exception(error)
        finally:
            self.finish()

    def _take_updates(self):
        with self._lock:
            updates = self._updates
            self._updates = _Updates()
            now = time.monotonic()
            for request_id, deadline in list(self._deadlines.items()):
                if now >= deadline and request_id not in self._cancel_requested:
                    self._cancel_requested.add(request_id)
                    updates.cancellations[self._engine_id(request_id)] = 'timeout'
            updates.caller_done = self._closed and self._caller.done()
            if updates.caller_done and self._caller.exception() is not None:
                updates.caller_error = repr(self._caller.exception())
            return updates

    def _settle(self, engine_id, result=None, error=None):
        owner, request_id = engine_id.split(':', 1)
        if int(owner) != self._rank:
            return
        with self._lock:
            future = self._futures[request_id]
            if future.done():
                return
            self._deadlines.pop(request_id, None)
            if isinstance(error, CancelledError):
                future.cancel()
            elif error is not None:
                future.set_exception(error)
            else:
                future.set_result(result)

    def _fail(self, error):
        with self._lock:
            self._closed = True
            for future in self._futures.values():
                if not future.done():
                    future.set_exception(error)


def _first_error(errors):
    for rank, error in enumerate(errors):
        if error is not None:
            return f'rank {rank}: {error}'
    return None


class ColocateRolloutDriver:
    """Replicate routing decisions over a CPU control group and step the local TP engine."""

    def __init__(self, rank, tp_size, exchange, stepper, default_config):
        self.rank = rank
        self.tp_size = tp_size
        self.instance = rank // tp_size
        self.exchange = exchange
        self.stepper = stepper
        self.requests = ColocateRollout(rank, default_config, stepper.max_model_len)

    def run(self, caller):
        try:
            capacities, context_lengths = zip(*self.exchange((self.stepper.capacity, self.stepper.max_model_len)))
            for start in range(0, len(capacities), self.tp_size):
                group = capacities[start:start + self.tp_size]
                if group[0] <= 0 or len(set(group)) != 1:
                    raise ColocateRolloutError(f'Invalid colocate capacity within a TP group: {group}.')
            capacities = capacities[::self.tp_size]
            # A queued request can be assigned to any instance with a free slot.
            self.requests._max_model_len = min(context_lengths)
            pending = self._apply_commands([], [], [0] * len(capacities))
            caller_thread = Thread(target=self.requests._run_caller, args=(caller, ), daemon=True)
            caller_thread.start()
            self._run(capacities, pending[self.instance])
        except BaseException as error:
            self.requests._fail(error)
            if not isinstance(error, ColocateRolloutCleanupError):
                self._cleanup()
            raise
        caller_thread.join()
        return self.requests._caller.result()

    def _run(self, capacities, local_pending):
        waiting = {}
        assigned = {}
        loads = [0] * len(capacities)
        affinity = {}
        step = _Step(pending=local_pending)
        while True:
            reports = self.exchange((self.requests._take_updates(), step))
            updates, steps = zip(*reports)
            error = _first_error([update.caller_error or step.error for update, step in reports])
            if error is not None:
                raise ColocateRolloutError(error)

            cancelled = {}
            for update in updates:
                waiting.update((req.engine_id, req) for req in update.submissions)
                cancelled.update(update.cancellations)

            pending = self._settle_steps(steps, assigned, loads, cancelled)
            abort = self._cancel_requests(cancelled, waiting, assigned, loads)
            add = self._admit(waiting, assigned, loads, capacities, affinity)
            if abort or add:
                pending = self._apply_commands(abort, add, loads)
            for engine_id, reason in cancelled.items():
                if reason == 'timeout':
                    error = TimeoutError(f'Colocate request {engine_id!r} timed out.')
                else:
                    error = CancelledError()
                self.requests._settle(engine_id, error=error)

            if not any(pending) and not waiting and not assigned:
                if all(update.caller_done for update in updates):
                    return
                time.sleep(0.002)
            step = self._step(pending[self.instance], loads[self.instance])

    def _settle_steps(self, steps, assigned, loads, cancelled):
        pending = []
        for start in range(0, len(steps), self.tp_size):
            leader = steps[start]
            if any((step.finished, step.pending) != (leader.finished, leader.pending)
                   for step in steps[start + 1:start + self.tp_size]):
                raise ColocateRolloutError(f'vLLM request state diverged in TP group led by rank {start}.')
            pending.append(leader.pending)
            for engine_id in leader.finished:
                loads[assigned.pop(engine_id)] -= 1
                if engine_id not in cancelled:
                    self.requests._settle(engine_id, result=leader.results[engine_id])
        return pending

    def _cancel_requests(self, cancelled, waiting, assigned, loads):
        abort = []
        for engine_id in cancelled:
            waiting.pop(engine_id, None)
            instance = assigned.pop(engine_id, None)
            if instance is not None:
                loads[instance] -= 1
                abort.append((instance, engine_id))
        return abort

    def _admit(self, waiting, assigned, loads, capacities, affinity):
        add = []
        for engine_id, request in list(waiting.items()):
            available = [i for i, capacity in enumerate(capacities) if loads[i] < capacity]
            if not available:
                break
            origin = int(engine_id.split(':', 1)[0]) // self.tp_size
            preferred = affinity.get(request.session_id, origin)
            instance = preferred if preferred in available else min(available, key=loads.__getitem__)
            if request.session_id is not None:
                affinity[request.session_id] = instance
            loads[instance] += 1
            assigned[engine_id] = instance
            del waiting[engine_id]
            add.append((instance, request))
        return add

    def _apply_commands(self, abort, add, loads):
        state, error = None, None
        try:
            self.stepper.abort([engine_id for instance, engine_id in abort if instance == self.instance])
            for instance, request in add:
                if instance == self.instance:
                    self.stepper.add(request.engine_id, *pickle.loads(request.payload))
            state = self.stepper.state()
        except Exception as exc:
            error = repr(exc)
        states, errors = zip(*self.exchange((state, error)))
        error = _first_error(errors)
        if error is not None:
            raise ColocateRolloutError(f'vLLM admission or abort failed on {error}')
        return self._check_states(states, loads)

    def _step(self, pending, expected):
        if not pending:
            return _Step()
        try:
            results = self.stepper.step()
            finished = tuple(sorted(results))
            count, pending = self.stepper.state()
            if count != expected - len(finished) or (count and not pending):
                raise RuntimeError(f'Unexpected vLLM state after step: {count} live requests, {finished=}.')
            return _Step(finished, pending, results if self.rank % self.tp_size == 0 else {})
        except Exception as error:
            return _Step(error=f'vLLM step failed: {error!r}')

    def _check_states(self, states, loads):
        pending = []
        for start in range(0, len(states), self.tp_size):
            group_states = states[start:start + self.tp_size]
            count, work_left = group_states[0]
            if (any(state != group_states[0] for state in group_states) or count != loads[start // self.tp_size]
                    or (count and not work_left)):
                raise ColocateRolloutError(f'Unexpected vLLM request state on ranks {start}:{start + self.tp_size}: '
                                           f'{group_states}.')
            pending.append(work_left)
        return pending

    def _cleanup(self):
        try:
            state, error = None, None
            try:
                self.stepper.abort_all()
                state = self.stepper.state()
            except Exception as exc:
                error = repr(exc)
            states, errors = zip(*self.exchange((state, error)))
            if (error := _first_error(errors)) is not None:
                raise ColocateRolloutError(error)
            pending = self._check_states(states, [0] * (len(states) // self.tp_size))
            if any(pending):
                step = self._step(pending[self.instance], 0)
                if any(s.pending or s.error is not None for s in self.exchange(step)):
                    raise ColocateRolloutError('vLLM did not drain after aborting its requests.')
        except Exception as error:
            raise ColocateRolloutCleanupError('Unable to confirm that the colocate engine drained.') from error
