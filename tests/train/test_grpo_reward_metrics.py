# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import pytest
import torch
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

from swift.rl_core.data import GRPOSample
from swift.rlhf_trainers import grpo_trainer
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
from swift.rlhf_trainers.utils import get_even_process_data


@pytest.mark.parametrize('dynamic', [False, True])
@pytest.mark.parametrize('training', [False, True])
def test_missing_task_does_not_poison_logging_window(dynamic, training):
    trainer = object.__new__(GRPOTrainer)
    trainer.model = torch.nn.Linear(1, 1).train(training)
    trainer.accelerator = SimpleNamespace(device=torch.device('cpu'))
    trainer.num_generations = trainer.num_generations_eval = 2
    trainer.dynamic_num_samples = dynamic
    trainer.kl_in_reward = False
    trainer.beta = 0.0
    trainer.reward_weights = torch.ones(2)
    trainer.reward_func_names = ['task_a', 'task_b']
    trainer.advantage_estimator = 'grpo'
    trainer.scale_rewards = 'group'
    trainer._metrics = {'train': defaultdict(list), 'eval': defaultdict(list)}
    trainer._logs = {'rewards': defaultdict(list)}
    samples = [SimpleNamespace(prompt_id='p', request_id='a'), SimpleNamespace(prompt_id='p', request_id='b')]
    batches = [[[1., float('nan')], [3., float('nan')]], [[float('nan'), 2.], [float('nan'), 4.]],
               [[5., float('nan')], [7., float('nan')]]]
    for batch in batches:
        rewards = torch.tensor(batch)
        current_samples = samples
        if dynamic:
            rewards = rewards.repeat_interleave(2, dim=0)
            current_samples = [sample for sample in samples for _ in range(2)]
        advantages = trainer._compute_advantages(current_samples, rewards, [])
        assert torch.isfinite(advantages).all()
    metrics = trainer._metrics['train' if training else 'eval']
    assert metrics['rewards/task_a/mean'] == [2.0, 6.0], metrics
    assert metrics['rewards/task_b/mean'] == [3.0], metrics
    assert metrics['rewards/task_a/std'] == pytest.approx([math.sqrt(2), math.sqrt(2)])
    assert metrics['rewards/task_b/std'] == pytest.approx([math.sqrt(2)])
    assert all(math.isfinite(value) for values in metrics.values() for value in values), metrics
    assert math.isclose(sum(metrics['rewards/task_a/mean']) / 2, 4.0)


@pytest.mark.parametrize('dynamic', [False, True])
@pytest.mark.parametrize(
    'turn_counts', [(None, ) * 4, (None, 3, 6, 8) * 4, (2, 3, 6, 8)],
    ids=['empty-ranks', 'partially-missing', 'complete'])
def test_num_turns_collectives_match_across_ranks(monkeypatch, dynamic, turn_counts):
    samples = [
        GRPOSample(
            messages=[], request_id=chr(ord('a') + i // 2), rollout_infos={} if turns is None else {'num_turns': turns})
        for i, turns in enumerate(turn_counts)
    ]
    trainer = object.__new__(GRPOTrainer)
    trainer.accelerator = SimpleNamespace(device=torch.device('cpu'), num_processes=16, is_main_process=False)
    trainer.args = SimpleNamespace(gradient_checkpointing_kwargs=None, report_to=[])
    trainer.model = torch.nn.Linear(1, 1)
    trainer.template = SimpleNamespace()
    trainer.dynamic_num_samples = dynamic
    trainer.beta = 0.0
    trainer.is_multimodal = trainer._has_teacher = trainer.use_teacher_api = False
    trainer._is_dynamic_self_distillation = False
    trainer._train_profile = None
    trainer._template_context = lambda _: nullcontext()
    trainer.split_by_mini_batches = lambda _: [[sample] for sample in samples]
    trainer._get_per_token_logps_and_entropies = lambda *args, **kwargs: (None, None)

    def collate(*args, **kwargs):
        return {}, SimpleNamespace(
            completion_mask=torch.ones(1, 1, dtype=torch.bool), truncated_mask=torch.zeros(1, dtype=torch.bool))

    monkeypatch.setattr(grpo_trainer, 'encode_sample', lambda *_: {})
    monkeypatch.setattr(grpo_trainer, 'collate_to_grpo_micro_batch', collate)
    metadata = [(sample.request_id, turns) for sample, turns in zip(samples, turn_counts)]
    expected = [] if None in turn_counts else [5.5 if dynamic else 4.75]

    for rank in range(trainer.accelerator.num_processes):
        trainer.accelerator.process_index = rank
        trainer._metrics = {'train': defaultdict(list)}
        local_samples = get_even_process_data(trainer, samples)
        local_metadata = get_even_process_data(trainer, metadata)
        # Every rank holds the same SP-collated lengths and masks, even if it owns no rollout samples.
        calls = iter([
            ([[1]] * len(samples), [[1]] * len(samples) * 16),
            ([[False]] * len(samples), [[False]] * len(samples) * 16),
            (local_metadata, metadata),
        ])

        def gather_object(local_values):
            expected_local, gathered = next(calls)
            assert local_values == expected_local
            return gathered

        monkeypatch.setattr(grpo_trainer, 'gather_object', gather_object)
        trainer._prepare_batch_inputs(local_samples)
        assert next(calls, None) is None
        assert trainer._metrics['train'].get('num_turns', []) == expected
