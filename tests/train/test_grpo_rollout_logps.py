# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from collections import defaultdict
from contextlib import nullcontext
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import HfArgumentParser, PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.infer_engine.protocol import (ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage,
                                         RolloutOutput, UsageInfo)
from swift.rl_core.data import GRPOSample
from swift.rlhf_trainers import grpo_trainer, rollout_mixin
from swift.rlhf_trainers.arguments import GRPOConfig
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
from swift.rlhf_trainers.utils import collate_to_grpo_micro_batch, encode_sample
from swift.template import Template, TemplateMeta


@pytest.fixture
def template():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<eos>', pad_token='<pad>')
    tokenizer.model_info = SimpleNamespace(config=SimpleNamespace(), task_type='causal_lm', max_model_len=256)
    tokenizer.model_meta = SimpleNamespace(is_multimodal=False)
    template = Template(tokenizer, TemplateMeta('test', prefix=[], prompt=['{{QUERY}}'], chat_sep=['\n']))
    template.set_mode('train')
    return template


def _sample(template, text='axb', mask=None, logps=None):
    return GRPOSample(
        messages=[{
            'role': 'user',
            'content': 'prompt'
        }, {
            'role': 'assistant',
            'content': text
        }],
        response_token_ids=template.tokenizer.encode(text, add_special_tokens=False),
        response_loss_mask=[1, 0, 1] if mask is None else mask,
        rollout_logprobs=[[-2.0, -2.0]] if logps is None else logps)


def _trainer(template, source=None, beta=0.0):
    trainer = object.__new__(GRPOTrainer)
    trainer.model = torch.nn.Linear(1, 1)
    trainer.args = SimpleNamespace(
        report_to=[],
        gradient_checkpointing_kwargs=None,
        steps_per_generation=1,
        gradient_accumulation_steps=1,
        delta=None)
    if source is not None:
        trainer.args.old_policy_logps_source = source
    trainer.template = template
    trainer.accelerator = SimpleNamespace(
        device=torch.device('cpu'),
        num_processes=1,
        process_index=0,
        is_main_process=True,
        gather_for_metrics=lambda x: x)
    trainer._metrics = {'train': defaultdict(list)}
    trainer.loss_type = 'dapo'
    trainer.num_iterations = 1
    trainer.beta = beta
    trainer.ref_model = None
    trainer._is_dynamic_self_distillation = True
    trainer.importance_sampling_level = 'token'
    trainer.epsilon_low = trainer.epsilon_high = 0.2
    trainer.dynamic_num_samples = trainer.is_multimodal = trainer.use_teacher_api = trainer._has_teacher = False
    trainer.compute_entropy = trainer.overlong_filter = trainer.log_rollout_offpolicy_metrics = False
    trainer.kl_in_reward = trainer.disable_rollout_importance_sampling = trainer.model_accepts_loss_kwargs = False
    trainer.rollout_importance_sampling_mode = trainer.off_policy_sequence_mask_delta = None
    trainer.compute_loss_func = trainer.chord_sft_iterator = trainer._train_profile = None
    trainer.sdar_loss_coef = 0.0
    return trainer


def test_old_policy_logps_cli(tmp_path):
    parser = HfArgumentParser(GRPOConfig)
    base = ['--output_dir', str(tmp_path), '--use_cpu', 'true', '--report_to', 'none']
    assert parser.parse_args_into_dataclasses(base)[0].old_policy_logps_source == 'recompute'
    rollout = base + [
        '--old_policy_logps_source', 'rollout', '--use_vllm', 'true', '--vllm_mode', 'colocate', '--loss_type', 'dapo',
        '--temperature', '1'
    ]
    assert parser.parse_args_into_dataclasses(rollout)[0].old_policy_logps_source == 'rollout'
    for key, value in [('rollout_importance_sampling_mode', 'token_mask'), ('log_rollout_offpolicy_metrics', 'true'),
                       ('kl_in_reward', 'true'), ('advantage_reweight', 'rlsd'), ('sdar_loss_coef', '1'),
                       ('importance_sampling_level', 'sequence'), ('num_iterations', '2'), ('top_p', '0.9'),
                       ('top_k', '20'), ('temperature', '0.9')]:
        with pytest.raises(ValueError, match=f'old_policy_logps_source=rollout requires .*{key}'):
            parser.parse_args_into_dataclasses(rollout + [f'--{key}', value])


@pytest.mark.parametrize('source', [None, 'rollout'], ids=['default', 'rollout'])
def test_dapo_ratio_clipping_and_gradient(template, source):
    trainer = _trainer(template, source)
    current = (-2 + torch.tensor([[1.5, 15.0, 1.1], [0.6, 20.0, 0.9]]).log()).requires_grad_()
    calls = []

    def score(*args, **kwargs):
        calls.append(torch.is_grad_enabled())
        return current.clone(), None

    trainer._get_per_token_logps_and_entropies = score
    inputs, = trainer._prepare_batch_inputs([_sample(template), _sample(template, 'cyd')])
    assert calls == ([] if source else [False])
    batch = inputs['grpo_batch']
    assert batch.ref_per_token_logps is None
    if source:
        assert batch.old_per_token_logps is batch.rollout_per_token_logps
    batch.advantages = torch.tensor([[2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]])
    loss, metrics = trainer._compute_loss_and_metrics(trainer.model, inputs['model_inputs'], batch)
    loss.backward()
    assert calls[-1] is True
    assert loss.item() == pytest.approx(-0.725 if source else -0.5)
    assert metrics['clipping']['region_clip_mean'] == (0.5 if source else 0.0)
    expected_grad = [[0.0, 0.0, -0.55], [0.0, 0.0, 0.225]] if source else [[-0.5, 0.0, -0.5], [0.25, 0.0, 0.25]]
    torch.testing.assert_close(current.grad, torch.tensor(expected_grad))


@pytest.mark.parametrize('explicit_ref', [False, True])
def test_rollout_logps_preserve_reference_scoring(template, explicit_ref):
    trainer = _trainer(template, 'rollout', beta=0.04)
    trainer.ref_model = torch.nn.Linear(1, 1) if explicit_ref else None
    ref_contexts = []

    def ref_context():
        ref_contexts.append(True)
        return nullcontext()

    trainer.null_ref_context = ref_context
    calls = []

    def score(model, *args, **kwargs):
        assert not torch.is_grad_enabled()
        calls.append(model)
        return torch.tensor([[-3.0, 0.0, -3.0]]), None

    trainer._get_per_token_logps_and_entropies = score
    inputs, = trainer._prepare_batch_inputs([_sample(template)])
    assert calls == [trainer.ref_model if explicit_ref else trainer.model]
    assert ref_contexts == ([] if explicit_ref else [True])
    torch.testing.assert_close(inputs['grpo_batch'].ref_per_token_logps, torch.tensor([[-3.0, 0.0, -3.0]]))


@pytest.mark.parametrize('padding_free', [False, True])
@pytest.mark.parametrize('include_empty_turn', [False, True])
def test_multiturn_logps_align_with_loss_mask(template, padding_free, include_empty_turn):
    template.padding_free = padding_free
    sample = GRPOSample(
        messages=[{
            'role': role,
            'content': text
        } for role, text in [('user', 'prompt'), ('assistant',
                                                  'ax'), ('tool',
                                                          'tool output'), ('assistant',
                                                                           'rejected'), ('user',
                                                                                         'retry'), ('assistant', 'byz')]
                  ],
        response_token_ids=[template.tokenizer.encode(text) for text in ['ax', 'rejected', 'byz']],
        response_loss_mask=[[1, 0], [0] * len('rejected'), [1, 0, 1]],
        rollout_logprobs=[[-1.0], [], [-2.0, -3.0]] if include_empty_turn else [[-1.0], [-2.0, -3.0]])
    samples = [sample, _sample(template, text='c', mask=[1], logps=[[-4.0]])]
    for item in samples:
        item.encoded = encode_sample(item, template)
    _, batch = collate_to_grpo_micro_batch(
        samples, template, device=torch.device('cpu'), use_logits_to_keep=True, require_rollout_logps=True)
    torch.testing.assert_close(batch.rollout_per_token_logps[batch.completion_mask], torch.tensor([-1., -2., -3., -4.]))
    assert (batch.rollout_per_token_logps[~batch.completion_mask] == 0).all()


@pytest.mark.parametrize('logps,error', [([], '0 rollout logprobs'), ([[]], '0 rollout logprobs'),
                                         ([[None, -2.0]], 'missing rollout logprobs'),
                                         ([[float('nan'), -2.0]], 'non-finite rollout logprobs'),
                                         ([[-2.0, float('-inf')]], 'non-finite rollout logprobs'),
                                         ([[-1.0, -2.0, -3.0]], '3 rollout logprobs for 2 loss tokens'),
                                         ([[-1.0], [-2.0]], 'one rollout logprob list per response turn')])
def test_rollout_rejects_missing_or_misaligned_logps(template, logps, error):
    trainer = _trainer(template, 'rollout')
    with pytest.raises(ValueError, match=f'old_policy_logps_source=rollout: .*{error}'):
        trainer._prepare_batch_inputs([_sample(template, logps=logps)])


def test_rollout_rejects_a_different_labeled_token_with_same_count(template):
    sample = _sample(template)
    sample.encoded = encode_sample(sample, template)
    sample.encoded['labels'][-1] = template.tokenizer.eos_token_id
    with pytest.raises(ValueError, match='loss labels do not match the sampled response_token_ids'):
        collate_to_grpo_micro_batch([sample],
                                    template,
                                    device=torch.device('cpu'),
                                    use_logits_to_keep=True,
                                    require_rollout_logps=True)


def test_rollout_rejects_opsd_sample(template):
    trainer = _trainer(template, 'rollout')
    sample = _sample(template)
    sample.teacher_prompt = 'teacher prompt'
    with pytest.raises(ValueError, match='old_policy_logps_source=rollout: .*OPSD teacher data'):
        trainer._prepare_batch_inputs([sample])


def test_recompute_keeps_legacy_trailing_logprob_compatibility(template):
    sample = _sample(template, logps=[[-1.0, -2.0, -3.0]])
    sample.encoded = encode_sample(sample, template)
    _, batch = collate_to_grpo_micro_batch([sample], template, device=torch.device('cpu'), use_logits_to_keep=True)
    torch.testing.assert_close(batch.rollout_per_token_logps[batch.completion_mask], torch.tensor([-1., -2.]))


def test_rollout_requires_scheduler_logps_for_scheduler_tokens(template):
    trainer = _trainer(template, 'rollout')
    ids = template.tokenizer.encode('a')
    choice = ChatCompletionResponseChoice(
        0, ChatMessage('assistant', 'a'), 'stop', token_ids=ids, logprobs={'content': [{
            'logprob': -1.0
        }]})
    response = ChatCompletionResponse(model='test', choices=[choice], usage=UsageInfo(1, 1, 2))
    sample = GRPOSample(messages=[{'role': 'user', 'content': 'prompt'}])
    ordinary, = trainer._postprocess_rollout_outputs([sample], [RolloutOutput(response=response)])
    assert ordinary.rollout_logprobs == [[-1.0]]
    scheduled, = trainer._postprocess_rollout_outputs(
        [sample], [RolloutOutput(response=response, messages=ordinary.messages, response_token_ids=[ids])])
    assert scheduled.rollout_logprobs == []


def test_sp16_rollout_logps_keep_idle_slots_and_fail_before_forward(template, monkeypatch):
    successful = [_sample(template) for _ in range(10)]
    for i, sample in enumerate(successful):
        sample.request_id = str(i)
        sample.rollout_logprobs = [[-float(i + 1), -2.0]]
    local_samples = [[sample] for sample in successful] + [[] for _ in range(6)]
    template.sequence_parallel_size = 16
    template.padding_free = True
    sp = SimpleNamespace(gqa_head_repeats=True, sp_world_size=16, rp_world_size=1, world_size=16, sp_group=None)
    monkeypatch.setattr(grpo_trainer, 'sequence_parallel', sp)
    monkeypatch.setattr(rollout_mixin, 'sequence_parallel', sp)

    def gather_samples(out, data, group):
        assert data == local
        out[:] = local_samples

    monkeypatch.setattr(rollout_mixin.dist, 'all_gather_object', gather_samples)

    for rank, local in enumerate(local_samples):
        trainer = _trainer(template, 'rollout')
        trainer.accelerator.process_index = rank
        trainer.args.steps_per_generation = 2
        trainer.args.gradient_accumulation_steps = 32
        trainer._buffered_inputs = None
        trainer._generate_and_score_completions = trainer._prepare_batch_inputs
        trainer._get_per_token_logps_and_entropies = lambda *args, **kwargs: pytest.fail('unexpected scoring forward')

        expected = iter([[], [[2]] * 160, [[False]] * 160, [(s.request_id, None) for s in successful]])
        monkeypatch.setattr(grpo_trainer, 'gather_object', lambda _: next(expected))
        slots = []
        for trainer._step in range(32):
            slots.append(trainer._prepare_inputs(local))
        assert next(expected, None) is None
        assert slots[:22] == [{'_sp_idle': True}] * 22
        active = [slot['grpo_batch'] for slot in slots[22:]]
        assert [batch.old_per_token_logps[0, 0].item() for batch in active] == list(range(-1, -11, -1))
        assert all(batch.num_items_in_batch.item() == 320 for batch in active)
        assert trainer.compute_loss(trainer.model, slots[0]).item() == 0

        trainer.beta = 0.04
        message = 'rank 7, micro-batch 9: sample 0 has 0 rollout logprobs for 2 loss tokens'
        if rank == 7:
            successful[-1].rollout_logprobs = []

        def gather_errors(errors):
            assert errors == ([message] if rank == 7 else [])
            return [message]

        monkeypatch.setattr(grpo_trainer, 'gather_object', gather_errors)
        with pytest.raises(ValueError, match=message):
            trainer._prepare_batch_inputs(local)
        successful[-1].rollout_logprobs = [[-10.0, -2.0]]
