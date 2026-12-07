# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
import torch.nn.functional as F
from contextlib import nullcontext
from importlib import import_module
from transformers import masking_utils, modeling_flash_attention_utils
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from types import SimpleNamespace

from swift.model.models.qwen import _get_local_conv_weights, _run_qwen3_5_causal_conv1d
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer, RolloutTrainerMixin
from swift.sequence_parallel import GatherLoss, sequence_parallel
from swift.sequence_parallel.sequence_parallel import SequenceParallel


def _model_config():
    return SimpleNamespace(
        model_info=SimpleNamespace(model_name='Qwen3.8-27B'),
        config=SimpleNamespace(
            model_type='qwen3_5',
            text_config=SimpleNamespace(
                num_attention_heads=24,
                num_key_value_heads=4,
                linear_num_key_heads=16,
                linear_num_value_heads=48,
                attention_dropout=0.0,
                _attn_implementation='sdpa')))


def test_sp16_mesh_uses_pure_ulysses(monkeypatch):
    monkeypatch.setenv('WORLD_SIZE', '16')
    sp = SequenceParallel()
    model = _model_config()
    assert sp._get_gqa_head_repeats(8, model, False) is None
    assert sp._get_gqa_head_repeats(16, model, False) == (2, 4)
    with pytest.raises(ValueError, match='padding_free'):
        sp._get_gqa_head_repeats(16, model, True)
    monkeypatch.setenv('WORLD_SIZE', '8')
    with pytest.raises(ValueError, match='world size of 16'):
        sp._get_gqa_head_repeats(16, model, False)
    model.config.text_config.linear_num_value_heads = 32
    with pytest.raises(ValueError, match='48 linear V'):
        sp._get_gqa_head_repeats(16, model, False)
    model.model_info.model_name = 'Qwen3.5-27B'
    assert sp._get_gqa_head_repeats(16, model, False) is None

    sp.world_size = 16
    sp.num_heads = 4
    monkeypatch.setenv('WORLD_SIZE', '16')
    sp_module = import_module('swift.sequence_parallel.sequence_parallel')
    monkeypatch.setattr(sp_module, 'init_device_mesh', lambda _, **kwargs: kwargs['mesh_shape'])
    sp._init_device_mesh()
    assert sp.device_mesh == (1, 4, 4)
    sp.gqa_head_repeats = (2, 4)
    sp._init_device_mesh()
    assert sp.device_mesh == (1, 16)


def test_qwen_sp16_gqa_preserves_causal_outputs_and_gradients(monkeypatch):

    class HeadShards:
        """Simulate all ranks on CPU, with the same contiguous head partitions as Ulysses."""

        def __init__(self, local_attn, sp):
            self.local_attn = local_attn

        def __call__(self, query, key, value, mask, **kwargs):
            shards = zip(*(tensor.chunk(16, dim=2) for tensor in (query, key, value)))
            outputs = []
            for q, k, v in shards:
                assert (q.shape[2], k.shape[2], v.shape[2]) == (3, 1, 1)
                outputs.append(self.local_attn(q, k, v, mask, **kwargs))
            return torch.cat(outputs, dim=2)

    sp_module = import_module('swift.sequence_parallel.sequence_parallel')
    monkeypatch.setattr(sp_module, 'DistributedAttention', HeadShards)
    monkeypatch.setattr(modeling_flash_attention_utils, 'is_flash_attn_available', lambda: False)
    for interface in (ALL_ATTENTION_FUNCTIONS, masking_utils.ALL_MASK_ATTENTION_FUNCTIONS):
        monkeypatch.setattr(interface, '_global_mapping', interface._global_mapping.copy())
        monkeypatch.setattr(interface, '_local_mapping', interface._local_mapping.copy())
    monkeypatch.setattr(masking_utils, 'flash_attention_mask', masking_utils.flash_attention_mask)
    monkeypatch.setattr(masking_utils, 'create_causal_mask', masking_utils.create_causal_mask)
    monkeypatch.setattr(masking_utils, 'origin_create_causal_mask', None, raising=False)

    attention = torch.nn.Identity()
    attention.is_causal = True
    attention.num_key_value_groups = 6
    sp = SequenceParallel()
    sp.world_size = sp.sp_world_size = 16
    sp.rp_world_size = 1
    sp.gqa_head_repeats = (2, 4)
    sp._prepare_flash_attn(attention)

    generator = torch.Generator().manual_seed(42)
    raw = [torch.randn(1, n_heads, 19, 8, generator=generator, dtype=torch.float64) for n_heads in (24, 4, 4)]
    q, k, v = [tensor.requires_grad_() for tensor in raw]
    # Use the same rotated Q/K in both paths. The SP padding positions have no loss.
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    angles = torch.randn(1, 19, 4, generator=generator, dtype=q.dtype)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, angles.cos(), angles.sin())
    q_pad, k_pad, v_pad = [F.pad(tensor, (0, 0, 0, 13)) for tensor in (q_rot, k_rot, v)]
    actual, _ = ALL_ATTENTION_FUNCTIONS['sdpa'](attention, q_pad, k_pad, v_pad, None)
    expected = F.scaled_dot_product_attention(
        q_rot, k_rot.repeat_interleave(6, dim=1), v.repeat_interleave(6, dim=1), is_causal=True).transpose(1, 2)
    torch.testing.assert_close(actual[:, :19], expected)
    mask = torch.tensor([i >= 4 and i not in {8, 9, 10, 15} for i in range(19)])
    actual_grad = torch.autograd.grad(actual[:, :19][:, mask].square().sum(), (q, k, v), retain_graph=True)
    expected_grad = torch.autograd.grad(expected[:, mask].square().sum(), (q, k, v))
    for actual_tensor, expected_tensor in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual_tensor, expected_tensor)


def test_gdn_sp16_depthwise_convolution_channels_and_bias():
    torch.manual_seed(42)
    model = SimpleNamespace(
        key_dim=32, head_k_dim=2, head_v_dim=2, conv1d=torch.nn.Conv1d(160, 160, 4, groups=160, bias=True))
    x = torch.randn(1, 19, 160)
    partitions = (32, 32, 96)
    q, k, v = x.split(partitions, dim=-1)
    shards = []
    for rank in range(16):
        weights, bias = _get_local_conv_weights(model, sp_rank=rank, local_num_k_heads=1, local_num_v_heads=3)
        local_x = torch.cat(
            (q[..., 2 * rank:2 * rank + 2], k[..., 2 * rank:2 * rank + 2], v[..., 6 * rank:6 * rank + 6]), dim=-1)
        local_conv = _run_qwen3_5_causal_conv1d(local_x, weights, bias, 'silu', None, None)
        shards.append(local_conv.split((2, 2, 6), dim=-1))
    actual = torch.cat([torch.cat(part, dim=-1) for part in zip(*shards)], dim=-1)
    expected = _run_qwen3_5_causal_conv1d(x, model.conv1d.weight.squeeze(1), model.conv1d.bias, 'silu', None, None)
    torch.testing.assert_close(actual, expected)


def test_sp16_grpo_short_window_keeps_real_backward_in_final_slot(monkeypatch):
    chunks = [[segment] for segment in range(4)] + [[] for _ in range(12)]
    monkeypatch.setattr(RolloutTrainerMixin, 'split_by_mini_batches', lambda *_: chunks)
    monkeypatch.setattr(sequence_parallel, 'gqa_head_repeats', (2, 4))
    trainer = object.__new__(GRPOTrainer)
    trainer.args = SimpleNamespace(steps_per_generation=1, gradient_accumulation_steps=16, report_to=[])
    trainer.model = SimpleNamespace(training=True)
    trainer.template = SimpleNamespace(sequence_parallel_size=16)
    trainer.accelerator = SimpleNamespace(device='cpu', is_main_process=True)
    trainer.loss_type = 'dapo'
    trainer.num_iterations = 1
    trainer._train_profile = None
    trainer._buffered_inputs = None
    trainer._generate_and_score_completions = lambda _: [dict(segment=s) for (s, ) in trainer.split_by_mini_batches([])]

    actual = []
    for trainer._step in range(16):
        actual.append(trainer._prepare_inputs([]))
    assert actual == [{'_sp_idle': True}] * 12 + [dict(segment=s) for s in range(4)]
    assert trainer.compute_loss(trainer.model, actual[0]).item() == 0.0
    trainer._step = 0
    trainer.current_gradient_accumulation_steps = 3
    with pytest.raises(ValueError, match='full accumulation window'):
        trainer._prepare_inputs([])
    trainer._generate_and_score_completions = lambda _: [dict(segment=s) for s in range(17)]
    with pytest.raises(ValueError, match='1 to 16 SP16 micro-batches'):
        trainer._prepare_inputs([])


def test_grpo_sp_logps_exclude_sequence_padding(monkeypatch):
    trainer = object.__new__(GRPOTrainer)
    trainer.temperature = 1.0
    trainer.template = SimpleNamespace(padding_free=False)
    trainer.processing_class = SimpleNamespace(pad_token_id=0)
    trainer._template_context = lambda *_: nullcontext()
    monkeypatch.setattr(sequence_parallel, 'prepare_inputs', lambda _: None)
    ids = torch.arange(19).unsqueeze(0)
    labels = torch.roll(F.pad(ids, (0, 13)), shifts=-1, dims=-1)
    monkeypatch.setattr(sequence_parallel, 'pad_and_split_inputs', lambda *args, **kwargs:
                        (None, None, labels, None, None, None, None))
    monkeypatch.setattr(GatherLoss, 'apply', lambda logps, *_: (logps, None))
    logits = torch.randn(1, 32, 24, generator=torch.Generator().manual_seed(42))

    def model(**_):
        return SimpleNamespace(logits=logits)

    actual, _ = trainer._get_logps_via_sp(model, {}, None, 9, ids)
    expected = logits[:, 9:18].log_softmax(dim=-1).gather(-1, ids[:, 10:].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(actual, expected)
