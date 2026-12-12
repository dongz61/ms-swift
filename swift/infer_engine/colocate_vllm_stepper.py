# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from dataclasses import asdict

from swift.template import StdTemplateInputs
from swift.utils import get_logger
from .protocol import RolloutOutput


class GRPOVllmStepper:
    """Single-owner adapter for the in-process vLLM V1 engine."""

    def __init__(self, engine, rank, tp_size, trace_schedule=False, use_rollout_logps=False):
        from vllm import envs
        from vllm.distributed import get_tp_group

        self.swift_engine = engine
        self.engine = engine.engine
        core = getattr(getattr(self.engine, 'engine_core', None), 'engine_core', None)
        if (engine.use_async_engine or engine.distributed_executor_backend != 'external_launcher' or core is None
                or getattr(self.engine, 'dp_group', None) is not None
                or core.vllm_config.parallel_config.data_parallel_size != 1
                or core.vllm_config.parallel_config.pipeline_parallel_size != 1
                or getattr(core.vllm_config.parallel_config, 'prefill_context_parallel_size', 1) != 1
                or getattr(core, 'batch_queue', None) is not None):
            raise ValueError('Continuous colocate rollout requires in-process vLLM V1 with external_launcher, '
                             'TP only and async_scheduling disabled.')
        if not getattr(envs, 'VLLM_DISABLE_REQUEST_ID_RANDOMIZATION', True):
            raise ValueError('Continuous colocate rollout requires deterministic vLLM request IDs.')
        first_rank = rank // tp_size * tp_size
        if list(get_tp_group().ranks) != list(range(first_rank, first_rank + tp_size)):
            raise ValueError('The vLLM TP group does not match the Swift colocate instance.')
        self.scheduler = core.scheduler
        self.capacity = core.vllm_config.scheduler_config.max_num_seqs
        self.max_model_len = core.vllm_config.model_config.max_model_len
        self.leader = rank % tp_size == 0
        self.trace_schedule = trace_schedule and self.leader
        self.instance = rank // tp_size
        self.iteration = 0
        self.use_rollout_logps = use_rollout_logps
        self.requests = {}
        engine.template.set_mode('vllm')

    def state(self):
        return self.engine.get_num_unfinished_requests(), self.scheduler.has_requests()

    @torch.inference_mode()
    def add(self, engine_id, request, config, prompt_token_ids=None):
        from vllm.sampling_params import RequestOutputKind

        config.logprobs = True
        config.return_details = True
        template = self.swift_engine.template
        if prompt_token_ids is None:
            inputs = template.encode(request, return_template_inputs=True)
            self.swift_engine.set_default_max_tokens(config, inputs)
        else:
            template_inputs = StdTemplateInputs.from_dict(asdict(request))
            if template_inputs.is_multimodal:
                raise ValueError('prompt_token_ids supports text-only requests.')
            template._preprocess_tools(template_inputs)
            inputs = {'input_ids': prompt_token_ids.copy(), 'template_inputs': template_inputs}
        params = self.swift_engine._prepare_generation_config(config)
        self.swift_engine._add_stop_words(params, config)
        params.output_kind = RequestOutputKind.FINAL_ONLY
        if self.use_rollout_logps and (params.temperature != 1.0 or params.top_p != 1.0 or params.top_k not in (-1, 0)
                                       or params.min_p != 0.0 or params.repetition_penalty != 1.0
                                       or params.presence_penalty != 0.0 or params.frequency_penalty != 0.0
                                       or config.structured_outputs_regex):
            raise ValueError('old_policy_logps_source=rollout requires untransformed per-request sampling.')
        adapter_request = self.swift_engine._get_grpo_lora_request()
        self.requests[engine_id] = (inputs, config, prompt_token_ids)
        self.swift_engine._add_request(inputs, params, engine_id, adapter_request=adapter_request)

    def abort(self, engine_ids):
        if engine_ids:
            self.engine.abort_request(engine_ids)
            for engine_id in engine_ids:
                self.requests.pop(engine_id, None)

    def abort_all(self):
        self.abort(list(self.requests))

    def _trace_step(self):
        schedule = self.scheduler.schedule

        def traced_schedule():
            output = schedule()
            decoding = [
                req_id for req_id in output.num_scheduled_tokens
                if self.scheduler.requests[req_id].num_output_tokens > 0
            ]
            get_logger().info_if(
                f'colocate instance={self.instance} iteration={self.iteration} '
                f'scheduled={output.num_scheduled_tokens} decoding={decoding}', True)
            self.iteration += 1
            return output

        self.scheduler.schedule = traced_schedule
        try:
            return self.engine.step()
        finally:
            self.scheduler.schedule = schedule

    @torch.inference_mode()
    def step(self):
        outputs = self._trace_step() if self.trace_schedule else self.engine.step()
        results = {}
        for output in outputs:
            if not output.finished:
                continue
            engine_id = output.request_id
            inputs, config, prompt_token_ids = self.requests[engine_id]
            if prompt_token_ids is not None and (output.prompt_token_ids is None
                                                 or list(output.prompt_token_ids) != prompt_token_ids):
                raise ValueError(f'vLLM returned different prompt token IDs for {engine_id!r}.')
            result = None
            if self.leader:
                request_id = engine_id.split(':', 1)[1]
                (sample, ) = output.outputs
                token_ids = list(sample.token_ids)
                logprobs = sample.logprobs
                if token_ids and (logprobs is None or len(logprobs) != len(token_ids)):
                    raise ValueError(f'vLLM returned misaligned logprobs for {request_id!r}.')
                sampled_logps = [entry[token_id].logprob for entry, token_id in zip(logprobs or [], token_ids)]
                response = self.swift_engine._create_chat_completion_response(output, inputs, config, request_id)
                result = RolloutOutput(
                    response=response, response_token_ids=[token_ids], rollout_logprobs=[sampled_logps])
            results[engine_id] = result
            del self.requests[engine_id]
        return results
