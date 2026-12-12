# Multi-turn Training

In reinforcement-learning scenarios, the model may need to interact with the environment over multiple turns (e.g., tool calls).
This interactive training requires the model to carry out continuous reasoning based on the feedback from the environment.
This document explains in detail how to customise the multi-turn training workflow in GRPO training.

> GKD also supports multi-turn training, sharing the same `MultiTurnScheduler` infrastructure as GRPO.

The figure below shows a typical multi-turn training process, where the model may perform several rollout rounds that include environment interaction, tool calls, and so on:

![Multi-turn example](../../../../resources/grpo_multi_turn.png)

## MultiTurnScheduler

`MultiTurnScheduler` is an abstract base class that provides the default multi-turn dialogue-management logic.
Its workflow is illustrated below:

<img src="https://raw.githubusercontent.com/modelscope/ms-swift/main/docs/resources/multiturn_pipeline.png" width="300" />

The scheduler is responsible for two core functions:
- **Termination check** — decide whether the current turn of inference should stop via `check_finished`.
- **Inference request construction** — build the request object for the next turn via `step`.

Key methods of the abstract base class `MultiTurnScheduler`:

```python
class MultiTurnScheduler(ABC):

    def __init__(self, max_turns: Optional[int] = None, *args, **kwargs):
        self.max_turns = max_turns

    def on_trajectory_start(self, requests: List['RolloutInferRequest']) -> None:
        """Called before the first inference turn to initialize trajectory-level state.

        This method can directly modify requests (e.g., inject initial environment observation).
        Default is no-op.
        """
        pass

    def on_turn_end(self, infer_request: 'RolloutInferRequest',
                    response_choice: 'ChatCompletionResponseChoice',
                    current_turn: int) -> Dict[str, Any]:
        """Called after the assistant message is appended and before check_finished.

        Used to advance the environment state (e.g., env.step) and return per-turn metadata.

        Returns:
            Dict[str, Any]: may optionally contain:
                - 'done' (bool): if present, overrides the result of check_finished
                - 'rollout_infos' (dict): merged into the accumulated trajectory info
        Default returns an empty dict (no-op).
        """
        return {}

    def step(self, infer_request: 'RolloutInferRequest', response_choice: 'ChatCompletionResponseChoice',
             current_turn: int) -> Dict:
        """
        Handle the transition between dialogue turns.

        Args:
            infer_request: current inference request
            response_choice: response of the current turn
            current_turn: current turn index (starting from 1)

        Returns:
            Dict[str, Any]: a dict containing the result of this turn
                - infer_request (required): the inference request for the next turn
                - response_token_ids (optional): token IDs of each rollout response
                - response_loss_mask (optional): loss mask of each rollout response
                - rollout_logprobs (optional): token logps of each rollout response
                - rollout_infos (optional): extra information
        """
        raise NotImplementedError

    def check_finished(self, infer_request: 'RolloutInferRequest', response_choice: 'ChatCompletionResponseChoice',
                       current_turn: int) -> bool:
        """
        Default termination logic for multi-turn rollout.

        Termination conditions:
        1. The response is truncated (finish_reason == 'length').
        2. The dialogue reaches the maximum number of turns (if max_turns is set).

        Args:
            infer_request: the inference request
            response_choice: response choice containing finish_reason
            current_turn: current turn index

        Returns:
            bool: True to stop, False to continue
        """
        if response_choice.finish_reason == 'length':
            return True
        if self.max_turns and current_turn >= self.max_turns:
            return True
        return False
```

Arguments passed to `step` and `check_finished`:
- **infer_request**: current inference request
- **response_choice**: inference result of the current turn
- **current_turn**: current turn index (starting from 1)

<details><summary>Input example (click to expand)</summary>

```python
infer_request
"""
RolloutInferRequest(
    messages=[
        {'role': 'system', 'content': 'A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>\n'}, {'role': 'user', 'content': 'What is the value of $\\sqrt{36 \\times \\sqrt{16}}$?'},
        {'role': 'assistant', 'content': 'To find the value of \\(\\sqrt{36 \\times \\sqrt{16}}\\), we will break down the problem step-by-step.\n\nFirst, we need to evaluate the inner square root:\n\\[\n\\sqrt{16}\n\\]\nWe know that:\n\\[\n4^2 = 16 \\implies \\sqrt{16} = 4\n\\]\n\nNext, we substitute this result back into the original expression:\n\\[\n\\sqrt{36 \\times \\sqrt{16}} = \\sqrt{36 \\times 4}\n\\]\n\nNow, we need to evaluate the product inside the square root:\n\\[\n36 \\times 4 = 144\n\\]\n\nSo, the expression simplifies to:\n\\[\n\\sqrt{144}\n\\]\n\nFinally, we determine the square root of 144:\n\\[\n\\sqrt{144} = 12\n\\]\n\nThus, the value of \\(\\sqrt{36 \\times \\sqrt{16}}\\) is:\n\\[\n\\boxed{12}\n\\]'}
    ],
    images=[],
    audios=[],
    videos=[],
    tools=None,
    objects={},
    data_dict={
        'problem': 'What is the value of $\\sqrt{36 \\times \\sqrt{16}}$?',
        'solution': "To solve the problem, we need to evaluate the expression \\(\\sqrt{36 \\times \\sqrt{16}}\\).\n\nWe can break down the steps as follows:\n\n1. Evaluate the inner square root: \\(\\sqrt{16}\\).\n2. Multiply the result by 36.\n3. Take the square root of the product obtained in step 2.\n\nLet's compute this step by step using Python code for accuracy.\n```python\nimport math\n\n# Step 1: Evaluate the inner square root\ninner_sqrt = math.sqrt(16)\n\n# Step 2: Multiply the result by 36\nproduct = 36 * inner_sqrt\n\n# Step 3: Take the square root of the product\nfinal_result = math.sqrt(product)\nprint(final_result)\n```\n```output\n12.0\n```\nThe value of \\(\\sqrt{36 \\times \\sqrt{16}}\\) is /\\(\\boxed{12}\\)."
        }
    )
"""
response_choice
"""
ChatCompletionResponseChoice(
    index=0,
    message=ChatMessage(
        role='assistant',
        content='To find the value of \\(\\sqrt{36 \\times \\sqrt{16}}\\), we will break down the problem step-by-step.\n\nFirst, we need to evaluate the inner square root:\n\\[\n\\sqrt{16}\n\\]\nWe know that:\n\\[\n4^2 = 16 \\implies \\sqrt{16} = 4\n\\]\n\nNext, we substitute this result back into the original expression:\n\\[\n\\sqrt{36 \\times \\sqrt{16}} = \\sqrt{36 \\times 4}\n\\]\n\nNow, we need to evaluate the product inside the square root:\n\\[\n36 \\times 4 = 144\n\\]\n\nSo, the expression simplifies to:\n\\[\n\\sqrt{144}\n\\]\n\nFinally, we determine the square root of 144:\n\\[\n\\sqrt{144} = 12\n\\]\n\nThus, the value of \\(\\sqrt{36 \\times \\sqrt{16}}\\) is:\n\\[\n\\boxed{12}\n\\]', tool_calls=None),
        finish_reason='stop',
        logprobs=None,
        messages=None)
"""
# response_choice.messages will be copied at the end of multi-turn inference.
```
</details>

<br>
<br>

The default `check_finished` logic stops inference in the following cases:
- The model reply is truncated, i.e. exceeds `max_completion_length`.
- The number of inference turns exceeds the specified maximum.

For the full default multi-turn rollout logic, see the `run` method of the class.
You can override `run` to implement a completely custom workflow.

## Setting multi-turn parameters

Specify the scheduler via `multi_turn_scheduler` in the `swift rollout` command:

```bash
swift rollout \
    --model Qwen/Qwen3-1.7B \
    --vllm_use_async_engine true \
    --multi_turn_scheduler thinking_tips_scheduler \
    --vllm_max_model_len 32768 \
    --vllm_gpu_memory_utilization 0.8 \
    --max_turns 3
```

> With the `external_plugins` argument you can register your own local scheduler with ms-swift.
> Refer to the [plugin code](https://github.com/modelscope/ms-swift/blob/main/examples/train/grpo/plugin/plugin.py).

A full multi-turn training script can be found [here](https://github.com/modelscope/ms-swift/blob/main/examples/train/grpo/external/vllm_multi_turn.sh).

For multi-turn rollout we use `AsyncEngine` to perform efficient batched asynchronous sampling.
AsyncEngine reduces compute bubbles in multi-turn inference:

<img src="https://raw.githubusercontent.com/modelscope/ms-swift/main/docs/resources/asyncengine.png" width="400" />

Use the `vllm_use_async_engine` argument in the `rollout` command to specify the engine type (async is the default).

> Note: The async engine is only available in server mode.

### GYM environment training

If your multi-turn task can be modeled as a standard gym environment (`reset` / `step` / reward produced by the env directly), use the built-in `gym_scheduler` and implement an `Env` subclass to describe the task.

`GYMScheduler` is based on the generic hook protocol and does not require overriding the `run` method:
- **`on_trajectory_start`**: calls `env.reset` and injects the initial observation into the first user message
- **`on_turn_end`**: calls `env.step` to advance the environment, returns `{'done': bool, 'rollout_infos': dict}`

This design makes `GYMScheduler` compatible with both server mode (`run()`) and colocate mode (`run_multi_turn()`) — users only need to implement the `Env` interface.

See the [GYM environment training doc](./gym_env.md) for the full interface, the steps to define a custom env, and a minimal end-to-end example with no external dependencies (FrozenLake — runs out of the box on Megatron in colocate mode).

## Advanced topics

### Customising the interaction logic

In the default logic we treat the whole multi-turn rollout as one trajectory when computing the loss.
This assumes the model's history is not modified during interaction.

In some scenarios you may need to dynamically change the history during rollout (e.g., compressing context).
In that case each turn should be treated as a separate trajectory.

#### Approach 1: Using hooks

```python
class CustomScheduler(MultiTurnScheduler):
    def on_trajectory_start(self, requests):
        # Initialise before the first turn (e.g., env.reset, inject initial state)
        for req in requests:
            req.messages = [system_msg, user_msg(initial_observation)]

    def on_turn_end(self, req, response_choice, current_turn):
        # Advance state after each turn, return done and rollout_infos
        next_obs, reward, done = self.advance_env(req.messages)
        return {
            'done': done,
            'rollout_infos': {'reward': reward, ...}
        }
```

This approach works with both server mode and colocate mode, and does not require overriding the `run` method.

#### Approach 2: Overriding the `run` method (fully custom)

A common scenario is for "thinking" models: during real inference the model keeps only the last reasoning step and discards previous ones.

For such cases override the `run` method in your scheduler to return the result for each rollout turn individually.
The built-in `ThinkingModelTipsScheduler` shows how to fully customise multi-turn inference by overriding `run()`.
See the implementation in [multi_turn.py](https://github.com/modelscope/ms-swift/blob/main/swift/rollout/multi_turn.py).

**NOTE**: In this scenario, the data for a single trajectory is split into multiple records. When computing rewards, you must assign the same reward to every record that belongs to the same trajectory.

The complete trajectory can be accessed via `trajectory_inputs` in `kwargs`.

For a concrete implementation, see the [MultiTurnThinkingTips class](https://github.com/modelscope/ms-swift/blob/main/examples/train/grpo/plugin/plugin.py)

### Multimodal Data Override
In multimodal, multi-turn interactions, you may need to dynamically add, delete, or modify multimodal data during the conversation and ensure these changes are synchronized to the trainer.

Implementation: Use `rollout_infos` to override the original multimodal content in the dataset by specifying the corresponding keys.

Supported override keys: images, audios, videos.

For details, see [DeepEyes Scheduler](https://github.com/modelscope/ms-swift/blob/main/examples/train/grpo/plugin/deepeyes/deepeyes_plugin.py#L403-L404).

### Returning response token IDs

In the default workflow the scheduler returns text, the trainer re-encodes it to token IDs for training.
To avoid this extra encoding, have the scheduler return `response_token_ids` directly.

Steps:

- Read the `token_ids` attribute from `response_choice` to obtain the sequence.
- Include `response_token_ids` in the dict returned by `step` / `run`; the trainer can then use them directly.

For a concrete implementation, refer to the [ThinkingModelTipsScheduler class](https://github.com/modelscope/ms-swift/blob/main/swift/rollout/multi_turn.py)

### Loss mask

When the environment or a tool call returns content that becomes part of the model response, you may want to mask it so the model is not penalised on externally generated tokens.

You can set the loss mask in two ways.

**1. Using `loss_scale`**

ms-swift provides the `loss_scale` parameter to scale or mask parts of the response.
For example, `--loss_scale last_round` zeroes out the loss for all but the last round.
Custom `loss_scale` can also be implemented; see the [customisation guide](../../../Customization/Architecture.md#loss-scale).

> Note: In GRPO, `loss_scale` serves only as a mask; it does not scale the loss.

**2. Using `loss_mask`**

In `step` or `run`, set `response_loss_mask` to define a custom mask.
This requires returning `response_token_ids`; the mask must be the same length.
When `response_loss_mask` is provided, `loss_scale` is ignored.

For how to return response_loss_mask, see the [ToolCallScheduler class](https://github.com/modelscope/ms-swift/blob/main/examples/train/grpo/plugin/plugin.py)
### Reward-function related tips

**Accessing multi-turn rollout information in a reward function**

Return a `rollout_infos` object from `step` / `run`, then read it from `kwargs` in the reward function:

```python
class Scheduler():
    def step(self, infer_request: 'RolloutInferRequest', response_choice: 'ChatCompletionResponseChoice',
             current_turn: int) -> Dict:
        ...
        return {'infer_request': infer_request, 'rollout_infos': extra_dict}

class RewardFunction():
    def __call__(self, completions, **kwargs):
        infos = kwargs.get('rollout_infos', {})
        ...
```

### Accessing additional dataset information in scheduler

Set `--vllm_server_pass_dataset` on the training side to pass other dataset columns to the scheduler.
They can be read from `infer_request.data_dict`.

### Training-Inference-Mismatch

Swift supports returning rollout logprobs from the vLLM side to address training-inference mismatch issues. For details, please refer to this [document](../AdvancedResearch/training_inference_mismatch.md).

In multi-turn training, if `rollout_importance_sampling_mode` is enabled, the framework automatically collects log probabilities from each rollout turn to correct off-policy issues.

**Default Behavior**:
- When using the default `run` method, the framework automatically extracts log probabilities from `response_choice.logprobs`
- These logprobs are passed to the trainer along with `response_token_ids` and `response_loss_mask`

**Notes for Custom Schedulers**:

If you modify the response in your `step` method (e.g., truncation, adding content), you need to return the corresponding `rollout_logprobs`:

**Key Rules**:
- The length of `rollout_logprobs` should equal the count of 1s in `response_loss_mask`
- For tokens with `loss_mask=0` (e.g., user-added prompts, tool return results), no logprobs are needed
- If `step` does not return `rollout_logprobs`, the framework will automatically extract them from `response_choice.logprobs`

**When Overriding the `run` Method**:

If you completely override the `run` method, you need to manually collect and pass `rollout_logprobs`

For implementation, please refer to [here](https://github.com/modelscope/ms-swift/blob/main/swift/rollout/multi_turn.py)

## Continuous batching within a colocate rollout

For Transformers GRPO, set `--use_vllm true --vllm_mode colocate --async_generate false --vllm_colocate_continuous_batching true`. The number of instances is the training world size divided by `--vllm_tensor_parallel_size`, and `--vllm_max_num_seqs` sets the capacity of each instance. For example, 16 ranks with `--vllm_tensor_parallel_size 8 --vllm_max_num_seqs 2` give two TP8 instances with two slots each. Keep the sleep and offload settings for training on the same devices. This interface uses in-process vLLM V1 (≥ 0.10.2) with `external_launcher` and synchronous engine steps. Swift disables vLLM `async_scheduling` for this mode.

Call `self.run_colocate_rollout(caller)` on every rank from the trainer's `_infer_single_or_multi_turn` hook. Each rank runs its callback on a producer thread. Callbacks may run several agents using the per-round handle, and ranks with no local work can return immediately. This example submits each local sample independently and retrieves its result by ID.

```python
import asyncio
from dataclasses import replace


def _infer_single_or_multi_turn(self, samples, request_config, is_global_inputs=False):
    requests = self.samples2requests(samples)
    config = self._get_request_config()

    def caller(rollout):
        async def generate(index, request):
            request_id = request.uuid or str(index)
            seed = (config.seed or 0) + index
            rollout.submit(request_id, request, replace(config, seed=seed), session_id=request_id, timeout=120)
            return await rollout.result_async(request_id)

        async def run():
            outputs = await asyncio.gather(*(generate(i, req) for i, req in enumerate(requests)))
            rollout.finish()
            return outputs

        return asyncio.run(run())

    return self._postprocess_rollout_outputs(samples, self.run_colocate_rollout(caller))
```

Each request can set its own `RequestConfig`, including `seed`, `max_tokens`, and `stop`. Use a fresh request ID with the same `session_id` for a later turn. A new request may use another instance when its preferred instance is full. When every instance is full, it stays in the shared queue. Use `result(id)` for a blocking call or `result_async(id)` to await requests independently. The returned `RolloutOutput` includes `response.id`, `response_token_ids[0]`, and `rollout_logprobs[0]` in sampled order. When using `old_policy_logps_source=rollout`, preserve that mode's sampling settings and align multi-turn results with the trajectory's loss masks.

`cancel(id)` cancels a queued or active request at a step boundary. The timeout in `submit(..., timeout=...)` spans queueing and generation. Cancelling a task awaiting `result_async` also requests an abort. `finish()` closes submissions on this rank, and returning from the callback closes submissions automatically. Training resumes after all callbacks finish and the engines drain. A caller or engine exception is propagated across ranks and aborts the round. Device collective failures are handled by the process group timeout.

Set `trace_schedule=True` to log the vLLM scheduling decisions on each instance's TP leader. Request IDs appear as `<origin rank>:<request ID>`. To verify a late admission, wait for A in `decoding`, submit B, and look for both IDs in the same `scheduled` record. Check that B's callback returns first. The instances synchronize CPU control messages at each step boundary.

### Pretokenized text prompts for TITO

Inside the same rollout callback, the first request can use messages as usual. For a later turn, pass the complete pretokenized prompt to `submit(..., prompt_token_ids=...)`. Swift sends these IDs to vLLM directly, bypassing message rendering, tokenization, and template truncation. The `InferRequest` can still carry messages, tools, and `chat_template_kwargs` for response decoding and tool parsing. Use `messages=[]` when only other metadata is needed. This path supports text inputs, including text sent to a multimodal model.

```python
from swift.infer_engine import InferRequest

first_id = rollout.submit('agent-1-turn-1', first_request, session_id='agent-1')
first = await rollout.result_async(first_id)

# Tool execution and suffix encoding take place in the caller.
next_prompt = first.response.prompt_token_ids + first.response_token_ids[0] + suffix_ids
metadata = InferRequest(messages=[], tools=tools)
next_id = rollout.submit(
    'agent-1-turn-2', metadata, session_id='agent-1', prompt_token_ids=next_prompt)
second = await rollout.result_async(next_id)
```

`prompt_token_ids` must be a nonempty list of nonnegative integers and include any special tokens needed by the caller. The shared context limit is the smallest vLLM `max_model_len` among the instances that can serve the request. If the prompt reaches or exceeds that limit, `submit()` raises `ValueError` before queueing. A `max_tokens` that exceeds the remaining context is capped at the remaining space. `max_tokens=None` uses all remaining space. Omitting `prompt_token_ids` uses the message template path.

`result.response.prompt_token_ids` contains the prompt reported by vLLM, which Swift checks against the submitted IDs. `result.response_token_ids[0]` and `result.rollout_logprobs[0]` align token by token. Any sampled EOS, stop token, or tokens that triggered a stop string are preserved as returned by vLLM, even if the decoded text omits the ending. Swift adds no EOS on length termination. Inspect the returned IDs and encode only missing boundaries and new content into `suffix_ids`.
