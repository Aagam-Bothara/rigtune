# Pre-check: Qwen/Qwen3.5-9B on 2x L40S, vllm/vllm-openai:v0.33.0 (vLLM 0.33.0)

## What the main run assumes of vLLM

- [not reached] POST /sleep?level=1 puts an engine to sleep (/is_sleeping says true): the check stopped before this step
- [not reached] GET /health answers 200 while an engine is asleep (a supervisor polling it keeps it): no engine was put to sleep
- [not reached] a level-1 sleep frees enough for a second engine at the --gpu-memory-utilization asked: the check stopped before this step
- [not reached] a second engine starts and serves on the same GPUs beside a sleeping one: the check stopped before this step
- [not reached] POST /wake_up wakes the engine, and it answers a prompt as before the sleep (temperature 0): the check stopped before this step
- [**refuted**] vLLM starts an engine given --kv-cache-memory-bytes and --gpu-memory-utilization together: setup: the light layout did not start with --gpu-memory-utilization 0.90 --kv-cache-memory-bytes 34885284659: light exited with code 1 before it was ready: raise RuntimeError( (see switch-light.log)
- [not reached] vllm:num_requests_running and vllm:num_requests_waiting reach 0 once the load stops (the drain is judged at the engine): no switch got this far
- [not reached] POST /reset_prefix_cache succeeds on a drained engine: no switch got this far
- [not reached] a woken engine's first answer reuses no cached tokens (prompt_tokens_details.cached_tokens is reported, and is 0): no engine was woken and asked the canary
- [not reached] a woken engine's first answer equals its answer before it first slept (temperature 0): no engine was woken and asked the canary
- [not reached] a woken engine's prefix cache works again (the repeated canary is served with cached tokens > 0): no engine was woken and asked the canary
- [not reached] sleeping engines leave the same leftover on the GPUs from cycle to cycle: fewer than two switches were made

## Sleep/wake check: restart

tp 2, first engine start: the first engine was not ready after 600 s

### tensor-parallel 2: restart, failed at first engine start

Timings (s): final_release 0.02

| after | GPU 0 MiB | GPU 1 MiB |
|---|---|---|
| baseline | 563 | 564 |

## Switch check: switch failed

setup: the light layout did not start with --gpu-memory-utilization 0.90 --kv-cache-memory-bytes 34885284659: light exited with code 1 before it was ready: raise RuntimeError( (see switch-light.log)

Light layout: --gpu-memory-utilization 0.9, --kv-cache-memory-bytes 34885284659. Start (s): {'heavy-a': 185.22, 'heavy-b': 185.22}.
