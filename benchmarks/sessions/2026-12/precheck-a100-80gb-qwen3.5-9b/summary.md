# Pre-check: Qwen/Qwen3.5-9B on 2x A100-80GB, vllm/vllm-openai:v0.33.0 (vLLM 0.33.0)

## What the main run assumes of vLLM

- [confirmed] POST /sleep?level=1 puts an engine to sleep (/is_sleeping says true): tp 2: asleep in 3.14 s
- [confirmed] GET /health answers 200 while an engine is asleep (a supervisor polling it keeps it): tp 2: HTTP 200
- [confirmed] a level-1 sleep frees enough for a second engine at the --gpu-memory-utilization asked: tp 2: leftover at most 4018 MiB per GPU, second engine at 0.9
- [confirmed] a second engine starts and serves on the same GPUs beside a sleeping one: tp 2: ready in 143.14 s
- [confirmed] POST /wake_up wakes the engine, and it answers a prompt as before the sleep (temperature 0): tp 2: woke in 2.17 s (plain form)
- [confirmed] the light layout starts beside the sleeping one at the --gpu-memory-utilization their leftover allows, vLLM sizing its own KV cache: --gpu-memory-utilization 0.9: ready in 141.13 s
- [confirmed] vllm:num_requests_running and vllm:num_requests_waiting reach 0 once the load stops (the drain is judged at the engine): 4 drains, 2.06 s at most
- [confirmed] POST /reset_prefix_cache succeeds on a drained engine: 4 resets
- [confirmed] a woken engine's first answer reuses no cached tokens (prompt_tokens_details.cached_tokens is reported, and is 0): 6 wakes: 0 cached tokens each
- [confirmed] a woken engine's first answer equals its answer before it first slept (temperature 0): 6 wakes: every first answer the same
- [confirmed] a woken engine's prefix cache works again (the repeated canary is served with cached tokens > 0): 6 wakes: 528, 528, 528, 528, 528, 528 cached tokens
- [confirmed] sleeping engines leave the same leftover on the GPUs from cycle to cycle: +0 MiB from the first switch to the last

## Sleep/wake check: sleep

every step worked at every size, and the second engine fitted

### tensor-parallel 2: sleep

Timings (s): first_start 289.31, first_request 0.362, sleep 3.14, second_start 143.14, second_request 0.373, second_stop 0.84, second_release 0.02, wake 2.17, request_after_wake 0.36, final_release 0.02

| after | GPU 0 MiB | GPU 1 MiB |
|---|---|---|
| baseline | 744 | 744 |
| awake | 75,425 | 75,425 |
| asleep | 4,761 | 4,761 |
| both | 77,757 | 77,757 |
| awake_again | 75,449 | 75,449 |

## Switch check: switch ok

4 switches, every canary passed, every gap within 15 s

Light layout: --gpu-memory-utilization 0.9, KV cache sized by vLLM. Start (s): {'heavy-a': 232.32, 'heavy-b': 232.32, 'light': 141.13}.

| cycle | switch | stop | drain | reset | sleep | wake | canary | gap s | ok |
|---|---|---|---|---|---|---|---|---|---|
| 1 | light -> heavy | 0.0 | 1.02 | 0.007 | 3.058 | 2.721 | 0.629 | 7.435 | yes |
| 1 | heavy -> light | 0.0 | 2.058 | 0.005 | 2.389 | 1.785 | 0.46 | 6.697 | yes |
| 2 | light -> heavy | 0.0 | 2.028 | 0.005 | 3.016 | 2.834 | 0.628 | 8.511 | yes |
| 2 | heavy -> light | 0.0 | 2.054 | 0.005 | 2.639 | 1.759 | 0.454 | 6.911 | yes |

Memory per GPU after each step (MiB):

| cycle | switch | step | GPU 0 | GPU 1 |
|---|---|---|---|---|
| 1 | light -> heavy | stop | 77,243 | 77,243 |
| 1 | light -> heavy | drain | 77,243 | 77,243 |
| 1 | light -> heavy | reset | 77,243 | 77,243 |
| 1 | light -> heavy | sleep | 6,009 | 6,009 |
| 1 | light -> heavy | wake | 70,395 | 70,395 |
| 1 | light -> heavy | canary | 70,497 | 70,497 |
| 1 | heavy -> light | stop | 70,499 | 70,499 |
| 1 | heavy -> light | drain | 70,499 | 70,499 |
| 1 | heavy -> light | reset | 70,499 | 70,499 |
| 1 | heavy -> light | sleep | 6,009 | 6,009 |
| 1 | heavy -> light | wake | 77,209 | 77,209 |
| 1 | heavy -> light | canary | 77,267 | 77,267 |
| 2 | light -> heavy | stop | 77,267 | 77,267 |
| 2 | light -> heavy | drain | 77,267 | 77,267 |
| 2 | light -> heavy | reset | 77,267 | 77,267 |
| 2 | light -> heavy | sleep | 6,009 | 6,009 |
| 2 | light -> heavy | wake | 70,395 | 70,395 |
| 2 | light -> heavy | canary | 70,497 | 70,497 |
| 2 | heavy -> light | stop | 70,499 | 70,499 |
| 2 | heavy -> light | drain | 70,499 | 70,499 |
| 2 | heavy -> light | reset | 70,499 | 70,499 |
| 2 | heavy -> light | sleep | 6,009 | 6,009 |
| 2 | heavy -> light | wake | 77,209 | 77,209 |
| 2 | heavy -> light | canary | 77,267 | 77,267 |
