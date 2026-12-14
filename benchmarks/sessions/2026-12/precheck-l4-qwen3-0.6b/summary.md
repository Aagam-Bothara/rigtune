# Pre-check: Qwen/Qwen3-0.6B on 2x L4, vllm/vllm-openai:v0.33.0 (vLLM 0.33.0)

## What the main run assumes of vLLM

- [confirmed] POST /sleep?level=1 puts an engine to sleep (/is_sleeping says true): tp 1: asleep in 0.65 s; tp 2: asleep in 0.45 s
- [confirmed] GET /health answers 200 while an engine is asleep (a supervisor polling it keeps it): tp 1: HTTP 200; tp 2: HTTP 200
- [confirmed] a level-1 sleep frees enough for a second engine at the --gpu-memory-utilization asked: tp 1: leftover at most 711 MiB per GPU, second engine at 0.86; tp 2: leftover at most 973 MiB per GPU, second engine at 0.85
- [confirmed] a second engine starts and serves on the same GPUs beside a sleeping one: tp 1: ready in 93.11 s; tp 2: ready in 109.13 s
- [confirmed] POST /wake_up wakes the engine, and it answers a prompt as before the sleep (temperature 0): tp 1: woke in 0.22 s (plain form); tp 2: woke in 0.12 s (plain form)
- [confirmed] vLLM starts an engine given --kv-cache-memory-bytes and --gpu-memory-utilization together: --gpu-memory-utilization 0.86 --kv-cache-memory-bytes 12181559050: ready in 108.13 s
- [confirmed] vllm:num_requests_running and vllm:num_requests_waiting reach 0 once the load stops (the drain is judged at the engine): 4 drains, 2.08 s at most
- [confirmed] POST /reset_prefix_cache succeeds on a drained engine: 4 resets
- [confirmed] a woken engine's first answer reuses no cached tokens (prompt_tokens_details.cached_tokens is reported, and is 0): 6 wakes: 0 cached tokens each
- [confirmed] a woken engine's first answer equals its answer before it first slept (temperature 0): 6 wakes: every first answer the same
- [confirmed] a woken engine's prefix cache works again (the repeated canary is served with cached tokens > 0): 6 wakes: 512, 512, 512, 512, 512, 512 cached tokens
- [confirmed] sleeping engines leave the same leftover on the GPUs from cycle to cycle: +0 MiB from the first switch to the last

## Sleep/wake check: sleep

every step worked at every size, and the second engine fitted

### tensor-parallel 1: sleep

Timings (s): first_start 160.2, first_request 0.227, sleep 0.65, second_start 93.11, second_request 0.224, second_stop 1.3, second_release 0.04, wake 0.22, request_after_wake 0.225, final_release 0.03

| after | GPU 0 MiB |
|---|---|
| baseline | 424 |
| awake | 21,103 |
| asleep | 1,135 |
| both | 20,436 |
| awake_again | 21,107 |

### tensor-parallel 2: sleep

Timings (s): first_start 163.21, first_request 0.181, sleep 0.45, second_start 109.13, second_request 0.174, second_stop 0.78, second_release 0.03, wake 0.12, request_after_wake 0.173, final_release 0.03

| after | GPU 0 MiB | GPU 1 MiB |
|---|---|---|
| baseline | 424 | 424 |
| awake | 21,175 | 21,175 |
| asleep | 1,397 | 1,397 |
| both | 20,562 | 20,562 |
| awake_again | 21,177 | 21,177 |

## Switch check: switch ok

4 switches, every canary passed, every gap within 15 s

Light layout: --gpu-memory-utilization 0.86, --kv-cache-memory-bytes 12181559050. Start (s): {'heavy-a': 93.15, 'heavy-b': 93.18, 'light': 108.13}.

| cycle | switch | stop | drain | reset | sleep | wake | canary | gap s | ok |
|---|---|---|---|---|---|---|---|---|---|
| 1 | light -> heavy | 0.0 | 2.038 | 0.008 | 0.41 | 0.383 | 0.323 | 3.162 | yes |
| 1 | heavy -> light | 0.0 | 2.077 | 0.007 | 0.208 | 0.39 | 0.235 | 2.917 | yes |
| 2 | light -> heavy | 0.0 | 2.036 | 0.007 | 0.114 | 0.376 | 0.319 | 2.852 | yes |
| 2 | heavy -> light | 0.0 | 2.069 | 0.007 | 0.182 | 0.383 | 0.231 | 2.872 | yes |

Memory per GPU after each step (MiB):

| cycle | switch | step | GPU 0 | GPU 1 |
|---|---|---|---|---|
| 1 | light -> heavy | stop | 14,514 | 14,514 |
| 1 | light -> heavy | drain | 14,514 | 14,514 |
| 1 | light -> heavy | reset | 14,514 | 14,514 |
| 1 | light -> heavy | sleep | 2,108 | 2,108 |
| 1 | light -> heavy | wake | 20,476 | 20,476 |
| 1 | light -> heavy | canary | 20,496 | 20,496 |
| 1 | heavy -> light | stop | 20,498 | 20,498 |
| 1 | heavy -> light | drain | 20,498 | 20,498 |
| 1 | heavy -> light | reset | 20,498 | 20,498 |
| 1 | heavy -> light | sleep | 2,108 | 2,108 |
| 1 | heavy -> light | wake | 14,514 | 14,514 |
| 1 | heavy -> light | canary | 14,516 | 14,516 |
| 2 | light -> heavy | stop | 14,516 | 14,516 |
| 2 | light -> heavy | drain | 14,516 | 14,516 |
| 2 | light -> heavy | reset | 14,516 | 14,516 |
| 2 | light -> heavy | sleep | 2,108 | 2,108 |
| 2 | light -> heavy | wake | 20,476 | 20,476 |
| 2 | light -> heavy | canary | 20,496 | 20,496 |
| 2 | heavy -> light | stop | 20,498 | 20,498 |
| 2 | heavy -> light | drain | 20,498 | 20,498 |
| 2 | heavy -> light | reset | 20,498 | 20,498 |
| 2 | heavy -> light | sleep | 2,108 | 2,108 |
| 2 | heavy -> light | wake | 14,514 | 14,514 |
| 2 | heavy -> light | canary | 14,516 | 14,516 |
