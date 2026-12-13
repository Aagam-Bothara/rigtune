# rigtune against stock vLLM's multi-GPU modes: Qwen3-8B, 4x A100 80 GB, agent traffic

One run on Modal on 12-13 December 2026 with `benchmarks/modal_multigpu.py` (vLLM 0.33.0). Each contender ran
alone on the same four GPUs and was measured by the same load generator (`benchmarks/measure_endpoint.py`, 8
client processes) on the same held-out agent traffic.

## Contenders

- **stock-tp**: `vllm serve Qwen/Qwen3-8B --tensor-parallel-size 4`, stock settings.
- **stock-dp**: `vllm serve Qwen/Qwen3-8B --data-parallel-size 4`, stock settings, with vLLM's own load balancing.
- **rigtune**: `rigtune serve --profile` with the profile `rigtune recalibrate --layout auto` produced on these
  GPUs. It picked 2 replicas of 2-way tensor-parallel engines, batch 128, with an fp8 KV cache and FlashInfer
  attention, behind rigtune's prefix-aware balancer.

Both stock servers ran with `--enable-prompt-tokens-details`, as rigtune's engines do, so that prefix reuse is
measured for all three.

## Traffic

The traffic is agent traces from `benchmarks/make_agent_trace.py`, at 480 sessions per trace. Each session
holds requests given whole: a shared 1,000-token system prompt, a working context of edited memory, retrieval
results, and a growing history. No prompt is longer than 6,000 tokens.

rigtune calibrated on seed 0. Every contender was measured on seeds 1, 2 and 3, one trace per repeat, so no
repeat met the cache the one before it left. The levels were 8, 32 and 64 users (the `long-concurrent` preset),
and every level ran its users.

## Results (median of 3 repeats)

| users | contender | tok/s | vs stock-tp | TTFT p50 ms | TTFT p95 ms | prefix reuse | J/token | failed |
|---|---|---|---|---|---|---|---|---|
| 8 | stock-tp | 966 | | 116 | 266 | 0.80 | 1.25 | 0/188 |
| 8 | stock-dp | 493 | -49% | 222 | 489 | 0.46 | 2.32 | 0/188 |
| 8 | rigtune | 789 | -18% | 81 | 264 | 0.80 | 1.56 | 0/188 |
| 32 | stock-tp | 2,035 | | 188 | 513 | 0.80 | 0.65 | 0/726 |
| 32 | stock-dp | 1,381 | -32% | 204 | 629 | 0.57 | 0.98 | 0/726 |
| 32 | rigtune | 2,052 | +1% | 191 | 572 | 0.80 | 0.63 | 0/726 |
| 64 | stock-tp | 2,679 | | 244 | 543 | 0.83 | 0.54 | 0/1500 |
| 64 | stock-dp | 2,039 | -24% | 277 | 930 | 0.60 | 0.74 | 0/1494 |
| 64 | rigtune | **3,039** | **+13.5%** | **173** | 572 | 0.82 | **0.47** | 0/1500 |

## What it shows

- **Data parallelism loses on agent traffic.** vLLM's own data parallelism is the slowest mode at every level, 24
  to 49% behind its tensor parallelism. Its load balancer does not know which engine holds a conversation's
  history, so prefix reuse falls to 0.46-0.60 from tensor parallelism's 0.80-0.83.
- **rigtune keeps the reuse and spreads the load.** Its balancer sends each request where its prefix is cached, so
  rigtune keeps tensor parallelism's reuse (0.80-0.82) while spreading the load over two engines. At 64 users it
  is 13.5% faster than stock tensor parallelism, with a 29% faster median first token, the same p95 and 14% less
  energy per token.
- **It wins under load, not everywhere.** At 32 users it ties. At 8 users it is 18% slower: it picked the layout
  that wins at the busiest level its calibration scored (64), and at light load one engine across all four GPUs
  answers each request faster.

## Limits

- **Narrow scope:** one model, one GPU type, one workload and one run. The stock rows use vLLM's default
  settings. rigtune's row also carries what its single-GPU search found (the fp8 KV cache: 1,208 against 988
  tok/s on one GPU), so the gain is the balancer and layout together with that tuning, not the balancer alone.
- **The calibration's cost is not in these numbers.** rigtune's calibration took about an hour on these GPUs.
- **Pools and overflow not covered:** disaggregated prefill/decode pools (the image had no NIXL) and overflow to a
  cloud API were not part of this run.

## Files

- **`summary.json`** holds the per-level medians, the exit codes and rigtune's pick.
  `python benchmarks/summarize_multigpu.py summary.json` prints these tables.
- **`stock-tp.json`, `stock-dp.json` and `rigtune.json`** hold every repeat's full metrics per level.
- **`calibrate.log`** is rigtune's calibration: the single-GPU search, then the layouts (4 replicas: 2,439 tok/s;
  2x TP=2: 2,823-2,874; TP=4: 2,442-2,586, all at 64 users).
- **The `*-server.log` files** are each server's own log.
- **`params.json`** holds the run's settings. Cost: about 2 hours of 4x A100 80 GB on Modal, roughly $22-25.
