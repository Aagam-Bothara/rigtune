# Qwen3.5-9B on an A100 SXM at 32 users, with GSM8K answers graded (9 Dec 2026)

```bash
modal run --detach benchmarks/modal_high_conc_kernels.py --name hc-answers-qwen35-9b-a100 --gpu A100-80GB \
    --model Qwen/Qwen3.5-9B --workload chat --levels 32 --budget 35m --repeats 3 --check-items 300 --hours 3 --spawn
```

The setup of hc-kernels-qwen35-9b-a100 (Dolly, `--speculative all`, `--kernel auto`, 35-minute budget), compared at
32 users only, with `--check-answers gsm8k --check-items 300`: every row answers the first 300 GSM8K items, greedy,
graded against stock vLLM with at most a 3-point loss allowed. vLLM 0.33.0, A100-SXM4-80GB. Calibration picked the
same configuration as that session: `vllm/bf16/ctx8192/b64/gmu0.95/sd=mtp:3`.

## Result (`compare.verdict.md`)

rigtune: median 2,218 tok/s at 32 users (runs 2,179-2,251).

| Row | Median tok/s | rigtune's gain | Verdict |
|---|---|---|---|
| stock vLLM | 1,576 | +40.7% (worst round +39.2%) | **win** |
| bare vLLM | 1,553 | +42.8% | provisional: one of its 3 runs missed the limits |
| expert: fp8 KV cache | 1,610 | +37.7% | **win** |
| expert: n-gram | 974 | +127.8% | **win** |

Answers (`compare.answers.jsonl`):

| Row | Right | Lost vs stock | Gained vs stock | Lower bound | Check |
|---|---|---|---|---|---|
| rigtune | 289 of 300 | 0 | 4 | +0.1 points | holds |
| stock vLLM | 285 of 300 | - | - | - | - |
| expert: fp8 KV cache | 288 of 300 | 3 | 6 | -1.2 points | holds |
| expert: n-gram | 285 of 300 | 1 | 1 | -1.6 points | holds |

## What this does not show

- **Absolute throughput against the other sessions.** This run's tok/s are lower than hc-kernels-qwen35-9b-a100's at
  the same level (2,218 against 2,633 for the same pick); the rows here also served the grading passes. Compare the
  gains, each against its own stock row in the same run.
- One model, one card, one session; 300 items, as the November H200 run.
