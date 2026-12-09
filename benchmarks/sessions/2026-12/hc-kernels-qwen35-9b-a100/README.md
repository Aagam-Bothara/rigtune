# Qwen3.5-9B on an A100 SXM at 8, 32 and 64 users, `--kernel auto` with a 35-minute budget (9 Dec 2026)

```bash
modal run benchmarks/modal_high_conc_kernels.py --name hc-kernels-qwen35-9b-a100 --gpu A100-80GB \
    --model Qwen/Qwen3.5-9B --levels 8,32,64 --budget 35m --hours 3
```

`rigtune recalibrate` on 300 Dolly prompts (`--workload chat`, `--speculative all`, `--kernel auto`, 35-minute
budget), then `rigtune compare` on 300 held-out ones at 8, 32 and 64 users, 3 interleaved rounds, against stock vLLM,
bare vLLM and the expert rows, with `--verdict`. rigtune 0.3.0 at `9384ee4`, vLLM 0.33.0, A100-SXM4-80GB on Modal.

## Result (`compare.verdict.md`)

The pick, `vllm/bf16/ctx8192/b64/gmu0.95/sd=mtp:3` (the checkpoint's MTP head drafting 3 tokens), scored at 32 users:
median 2,633 tok/s (runs 2,602-2,656).

| Row | Median tok/s at 32 users | rigtune's gain | Verdict |
|---|---|---|---|
| stock vLLM | 1,814 | +45.1% (worst round +44.9%) | ahead on speed, answers unchecked |
| bare vLLM | 1,818 | +44.8% | ahead on speed, answers unchecked |
| expert: fp8 KV cache | 1,811 | +45.4% | ahead on speed, answers unchecked |
| expert: n-gram | 1,167 | +125.6% | ahead on speed, answers unchecked |

Per level against stock (round 1): 952 vs 567 at 8 users, 2,656 vs 1,834 at 32, 2,510 vs 1,717 at 64.

## What this does not show

- **`--kernel auto` itself.** The kernel stage runs last, and the 35-minute budget ran out after 13 trials; every
  kernel candidate is among the 11 skipped (`calibrate.log`). See hc-kernels-qwen35-9b-a100-b75.
- **Answers.** Not graded here; see hc-answers-qwen35-9b-a100, the same setup with GSM8K grading.
- One model, one card, one session.
