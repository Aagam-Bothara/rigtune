# Qwen3.5-9B on an A100 SXM at 32-128 users, `--kernel auto` with a 75-minute budget (9 Dec 2026)

```bash
modal run --detach benchmarks/modal_high_conc_kernels.py --name hc-kernels-qwen35-9b-a100-b75 --gpu A100-80GB \
    --model Qwen/Qwen3.5-9B --workload high-concurrency --levels 8,32,64 --budget 75m --hours 4
```

As hc-kernels-qwen35-9b-a100, but calibrated on the `high-concurrency` workload (32, 64 and 128 users, 256-token
prompts, 64 output tokens) with a 75-minute budget, so the kernel stage is reached. vLLM 0.33.0, A100-SXM4-80GB.
The first attempt was preempted by Modal and a second cut off when the launching machine lost its network; this is
the third, on the resumable harness.

## Result

Calibration (`calibrate.log`, 32 trials in 74 minutes, 4 skipped): the pick is
`vllm/bf16/ctx16384/b204/gmu0.95/sd=mtp:1/kern=attn=TRITON_ATTN`, 4,070 tok/s at 128 users on its confirm run. The
kernel candidates on the leader (MTP 1 token, batch 204) at 128 users:

| Kernel setting | tok/s | against the leader's 3,898 |
|---|---|---|
| `attn=TRITON_ATTN` | 4,056 | +4% |
| `cg=FULL` | 3,871 | tie |
| `attn=FLASH_ATTN` | 3,831 | -2% |
| `attn=FLASHINFER` | 3,068 (its best, at 64 users) | worse |

Held-out comparison (`compare.verdict.md`), scored at 64 users: rigtune median 3,195 tok/s (runs 3,176-3,223).

| Row | Median tok/s at 64 users | rigtune's gain | Verdict |
|---|---|---|---|
| stock vLLM | 2,417 | +32.2% (worst round +31.9%) | ahead on speed, answers unchecked |
| bare vLLM | 2,407 | +32.7% | ahead on speed, answers unchecked |
| expert: fp8 KV cache | 2,387 | +33.9% | ahead on speed, answers unchecked |
| expert: n-gram | 1,205 | +165.1% | ahead on speed, answers unchecked |

## What this does not show

- **How much of the gain is the kernel setting.** The comparison pits the whole pick against stock; Triton attention's
  own share was about 4% in calibration, on single trials.
- **Answers.** Not graded here.
- One model, one card, one session; `--kernel auto` stays off by default.
