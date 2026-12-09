# Qwen4-35B-A3B-FP8 on an H100 at 64 users, with GSM8K answers graded (9 Dec 2026)

```bash
modal run --detach benchmarks/modal_high_conc_kernels.py --name hc-kernels-qwen4-35b-a3b-h100-v2 --gpu H100 \
    --model Qwen/Qwen4-35B-A3B-FP8 --workload high-concurrency --levels 8,32,64 --budget 60m \
    --check-items 200 --hours 4.0 --trust-remote-code --spawn
```

Calibrated on 300 Dolly prompts under the `high-concurrency` preset (`--speculative all --kernel auto --budget 60m --trust-remote-code`), then measured three times, interleaved, on 300 held-out Dolly prompts at 8, 32 and 64 users (`--bare-stock --expert --verdict --check-answers gsm8k --check-items 200`). Ran on one NVIDIA H100 80GB HBM3 in `vllm/vllm-openai:qwen4` (`vllm 0.1.dev26393+gf247de72b`, 64 GB host RAM for Qwen4's CPU-offloaded Engram table) with no Qwen4-specific code in rigtune.

## Result (`compare.verdict.md`)

Calibration (`calibrate.log`, 25 trials in 46.5 minutes, 0 failures) picked:
`vllm/ckpt-fp8/ctx8192/b64/gmu0.95/pb16384/kvfp8/sd=mtp:1` (4,306 tok/s confirmed at 64 users, 218 ms p95 TTFT, 0.109 J/tok; `--kernel auto` tried `cg=FULL`, `attn=FLASHINFER`, `attn=FLASH_ATTN`, and `attn=TRITON_ATTN`, with `attn=FLASHINFER` reaching 4,450 tok/s at 128 users outside the 1,000 ms TTFT ceiling).

Held-out comparison (`compare.verdict.md`), scored at 64 users: rigtune median **4,514.9 tok/s** (runs 4,460.5–4,559.1, 3 of 3 met the limits).

| Row | Median tok/s at 64 users | rigtune's gain | Verdict |
|---|---|---|---|
| stock vLLM | 3,292.9 | +37.1% (worst round +35.4%) | **win** |
| bare vLLM | 3,279.8 | +37.7% (worst round +36.1%) | row's answers worse (196/200 vs 198/200) |
| expert: batched tokens (16384) | 3,279.9 | +37.7% (worst round +34.8%) | **win** |
| expert: fp8 KV cache | 3,216.8 | +40.4% (worst round +39.8%) | **win** |
| expert: n-gram | - (0 of 3) | - | not applicable (failed to start) |

Answers graded on `gsm8k` (200 items, greedy, `compare.answers.jsonl`):

| Row | Right | Lost vs stock | Gained vs stock | Lower bound | Check |
|---|---|---|---|---|---|
| rigtune | 198 of 200 | 0 | 0 | -1.9 points | holds |
| stock vLLM | 198 of 200 | - | - | - | holds (0/200 noise floor) |
| bare vLLM | 196 of 200 | 2 | 0 | -3.6 points | fails |
| expert: batched tokens | 198 of 200 | 0 | 0 | -1.9 points | holds |
| expert: fp8 KV cache | 199 of 200 | 0 | 1 | -1.4 points | holds |

## What this does not show

- **`mtp:3` was not tried.** rigtune's generic safetensors weight sizer counted Qwen4's ~20.5 GB CPU-offloaded Engram table as GPU VRAM (56.0 GiB total), so the planner did not fit `mtp:3` at batch 64 on 80 GB. Excluding CPU-offloaded tables generically may open more headroom.
- **Single engine (`vllm/vllm-openai:qwen4`).** SGLang was not in this container.
- **300 held-out prompts across 3 levels (100 per level).** That is below 2×64 = 128 at the 64-user level; every row saw the exact same prompts.
- One model, one card, one session; 200 GSM8K items.
