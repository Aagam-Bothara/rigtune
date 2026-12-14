# Phase 4 on SGLang: Qwen/Qwen3.5-9B on 4 GPUs

## 1. Smoke test: passed

Thinking Process:

1.  **Analyze the Request:**
    *   Input: "Reply with one word: ready."
    *   Constraint

rigtune's pick: 2 x tp2, batch 128

## 4. Load ramp 8 -> 64 -> 8 users, one server per contender

- **rigtune**: rigtune serve --profile, its calibrated layout
- **stock-sglang-tp**: tensor parallel 4, SGLang's defaults
- **stock-sglang-dp**: data parallel 4, router defaults (cache_aware, balance threshold 64)
- **expert-sglang-dp**: data parallel 4, cache-aware router, balance threshold 4 (tuned)

Stock SGLang ran with --enable-cache-report: it only adds the cached-token count to each response, so that prefix reuse can be read; it changes nothing SGLang does. The two data-parallel rows run the same sglang-router 0.3.2 launcher with --router-policy cache_aware and differ in one flag, --router-balance-abs-threshold: 64 (its default) for stock-sglang-dp, 4 for expert-sglang-dp.

| phase | users | figure | rigtune | stock-sglang-tp | stock-sglang-dp | expert-sglang-dp |
|---|---|---|---|---|---|---|
| 1 | 8 | tok/s | 682 | 896 | 390 | 431 |
| 1 | 8 | TTFT p50 ms | 112 | 185 | 304 | 222 |
| 1 | 8 | TTFT p95 ms | 783 | 761 | 730 | 436 |
| 1 | 8 | task p50 s | 8.4 | 6.6 | 13.9 | 12.7 |
| 1 | 8 | task p95 s | 12.9 | 9.6 | 22.4 | 20.3 |
| 1 | 8 | prefix reuse | 0.79 | 0.71 | 0.71 | 0.66 |
| 1 | 8 | failed | 0/62 | 0/62 | 0/62 | 0/62 |
| 2 | 64 | tok/s | 3,027 | 2,865 | 2,473 | 2,480 |
| 2 | 64 | TTFT p50 ms | 597 | 1,025 | 740 | 716 |
| 2 | 64 | TTFT p95 ms | 1,305 | 1,747 | 1,568 | 1,425 |
| 2 | 64 | task p50 s | 18.7 | 20.7 | 21.0 | 22.1 |
| 2 | 64 | task p95 s | 22.4 | 24.9 | 29.2 | 27.1 |
| 2 | 64 | prefix reuse | 0.76 | 0.71 | 0.71 | 0.70 |
| 2 | 64 | failed | 0/502 | 0/502 | 0/515 | 0/500 |
| 3 | 8 | tok/s | 911 | 1,144 | 581 | 562 |
| 3 | 8 | TTFT p50 ms | 133 | 192 | 186 | 248 |
| 3 | 8 | TTFT p95 ms | 272 | 360 | 372 | 441 |
| 3 | 8 | task p50 s | 8.2 | 6.6 | 13.0 | 13.4 |
| 3 | 8 | task p95 s | 8.8 | 7.4 | 14.4 | 15.1 |
| 3 | 8 | prefix reuse | 0.76 | 0.70 | 0.64 | 0.64 |
| 3 | 8 | failed | 0/60 | 0/60 | 0/60 | 0/60 |

Spread over stock-sglang-dp's workers, the scheduler's log lines (prefill and decode batches) with #running-req above 0, per DP rank, the whole ramp: DP0 101, DP1 115, DP2 142, DP3 178.

Spread over expert-sglang-dp's workers, the scheduler's log lines (prefill and decode batches) with #running-req above 0, per DP rank, the whole ramp: DP0 142, DP1 124, DP2 179, DP3 137.
