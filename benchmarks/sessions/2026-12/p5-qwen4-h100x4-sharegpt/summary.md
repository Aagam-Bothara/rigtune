# Phase 4: Qwen/Qwen4-35B-A3B-FP8 on 4 GPUs

## a. Sleep/wake check: not run

the check left no result

## d. Load ramp 8 -> 64 -> 8, one server per contender

| contender | phase | users | tok/s | TTFT p50 ms | TTFT p95 ms | prefix reuse | failed |
|---|---|---|---|---|---|---|---|
| rigtune | 1 | 8 | 1,635 | 151 | 234 | 0.34 | 0/48 |
| rigtune | 2 | 64 | 7,433 | 257 | 396 | 0.25 | 0/384 |
| rigtune | 3 | 8 | 1,614 | 125 | 206 | 0.37 | 0/48 |
| stock-tp | 1 | 8 | 1,513 | 250 | 1,680 | 0.45 | 0/48 |
| stock-tp | 2 | 64 | 6,092 | 424 | 664 | 0.33 | 0/384 |
| stock-tp | 3 | 8 | 1,695 | 221 | 279 | 0.42 | 0/48 |
| stock-dp | 1 | 8 | 1,128 | 171 | 574 | 0.09 | 0/48 |
| stock-dp | 2 | 64 | 5,525 | 364 | 549 | 0.08 | 0/384 |
| stock-dp | 3 | 8 | 1,216 | 173 | 312 | 0.09 | 0/48 |
