# Phase 4: Qwen/Qwen3.5-9B on 4 GPUs

## a. Sleep/wake check: sleep

every step worked at every size, and the second engine fitted

| TP | verdict | sleep s | wake s | residue GiB/GPU (max) | second engine util | second ready s |
|---|---|---|---|---|---|---|
| 2 | sleep | 2.1 | 1.4 | 3.9 | 0.90 | 130 |
| 4 | sleep | 1.9 | 2.4 | 3.9 | 0.90 | 134 |

## g. Scripted switch: switch ok

10 switches, every canary passed, every gap within 15 s

| cycle | switch | gap s | drain s | reset s | sleep s | wake s | canary s | ok | first TTFT max s after | steady TTFT p50 s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | light -> heavy | 8.15 | 2.03 | 0.01 | 3.10 | 2.56 | 0.46 | yes | 0.47 | 0.11 |
| 1 | heavy -> light | 5.93 | 2.06 | 0.01 | 1.61 | 1.93 | 0.33 | yes | 0.11 | 0.09 |
| 2 | light -> heavy | 5.59 | 2.02 | 0.00 | 0.79 | 2.33 | 0.45 | yes | 0.19 | 0.11 |
| 2 | heavy -> light | 5.95 | 2.05 | 0.00 | 1.70 | 1.87 | 0.34 | yes | 0.11 | 0.10 |
| 3 | light -> heavy | 5.81 | 2.03 | 0.01 | 0.91 | 2.41 | 0.45 | yes | 0.20 | 0.11 |
| 3 | heavy -> light | 7.00 | 3.07 | 0.01 | 1.70 | 1.88 | 0.34 | yes | 0.11 | 0.09 |
| 4 | light -> heavy | 5.66 | 2.02 | 0.01 | 0.80 | 2.38 | 0.45 | yes | 0.19 | 0.11 |
| 4 | heavy -> light | 6.04 | 2.05 | 0.01 | 1.72 | 1.94 | 0.34 | yes | 0.11 | 0.09 |
| 5 | light -> heavy | 5.74 | 2.02 | 0.01 | 0.90 | 2.37 | 0.45 | yes | 0.19 | 0.11 |
| 5 | heavy -> light | 5.88 | 2.05 | 0.00 | 1.62 | 1.86 | 0.35 | yes | 0.12 | 0.09 |

Leftover across cycles: steady (0 MiB). Host memory peak: 172.1 GiB (rss). Light layout: --gpu-memory-utilization 0.90, KV cache sized by vLLM.

## c. Scheduler arm: 64 agent users beside 32 background users, --max-in-flight 48

Runs: fifo; priority (background share 0.5, the default); priority-share1 (background share 1.0, no cap). fifo against priority-share1: the queue order alone (neither caps background work). priority-share1 against priority: the background cap alone (the default share, 0.5, of the slots). fifo against priority: both together, as rigtune serves by default.

| run | repeats | task p50 s | task p95 s | tasks done | not finished | agent failed | flood tok/s | flood latency p95 s | flood 429s | flood alone s |
|---|---|---|---|---|---|---|---|---|---|---|
| fifo | 3 | 42.9 | 61.1 | 233 | 0 | 0/3,194 | 1,196 | 9.6 | 0 | 32 |
| priority | 3 | 29.2 | 41.8 | 241 | 0 | 0/3,233 | 770 | 27.6 | 0 | 33 |
| priority-share1 | 3 | 28.7 | 40.9 | 239 | 0 | 0/3,162 | 1,046 | 27.0 | 0 | 32 |

Per class, from /rigtune/scheduler (--queue-timeout 600 s); a refused agent's session is not in the task times above:

| run | class | admitted | refused (queue full) | timed out | evicted | queue wait p95 s |
|---|---|---|---|---|---|---|
| fifo | followup | 3,046 | 0 | 0 | 0 | 4.6 |
| fifo | interactive | 340 | 0 | 0 | 0 | 4.4 |
| fifo | background | 2,218 | 0 | 0 | 0 | 4.2 |
| priority | followup | 3,080 | 0 | 0 | 0 | 3.1 |
| priority | interactive | 345 | 0 | 0 | 0 | 11.8 |
| priority | background | 1,067 | 0 | 0 | 0 | 22.2 |
| priority-share1 | followup | 3,012 | 0 | 0 | 0 | 3.1 |
| priority-share1 | interactive | 342 | 0 | 0 | 0 | 11.3 |
| priority-share1 | background | 1,664 | 0 | 0 | 0 | 21.9 |

## d. Load ramp 8 -> 64 -> 8, one server per contender

| contender | phase | users | tok/s | TTFT p50 ms | TTFT p95 ms | prefix reuse | failed |
|---|---|---|---|---|---|---|---|
| rigtune | 1 | 8 | 655 | 181 | 430 | 0.70 | 0/62 |
| rigtune | 2 | 64 | 2,771 | 917 | 1,579 | 0.69 | 0/502 |
| rigtune | 3 | 8 | 824 | 199 | 409 | 0.70 | 0/60 |
| stock-tp | 1 | 8 | 772 | 215 | 537 | 0.72 | 0/62 |
| stock-tp | 2 | 64 | 1,909 | 350 | 1,051 | 0.70 | 0/502 |
| stock-tp | 3 | 8 | 935 | 264 | 472 | 0.71 | 0/60 |
| stock-dp | 1 | 8 | 404 | 294 | 504 | 0.38 | 0/62 |
| stock-dp | 2 | 64 | 2,054 | 415 | 1,128 | 0.49 | 0/502 |
| stock-dp | 3 | 8 | 510 | 240 | 541 | 0.36 | 0/60 |

## f. Layout arm: one profile, served for each traffic mix

- --traffic-mix 8=1, explain: tp=4, batch 128, token budget 16384: 100% (8: 100%)  <- served for this mix
- --traffic-mix 64=1, explain: 2 replicas of tp=2, batch 64, token budget 16384: 100% (64: 100%)  <- served for this mix

| users | traffic mix | layout served | repeats | tok/s | TTFT p50 ms | TTFT p95 ms | task p50 s | task p95 s | failed |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 8=1 | 1 x tp4 | 3 | 983 | 242 | 394 | 7.6 | 11.1 | 0/360 |
| 8 | 64=1 | 2 x tp2 | 3 | 799 | 194 | 364 | 9.8 | 12.7 | 0/352 |
| 32 | 8=1 | 1 x tp4 | 3 | 2,192 | 583 | 1,016 | 12.8 | 17.9 | 0/1,499 |
| 32 | 64=1 | 2 x tp2 | 3 | 2,170 | 483 | 954 | 13.4 | 17.9 | 0/1,486 |
| 64 | 8=1 | 1 x tp4 | 3 | 2,856 | 1,031 | 1,944 | 20.0 | 28.6 | 0/3,215 |
| 64 | 64=1 | 2 x tp2 | 3 | 2,987 | 910 | 1,676 | 19.1 | 27.3 | 0/3,175 |
