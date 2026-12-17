## Verdict: RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic on NVIDIA RTX PRO 6000 Blackwell Server Edition

measured on `long-concurrent`; objective `balanced` (TTFT <= 20000 ms, TPOT <= 150 ms).

Ran on NVIDIA RTX PRO 6000 Blackwell Server Edition (driver 620.70.10, CUDA 13.5), Linux 4.19.0-gvisor, Python 3.12.3; engines: vllm 0.33.0 (flashinfer 0.7.2.post1, tokenizers 0.23.3, torch 2.14.0+cu130, transformers 5.20.2); rigtune 0.6.1 (not run from a checkout).
Weights: `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` at revision main (none asked for), cached snapshot 24225d6fc3613bb4367d1b48953d2c35722c9135.
Workload `long-concurrent` from `synthetic`, seed 0, temperature 0; to get the prompts again: rigtune.calibrate.datasets rebuilds them from `synthetic` with seed 0 at the commit above: synthetic prompts are generated, a named dataset is downloaded from the Hugging Face Hub and sampled.
Command: `rigtune compare RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic --workload long-concurrent --speculative all --budget 55m --bare-stock --repeats 2 --verdict --out results`.
Options: objective balanced; workload long-concurrent; measured_on long-concurrent; repeats 2; ttft_ceiling_ms 20000.0; ttft_percentile 95; tpot_ceiling_ms 150.0; bare_stock True; verdict_thresholds {'stock': 0.2, 'tuner': 0.1, 'expert': 0.1, 'loss_margin': 0.0}.
Engine logs: RedHatAI__gemma-4-26B-A4B-it-FP8-dynamic/compare-long-concurrent, under rigtune's logs folder (rigtune.cache.logs_dir()); each run's log names are in its run record.
Scored `455de18ff87b2a29__RedHatAI__gemma-4-26B-A4B-it-FP8-dynamic__long-concurrent__balanced.json`, sha256 396338e553649e03970cebcfdaf3527ab5eabe79e2dabd39a1c68ab1925b982b.

Rule: only runs that met the limits count. A win needs rigtune's median and its worst paired round at least +20% above a stock row (+10% above a tuner row, +10% above an expert row) and every rigtune run above every run of that row; a loss is a row ahead in its median and in every round, with every one of its runs above every rigtune run. Either needs 3 runs on each side and 3 paired rounds, or it is provisional. A win also needs rigtune's answers checked and unchanged; ahead on speed without that is "ahead on speed, answers unchecked", never a win. Rigtune behind otherwise is behind when its median and most paired rounds trail by more than the row's own spread, else behind within noise; anything else is a tie. A row that could not start, never met the limits or was not run is not applicable.

rigtune `vllm/ckpt-fp8/ctx32768/b256/gmu0.95/kvfp8/sd=ngram_gpu:4`: median 1202.7 tok/s at 64 users, runs 1202.7-1203.7 (2 of 2 met the limits)

| Row | Kind | Needs | Median tok/s | Runs | Gain | Worst round | Ranges | Verdict |
|---|---|---|---|---|---|---|---|---|
| vllm-default (`vllm/ckpt-fp8/ctx262144/b256/gmu0.90`) | stock | +20% | 722.2 | 722.2-722.6 (2 of 2) | +66.5% | +66.4% | apart | **provisional**: would be ahead on speed, answers unchecked, not a win: +66.5%, worst paired round +66.4%, both at least +20%, ranges apart; but rigtune met the limits in 2 runs, this row met the limits in 2 runs, fewer than 3; rigtune's answers were not graded |
| vllm-bare (`engine defaults`) | stock | +20% | 722.0 | 722.0-722.4 (2 of 2) | +66.6% | +66.6% | apart | **provisional**: would be ahead on speed, answers unchecked, not a win: +66.6%, worst paired round +66.6%, both at least +20%, ranges apart; but rigtune met the limits in 2 runs, this row met the limits in 2 runs, fewer than 3; rigtune's answers were not graded |

Answers at 64 users, rigtune's scored level, over every run that answered there (every row is sent the same prompts at a level). Changed from its engine's stock row means a mean length off by more than 25%, a share cut at max tokens off by more than 10 points, or a share that loops above the stock row's by more than 5 points:

| Row | Answers | Mean tokens | Ended on their own | Cut at max tokens | Repeated 4-grams | Looping | Against its stock row |
|---|---|---|---|---|---|---|---|
| rigtune | 256 | 256 | 0 | 256 | 96% | 248 of 248 | same |
| vllm-default | 256 | 256 | 0 | 256 | 94% | 250 of 254 | same |
| vllm-bare | 256 | 256 | 0 | 256 | 94% | 250 of 254 | same |

**Overall: 2 provisional: too few runs met the limits to call a win or a loss**
_answers were not graded (compare --check-answers), so no row is a win: rigtune ahead of a row is ahead on speed, answers unchecked_
_every row was measured 2 times, interleaved; tok/s is the median run's, and the spread is (max - min) / median_
