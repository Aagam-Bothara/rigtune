## Verdict: Qwen/Qwen4-35B-A3B-FP8 on NVIDIA H100 80GB HBM3

measured on `file-heldout-fc5b6407-c8-32-64`, calibrated on `file-train-d03d5896`; objective `balanced` (TTFT <= 1000 ms, TPOT <= 150 ms).

Ran on NVIDIA H100 80GB HBM3 (driver 620.70.06, CUDA 13.5), Linux 4.19.0-gvisor, Python 3.14.10; engines: vllm 0.1.dev26393+gf247de72b (flashinfer 0.7.6, tokenizers 0.23.3, torch 2.14.0+cu132, transformers 5.24.1); rigtune 0.3.0 (not run from a checkout).
Prompts: calibration_prompts `train.jsonl` sha256 d03d589625eea015d475c8526a27ffc900517fa443c5930b3093f4d6ca7b69eb; measured_prompts `heldout.jsonl` sha256 fc5b6407bbd865dbb38f5415f4de5a8a7f4130c6776fc7249007c3deb6ca3d17.
Weights: `Qwen/Qwen4-35B-A3B-FP8` at revision main (none asked for), cached snapshot 96ea0a8503cae69ab63ba4710bce595e50d2998e.
Workload `file-heldout-fc5b6407` from `file:heldout.jsonl`, seed 0, temperature 0; to get the prompts again: a copy of the file is beside the results.
Prompt files copied to `47d8b73bb0a0df12__Qwen__Qwen4-35B-A3B-FP8__file-heldout-fc5b6407-c8-32-64__balanced.inputs/train.jsonl`, `47d8b73bb0a0df12__Qwen__Qwen4-35B-A3B-FP8__file-heldout-fc5b6407-c8-32-64__balanced.inputs/heldout.jsonl`.
Added rows from `expert_rows.json` sha256 30ebee03b0f19e484afbfa04a83e16bed467ff8d479a4d8a535050112b8ce896 (their content is in the verdict's JSON).
Command: `rigtune compare Qwen/Qwen4-35B-A3B-FP8 --backend vllm --workload high-concurrency --workload-file train.jsonl --eval-workload-file heldout.jsonl --speculative all --kernel auto --budget 60m --levels 8,32,64 --repeats 3 --bare-stock --expert --verdict --out compare --trust-remote-code --check-answers gsm8k --check-items 200`.
Options: objective balanced; workload file-train-d03d5896; measured_on file-heldout-fc5b6407-c8-32-64; levels [8, 32, 64]; repeats 3; backend vllm; ttft_ceiling_ms 1000.0; ttft_percentile 95; tpot_ceiling_ms 150.0; expert True; bare_stock True; check_answers gsm8k; check_items 200; max_accuracy_loss_points 3.0; verdict_thresholds {'stock': 0.2, 'tuner': 0.1, 'expert': 0.1, 'loss_margin': 0.0}.
Engine logs: Qwen__Qwen4-35B-A3B-FP8/compare-file-heldout-fc5b6407, under rigtune's logs folder (rigtune.cache.logs_dir()); each run's log names are in its run record.
Scored `47d8b73bb0a0df12__Qwen__Qwen4-35B-A3B-FP8__file-heldout-fc5b6407-c8-32-64__balanced.json`, sha256 2cd805d0883feeb3d2b8c12b9498c81ac03dd622fdfb80fec526808fcabc004d.

Rule: only runs that met the limits count. A win needs rigtune's median and its worst paired round at least +20% above a stock row (+10% above a tuner row, +10% above an expert row) and every rigtune run above every run of that row; a loss is a row ahead in its median and in every round, with every one of its runs above every rigtune run. Either needs 3 runs on each side and 3 paired rounds, or it is provisional. A win also needs rigtune's answers checked and unchanged; ahead on speed without that is "ahead on speed, answers unchecked", never a win. Rigtune behind otherwise is behind when its median and most paired rounds trail by more than the row's own spread, else behind within noise; anything else is a tie. A row that could not start, never met the limits or was not run is not applicable.

rigtune `vllm/ckpt-fp8/ctx8192/b64/gmu0.95/pb16384/kvfp8/sd=mtp:1`: median 4514.9 tok/s at 64 users, runs 4460.5-4559.1 (3 of 3 met the limits)

| Row | Kind | Needs | Median tok/s | Runs | Gain | Worst round | Ranges | Verdict |
|---|---|---|---|---|---|---|---|---|
| vllm-default (`vllm/ckpt-fp8/ctx1048576/b256/gmu0.90`) | stock | +20% | 3292.9 | 3263.0-3366.6 (3 of 3) | +37.1% | +35.4% | apart | **win**: +37.1%, worst paired round +35.4%, both at least +20%, ranges apart |
| vllm-bare (`engine defaults`) | stock | +20% | 3279.8 | 3278.0-3282.4 (3 of 3) | +37.7% | +36.1% | apart | **row's answers worse**: answers differ: fails: 2 lost and 0 gained of 200 items against vllm-default; the lower bound of the difference is -3.6 points, against -3; vllm-default itself differed on 0 of 200 items between two passes; 1 of its 200 answers stopped at the 1024-token limit and are graded wrong |
| vllm-expert-batched-tokens (`vllm/ckpt-fp8/ctx1048576/b256/gmu0.90/pb16384`) | expert | +10% | 3279.9 | 3248.1-3349.0 (3 of 3) | +37.7% | +34.8% | apart | **win**: +37.7%, worst paired round +34.8%, both at least +10%, ranges apart |
| vllm-expert-ngram (`vllm/ckpt-fp8/ctx1048576/b256/gmu0.90/speculative_config={"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}`) | expert | +10% | - | - (0 of 3) | - | - | - | **not applicable**: could not start or failed: failed to start (rc=1) |
| vllm-expert-kv-fp8 (`vllm/ckpt-fp8/ctx1048576/b256/gmu0.90/kvfp8`) | expert | +10% | 3216.8 | 3190.6-3225.0 (3 of 3) | +40.4% | +39.8% | apart | **win**: +40.4%, worst paired round +39.8%, both at least +10%, ranges apart |
| sglang-expert-ngram | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: sglang is not one of this comparison's engines |
| sglang-expert-eagle3 | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: sglang is not one of this comparison's engines |
| sglang-expert-kv-fp8-e4m3 | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: sglang is not one of this comparison's engines |
| sglang-expert-torch-compile | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: sglang is not one of this comparison's engines |

Answers at 64 users, rigtune's scored level, over every run that answered there (every row is sent the same prompts at a level). Changed from its engine's stock row means a mean length off by more than 25%, a share cut at max tokens off by more than 10 points, or a share that loops above the stock row's by more than 5 points:

| Row | Answers | Mean tokens | Ended on their own | Cut at max tokens | Repeated 4-grams | Looping | Against its stock row |
|---|---|---|---|---|---|---|---|
| rigtune | 300 | 387 | 129 | 171 | 24% | 63 of 300 | same |
| vllm-default | 300 | 382 | 131 | 169 | 24% | 65 of 300 | same |
| vllm-bare | 300 | 389 | 123 | 177 | 25% | 67 of 300 | same |
| vllm-expert-batched-tokens | 300 | 382 | 129 | 171 | 23% | 67 of 300 | same |
| vllm-expert-ngram | not recorded | | | | | | unknown: vllm-expert-ngram recorded no answers at 64 users |
| vllm-expert-kv-fp8 | 300 | 396 | 118 | 182 | 26% | 71 of 300 | same |

Answers graded on `gsm8k` (200 items, greedy), each against its engine's stock row, allowed to lose at most 3 points. The stock rows answer twice; the floor is how many items their two passes disagreed on. Cut off counts the answers that stopped at the token limit, graded wrong whatever they would have said (- where the engine did not say how each answer ended):

| Row | Right | Cut off | Against | Lost | Gained | Lower bound | Floor | Check |
|---|---|---|---|---|---|---|---|---|
| rigtune | 198 of 200 | 1 | vllm-default | 0 | 0 | -1.9 pts | 0 of 200 | holds |
| vllm-default | 198 of 200 | 1 | - | - | - | - | 0 of 200 | holds |
| vllm-bare | 196 of 200 | 1 | vllm-default | 2 | 0 | -3.6 pts | 0 of 200 | **fails** |
| vllm-expert-batched-tokens | 198 of 200 | 2 | vllm-default | 0 | 0 | -1.9 pts | 0 of 200 | holds |
| vllm-expert-ngram | 0 of 0 | - | - | - | - | - | - | not checked |
| vllm-expert-kv-fp8 | 199 of 200 | 1 | vllm-default | 0 | 1 | -1.4 pts | 0 of 200 | holds |

**Overall: win on the 3 rows that could be compared; 5 not applicable; 1 whose answers are worse, so not a win against every row**
_vllm-expert-batched-tokens: at up to 64 users, a batched-token budget of 16384 (a step here holds at most 64 x 101 + 64 = 6528 tokens) cannot act, so on these settings it measures like its engine's stock row; measure at more users (compare --levels) to see them act_
_vllm-expert-ngram's answers were not checked: not graded: its engine never answered the items_
_vllm-expert-batched-tokens is an expert row: vllm-default plus `--max-num-batched-tokens 16384`: "For optimal throughput, we recommend setting `max_num_batched_tokens > 8192` especially for smaller models on large GPUs." (docs/configuration/optimization.md, Performance Tuning with Chunked Prefill, read at v0.29.0 and v0.33.0)_
_vllm-expert-batched-tokens: the page was read at vllm 0.29.0 and 0.33.0; this is 0.1.dev26393+gf247de72b_
_vllm-expert-ngram is an expert row: vllm-default plus `--speculative-config '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}'`: "This document shows how to use [Speculative Decoding](https://arxiv.org/pdf/2302.01318) with vLLM to reduce inter-token latency under medium-to-low QPS (queries per second), memory-bound workloads." (docs/features/speculative_decoding/README.md, introduction, read at v0.29.0 and v0.33.0); "| N-gram | Low to medium gain | Medium gain | Lightweight and easy to enable. |" (docs/features/speculative_decoding/README.md, Method Selection at a Glance, read at v0.29.0 and v0.33.0)_
_vllm-expert-ngram: the page was read at vllm 0.29.0 and 0.33.0; this is 0.1.dev26393+gf247de72b_
_vllm-expert-kv-fp8 is an expert row: vllm-default plus `--kv-cache-dtype fp8`: "Quantizing the KV (Key-Value) cache to FP8 format can significantly reduce its memory footprint. This optimization enables you to store more tokens in memory, leading to improved throughput and support for longer context windows." (docs/features/quantization/quantized_kvcache.md, FP8 KV Cache Overview, read at v0.29.0 and v0.33.0)_
_vllm-expert-kv-fp8: the page was read at vllm 0.29.0 and 0.33.0; this is 0.1.dev26393+gf247de72b_
_sglang-expert-ngram (expert) was not measured: sglang is not one of this comparison's engines_
_sglang-expert-eagle3 (expert) was not measured: sglang is not one of this comparison's engines_
_sglang-expert-kv-fp8-e4m3 (expert) was not measured: sglang is not one of this comparison's engines_
_sglang-expert-torch-compile (expert) was not measured: sglang is not one of this comparison's engines_
_rigtune's pick was calibrated on `file-train-d03d5896`; every row here was measured on `file-heldout-fc5b6407`, which calibration never saw_
_measured at 8, 32, 64 users instead of the workload's own 32, 64, 128; the prompt file holds 300 prompts (100 per level across 3 levels), fewer than twice the busiest level, so that level may not stay full_
_every row was measured 3 times, interleaved; tok/s is the median run's, and the spread is (max - min) / median_
