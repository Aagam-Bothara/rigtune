## Verdict: Qwen/Qwen3.5-9B on NVIDIA A100-SXM4-80GB

measured on `file-heldout-fc5b6407-c8-32-64`, calibrated on `file-train-d03d5896`; objective `balanced` (TTFT <= 500 ms, TPOT <= 50 ms).

Ran on NVIDIA A100-SXM4-80GB (driver 620.70.06, CUDA 13.5), Linux 4.19.0-gvisor, Python 3.12.3; engines: vllm 0.33.0 (flashinfer 0.7.2.post1, tokenizers 0.23.3, torch 2.14.0+cu130, transformers 5.20.2); rigtune 0.3.0 (not run from a checkout).
Prompts: calibration_prompts `train.jsonl` sha256 d03d589625eea015d475c8526a27ffc900517fa443c5930b3093f4d6ca7b69eb; measured_prompts `heldout.jsonl` sha256 fc5b6407bbd865dbb38f5415f4de5a8a7f4130c6776fc7249007c3deb6ca3d17.
Weights: `Qwen/Qwen3.5-9B` at revision main (none asked for), cached snapshot c202236235762e1c871ad0ccb60c8ee5ba337b9a.
Workload `file-heldout-fc5b6407` from `file:heldout.jsonl`, seed 0, temperature 0; to get the prompts again: a copy of the file is beside the results.
Prompt files copied to `34112942462aa042__Qwen__Qwen3.5-9B__file-heldout-fc5b6407-c8-32-64__balanced.inputs/train.jsonl`, `34112942462aa042__Qwen__Qwen3.5-9B__file-heldout-fc5b6407-c8-32-64__balanced.inputs/heldout.jsonl`.
Added rows from `expert_rows.json` sha256 30ebee03b0f19e484afbfa04a83e16bed467ff8d479a4d8a535050112b8ce896 (their content is in the verdict's JSON).
Command: `rigtune compare Qwen/Qwen3.5-9B --backend vllm --workload chat --workload-file train.jsonl --eval-workload-file heldout.jsonl --speculative all --kernel auto --budget 35m --levels 8,32,64 --repeats 3 --bare-stock --expert --verdict --out compare`.
Options: objective balanced; workload file-train-d03d5896; measured_on file-heldout-fc5b6407-c8-32-64; levels [8, 32, 64]; repeats 3; backend vllm; ttft_ceiling_ms 500.0; ttft_percentile 95; tpot_ceiling_ms 50.0; expert True; bare_stock True; verdict_thresholds {'stock': 0.2, 'tuner': 0.1, 'expert': 0.1, 'loss_margin': 0.0}.
Engine logs: Qwen__Qwen3.5-9B/compare-file-heldout-fc5b6407, under rigtune's logs folder (rigtune.cache.logs_dir()); each run's log names are in its run record.
Scored `34112942462aa042__Qwen__Qwen3.5-9B__file-heldout-fc5b6407-c8-32-64__balanced.json`, sha256 bfa02534e477ce63149c20a82fe9dbd24a6062f8686f6cb68310626e0648baef.

Rule: only runs that met the limits count. A win needs rigtune's median and its worst paired round at least +20% above a stock row (+10% above a tuner row, +10% above an expert row) and every rigtune run above every run of that row; a loss is a row ahead in its median and in every round, with every one of its runs above every rigtune run. Either needs 3 runs on each side and 3 paired rounds, or it is provisional. A win also needs rigtune's answers checked and unchanged; ahead on speed without that is "ahead on speed, answers unchecked", never a win. Rigtune behind otherwise is behind when its median and most paired rounds trail by more than the row's own spread, else behind within noise; anything else is a tie. A row that could not start, never met the limits or was not run is not applicable.

rigtune `vllm/bf16/ctx8192/b64/gmu0.95/sd=mtp:3`: median 2632.9 tok/s at 32 users, runs 2601.8-2656.3 (3 of 3 met the limits)

| Row | Kind | Needs | Median tok/s | Runs | Gain | Worst round | Ranges | Verdict |
|---|---|---|---|---|---|---|---|---|
| vllm-default (`vllm/bf16/ctx262144/b256/gmu0.90`) | stock | +20% | 1814.0 | 1717.2-1833.7 (3 of 3) | +45.1% | +44.9% | apart | **ahead on speed, answers unchecked**: +45.1%, worst paired round +44.9%, both at least +20%, ranges apart; rigtune's answers were not graded |
| vllm-bare (`engine defaults`) | stock | +20% | 1818.3 | 1810.3-1828.4 (3 of 3) | +44.8% | +43.1% | apart | **ahead on speed, answers unchecked**: +44.8%, worst paired round +43.1%, both at least +20%, ranges apart; rigtune's answers were not graded |
| vllm-expert-ngram (`vllm/bf16/ctx262144/b256/gmu0.90/speculative_config={"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}`) | expert | +10% | 1167.3 | 1153.3-1169.7 (3 of 3) | +125.6% | +122.4% | apart | **ahead on speed, answers unchecked**: +125.6%, worst paired round +122.4%, both at least +10%, ranges apart; rigtune's answers were not graded |
| vllm-expert-kv-fp8 (`vllm/bf16/ctx262144/b256/gmu0.90/kvfp8_e5m2`) | expert | +10% | 1811.3 | 1781.1-1851.4 (3 of 3) | +45.4% | +40.5% | apart | **ahead on speed, answers unchecked**: +45.4%, worst paired round +40.5%, both at least +10%, ranges apart; rigtune's answers were not graded |
| vllm-expert-batched-tokens | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: not on an A100: vLLM's own source: "Setting large `max_num_batched_tokens` for A100 reduces throughput, see PR #17885 for more details." (vllm/engine/arg_utils.py EngineArgs.get_batch_defaults, NOTE(Kuntai), v0.29.0 and v0.33.0), so the row would not be what the page recommends |
| sglang-expert-ngram | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: sglang is not one of this comparison's engines |
| sglang-expert-eagle3 | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: sglang is not one of this comparison's engines |
| sglang-expert-kv-fp8-e4m3 | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: sglang is not one of this comparison's engines |
| sglang-expert-torch-compile | expert | +10% | - | - (0 of 0) | - | - | - | **not applicable**: not run: sglang is not one of this comparison's engines |

Answers at 32 users, rigtune's scored level, over every run that answered there (every row is sent the same prompts at a level). Changed from its engine's stock row means a mean length off by more than 25%, a share cut at max tokens off by more than 10 points, or a share that loops above the stock row's by more than 5 points:

| Row | Answers | Mean tokens | Ended on their own | Cut at max tokens | Repeated 4-grams | Looping | Against its stock row |
|---|---|---|---|---|---|---|---|
| rigtune | 96 | 423 | 36 | 60 | 12% | 9 of 93 | same |
| vllm-default | 96 | 422 | 37 | 59 | 12% | 9 of 93 | same |
| vllm-bare | 96 | 422 | 37 | 59 | 13% | 9 of 93 | same |
| vllm-expert-ngram | 96 | 422 | 38 | 58 | 12% | 9 of 93 | same |
| vllm-expert-kv-fp8 | 96 | 419 | 38 | 58 | 13% | 10 of 93 | same |

**Overall: ahead on speed on the 4 rows that could be compared; 5 not applicable, with rigtune's answers unchecked against 4 rows: not a win**
_vllm-default's counted runs were scored at different levels (32, 64 users): each run counts at the busiest level at which it met the limits_
_answers were not graded (compare --check-answers), so no row is a win: rigtune ahead of a row is ahead on speed, answers unchecked_
_vllm-expert-ngram is an expert row: vllm-default plus `--speculative-config '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}'`: "This document shows how to use [Speculative Decoding](https://arxiv.org/pdf/2302.01318) with vLLM to reduce inter-token latency under medium-to-low QPS (queries per second), memory-bound workloads." (docs/features/speculative_decoding/README.md, introduction, read at v0.29.0 and v0.33.0); "| N-gram | Low to medium gain | Medium gain | Lightweight and easy to enable. |" (docs/features/speculative_decoding/README.md, Method Selection at a Glance, read at v0.29.0 and v0.33.0)_
_vllm-expert-kv-fp8 is an expert row: vllm-default plus `--kv-cache-dtype fp8`: "Quantizing the KV (Key-Value) cache to FP8 format can significantly reduce its memory footprint. This optimization enables you to store more tokens in memory, leading to improved throughput and support for longer context windows." (docs/features/quantization/quantized_kvcache.md, FP8 KV Cache Overview, read at v0.29.0 and v0.33.0)_
_vllm-expert-kv-fp8: this card does not have vllm's fp8 KV cache as rigtune runs it, so the row uses fp8_e5m2: `--kv-cache-dtype fp8_e5m2`: "`kv_cache_dtype="fp8_e5m2"`: Supported on CUDA 11.8+" (docs/features/quantization/quantized_kvcache.md, Additional kv_cache_dtype Options, read at v0.29.0 and v0.33.0); on a card where rigtune does not run vLLM's fp8 (e4m3) cache, Ampere among them, the row uses the page's other fp8 format, which rigtune runs there through FlashInfer (rigtune/backends/vllm.py AMPERE_FP8_KV)_
_vllm-expert-kv-fp8 changes what the model computes (a quantized KV cache): this comparison measures its speed, not its answers_
_vllm-expert-batched-tokens (expert) was not measured: not on an A100: vLLM's own source: "Setting large `max_num_batched_tokens` for A100 reduces throughput, see PR #17885 for more details." (vllm/engine/arg_utils.py EngineArgs.get_batch_defaults, NOTE(Kuntai), v0.29.0 and v0.33.0), so the row would not be what the page recommends_
_sglang-expert-ngram (expert) was not measured: sglang is not one of this comparison's engines_
_sglang-expert-eagle3 (expert) was not measured: sglang is not one of this comparison's engines_
_sglang-expert-kv-fp8-e4m3 (expert) was not measured: sglang is not one of this comparison's engines_
_sglang-expert-torch-compile (expert) was not measured: sglang is not one of this comparison's engines_
_rigtune's pick was calibrated on `file-train-d03d5896`; every row here was measured on `file-heldout-fc5b6407`, which calibration never saw_
_measured at 8, 32, 64 users instead of the workload's own 1, 4, 8; the prompt file holds 0 prompts, fewer than twice the busiest level, so that level may not stay full_
_every row was measured 3 times, interleaved; tok/s is the median run's, and the spread is (max - min) / median_
