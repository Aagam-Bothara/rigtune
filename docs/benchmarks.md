# Benchmarks

Every number rigtune claims, and how it was measured. The [README](../README.md) has the headline results, [At a glance](#at-a-glance) has the main results in one table, and [Limits](#limits) says what they do not show; how calibration works is in [usage.md](usage.md).

> **Correction (September 2026).** Earlier versions of this section reported RTX 3090 and CPU throughput measured with a harness that sent the same prompts at every concurrency level of a trial. The engine's prompt cache then made every later level's prefill nearly free, so those numbers were inflated (one configuration read 3638 tok/s with replayed prompts and 1814 with fresh ones). They have been removed; the git history has them, and the raw files stay in [benchmarks/results/](../benchmarks/results/) for the memory figures below, which prompt caching does not affect. Every throughput number here now comes from the fixed harness.

## At a glance

The newest results are in [2026 models on current engines](#2026-models-on-current-engines): Qwen3.5-9B and Gemma 4 12B on vLLM 0.33 and SGLang 0.5.23, against vLLM's auto_tune, llm-optimizer and expert settings, and Qwen3.5-35B-A3B (MoE) on an H200 against vLLM's stock and expert settings, with answers checked. The table below comes from the 2025 engines.

Qwen2.5 and Llama 3.1 models on rented GPUs, objective `balanced`, rigtune's default `--quant auto` (no 4-bit weights), vLLM 0.29 on the A40, A100, H100 and RTX 4090 and vLLM 0.11 on the L4. The latency ceiling is judged on the 95th-percentile time to first token, rigtune's default. The Llama rows, your own prompts and the L4 on `sharegpt` were calibrated that way on 14–15 September, and every row there was measured 3 times, interleaved (twice on the H100). The other rows are single runs judged by the median and **re-scored** from their recorded measurements with `benchmarks/rescore_ttft.py`, not re-measured; where that changed a number, the median's follows in brackets, and a calibration judged at p95 could choose differently. Full tables, per-strategy ablations and methods are in the sections below.

| Machine, model | Workload | rigtune pick | vs stock `vllm serve` | vs stock with `--quantization fp8` |
|---|---|---|---|---|
| A40, Llama 3.1 8B | **prompts calibration never saw** (calibrated on 300 Dolly prompts, measured on 300 others) | vLLM bf16 + 1B draft model | **+93%**, and +97% over stock SGLang (505 against 262 and 257 tok/s); +67% on OpenAssistant prompts | fp8 weights fail on Ampere |
| A100 80 GB, Llama 3.1 8B | the same | vLLM bf16 + 1B draft model | **+59%** (1153 against 724); +47% on OpenAssistant prompts | fp8 weights fail on Ampere |
| H100 NVL, Llama 3.1 8B | the same | fp8 + 1B draft model, 8k prefill budget | +87% (2164 against 1155) | **+24%** (against 1743); +8% on OpenAssistant prompts |
| RTX 4090 24 GB, Llama 3.1 8B | the same | SGLang fp8 | stock fails to start (its 131k context does not fit); +71% over stock SGLang (765 against 448) | fails to start |
| A40, 3B | `extract` (copy facts out of news articles) | bf16 + 0.5B draft model | **+66.5%** | stock fp8 fails to start (vLLM 0.29 on Ampere) |
| A40, 3B | `sharegpt` (real chat first turns) | bf16 + fp8 KV cache, batch 512 | +10.3% | fails to start |
| A40, 3B | `code-edit` (add type hints to functions) | bf16 + fp8 KV cache | +5.2%† | fails to start |
| A40, 3B | **your own prompts** (300 from Dolly-15k, `--workload-file`), vLLM and SGLang both candidates | vLLM bf16 + fp8 KV cache + 0.5B draft model, 16k prefill budget | **+22.8%**, and +30.3% over stock SGLang (619 against 504 and 475 tok/s, p95 157 ms); ranges do not overlap | fails to start |
| A40, 3B | the same prompts, recalibrated with suffix decoding installed; measured on 300 others | vLLM bf16 + fp8 KV cache + suffix decoding, 8k prefill budget | **+122%**, and +110% over stock SGLang (994 against 448 and 472 tok/s) | fails to start |
| L4 24 GB, 7B | `chat` | fp8 weights | stock misses the 50 ms/token target at any load | tie, 107 tok/s at 4 users (195 at 8) |
| L4 24 GB, 7B | `sharegpt` | fp8 weights, 8k prefill budget | **+71%**, 219 against 128 tok/s at 8 users (by the median: +80%, 738 at 32) | tie, 219 against 212 |
| CPU container (7.65 cores), 0.5B | `default` | llama.cpp, 1 slot + n-gram speculation | misses the 500 ms ceiling by 18 ms at p95, which stock `llama-server` meets (+36.5% by the median*) | |

\* Synthetic prompts, which flatter n-gram speculation; treat it as an upper bound.

† A single run, inside the run-to-run spread that repeated runs showed on real text (up to about 6%), so not yet a reliable gain; `compare --repeats 3` would settle it.

- **The right precision depends on the card and the latency target.** On the L4, fp8 beat 4-bit because 4-bit's slower prefill broke the first-token target; on the A40, where vLLM 0.29 offers no fp8, 4-bit ran at twice bf16.
- **Quality was measured, in a separate experiment.** `benchmarks/task_quality.py` graded all 1,319 GSM8K problems at each precision, paired against bf16: on Qwen2.5-3B fp8 cost 2.4 points and 4-bit 4–5 (all significant); on 7B none cost a measurable amount. That is why `--quant auto` leaves 4-bit out; `--quant auto,awq,gptq` puts it back (it doubled throughput on real text). By default rigtune does not grade answers while it calibrates, so `--quant` is where you decide what it may trade; `--eval-set` grades them and refuses what it cannot certify, but has not run on a GPU yet. An 8-bit W8A8 checkpoint cost Qwen2.5-3B 1.3 points, not significant, and ran 38–48% faster than bf16 on an A40, where vLLM 0.29 has no fp8 weights; it is opt-in (`--quant auto,w8a8`) until a second model agrees.
- **Judged by the tail, a card promises less.** By the median, 8 of 20 recorded picks sent more than 1 request in 20 past the time-to-first-token ceiling; at p95 they serve fewer users at once (the L4 on `sharegpt`: 738 tok/s at 32 users by the median, 219 at 8 calibrated at p95). Stock settings queue worse at the tail as often as not, so the lead over stock grew in some rows (on an A40 on `high-concurrency`, +6% became +20%) and vanished in others (stock fp8 on the L4). [The re-scored tables](#judged-at-the-95th-percentile).
- **Some strategies only pay together, and some get in each other's way.** On `extract` the fp8 cache helped on its own but slowed the draft model. The search finds that by undoing each change it adopted.
- **Speculative decoding depends on load, content and the proposer.** On `extract` on an A40, suffix decoding ran 2.6× plain bf16 at 8 users and 1.6× at 32, and vLLM's n-gram lookup, which collapsed from four users up on its CPU proposer, ran 1.7× bf16 at 8 users on the GPU proposer (single trials). On your own prompts the draft model was the pick at p95; with arctic-inference installed, a recalibration picked suffix decoding and measured +122% on prompts it never saw. rigtune measures at your workload's concurrency.

## Hardware and engines measured

| Hardware | Backends tried | Measured |
|---|---|---|
| NVIDIA, compute capability ≥ 7.5 | vLLM, SGLang, llama.cpp (CUDA) | vLLM 0.11 and 0.29 and llama.cpp on an A40 and an L4, two-GPU layouts on a pair of A40s; vLLM 0.29 and SGLang 0.5.19 (from its own environment via `SGLANG_PYTHON`) on an A40, an A100, an RTX 4090 and, vLLM only, an H100 NVL; vLLM 0.33 and SGLang 0.5.23 on an A40 and an A100 SXM, and vLLM 0.33 on an H200 ([2026 models](#2026-models-on-current-engines)); and vLLM 0.33 on an RTX PRO 6000 Blackwell (`rigtune recipes run`, Gemma 4 26B-A4B FP8, [below](#gemma-4-26b-a4b-fp8-on-an-rtx-pro-6000-blackwell-rigtune-recipes-run)) |
| NVIDIA, compute capability < 7.5 | llama.cpp (CUDA) | **never benchmarked** |
| x86 CPU | llama.cpp; vLLM-CPU with AVX-512 | llama.cpp in a CPU container; vLLM-CPU **never benchmarked** |

Linux, Python 3.10–3.13.

## Re-measured on an A40

One A40 (48 GB, Ampere, cc 8.6) on RunPod Secure Cloud, with vLLM 0.11.0 plus FlashInfer 0.3.1 and llama.cpp built from source on 12 September 2026. The model is Qwen2.5-3B-Instruct unless stated, the objective is `balanced`, and every concurrency level gets fresh prompts. The multi-GPU rows come from a second pod with two A40s linked only by PCIe. Raw results, ablations and quality data are in [benchmarks/strategies/](../benchmarks/strategies/), and [SUMMARY.md](../benchmarks/strategies/SUMMARY.md) has every table in full (`benchmarks/summarize_strategies.py` regenerates it).

**rigtune's pick against stock settings**, measured minutes apart on the same card. Stock means `vllm serve <model>`, the same with `--quantization fp8`, and `llama-server -m <Q4_K_M>`:

| workload | rigtune pick | tok/s | vs stock vLLM | vs stock vLLM fp8 | vs stock llama.cpp |
|---|---|---|---|---|---|
| `generation` | vLLM GPTQ 4-bit, batch 256 | 1157 | **+111%** | +38% | +514% |
| `chat-system` | vLLM GPTQ 4-bit, ctx 16k, batch 256 | 733 | **+69%** | +34% | +372% |
| `chat` | vLLM GPTQ 4-bit, batch 64 | 783 | **+67%** | +36% | +402% |
| `rag-shared` | vLLM AWQ 4-bit, ctx 32k, batch 64 | 480 | **+44%** | +27% | stock fails (4k context) |
| `high-concurrency` | vLLM AWQ 4-bit, batch 256 | 1786 | +6% | +60% | stock misses SLO |
| `rag` | vLLM bf16, ctx 32k | 106 | +1% | +134% | not measured |
| `chat`, **Qwen2.5-7B** | vLLM GPTQ 4-bit, batch 256 | 495 | **+113%** | +144% | +413% |
| `chat-system`, llama.cpp only | Q5_K_M, 8 slots, n-gram speculation | 455 | | | **+190%** |

**Read this before the table: on vLLM the gain is 4-bit weights, and 4-bit is not free.** Where rigtune picked a 4-bit checkpoint, swapping it for fp8 at the same settings cost 23–29% of the throughput. On GSM8K those checkpoints cost Qwen2.5-3B 4.1–5.0 points of accuracy, where fp8 cost 2.4; on Qwen2.5-7B they cost 0.7–1.1 points, within noise (see the quality tables below). Locked to `--quant bf16,fp8`, rigtune's gain over stock vLLM falls to +54% on `generation`, +27% on `chat` and +10% on `rag-shared`, and on `high-concurrency` it would serve bf16, matching stock. On Qwen2.5-7B `chat`, fp8 could not keep time to first token under the 500 ms ceiling above concurrency 4. Within that ceiling it measured below bf16, so there the 4-bit pick led fp8 by 144%, and locked to `bf16,fp8` rigtune would serve bf16 and roughly match stock. Because of that quality cost, `--quant auto` no longer picks 4-bit checkpoints. The runs above allowed them (that is `--quant auto,awq,gptq` today), and the `bf16,fp8` numbers in this paragraph are what the default does now. The stock llama.cpp column is dominated by its one-slot default: most of that gap is concurrency, not tuning.

**What each strategy was worth.** `benchmarks/ablate_strategies.py` flips one strategy of the pick at a time and measures both back to back:

| strategy (vLLM) | `chat` | `chat-system` | `rag-shared` | `high-concurrency` | `generation` |
|---|---|---|---|---|---|
| 4-bit weights, against fp8 at the same settings | +33% | did not fit* | +31% | +33% | +40% |
| prefix caching, on against off | | **+129%** | **+409%** | | |
| fp8 KV cache | −3.7% | −2.1% | +0.5% | −4.5% | −3.8% |
| n-gram speculative decoding | −6.9% | −19.7% | −9.4% | +0.1% | −12.1% |

\* The ablation did not yet step the batch down when fp8 weights did not fit at the pick's batch; it does now.

- **Prefix caching** is the largest single effect: on `rag-shared` it cut time to first token from 1377 to 386 ms. vLLM caches prefixes by default, so it is not a gain over stock; rigtune keeps it on and now measures it.
- **The fp8 KV cache and vLLM's n-gram speculation** never beat noise on these synthetic prompts (on real text the fp8 cache did; see [Real text, and a card where memory is tight](#real-text-and-a-card-where-memory-is-tight)), and the tie-break (fewer strategies wins inside 2%) kept them out of every pick. On llama.cpp the result was different. Its `ngram-mod` speculation won on `chat-system` (time per token 16.3 → 6.8 ms), and `--kv-unified` measured 12.7% better still. The staged search never tried that combination, because it had tested prefix flags before speculation joined the leader. Tuning one dimension at a time has limits, and this is one of them; the `--combine` stage, added since, measures such pairs.
- **Two GPUs** (`high-concurrency`, two PCIe A40s): two replicas gave 3216 tok/s against 1845 on one GPU (+74%). Tensor parallelism gave 1560, slower than one GPU. `--layout auto` picked replicas. That result is about the interconnect, not about tensor parallelism: on two **NVLinked** A100s with a 32B it won by 71% ([below](#two-nvlinked-a100s-with-a-32b)). Disaggregated prefill/decode on `rag` lost to one engine (102 against 105 tok/s, time to first token 3.1 s against 1.3 s), and `--phases auto` kept one engine.
- **Qwen2.5-7B `chat`**: the 4-bit pick reached 495 tok/s against 232 for stock vLLM, with time per token 11.9 ms against 31.3. The fp8 KV cache cost 1.5% and n-gram speculation 40%, and neither was picked.
- **Run-to-run variation** was 1–3% for vLLM on these synthetic prompts and up to 10% for llama.cpp. On real text, where answers stop when the model does, three interleaved runs spread by up to 5.6% (see [Your own prompts, SGLang, and a time budget](#your-own-prompts-sglang-and-a-time-budget)), so single-run gains of a few percent there are not conclusive. The same llama.cpp pick measured 508, 455 and 427 tok/s across calibration, comparison and ablation.

**Quality**, from `benchmarks/quality_check.py`, perplexity on the same public-domain book at every precision:

| model | bf16 | fp8 | AWQ 4-bit | GPTQ 4-bit |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 5.278 | +1.1% | +25.9% | +31.6% |
| Qwen2.5-7B-Instruct | 2.290 | +1.6% | +32.9% | +36.4% |

llama.cpp's own 4-bit fared better on the same text. Against Q8_0, Q6_K scored +0.9%, Q5_K_M +3.8% and Q4_K_M +10.1% (llama-perplexity, 3B). The book is almost certainly in the models' training data, so these losses partly measure lost memorisation.

**Task accuracy**, from `benchmarks/task_quality.py`: all 1319 GSM8K test problems, zero-shot with the chat template, greedy decoding, graded on the final number (every answer ended in one). Each precision is compared with bf16 problem by problem, with an exact McNemar test on the problems one got right and the other did not:

| model | bf16 | fp8 | AWQ 4-bit | GPTQ 4-bit |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 87.2% | 84.8% (−2.4, p = 0.002) | 82.2% (−5.0, p < 0.001) | 83.1% (−4.1, p < 0.001) |
| Qwen2.5-7B-Instruct | 91.6% | 91.4% (−0.2, p = 0.76) | 90.9% (−0.7, p = 0.35) | 90.5% (−1.1, p = 0.14) |

W8A8 weights (int8 weights and activations, `RedHatAI/Qwen2.5-3B-Instruct-quantized.w8a8`), graded on 14 September on vLLM 0.29 against a bf16 run of 86.4% on the same card: 85.1% (−1.3, 66 lost and 49 gained, p = 0.14). The two bf16 runs (87.2% and 86.4%) differ in engine version; each comparison is paired within its own run.

Each accuracy's 95% interval is about ±2 points. On 3B every quantization cost real accuracy: 2.4 points for fp8, 4–5 for the 4-bit checkpoints. On 7B no difference could be told apart from noise, including the 4-bit checkpoints whose perplexity rose 33–36%. So the book overstated 4-bit's damage at 7B and understated fp8's at 3B. 4-bit stays opt-in because it measurably hurts the 3B model and this is one task on one model family; on this evidence `--quant auto,awq,gptq` is a reasonable choice at 7B. These ran on vLLM 0.11 on the A40, where fp8 is weight-only (Marlin). On Ada fp8 also quantizes activations; on an L4 that cost Qwen2.5-7B nothing either (91.3% against 91.4% at bf16, 31 problems lost and 30 gained, p = 1.0). bf16 on the L4 scored 91.4% against 91.6% on the A40, so a few problems of difference is what changing the GPU alone does. llama.cpp's GGUF formats have not been graded.

## Real text, and a card where memory is tight

Measured on 12–13 September 2026 with vLLM 0.29.0 on the A40 (Qwen2.5-3B-Instruct) and vLLM 0.11.0 on an NVIDIA L4 (24 GB, Ada, cc 8.9, about 300 GB/s; Qwen2.5-7B-Instruct), default `--quant auto`, objective `balanced`. Stock rows are `vllm serve <model>`, the same with `--quantization fp8`, and `llama-server` with one slot.

**Real-text workloads on the A40** (ShareGPT first turns; type hints added to HumanEval functions; sentences with numbers copied out of CNN/DailyMail articles):

| workload | rigtune pick | tok/s | vs stock vLLM | stock vLLM fp8 | vs stock llama.cpp |
|---|---|---|---|---|---|
| `sharegpt` | vLLM bf16, fp8 KV cache, batch 512 | 1891 | +10.3% | fails to start (vLLM 0.29, Ampere) | +895% |
| `code-edit` | vLLM bf16, fp8 KV cache, batch 256 | 483 | +5.2% | fails to start | +158% |
| `extract` | vLLM bf16, batch 256, Qwen2.5-0.5B draft model | 731 | **+66.5%** | fails to start | +320% |

What each strategy was worth, flipped one at a time and measured back to back:

| strategy (vLLM, A40) | `sharegpt` | `code-edit` | `extract` |
|---|---|---|---|
| fp8 KV cache, on against off | +8.7% | +12.5% | −16.3%* |
| of which FlashInfer attention alone | +0.5% | +5.4% | −3.5%* |
| 4-bit weights (AWQ / GPTQ), not allowed by default | +110% / +109% | +117% / +122% | +19% / +23% |
| n-gram speculative decoding | −87% | −72% (best at one user, where it was +80%) | −68% (calibration) |
| draft-model speculative decoding (Qwen2.5-0.5B) | −27% | −11% | +13.5% (in the pick) |

\* The `extract` column flips the first run's pick, the fp8 KV cache with the draft model (628 tok/s in the comparison, +43% over stock). With the draft model on, the fp8 cache cost 16%: the draft model with an unquantized cache measured 728 tok/s against 609. The search had adopted the fp8 cache first (442 → 526 tok/s on its own) and measured the draft model only on top of it, and the combination stage only ever added changes, so it never tried taking the cache away again. A second run that also allowed single changes, still ranked by summed gains, picked the same configuration (638 tok/s): all eight of its combinations kept the fp8 cache. The stage now first measures the leader with each adopted change undone, and a third run found the configuration on its second undo trial: 726 tok/s in calibration and 731 in the comparison, the row in the table above.

- On Ampere the fp8 KV cache runs as e5m2 through FlashInfer, so turning it on also changes the attention kernel. A variant with the unquantized cache on FlashInfer separates the two: on `code-edit` each is worth about half, on `sharegpt` nearly all of it is the cache.
- 4-bit weights doubled throughput on real text, against +31–40% on the synthetic presets. On Qwen2.5-3B they cost 4–5 GSM8K points, which is why `--quant auto` still leaves them out.
- n-gram speculation has a sharp crossover. On `code-edit`, where the answer repeats much of the prompt, it cut time per token for one user from 12.9 to 7.4 ms; at four users it rose to 69 ms and throughput fell to a quarter. On `sharegpt`, where answers rarely repeat the prompt, it lost everywhere. The search measures at the workload's concurrency and rejected it both times.
- `extract` is where the search earned its keep: the answer copies sentences out of the prompt, so a small draft model guesses it well, and the pick ran 66.5% ahead of stock vLLM, which uses no draft model. The fp8 cache, worth +19% on its own, got in the draft model's way, and only undoing it found that (footnote above).
- The combination stage ran on all three workloads (4, 4 and 8 combinations). None beat the leader by more than the 2% noise band; on `extract` the first version missed a configuration 19% faster, and with the undo step a rerun found it.

**Qwen2.5-7B on an L4 (24 GB).** Weights take 14.2 GB in bf16 and 7.1 GB in fp8, against a 22 GB budget.

| workload | rigtune pick | tok/s | stock vLLM (bf16) | stock vLLM fp8 | stock llama.cpp |
|---|---|---|---|---|---|
| `chat` | vLLM fp8, ctx 8k, batch 64 | 195 | misses the 50 ms time-per-token ceiling at every concurrency (58–62 ms) | 195 | 49 |
| `sharegpt` | vLLM fp8, fp8 KV cache, prefill budget 16k, ctx 8k, batch 64 | 738 | 410 (rigtune +80%) | 701 (rigtune +5.3%) | 24 of 88 requests failed with one slot |

- Against stock settings the pick wins outright: stock vLLM serves bf16 and cannot meet the `chat` ceiling on this card at all, and on `sharegpt` it trails by 80%. Against someone who already passes `--quantization fp8` the pick ties on `chat` (every other knob measured within noise, 192–197 tok/s) and leads by 5.3% on `sharegpt`, where it added the fp8 cache and a larger prefill budget. That 5.3% cost latency: `balanced` maximises throughput under the 1000 ms TTFT ceiling, and the pick used most of it (985 ms against 605 for stock fp8).
- The precision choice depends on the card and the latency target. 4-bit AWQ decoded fastest here (255 tok/s at 8 users, 20–24 ms per token) but its prefill was slower, and time to first token passed the 500 ms ceiling from 4 users up (509 and 857 ms). fp8 prefills on the L4's fp8 tensor cores and stayed inside it. On the A40, where vLLM 0.29 offers no fp8, 4-bit was the fastest option by 2×.
- Flipped one at a time on `sharegpt`, the fp8 cache was worth 7.9% on the L4 too (681 tok/s without it), where it is native e4m3 with no change of attention kernel. n-gram speculation measured −1.2% here on vLLM 0.11, against −87% on the A40 on vLLM 0.29 with the e5m2 cache on FlashInfer, so that collapse belongs to that setup rather than to n-gram lookup as such. 4-bit reached 1026 tok/s at 32 users but 1.6 s to first token, so under the 1000 ms ceiling it qualified only at 8 users (373 tok/s).
- On GSM8K, fp8 cost Qwen2.5-7B nothing on the L4 either, where it also quantizes activations: 91.3% against 91.4% (31 problems lost, 30 gained).
- Memory bound less than expected. Qwen2.5-7B's grouped-query attention keeps its KV cache small (57 KB per token), so even bf16 had room for the concurrency these workloads reach; bandwidth was the binding limit, and fp8 halves the bytes per step.

**CPU only** (Qwen2.5-0.5B-Instruct, `default` workload, llama.cpp on the A40 pod's Xeon Gold 6342 with the GPU hidden). The container sees 96 CPUs but may use 7.65, and rigtune first gave llama.cpp 48 threads: 27 tok/s and 24 s to first token. The CPU probe now honours the cgroup quota and the affinity mask; with 7 threads the same configuration ran at 114 tok/s and 1.7 s. That still broke the 500 ms TTFT ceiling, so the pick was one slot with n-gram speculation: 92.2 tok/s against 67.5 for stock `llama-server` (+36.5%), both at about 475 ms. The synthetic prompts repeat themselves, which flatters n-gram speculation, so treat that gain as an upper bound.

## Your own prompts, SGLang, and a time budget

One A40 on 13–14 September 2026: vLLM 0.29.0 and SGLang 0.5.19 (in its own environment, found through `SGLANG_PYTHON`), Qwen2.5-3B-Instruct, objective `balanced`. The prompts were 300 drawn from Dolly-15k (CC BY-SA 3.0), a dataset no preset uses, passed with `--workload-file` and shaped by the `chat` template (1, 4 and 8 concurrent users). They are not committed; `benchmarks/make_dolly_prompts.py` rebuilds the same file. Every row was measured 3 times, interleaved.

**SGLang, first launch through rigtune** (smoke test, one short trial each): bf16 230.7 tok/s, AWQ 444.4, GPTQ 443.6, fp8_e5m2 KV cache 224.4, radix cache off 218.3 (time to first token 90 against 63 ms, since the smoke prompts share a prefix). Every flag rigtune passes was accepted.

**rigtune against stock settings on your own prompts:**

| row | median tok/s | runs | spread | TTFT |
|---|---|---|---|---|
| **rigtune:** vLLM bf16, fp8 KV cache, Qwen2.5-0.5B draft model, batch 64 | **547** | 566 / 536 / 547 | 5.6% | 120 ms |
| stock vLLM 0.29 | 496 (rigtune +10.3%) | 503 / 496 / 478 | 4.9% | 54 ms |
| stock SGLang 0.5.19 | 473 (rigtune +15.6%) | 473 / 475 / 473 | 0.3% | 54 ms |

- The gain is outside run-to-run noise: rigtune's slowest run beat both stock rows' fastest.
- SGLang led the first trial (490 against 471 tok/s for vLLM, with lower time to first token and 10% less energy per token). vLLM took the lead with the fp8 cache (521), then a 0.5B draft model (581). Undoing the batch step-up with the draft model on measured 603, the best trial of the search, and became the pick: the combination stage's undo step at work on a fresh workload. n-gram speculation collapsed to 141 tok/s, as on this card before.
- The pick scored 603 tok/s in calibration and 547 in the comparison: choosing the best of many noisy trials flatters it, which is why the comparison re-measures with repeats. Of the five picks a comparison has re-measured, the other four came within 1.4% of their calibration number. Calibration now re-measures its best three before choosing and reports the fresh number (`--confirm`; on the p95 re-run the pick measured 601 tok/s in the search and 616 re-measured).
- The draft model roughly doubled time to first token (120 against 54 ms), inside the `chat` preset's 500 ms ceiling.
- Later stages then varied only the current leader, so SGLang was never measured with the fp8 cache once vLLM led; whether it would have won with it is unknown. After the batch stage SGLang's best (490 tok/s) was 2% behind vLLM's (500), so the search now tunes it as well: every engine within 10% of the leader gets the later stages. SGLang's backend offers no speculative decoding, so a draft model was never an option for it. On the p95 re-run SGLang was tuned alongside vLLM and reached 518 tok/s; vLLM with the draft model won.
- Flipped one at a time (single runs, back to back): without the draft model 509 tok/s against the pick's 571, so the draft model is worth about 12%, nearly all of the gain over stock vLLM. Without the fp8 cache 565 (−1%, within noise once the draft model is on, though it was worth 4% before the draft model joined); with the unquantized cache but FlashInfer attention kept 541. With 4-bit weights, which `--quant auto` leaves out for quality, GPTQ reached 712 (+25%) and AWQ 625 (+9%).

**SGLang alone on `sharegpt`** (`--backend sglang`, one run per row): rigtune tuned SGLang to bf16 with the fp8_e5m2 KV cache at batch 64, 1952 tok/s against 1799 for stock SGLang (+8.5%, time to first token 364 against 318 ms). As on vLLM, the fp8 cache was the step that paid (1790 → 1948 tok/s in calibration); batch 16 left requests queueing (5.9 s to first token). SGLang's backend offers no speculative decoding yet, so none was tried. For scale only, since it came from another session: stock vLLM measured 1714 on the same workload and card.

**The same with `--budget 10m`:** calibration stopped after 6 trials in 580 s (precision, memory and batch for each engine) and skipped 7, the stages where the full run found its gain. The pick was plain vLLM bf16 at batch 64: 504 tok/s (504 / 505 / 503) against stock vLLM's 506 (518 / 503 / 506), which the comparison flagged as within run-to-run noise, and 474 for stock SGLang.

## The p95 search on hardware, and the new options

One A40 (vLLM 0.29.0, SGLang 0.5.19 through `SGLANG_PYTHON`) and one L4 (vLLM 0.11.0) on 14–15 September 2026, with everything built since the previous run switched on: the p95 ceiling, the busiest level measured first, runner-up tuning, the confirmation stage, the new speculative methods and W8A8 weights. Two L4 hosts failed first (downloads fell to 4.6 MB/s on one; the other lost its GPU mid-run, NVML "Unknown Error") and were replaced. The raw files are in [results-dolly/p95](../benchmarks/strategies/results-dolly/p95), [results-l4/p95](../benchmarks/strategies/results-l4/p95), [smoke-a40](../benchmarks/strategies/smoke-a40) and [task-quality-3b-w8a8.json](../benchmarks/strategies/task-quality-3b-w8a8.json).

**Your own prompts, judged at p95** (the Dolly-15k file above, vLLM and SGLang both candidates, every row 3 interleaved runs):

| row | median tok/s | runs | TTFT p95 |
|---|---|---|---|
| **rigtune:** vLLM bf16, fp8 KV cache, 0.5B draft model, 16k prefill budget, batch 64 | **619** | 619 / 619 / 617 | 157 ms |
| stock vLLM 0.29 | 504 (rigtune +22.8%) | 505 / 500 / 504 | 97 ms |
| stock SGLang 0.5.19 | 475 (rigtune +30.3%) | 475 / 475 / 474 | 67 ms |

- The gain is outside run-to-run noise: rigtune's slowest run beat both stock rows' fastest.
- The pick is the same kind as the median chose on these prompts before (a draft model on the fp8 cache), and it measured more: 619 tok/s against 547. Two things changed at once and are not separated: the warm-up, which keeps a first-use stall out of every measured level, and a 16k prefill budget in the pick. The stock rows barely moved (504 against 496, 475 against 473).
- The draft model met the 500 ms ceiling at 8 users with room to spare, at a p95 of 190–207 ms across its trials. GPU n-gram lookup qualified at 8 users too (487 tok/s) but trailed the fp8 cache (515).
- SGLang came within 10% of vLLM after the batch stage and got the later stages as well. Its best reached 518 tok/s; its backend has no speculative decoding, so it could not follow vLLM's draft model.
- SGLang with a 16k prefill budget ran out of memory at start-up with 93% of the GPU reserved, and the retry at 88% started. It did the same in the afternoon run: the first two times the retry has fired on hardware.
- The confirmation stage re-measured the best three: the pick measured 601 tok/s in the search and 616 re-measured.
- The calibration ran 35 trials in 46 minutes, against 21 trials in 53 minutes before the busiest level was measured first.

**The first p95 calibration of the same prompts** ([p95-old-warmup](../benchmarks/strategies/results-dolly/p95-old-warmup)) came out a tie: 523 tok/s (489 / 523 / 535) against 495 for stock vLLM and 492 for stock SGLang. It still used the old warm-up, two short requests to one slot, while the busiest level already ran first, so kernels that compile on first use did so during the level that is scored: the draft model's p95 at 8 users was 1213 and 1243 ms in its two trials and GPU n-gram lookup's 1008 and 1013 ms, and both were scored at 4 users. That is the artifact described in [Measuring the busiest level first](#measuring-the-busiest-level-first), fixed before the run above. That afternoon's `--budget 10m` run ([p95-old-warmup-budget](../benchmarks/strategies/results-dolly/p95-old-warmup-budget)) has the same flaw: its 7 trials reached the variations, none qualified at 8 users, and it served 499 tok/s against stock vLLM's 509. The budget's order has not been measured since.

**Qwen2.5-7B on `sharegpt` on the L4, judged at p95** (vLLM 0.11, every row 3 interleaved runs):

| row | median tok/s | runs | TTFT p95 |
|---|---|---|---|
| **rigtune:** fp8 weights, 8k prefill budget, batch 64 | 219 at 8 users | 219 / 218 / 219 | 436 ms |
| stock vLLM with `--quantization fp8` | 212 at 8 users | 212 / 219 / 212 | 467 ms |
| stock vLLM bf16 | 128 at 8 users (rigtune +71%) | 128 / 129 / 128 | 660 ms |

- The re-scored figures held: a tie with stock fp8 and +71% over stock bf16, every row at 8 users. None of the three rows kept the p95 under 1000 ms at 32 users.
- In the search the pick scored at 32 users with a p95 of 999 ms against the 1000 ms ceiling; the comparison measured it at 8. Whether a level meets the ceiling is decided by the second-slowest of its 32 requests, so a close call can go either way.
- The calibration ran 11 trials in 30 minutes, against 18 trials in 78 minutes before.

**Every new option on `extract`** (A40, Qwen2.5-3B, one trial per row measured at 1, 8 and 32 users in that order, [smoke-a40](../benchmarks/strategies/smoke-a40)), in tok/s:

| configuration | 1 user | 8 users | 32 users | TTFT p95 at 8 users |
|---|---|---|---|---|
| bf16 | 78 | 444 | 1044 | 490 ms |
| n-gram lookup on the CPU | 178 | 164 | 450 | 598 ms |
| n-gram lookup on the GPU (`ngram_gpu`) | 175 | 771 | 1406 | 1344 ms |
| 0.5B draft model | 142 | 646 | 1221 | 1620 ms |
| draft model, off above 8 running requests | 146 | 654 | 822 | 1657 ms |
| suffix decoding | 264 | 1141 | 1637 | 462 ms |
| fp8 KV cache (FlashInfer) | 77 | 538 | 1523 | 505 ms |
| int8 KV cache (`int8_per_token_head`, Triton) | 77 | 398 | 1040 | 1052 ms |
| W8A8 weights (`RedHatAI/Qwen2.5-3B-Instruct-quantized.w8a8`) | 109 | 659 | 1444 | 412 ms |

- Read the p95 column with care. These trials used the old warm-up and 8 users was each one's first batched level, so options whose kernels compile on first use (GPU n-gram lookup, the draft model, the int8 cache on Triton attention) paid for it there; on the Dolly re-run the draft model's p95 at 8 users fell from about 1.2 s to 0.2 s with the new warm-up. Throughput moves much less, since a one-second stall spreads over a level of 30 s or more.
- n-gram lookup's collapse under load was the CPU proposer. vLLM 0.29 turns async scheduling off for it and keeps it for the GPU proposer, which ran 4.7 times as fast at 8 users and beat plain bf16 at every load. The two differ in more than scheduling, so this does not prove async scheduling is the whole cause.
- Suffix decoding was the fastest option at every load, with a p95 at 8 users like bf16's. Its package, arctic-inference, is a vLLM plugin: with it installed, bf16 measured 78 / 441 / 1040 tok/s, as without it, and a second suffix run measured 263 / 1138 / 1649, within 1% of the first.
- Switching the draft model off above 8 running requests (vLLM's `num_speculative_tokens_per_batch_size`, not a rigtune option) started, but at 32 users it ran slower than no speculation (822 against 1044 tok/s): the draft model still holds its memory.
- W8A8 weights ran without the kernel failure that stops vLLM 0.29's fp8 weights on this card, 38–48% faster than bf16. On GSM8K they cost Qwen2.5-3B 1.3 points: 85.1% against 86.4% for bf16 in the same run (1122 and 1139 of 1319), 66 problems lost and 49 gained, McNemar p = 0.14, not significant; fp8 cost the same model 2.4 points. They stay opt-in until a second model or task agrees.
- The int8 cache lost to both the unquantized and the fp8 cache, so Ampere is no longer offered it.

## Llama 3.1 8B on four GPUs

A second model family on four cards, on 15 September 2026, asking four things: does the pick hold on prompts calibration never saw, does it beat a rule of thumb and random search given the same time, what does calibration cost, and does measuring the busiest level first still pick the same. The model is Meta-Llama-3.1-8B-Instruct through unsloth's ungated copy (`unsloth/Meta-Llama-3.1-8B-Instruct`, so no Hub token was needed; its draft model is `unsloth/Llama-3.2-1B-Instruct`), served by vLLM 0.29.0 with arctic-inference 0.1.1 for suffix decoding, and by SGLang 0.5.19, on RunPod: an A40 (48 GB, Ampere), an A100 SXM (80 GB, Ampere), an H100 NVL (94 GB, Hopper) and an RTX 4090 (24 GB, Ada). Every calibration ran on the 300 Dolly-15k prompts above. Every comparison was measured on 300 other Dolly prompts that share none with them (`make_dolly_prompts.py --offset 300`) or on 300 OpenAssistant conversation openers (`make_oasst_prompts.py`), with 3 interleaved runs a row (2 on the H100, the dearest card, where SGLang was left out to keep the run short). The raw files are in [results-llama](../benchmarks/strategies/results-llama).

**On prompts the search never saw** (held-out Dolly, median run in tok/s, runs in brackets):

| card | rigtune's pick | rigtune | stock vLLM | stock vLLM fp8 | stock SGLang | calibration |
|---|---|---|---|---|---|---|
| A40 | vLLM bf16, 1B draft model | **505** (505 / 505 / 506) | 262 (+93%) | not run* | 257 (+97%) | 29 trials, 56 min |
| A100 | vLLM bf16, 1B draft model | **1153** (1161 / 1153 / 1145) | 724 (+59%) | not run* | 722 (+60%) | 30 trials, 44 min |
| H100 NVL | vLLM fp8, 1B draft model, 8k prefill budget | **2164** (2229 / 2164) | 1155 (+87%) | 1743 (+24%) | not run | 27 trials, 37 min |
| RTX 4090 | SGLang fp8 | **765** (765 / 779 / 764) | fails to start | fails to start | 448 (+71%) | 16 trials, 22 min |
| RTX 4090, after the contender fix below | vLLM fp8, suffix decoding | **807** (822 / 807 / 795) | | | 459 (+76%) | 31 trials, 39 min |

\* vLLM 0.29 cannot start fp8 weights on Ampere (see above); the comparison left the row out.

- The picks held on prompts they were not chosen on: the A100's measured 1133 tok/s in its calibration and 1153 held out, the H100's 2172 and 2164, the 4090's 778 and 765.
- Stock vLLM does not start on the 24 GB card. It reserves room for the model's full 131,072-token context, which does not fit beside 16 GB of bf16 weights, nor beside 8 GB of fp8 ones.
- On the Ampere cards, where vLLM 0.29 has no fp8 weights, the whole gain is the draft model, found on every card where vLLM led. It costs time to first token (the A40's p95 181 ms against 139 for stock vLLM), well inside the 500 ms ceiling. On Qwen2.5-3B on the A40 the same kind of pick gained 22.8%.
- On the H100 the stronger stock row is fp8, and the draft model on top of fp8 added 24%. The confirmation stage moved the pick from 1948 tok/s in the search to 2172 re-measured.

**On OpenAssistant prompts** (the same picks, on a dataset nothing else here uses):

| card | rigtune | fastest stock | gain |
|---|---|---|---|
| A40 | 440 (440 / 440 / 438) | stock SGLang 264 | +67% |
| A100 | 1054 (1056 / 1047 / 1054) | stock vLLM 717 | +47% |
| H100 NVL | 1902 (1969 / 1902) | stock vLLM fp8 1755 | +8% |
| RTX 4090 (the pick before the fix) | 775 (775 / 775 / 774) | stock SGLang 460 | +68% |

- The gain shrank where the draft model had less to guess from: open-ended chat, against Dolly's many questions about a given passage. Against stock fp8 on the H100 it fell from +24% to +8%; against the fastest stock row on the A40, from +93% to +67%, and on the A100 from +59% to +47%.

**Qwen2.5-3B again, on the held-out prompts.** The same A40 calibrated Qwen2.5-3B afresh on the Dolly prompts, now with arctic-inference installed (the 14 September runs above did not have it, so they could not try suffix decoding). The pick was vLLM bf16 with the fp8 cache, suffix decoding and an 8k prefill budget, after 32 trials in 39 minutes, and on the held-out prompts it measured 994 tok/s (996 / 994 / 993, p95 72 ms) against 448 for stock vLLM (+122%) and 472 for stock SGLang (+110%). The earlier pick, a draft model, measured 619 on the calibration prompts. Suffix decoding was also the fastest option on `extract`; which speculative method wins is a property of the model, the card and the traffic, and here it was worth more than everything else together.

**Against a rule of thumb and random search, given the same time** (`benchmarks/search_baselines.py`: every pick re-measured in one session on the held-out prompts, 3 runs each):

| card | rigtune | random search, same time | rule of thumb | stock |
|---|---|---|---|---|
| A40 | 505 (29 trials) | 505 and 508 (seeds 0 and 1: 28 and 30 of 720 configurations) | 257 | vLLM 262 |
| A100 | 1150 (30 trials) | 1151 (29 of 960) | 674 | vLLM 724 |
| RTX 4090 | 763 (16 trials) | 1039 (12 of 984) | 666 | SGLang 448 |
| RTX 4090, after the fix, head to head | 813 (31 trials) | 1049 (the same pick) | 646 | |
| RTX 4090, with the explore stage, 66 minutes each | 815 (41 trials, 9 of them explore draws) | 1045 (40 of 984) | 667 | SGLang 448 |
| RTX 4090, speculation first (the current search), head to head | **1041** (24 trials, 43 min) | 1041 (its 66-minute pick) | | SGLang 448 |
| A100, speculation first, head to head | 1155 (20 trials, 28 min; the previous pick) | 1160 (its 44-minute pick) | | vLLM 726 |
| A40, speculation first, head to head | 506 (20 trials, 37 min; the previous pick) | 505 (its 56-minute pick) | | vLLM 262 |

- **Random search did as well as the staged search on the Ampere cards, and better on the 4090.** Every random pick carried the draft model. Speculation has four settings in the space (none, GPU n-gram lookup, suffix decoding and the draft model), so roughly one configuration in four carries it, and 28–30 draws are all but sure to include some, and on these cards the other settings moved throughput by 1% or less.
- **The rule of thumb** (vLLM; fp8 weights where the card runs them; the engine's 8-bit KV cache; the shortest context the workload allows; batch as close to 256 as fits; 90% of memory; no speculation, which costs throughput at that batch size) was no better than stock on the Ampere cards, because the fp8 cache costs throughput there (the A100: 674 against 724). Measuring beat guessing on every card; which search did the measuring mattered less.
- **Why the staged search lost on the 4090.** SGLang in fp8 led vLLM in fp8 by 14% after the batch stage, and the later stages tuned only engines within 10% of the leader, so vLLM's speculative methods were never tried; SGLang's backend offers none. The search now also tunes an engine further behind when a stage has something to try on it and nothing on the leader's engine. Recalibrated that way, the 4090 found vLLM with suffix decoding (909 tok/s in the search, 813 held out), but random search's pick still measured 29% more: the draft model with an int8 KV cache, a 16k prefill budget and a 4k context. The staged search measured the draft model (878 tok/s) and the int8 cache (670) one at a time, and the combination stage joins only changes that came within 5% of the leader on their own, so it never tried them together. One change at a time cannot see an interaction that neither change shows alone; random sampling can stumble on one.
- What the staged search still gives: the same answer on every run, each strategy tried at least once, and a profile that says what each change was worth. What it did not give, before speculation went first: more throughput than random sampling at the same cost.
- **An explore stage did not close the gap.** `--explore on` spends about 30% more trials, after the stages, on random configurations of the leading engine and precision. On the same 4090 its 9 draws (vLLM fp8, the best 869 tok/s against the leader's 921 in the search) found nothing better, and random search given the same 66 minutes still won by 28% on the held-out prompts (1045 against 815). Its first 12 draws, the same as in the earlier run, already held the draft-model combination; the stages had spent their trials on one change at a time. The option stays, off by default.
- **Speculation first closed the gap.** The search now tries speculative decoding before the prefill budget, the KV cache and the combinations, then tunes those on the engine's two best speculation settings, and skips an engine left more than 10% behind that has nothing more to offer. On the same 4090 it ran 24 trials in 43 minutes: SGLang stopped after two, suffix decoding (901 tok/s) and the draft model (879) led the speculation stage, and the draft branch found the draft model with the int8 cache and a 2k prefill budget, 994 tok/s re-measured. On the held-out prompts it ran 1041 tok/s (1044 / 1041 / 1041) against 1041 (1035 / 1043 / 1041) for random search's 66-minute pick, a tie inside run-to-run noise, and 30% ahead of the previous search's pick (802) and 133% ahead of stock SGLang. Re-measured with it, the A40 and A100 kept their ties and reached the same configurations the old order had picked, in fewer trials: on the A40 506 tok/s against random search's 505, after 20 trials in 37 minutes against 29 in 56; on the A100 1155 against 1160, 0.4% behind with random search's runs ahead in all three, after 20 trials in 28 minutes against 30 in 44. Both dropped SGLang after three trials, once vLLM with the draft model led it by 48% and 38%.

**Tail latency.** Each level rests on 32 requests. Across 161 measured levels in the Llama calibrations the p95 time to first token ran from 38 to 350 ms, except one draft-model combination on the A100 at 770 ms at 8 users, a clear miss that was scored at 4 users instead. No level had the 500 ms ceiling inside its p95's distribution-free interval, so the close-call rule never re-measured one. That interval is only as strong as 32 requests allow: the slowest of 32 samples sits above the true p95 with probability 1 − 0.95³² = 80.6%, so the screen runs at about 81% confidence, not 95%. A genuine one-sided 95% upper bound on a p95 needs 59 requests at a level, and a two-sided 95% interval needs 72; the rule is a screen for levels that cannot be called, not a certificate that a level meets its ceiling. The slowest requests of a level came in tight groups (the 770 ms level's interval was 769–770 ms), and for every pick in the comparisons the interval was at most 9 ms wide.

**Also learned on these cards:**

- SGLang 0.5.19 captures prefill CUDA graphs up to its prefill budget. With 8k and 16k budgets on the 24 GB card that capture ran out of GPU memory after the KV pool had left under 3 GB, and the retry with 88% reserved failed too, since the capture sits outside SGLang's memory fraction. The search skipped those trials; the planner does not model that memory.
- On the A40, vLLM 0.29's draft model on the fp8 KV cache (FlashInfer, the Ampere route) failed most requests with "CUDA error: an illegal memory access", where each worked alone. The search dropped those trials.
- The int8 KV cache (`int8_per_token_head`) ran on Hopper and Ada: on the H100 1679–1687 tok/s against 1734 for the fp8 cache, and it was part of random search's winning 4090 configuration.

## Qwen2.5-14B where memory binds

Random sampling matched the staged search on every 8B card, so the open question was whether it would keep pace in a space where good configurations are *rare* rather than one-in-four. A 14B in fp8 on a 24 GB RTX 4090 is that space: bf16 weights are 28 GB, so the planner rejects them outright, and **only 2 of 54 configurations per engine are feasible**. Qwen2.5-14B-Instruct, vLLM 0.29, calibrated on 300 Dolly-15k prompts and measured on 300 held out, 3 interleaved runs each ([results-14b](../benchmarks/strategies/results-14b)).

| row | tok/s | runs | TTFT p95 | J/tok |
|---|---|---|---|---|
| **rigtune** → `vllm/fp8/ctx4096/b16/gmu0.90/pb16384/kvfp8/sd=suffix:24` | **385** | 385 / 386 / 383 | 71 ms | 0.708 |
| random search, seed 0, the same 2489 s → `vllm/fp8/ctx4096/b16/gmu0.90/sd=suffix:24` | 369 | 368 / 369 / 369 | 74 ms | 0.788 |
| rule of thumb → `vllm/fp8/ctx4096/b16/gmu0.90/kvfp8` | 325 | 325 / 327 / 322 | 105 ms | 0.850 |
| stock vLLM (`bf16/ctx32768/b256`) | **fails to start** | | | |

- **The staged search won by 4.4%** here, its first outright win over random sampling at equal time: 28 trials in 2509 s against 44 of 104 configurations in 2489 s. It did not replicate once the space grew — see the run below. The ranges do not overlap (383–386 against 368–369), and the pick also used 10% less energy per token. Both searches found vLLM in fp8 with suffix decoding; only the staged one went on to add a 16k prefill budget and an fp8 KV cache, worth the difference.
- **There is no stock baseline on this card.** `vllm serve` with its defaults asks for 28 GB of weights and never starts, so the honest comparison is against the rule of thumb (+18.6%), not against a number stock could not produce.
- **SGLang cannot serve this model here at all**: CUDA out of memory at start-up at 93% and again at 88% of the GPU, with 7 MiB free of 23.5 GiB. On the 8B cards it was always a contender.
- **What the search measured.** Speculation first: suffix decoding 371 tok/s, GPU n-gram 329, none 327. Then, on the suffix branch, a 16k prefill budget (367) and the fp8 KV cache (381) — the int8-per-token-head cache lost at 375. The confirm stage re-measured the pick at 385 against 381 in the search.
- **Three caveats.** One rigtune trial (fp8 at 95% memory) failed on a Hugging Face download error caused by the pod's disk filling during a 28 GB fetch, not by the hardware; the search stepped down to 90% and carried on. Random search spent 62 s of its 2489 s (2.5%, 10 of 44 draws) on configurations carrying a draft model that could never launch, because Qwen2.5 changes vocabulary above 3B and the draft table offered one anyway — fixed since, and worth roughly one extra configuration it could have drawn. And this is one card with one seed: a first data point where the prediction held, not a law.

**The same card with the Hub's pre-quantized checkpoints in the space.** `--quant auto` excludes 4-bit AWQ, 4-bit GPTQ and int8 W8A8 because they can cost answer quality, so the table above is the best of a space that never contained this card's fastest configuration. Adding them (`--quant auto,awq,gptq,w8a8`) grows the space from 104 configurations to 788, and the result changes completely:

| row | tok/s | runs | TTFT p95 | J/tok |
|---|---|---|---|---|
| **rigtune** → `vllm/gptq/ctx8192/b16/gmu0.95/kvfp8/sd=suffix:24` | **1412** | 1415 / 1412 / 1403 | 93 ms | 0.261 |
| random search, seed 1, 2524 s → `vllm/gptq/ctx4096/b64/gmu0.80/pb8192/kvfp8/sd=suffix:24` | **1416** | 1416 / 1436 / 1412 | 83 ms | 0.260 |
| the fp8 pick above, re-measured on this pod | 365 | 365 / 363 / 369 | 85 ms | 0.751 |
| stock vLLM (`bf16/ctx32768/b256`) | fails to start | | | |

- **4-bit weights are worth 3.9× on this card**, at a third of the energy per token (0.261 against 0.751 J/tok). Smaller weights leave room for an 8k context where fp8 got 4k, and for speculation on top. Nobody running the default would find it: the winner is outside `--quant auto` by design.
- **The staged search's win did not replicate.** In the larger space random sampling matched it — 1416 against 1412, ranges overlapping (1412–1436 against 1403–1415) — and the comparison favoured rigtune, whose calibration took 3028 s against random search's 2524 s, because the budget was pinned to the earlier run's 2509 s rather than this one's. Random covered 3% of 788 configurations against 42% of 104 and still tied. One win in a small space, one tie in a large one.
- **What 4-bit costs in answers.** GSM8K, 200 problems, same card, greedy, compared problem by problem ([quality-14b-gsm8k.json](../benchmarks/strategies/quality-14b-gsm8k.json)): fp8 **95.0%** (190/200, CI 91.0–97.3) against GPTQ **93.0%** (186/200, CI 88.6–95.8), with 4 problems lost and 0 gained, nothing unparsed. About 2 points: every changed answer was a loss, which is a real direction, but at this sample size it is not significant (a sign test on 4 against 0 gives p ≈ 0.06) and the intervals overlap. It matches the 2–5 points measured for Qwen2.5-3B. So `--quant auto` keeps excluding these checkpoints, and 3.9× for perhaps 2 points stays a trade the operator makes knowingly.
- **The quality gate was inert for this run.** `--max-quality-loss 0.02` was passed and recorded in the profile, but the probe was never built — the guard tested prompts that a file workload only materialises later, per concurrency level — so no precision was ever compared and the 4-bit pick was gated by nothing. The bug was fixed afterwards; the GSM8K numbers above are the only quality evidence behind this pick.
- **Re-run with the fix, the gate measured this, and was then withdrawn.** Same card, same calibration, 48 prompts compared over their first 32 tokens, every precision answered twice: **fp8 differed from itself on 10%** of answer openings — identical weights, same prompts, greedy, because batched decoding is not bit-reproducible — while awq differed on 94%, gptq on 100% and w8a8 on 83%. No tolerance separates those from the floor, and GSM8K had just put gptq about 2 points behind fp8, so exact-match drift and answer quality disagree outright. The same run exposed a second bug: stage 1 refused all three cheaper precisions and the search still picked gptq, because dropping a precision from `kept` only stops it being tuned while the winner is the argmax over every successful trial. Both are fixed, and `--quality-probe` now records drift without refusing anything.

## Two NVLinked A100s with a 32B

Every earlier multi-GPU number came from two PCIe-linked A40s running a 3B, where tensor parallelism was *slower than a single card*. That left the obvious question unanswered: was that tensor parallelism failing, or PCIe failing? Qwen2.5-32B-Instruct in bf16 (~64 GB, so it fits one 80 GB card with room for a KV cache and all layouts are genuinely viable), two A100-SXM4-80GB with `NV12` between them, `--layout auto`, Dolly prompts ([results-multigpu](../benchmarks/strategies/results-multigpu)).

| layout | tok/s at 8 users |
|---|---|
| one A100, tuned (`bf16` + suffix decoding) | 172.6 |
| one A100, layout stage's own trial (`gmu0.90`) | 136.4 |
| **tensor parallel across both** (`tp2`, batch 16) | **295.8** |
| tensor parallel, batch 32 | 294.8 |

- **Tensor parallel won by 71%** over the best tuned single GPU — 1.71×, about 85% scaling across two cards — reversing the A40 result. The interconnect was the story there, not the layout.
- **Replicas was never measured, so this does not say tensor parallel is the best layout here.** A 20-minute budget stopped the base search after 6 trials (14 skipped) and the layout stage only reached its tensor-parallel trials. Replicas is exactly the layout that won on the A40 pair at 1.74×, so the comparison that matters on NVLink is still open. The profile's own note reads "tp=2 wins", which is true only of what it measured.
- **What the single GPU showed on the way.** Suffix decoding was the only real gain: 151.8 → 172.6 (+13.7%), where GPU n-gram lookup gave 153.2 (~1%) and no draft model exists for Qwen2.5 above 3B. An fp8 KV cache cost vLLM 4% (151.8 → 145.8), the third Ampere card where it does — yet it *helped* SGLang (149.2 → 161.6), an engine-specific reversal a single-engine tuner cannot see.

## Judged at the 95th percentile

Every comparison above judged the `balanced` ceiling on the median time to first token, which lets half the requests run past it. rigtune now judges it at the 95th percentile by default (`--ttft-percentile 50` restores the median). Every trial recorded both, so the same measurements can be re-scored without a GPU: `benchmarks/rescore_ttft.py` ranks each row under both rules, and its median columns reproduce the tables above. These numbers are **re-scored, not re-measured**, and rigtune's pick is still the one the median chose; a calibration judged at p95 could choose differently, which only a new run can show.

In 8 of 20 comparisons the load the median chose sent more than 1 request in 20 past the ceiling. Those rows, by the median → at p95:

| machine, model, engine | workload | ceiling | rigtune | vs stock bf16 | vs stock fp8 |
|---|---|---|---|---|---|
| A40, 3B, vLLM 0.11, 4-bit allowed | `high-concurrency` | 1000 ms | 1786 tok/s at 64 users → 1432 at 32 | +6% → +20% | +60% → +28% |
| A40, 7B, vLLM 0.11, 4-bit allowed | `chat` | 500 ms | 495 at 8 → 315 at 4 | +113% → +148% | +144% → +423% |
| A40, 3B, vLLM 0.11, `--phases auto` (served unified) | `rag` | 1500 ms | 106 at 8 → 46 at 1 | +1% → tie | +134% → +2% |
| two A40s, 3B, vLLM 0.11, two replicas | `high-concurrency` | 1000 ms | 3152 at 128 → 3049 at 64 | +84% → +143% | +134% → +164% |
| A40, 3B, llama.cpp only | `chat-system` | 500 ms | 455 at 4 → 368 at 1 | against stock llama.cpp: +190% → +135% | |
| L4, 7B, vLLM 0.11 | `chat` | 500 ms | 195 at 8 → 107 at 4 | stock misses the TPOT ceiling | tie → tie |
| L4, 7B, vLLM 0.11 | `sharegpt` | 1000 ms | 738 at 32 → 212 at 8 | +80% → +63% | +5% → tie |
| CPU, 0.5B, llama.cpp | `default` | 500 ms | 92 at 1 → misses (518 ms at p95) | against stock llama.cpp: +37% → stock meets it and the pick does not | |

The other 12 kept their load: every real-text pick on the A40 (`extract` three times, `sharegpt` on vLLM and on SGLang, `code-edit`), both Dolly runs, and `chat`, `chat-system`, `generation` and `rag-shared` on the A40 with vLLM 0.11. Some of their stock rows did not: stock fp8 on `chat` and `chat-system` fell back to fewer users, so rigtune's lead over it grew from +36% to +125% and from +34% to +121%.

What it shows: the median hid queueing. The picks that changed were the ones served at the highest load the median allowed, and judged by the tail they serve fewer users at once. Stock settings queue worse at the tail as often as not, so the lead over stock grew in some rows and shrank in others; where it was already small against the stronger stock row it stayed a tie or became one (`rag`, and the L4 on `chat` and `sharegpt`).

Measured since ([The p95 search on hardware](#the-p95-search-on-hardware-and-the-new-options)): the L4 on `sharegpt` came out as re-scored, 219 tok/s at 8 users and a tie with stock fp8, and on the Dolly prompts, which the re-score left unchanged, rigtune measured +22.8% over stock vLLM.

## Measuring the busiest level first

A trial measures each of its workload's concurrency levels in turn. Under `throughput` and `balanced` it scores at its fastest level that meets the limits, and throughput rises with load, so calibration now measures the busiest level first and stops at the first level that meets them. `benchmarks/early_stop_check.py` replays six recorded calibrations on an A40 that way, keeping for each trial only the levels a top-down run would have measured:

| calibration | trials | scores changed | same pick | measuring time skipped | of calibration time |
|---|---|---|---|---|---|
| `extract`, run 1 | 26 | 0 | yes | 18 of 32 min | 36% |
| `extract`, run 2 | 26 | 0 | yes | 17 of 32 min | 36% |
| `extract`, run 3 | 26 | 0 | yes | 17 of 32 min | 36% |
| Dolly prompts | 21 | 0 | yes | 15 of 26 min | 29% |
| Dolly prompts, `--budget 10m` | 6 | 0 | yes | 3 of 5 min | 34% |
| SGLang on `sharegpt` | 10 | 0 | yes | 10 of 13 min | 44% |
| Llama 3.1 8B on an RTX 4090, Dolly prompts, `--all-levels` | 12 | 0 | yes | 14 of 19 min | 45% |

No score and no pick changed, at the 95th percentile or at the median; the skipped levels took 35% of calibration time overall. The last row was recorded for this check on 15 September, with the current warm-up and every level of every trial measured (`--all-levels`), on a second model family and card: the same calibration took 22 minutes with the early stop and 31 without, for the same pick. Start-up and warm-up (33–76 s a trial) are untouched. Timed on GPUs since: 28 trials in 34 minutes and 35 in 46 on Dolly prompts on an A40, and 11 in 30 minutes on `sharegpt` on an L4, against 21 in 53 and 18 in 78 before. It can misjudge a trial whose throughput falls as load rises, as n-gram speculation's did; in these tables that happened only to configurations that lost either way. `latency` and `efficiency`, which can prefer a quieter level, and calibrations with a power stage, which compare energy per token over every level, still measure all of them.

What the replay could not show: in the old order the busiest level ran last, after quieter levels had warmed the engine; run first, it pays for kernels that compile on first use. In the recorded quiet-to-busy calibrations that cost fell on the first batched level instead. On Dolly prompts every draft-model trial had a p95 time to first token of 1.3–1.6 s at 4 users and 0.12–0.18 s at 8 users right after. On an A40 on 14 September, with the busiest level first, the draft model, GPU n-gram lookup and the int8 cache on Triton attention showed 0.6–1.2 s at 8 users, and vLLM 0.29 logged "Triton kernel JIT compilation during inference". Two such requests out of 32 set a p95, so under the p95 ceiling that spike alone kept speculation out of the Dolly pick. The warm-up now sends one short request per slot at the busiest level before any level is measured, instead of two requests to one slot; on the Dolly re-run it removed the spike for vLLM: the draft model's p95 at 8 users fell from 1.2 s to 0.19–0.21 s, and GPU n-gram lookup qualified at 8 users too. It has not been checked on SGLang or llama.cpp.

## When a calibration pays for itself

Calibration occupies the GPU without serving. Against the fastest stock setup that met the limits in the same comparison, the pick's extra throughput repays that time after `calibration seconds × stock tok/s ÷ (rigtune tok/s − stock tok/s)` of serving at the load the comparison scored. `benchmarks/break_even.py` computes it from the recorded comparisons. It prices throughput, for a server kept busy; at light traffic a pick's value is its latency instead, which this does not count.

| comparison | calibration | rigtune tok/s | fastest stock that met the limits | gain | break-even |
|---|---|---|---|---|---|
| A40, 7B, `chat` (4-bit allowed) | 26 min | 495 | stock vLLM 233 | +112% | 0.4 h |
| A40, 3B, `chat` (4-bit allowed) | 21 min | 783 | stock vLLM fp8 575 | +36% | 1.0 h |
| A40, 3B, `extract` | 46 min | 731 | stock vLLM 439 | +67% | 1.2 h |
| A40, 3B, `generation` (4-bit allowed) | 63 min | 1157 | stock vLLM fp8 837 | +38% | 2.7 h |
| A40, 3B, your own prompts at p95 | 46 min | 619 | stock vLLM 504 | +23% | 3.4 h |
| A40, 3B, SGLang on `sharegpt` | 22 min | 1952 | stock SGLang 1799 | +9% | 4.3 h |
| A40, 3B, `sharegpt` | 44 min | 1891 | stock vLLM 1714 | +10% | 7.1 h |
| A40, 3B, `high-concurrency` (4-bit allowed) | 32 min | 1786 | stock vLLM 1686 | +6% | 9.1 h |
| A40, 3B, `code-edit` | 39 min | 483 | stock vLLM 459 | +5%, single run | 13 h |
| L4, 7B, `sharegpt` at p95 | 30 min | 219 | stock vLLM fp8 212 | tie | never |
| A40, 3B, `rag` | 58 min | 106 | stock vLLM 105 | tie | never |
| L4, 7B, `chat` | 45 min | 195 | stock vLLM fp8 195 | tie | never |
| A40, 3B, your own prompts, `--budget 10m` (old warm-up) | 9 min | 499 | stock vLLM 509 | −2% | never |

- Where the pick beat the fastest stock setup by 20% or more, the calibration paid for itself within 0.4–3.4 hours of busy serving; at 5–10% it took 4–13 hours; a tie never pays it back (the script's arithmetic gives 16 to 1,079 hours for these, which is noise divided by noise).
- The rows marked "4-bit allowed" were picked when `--quant auto` still included 4-bit checkpoints (`--quant auto,awq,gptq` today), which cost the 3B model 4–5 GSM8K points.
- A calibration that finds nothing still costs its half hour. `--budget` caps that cost, at the price of the trials it skips.

**Llama 3.1 8B**, and Qwen2.5-3B recalibrated with suffix decoding available ([above](#llama-31-8b-on-four-gpus)), calibrated on Dolly prompts and measured on prompts calibration never saw:

| comparison | calibration | rigtune tok/s | fastest stock that met the limits | gain | break-even |
|---|---|---|---|---|---|
| RTX 4090, held-out Dolly | 22 min | 765 | stock SGLang 448 | +71% | 0.5 h |
| RTX 4090, OpenAssistant | 22 min | 775 | stock SGLang 460 | +68% | 0.5 h |
| RTX 4090, held-out Dolly, after the contender fix | 39 min | 807 | stock SGLang 459 | +76% | 0.9 h |
| A40, held-out Dolly | 56 min | 505 | stock vLLM 262 | +93% | 1.0 h |
| A40, OpenAssistant | 56 min | 440 | stock SGLang 264 | +67% | 1.4 h |
| A100, held-out Dolly | 44 min | 1153 | stock vLLM 724 | +59% | 1.2 h |
| A100, OpenAssistant | 44 min | 1054 | stock vLLM 717 | +47% | 1.5 h |
| H100 NVL, held-out Dolly | 37 min | 2164 | stock vLLM fp8 1743 | +24% | 2.6 h |
| H100 NVL, OpenAssistant | 37 min | 1902 | stock vLLM fp8 1755 | +8% | 7.4 h |
| A40, Qwen2.5-3B, held-out Dolly (suffix decoding) | 39 min | 994 | stock SGLang 472 | +110% | 0.6 h |

## Memory planner accuracy

Each trial compares the planner's memory estimate with actual allocations reported by NVML and the backend's startup log. Run `rigtune memory-report` to see the comparison, or add `--apply` to fit the planner's constants to your machine.

Measured on the A40 runs above, 146 trials with a memory reading across both pods:

| backend | scored on | trials | mean abs error | bias | worst under-prediction | worst over-prediction |
|---|---|---|---|---|---|---|
| vLLM | weights + workspace | 101 | **16.6%** | +10.9% | −26.5% | +104.8% |
| llama.cpp (CUDA) | peak device memory | 45 | **14.1%** | +13.3% | −18.7% | +23.1% |

The planner under-predicted vLLM's non-KV memory by up to 26.5%: the workspace fitted from these trials is 2.4 GB against its 1.5 GB constant. `rigtune memory-report --apply` therefore raises the safety margin from 5% to 15%.

What the planner is really judged on is whether a configuration it admits then runs out of memory, and here it did three times. vLLM at batch 512 with the fp8 KV cache failed twice, because its sampler warm-up needs memory the planner does not model. Both failures were on vLLM 0.11; on vLLM 0.29 the same shape started on every real-text workload, so calibration now retries an out-of-memory start-up with less memory reserved rather than assuming a buffer size. A two-GPU tensor-parallel engine at 95% memory utilisation failed on NCCL's buffers; tensor-parallel shapes are now capped at 90%. The report counted none of these, because it read only the last lines of the engine log. Start-up failures now carry the engine's out-of-memory message, so the next run counts them.

The two backends are scored on different quantities on purpose. vLLM and SGLang size their KV pool to fill `gpu_memory_utilization × VRAM`, so their peak memory is a policy choice, not a requirement; scoring against it compares two different things. On the A40 vLLM's KV pool was **4.0× larger** than the planner budgeted, which is why the conservative `PAGED_KV_FRACTION` did not reject workable configurations. llama.cpp allocates exactly what it is asked for, so it is scored on peak memory; its error is mostly over-prediction, from a hand-set 768 MB workspace constant against the 349 MB `rigtune memory-report --apply` fitted from the A40 trials.

## Performance predictor

The predictor uses a roofline model with three parameters per backend: bandwidth efficiency α, compute efficiency β and a per-step overhead. `rigtune fit` learns them from one machine's own trials and checks itself by leaving one trial out at a time. On the A40 runs:

| machine | backend | trials | throughput error, fitted | throughput error, defaults | rank correlation (Spearman ρ) |
|---|---|---|---|---|---|
| one A40 | llama.cpp (CUDA) | 117 | **22.9%** | 36.3% | **0.89** |
| one A40 | vLLM | 219 | 28.5% | **22.8%** | **0.88** |
| two A40s | vLLM | 168 | 35.9% | **11.5%** | **0.94** |

Fitting helped llama.cpp and hurt vLLM. vLLM's trials mix 3B and 7B models, 4-bit weights, prefix-cached prompts and prefill-bound workloads, which three parameters cannot all follow, and the fit chases time-to-first-token errors of 65–121% at the expense of throughput. `rigtune fit --apply` therefore keeps a backend's defaults whenever they predict better than the fit. The search needs the ranking more than the exact throughput, and a rank correlation of 0.88–0.94 is what lets it skip quantizations that cannot win. Time to first token is not predicted usefully: scheduling, queueing and prefix caching dominate it, and the model represents none of them.

## Energy at an arrival rate, re-scored under assumptions

**Computed, not measured, and it shows very little.** No calibration has recorded the card's idle draw or its wind-down, so `benchmarks/rescore_rate.py` re-scores the two recorded calibrations whose trials measured every concurrency level, with both assumed (60 W idle and a 30 J wind-down over 1 s for every configuration, its defaults). Every configuration is counted in one request size, the median answer length at 1 user across the calibration's trials.

| source profile | req/s | J/request pick | its J/request: idle + serving + wind-down | in flight; latency judged at | J/token pick at that rate |
|---|---|---|---|---|---|
| `benchmarks/strategies/results-llama/profiles/4090/balanced-file-dolly-d03d5896-levels-all-ttft-p95.json` (RTX 4090, Llama 3.1 8B, Dolly, current warm-up, every level; 512-token requests) | 0.05 | the J/token pick, SGLang fp8 | 2125 = 1200 + 903 + 23 | 0.25; 1/4 users | same |
| | 0.3 | SGLang fp8 with the fp8 KV cache | 717 = 200 + 511 + 6 | 1.54; 4/8 users | SGLang fp8, 735 (+2.5%) |
| | 1.0 | none eligible | — | 5.50; would need 11 users, the busiest measured is 8 | none eligible |
| `benchmarks/strategies/results-dolly/profiles/balanced-file-dolly-d03d5896.json` (A40, Qwen2.5-3B, Dolly, **quiet-to-busy order, before the warm-up fix**; 194-token requests) | 0.05 | vLLM bf16, batch 64 | 1672 = 1200 + 446 + 26 | 0.13; 1/4 users | b256, fp8 cache, draft model: 1556 but **infeasible**, p95 at 4 users |
| | 0.3 | same | 545 = 200 + 333 + 12 | 0.75; 1/4 users | 459, **infeasible**, same reason |
| | 1.0 | same | 239 = 60 + 178 + 1 | 2.88; 4/8 users | 191, **infeasible**, same reason |

The card's mean power is averaged over the Poisson count of requests in flight, with the empty server at idle power ([derivation](writeup.md#4-measurement-and-the-energy-objective)). What this does and does not show:

- **The A40 rows show nothing about energy.** At every rate the J/token pick costs *less* energy than the J/request pick and loses only on latency at 4 users. That calibration measured its levels quiet to busy, before the warm-up was fixed, and in it every draft-model trial had a p95 time to first token of 1.3–1.6 s at 4 users from kernels compiling on first use ([Measuring the busiest level first](#measuring-the-busiest-level-first)); the rate-aware latency check looks at 4 users even at 0.05 req/s, because about 1 arrival in 8 meets another request there, and it catches that artefact. These rows are kept, marked, so the artefact is not mistaken for a result.
- **On the 4090 one pick moves, by 2.5%,** from SGLang fp8 to the same with the fp8 KV cache at 0.3 req/s (its answers run 484 tokens at 1 user against 512, within the 25% the note calls output-changing). The three configurations this calibration measured twice (search and confirm runs) differ by 0.3–1.1% at each rate, so the move is outside that same-launch spread but well inside the up to 9.3% that picks have moved between calibrations; a single re-measurement could reverse it. It is the same pick at 0, 30, 60 and 100 W of assumed idle, by 2.2–2.7%.
- **The assumed idle changes the totals, not the picks.** At 0.3 req/s the 4090's J/request goes from 674 J at 0 W to 745 J at 100 W, because 1.54 requests in flight on average leaves the card empty 21% of the time; at 1.0 req/s it barely moves (254 to 255 J: empty 0.4% of the time). No pick in the table changes with the assumed idle, because every configuration of one engine is assumed to idle alike; idle could move a pick only if engines idle differently, which is what the GPU session measures.
- **How busy a rate can be judged.** Latency is judged no further than the busiest level measured, 8 users on both presets: the 4090's configurations can be judged up to 0.44–0.78 req/s (0.78 for the J/token pick), the A40's up to 0.23–1.51 req/s (1.46 for the J/token pick). At 1.0 req/s no 4090 configuration is eligible: 5.5 requests in flight on average means 95% of arrivals are served with up to 11. Judging latency at a level never measured would be extrapolating, so the profile says so instead.
- **Nothing here shows that the rate-aware pick saves energy.** That takes measuring both picks open-loop at the rate on one card, which is the GPU session in [Not yet measured](#not-yet-measured).

`PYTHONUTF8=1 python benchmarks/rescore_rate.py <profile.json> --idle-w 80 --hold-j 60` re-scores under other assumptions.

## 2026 models on current engines

Four head-to-head comparisons ran in November 2026: on a rented A40 48 GB (16–18 November) and an A100 SXM4 80 GB (18 November), with vLLM 0.33.0 and SGLang 0.5.23 in separate environments, and on a Modal H200 (20–21 November), vLLM 0.33.0 only, described [below the table](#qwen35-35b-a3b-on-an-h200). Their verdicts and scored results are in [benchmarks/sessions/2026-11/](../benchmarks/sessions/2026-11/); the plans that ran them come from `benchmarks/next_session_plan.py`.

**Method.**
- rigtune calibrated with `--speculative all --drafts verified --budget 60m`, objective `balanced` (p95 TTFT at most 500 ms, TPOT at most 50 ms), on 300 Dolly prompts.
- `rigtune compare --repeats 3 --expert --bare-stock --verdict` then measured every row three times, interleaved, on 300 other Dolly prompts that calibration never saw.
- Every competitor tool ran on the same card, held to the same hour and the same latency limits, and its pick was re-measured on those prompts:
  - vLLM's `auto_tune`, patched to judge p95 TTFT;
  - BentoML's llm-optimizer, on each engine;
  - NVIDIA's AIConfigurator, on each engine.
- The expert rows are each engine's stock setting plus one flag from that engine's own documentation, quoted in the verdict.

| tok/s at 8 users, held-out prompts | Qwen3.5-9B, A40 | Qwen3.5-9B, A100 SXM | Gemma 4 12B, A40 |
|---|---|---|---|
| **rigtune's pick** | **477.5–479.2**: vLLM bf16, the checkpoint's own MTP head at 3 tokens | **1067.3–1070.7**: the same, batch 64 | **995.9–1143.2**: vLLM bf16, suffix decoding at 24 tokens, batch 16 |
| stock vLLM / stock SGLang | 251.7 / 260.7 | 564.6 / 580.4 | 175.0 / 172.1 |
| vLLM `auto_tune` | 251.2 | 565.3 | 175.0 |
| llm-optimizer, vLLM / SGLang | 261.5 / 260.6 | 567.8 / 581.1 (vLLM's search cut off at the hour after 22 of 27 runs) | 175.1 / 172.2 |
| AIConfigurator | not applicable: no A40 data | not applicable: no data for Qwen3.5's hybrid layers | not applicable: no A40 data |
| best expert row | 259.8 (vLLM fp8 KV cache) | 580.5 (SGLang fp8 KV cache) | 666.6 (vLLM n-gram) |
| rigtune's lowest gain, worst paired round | +82.8% | +82.4% | +49.4% (over the n-gram row) |
| answers, all 1,319 GSM8K items, against stock vLLM | 19 lost, 16 gained; bound −1.16 | 11 lost, 9 gained; bound −0.9 | 9 lost, 7 gained; bound −0.83 |

Every rigtune run was above every run of every other row. The answer bound is the 95% lower bound of the paired difference in points, and −3 is allowed. All three picks certify, and stock vLLM differed from itself between two passes on 24, 15 and 15 items respectively.

**How the answers were graded.** On the A100 the comparison graded every row itself: its verdict is a win on all 11 rows that ran. On the A40 the comparison's own check failed both picks, and both verdict files say "no row counts":

- **Qwen3.5-9B.** Its template thinks by default, so every answer ran out of 512 tokens mid-thought.
- **Gemma 4 12B.** 300 items gave 4 lost and 0 gained, a bound of −3.4, which 300 items cannot tell from noise.

The A40 bounds above therefore come from scripts run afterwards, in `benchmarks/sessions/2026-11/*/answer-check/`. The Qwen script graded with thinking off; the Gemma script graded all 1,319 items the same way the comparison does. Both fixes are now in rigtune:

- A template with a thinking switch is graded with it off.
- The session grades every item.
- Answers get 1,024 tokens.

On the A100, 19–27 of each row's 1,319 answers still stopped at that limit and were graded wrong. That is the same for every row, so it does not favour rigtune.

### Qwen3.5-35B-A3B on an H200

A mixture-of-experts model (35B parameters, about 3B used a token) on a Hopper card, run with [modal_calibrate.py](../benchmarks/modal_calibrate.py) on vLLM 0.33.0's own image, so without SGLang or the competitor tools. Same method and prompts as above; answers graded by the comparison on 300 GSM8K items. Raw files and the command: [h200-qwen3.5-35b-a3b](../benchmarks/sessions/2026-11/h200-qwen3.5-35b-a3b/).

| tok/s at 8 users, held-out prompts | median (runs) | rigtune's gain, worst paired round |
|---|---|---|
| **rigtune's pick**: fp8 weights, fp8 KV cache, the MTP head at 3 tokens, batch 64 | **2058.5** (2018.1–2075.5) | |
| stock vLLM (bf16) / bare stock | 912.0 / 922.7 | +121.3% / +118.7% |
| stock vLLM with `--quantization fp8` | 1232.7 | +65.2% |
| best expert row (vLLM fp8 KV cache) | 933.5 | +116.0% |
| expert n-gram row | 720.1 | +177.3% |

Answers: 290 of 300 right, as stock vLLM; 3 lost, 3 gained; bound −2.0. The verdict is a win on all 6 rows that ran; the 4 SGLang expert rows are not applicable. Unlike the Ampere picks, this one takes fp8 weights and an fp8 KV cache together with MTP.

**What these results do not show.**
- **Much of the gain on Qwen comes from one setting an engineer could switch on by hand: the checkpoint's own MTP head.** None of the expert rows uses it. In the A100 calibration, SGLang with the head at 3 tokens reached 937–948 tok/s and vLLM at 1 token 877, against 1022.6 for the pick. An expert row with the MTP head is not built yet, so the margin over a well-read expert on this model is unmeasured and probably far smaller than the table's.
- **Only 1 to 8 users.** At 8 users the competitor tools' settings (batch caps, batched-token budgets, context length) cannot act, so their rows measure like stock; each verdict says so per row. 32–64 users need a load client with more than one process, which is not built ([Limits](#limits)).
- **Suffix decoding and its prompts.** Gemma's gain comes from suffix decoding on Dolly prompts, which copy from their context. Suffix decoding's gain varies between rounds (about 15% here; under 2% for the other rows), and it would be smaller on open-ended chat.
- **Coverage.** Three models on three cards, GSM8K as the only answer check. The one MoE model and the one Hopper card (the H200) were measured with vLLM only, against stock and expert rows, not the competitor tools.
- **Not applicable on these cards:**
  - SGLang with `--enable-torch-compile`: for Qwen, out of memory at start-up on both cards; for Gemma on the A40, it started but ran 7.8 tok/s at 1 user and never met the limits.
  - vLLM with an fp8 KV cache, for Gemma: did not start.
- **Not measured:** calibration's own accuracy gate (`--eval-set`).

### Gemma 4 26B-A4B FP8 on an RTX PRO 6000 Blackwell (`rigtune recipes run`)

Measured on 16 December 2026 on one RTX PRO 6000 Blackwell Server Edition on Modal with vLLM 0.33.0 and `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`rigtune recipes run`, branch `p5-cache` at `603d379`, its first GPU run). Raw files, commands and prompt script: [g4-26b-fp8-rtxpro6000](../benchmarks/sessions/2026-12/g4-26b-fp8-rtxpro6000/).

**Method.** 510 real US government reports (`ccdv/govreport-summarization`, test split), each cut to about 8,000 tokens and asked for a summary. 64 users, 170 requests per round, three rounds per setup, one server launch per recipe (`reports/recipes.json`). Answers graded against stock on 300 GSM8K items. Total GPU time: 1,469 s (~$1.40).

| setup | tok/s (3 rounds) | against stock | first token p50 / p95 | GSM8K (300 items, −3 bound) |
|---|---|---|---|---|
| `vllm serve MODEL` | 960, 968, 971 | | 1.0 / 14.1 s | 292/300 (reference) |
| fp8 KV cache (`--max-model-len 32768 --max-num-seqs 256 --gpu-memory-utilization 0.95 --kv-cache-dtype fp8`) | **1,274, 1,286, 1,294** | **+33%** | 0.8 / 10.6 s | 291/300 (−0.3 points, bound −2.1) |
| fp8 KV cache + GPU n-gram drafting (`ngram_gpu`, 4 tokens, lookup 2–4) | 1,626, 1,662, 1,649 | +70% | 0.8 / 10.8 s | 289/300 (−1.0 points, bound −3.1 — over limit) |

- **The fp8-KV recipe (`--kv-cache-dtype fp8` with `--max-model-len 32768 --max-num-seqs 256 --gpu-memory-utilization 0.95`) is the clean gain:** no request failed, GSM8K stayed within the 3-point bound, and the KV pool was never full (46% peak on stock). Because the recipe sets all four flags together, this run measures the combined recipe rather than isolating `--kv-cache-dtype fp8` alone.
- **Drafting depends on prompt overlap and missed the answer bound:** summaries copy text from the report, and 300 GSM8K items put the lower bound at −3.1 points (over the −3 limit).
- **Limits:** GSM8K prompts are short and do not prove long-document summaries are unchanged. This run predates the repetition-loop warning (`864811d`) and did not run `--improve`, so neither the loop warning nor `--improve` has run on a GPU.
- **Unquoted preliminary run (`synthetic/`):** an earlier `rigtune compare --workload long-concurrent` run on the same card used the preset's random-word prompts, causing 248/248 tuned answers and 250/254 stock answers to loop; its throughput is excluded here and must not be quoted.

## Against stock engines and vLLM's auto_tune (14 November 2026, raw files lost)

On 14 November 2026 one rented A40 (46 GB; vLLM 0.29.0 with torch 2.13.0 and transformers 5.23.0, SGLang 0.5.19 in its own environment, rigtune at 8503f2a) put rigtune's pick for Qwen2.5-7B-Instruct against stock vLLM, stock SGLang and the pick of vLLM's own tuner, `benchmarks/auto_tune/auto_tune.sh`. **The pod deleted itself three hours after the run, before its files were copied back: the results JSON, profiles and engine logs are lost.** The figures below were read from the pod over SSH during the run and copied from the session transcript; they cannot be re-checked.

The question and the pass rule were set in the session's runbook before the run (the runbook is not in the repository): on held-out prompts, rigtune's pick beats (a) stock vLLM and (b) stock SGLang by at least 20% and (c) auto_tune's pick by at least 10%, every row scored as `rigtune compare` scores it (its busiest level of 1, 4 and 8 users that keeps p95 TTFT at most 500 ms and TPOT at most 50 ms), with the ranges of 3 interleaved repeats apart; a baseline that cannot start is not applicable, never a pass. rigtune calibrated on 300 Dolly prompts (`file-dolly-d03d5896`, 23 trials in 2438 s) and every row was measured on 300 others (`file-dolly-heldout-fc5b6407`). auto_tune ran with its default grid of 2 × 4 combinations (`max-num-seqs` 128 and 256 by `max-num-batched-tokens` 512 to 4096), `MAX_MODEL_LEN=4096`, `INPUT_LEN=63` and `OUTPUT_LEN=395`, and its latency limit patched to judge the p95 time to first token at 500 ms, rigtune's own limit, instead of the P99 end-to-end latency, so that both tools were held to one metric; it finished in 2035 s. The session's script set the two lengths from the calibration (the mean prompt and answer it served, or the prompts' token counts and 256 answer tokens when the profile had none); which of the two it used was not recorded.

| Row (tok/s at 8 users) | Repeat 1 | Repeat 2 | Repeat 3 | Median | Verdict |
|---|---|---|---|---|---|
| rigtune, `vllm/bf16/ctx16384/b64/gmu0.95/kvfp8_e5m2/sd=ngram_gpu:4` | 493.0 | 482.3 | 591.4 | 493.0 | |
| (a) stock vLLM | 246.0 | 239.0 | 249.7 | 246.0 | pass, +100.4%, ranges apart |
| (b) stock SGLang | 241.0 | 239.8 | 247.3 | 241.0 | pass, +104.6%, ranges apart |
| (c) auto_tune's pick, `vllm/bf16/ctx4096/b256/gmu0.98/pb4096/pc` | 235.3 | 235.4 | 242.4 | 235.4 | pass, +109.5% as recorded, ranges apart |

TTFT p95 per repeat, in the same order: rigtune 113, 123, 147 ms; stock vLLM 128, 124, 128; stock SGLang 122, 126, 118; auto_tune's pick 132, 120, 121. The verdict was produced on the pod by a script that was never in the repository. `rigtune verdict` now applies that rule and more (a worst paired round that must clear the bar too, at least 3 runs on each side, and answers checked and unchanged before anything is called a win). On these per-repeat figures, reconstructed as `tests/fixtures/compare-2026-11-14-qwen2.5-7b-a40.json` where a test checks it, every speed criterion passes against all three rows, with the same medians and ranges and worst paired rounds of +100.4%, +101.1% and +104.9%, and the verdict is **ahead on speed, answers unchecked**, not a win: nothing about the answers was recorded. From figures rounded to 0.1 tok/s it computes +109.4% for (c), where the pod, working from the unrounded runs, printed +109.5%. The transcript does not say whether each run met the limits, only the median one, so the verdict counts all three and says so.

**The answers were never checked, and the pick's speed-up is unexplained.** In the calibration the pick's two settings were super-additive: against baselines of about 234-243 tok/s, n-gram speculation alone measured 277.8 and the fp8 KV cache alone 246.3, yet the two together 571.2 (574.7 when re-measured). Nothing measured explains that. One candidate is answers that grew long and repetitive, which n-gram lookup accepts easily: on an A40 calibration on Dolly prompts an fp8 KV cache answered the same prompts in 393 tokens where the configuration without it answered in 173 ([usage](usage.md#energy-at-your-arrival-rate)). Neither the answers' length nor their accuracy was recorded on 14 November, so this result is a speed comparison only and does not show the pick served answers as good as stock's.

What it does not show, besides: one model, one card and one workload at 1 to 8 users; auto_tune varies two batching settings only, a batch cap and a batched-token budget, which can hardly act at 8 users with short prompts (`rigtune verdict` now names such settings, and `compare --levels` measures at more users), and searched with random weights, random fixed-length prompts and open-loop load up to 256 sequences, so it tuned for a different load than the one it was scored on (its pick was re-measured with the real weights). The Qwen3.5-9B head-to-head ran but its verdict was never read and is lost with the files; Gemma 4 12B did not start on either engine ([Limits](#limits)). Both were run again, on current engines and with their files kept, in the [2026 sessions](#2026-models-on-current-engines).

### Reproducing a comparison

Everything that run used now lives in the repository. On a GPU machine with vLLM (and SGLang, through `SGLANG_PYTHON`) installed:

1. Calibrate on one prompt file: `rigtune recalibrate MODEL --workload chat --workload-file dolly.jsonl` (`benchmarks/make_dolly_prompts.py` writes it, and `--offset 300` the held-out set). `rigtune profiles` lists the profile JSON.
2. Match auto_tune's fixed lengths to what the calibration served: `python benchmarks/vllm_auto_tune.py lengths --profile PROFILE.json`.
3. Run auto_tune from a checkout of the installed release, in a directory named `vllm` (a sparse checkout is enough: `git clone --depth 1 --branch v0.29.0 --filter=blob:none --sparse https://github.com/vllm-project/vllm.git ~/src/vllm && git -C ~/src/vllm sparse-checkout set benchmarks/auto_tune`), then `python benchmarks/vllm_auto_tune.py run --vllm-src ~/src/vllm --model MODEL --rule ttft95 --limit-ms 500 --input-len N --output-len M --out at`. `--rule e2el99` keeps auto_tune's own P99 end-to-end limit instead. The patched copy and its diff (`at/auto_tune.diff`), its output and result folder, and `at/rows.json` are written to `at/`. It searches with random weights and open-loop load; `compare` re-measures its pick with the real weights. The command exits with auto_tune's own status, and the row's source says when that was not 0. auto_tune runs `pkill -if "vllm serve"`, so nothing else on the machine should have that in its command line while it runs.
4. Measure every row on the held-out prompts and score it: `rigtune compare MODEL --workload chat --workload-file dolly.jsonl --eval-workload-file dolly-heldout.jsonl --repeats 3 --expert --bare-stock --rows at/rows.json --verdict --check-answers gsm8k --out results`. It reuses the cached profile, keeps a record of every run with its answers' lengths, finish reasons and repetition, grades every row's answers on all 1,319 GSM8K problems by default (`--check-items 300` caps it to 300) against its engine's stock row (a row that loses more than 3 points cannot win), appends each to `results/<name>.runs.jsonl` the moment it is measured, and writes the verdict (win, tie or loss against every row; [details](usage.md#cli)) beside the results as `<name>.verdict.md` and `.verdict.json`, under a new name if an earlier run's files are there. If the comparison stops early, `rigtune verdict results/<name>.runs.jsonl` reads every run that finished and calls the result incomplete. Syncing to disk does not survive losing the machine: copy the `results/` folder off a rented one as each comparison ends. `rigtune verdict results/<name>.json --stock-gain 20 --tuner-gain 10 --expert-gain 10` scores the same file again at other thresholds.
5. On an Ampere card, check once by hand what the expert rows assume there and rigtune has never run: that SGLang starts with `--kv-cache-dtype fp8_e4m3` and serves a few requests (`$SGLANG_PYTHON -m sglang.launch_server --model-path MODEL --kv-cache-dtype fp8_e4m3`, then `curl` its `/v1/chat/completions`), and that vLLM does with `--kv-cache-dtype fp8_e5m2 --attention-backend FLASHINFER`. If SGLang's does not start, `compare` measures `sglang-expert-kv-fp8-e4m3` with `fp8_e5m2` and its notes say so; if it starts but its requests fail, the row is not applicable and no fallback is tried. Record which happened.

## Limits

- Given the same time, random sampling of the same settings matched the staged search on an A40 (two seeds) and an A100 and beat it by 29% on an RTX 4090, and by 28% again once an explore stage of random draws around the leader was added. Trying speculative decoding first fixed that card: the reordered search matched random search's best there in 43 minutes against 66 ([details](#llama-31-8b-on-four-gpus)). On the A40 and A100 it held the existing ties (506 against 505, 1155 against 1160) and cut the calibration by a third. Where memory binds the record is mixed: on a 14B in fp8 on a 24 GB card, with 2 of 54 configurations feasible, the staged search measured 385 tok/s against random sampling's 369 at equal time, but on the same card in the 788-configuration space that includes 4-bit checkpoints the two tied (1412 against 1416, with random search given less time) ([details](#qwen25-14b-where-memory-binds)). What pays is the set of settings tried and how each is measured: a fixed rule of thumb (fp8 weights and KV cache, a short context, batch 256), what an informed user might set without measuring, lost to the pick by 15–97% on the same three cards and did no better than stock settings on the two Ampere ones. Against someone who already knows the winning flags for this card and this traffic rigtune ties by construction; knowing them takes measuring.
- Never run on real hardware: vLLM-CPU, pre-Turing GPUs, `--power`, which has only run against a simulated NVML, the labelled accuracy gate (`--eval-set`), which has only run against scripted grades and a fake chat server, and KV-cache tiers (`--kv-tier auto`: vLLM's CPU tier, SGLang's hierarchical cache with its capped file tier, and either one on every engine of `--layout replicas`), which have run against fakes only. (Of what `--speculative all` adds, Qwen3.5's MTP head, SGLang n-gram/MTP, and Hub-found EAGLE3, DFlash and DSpark drafters have all run on real GPUs in the November–December 2026 sessions.) Session replay, explicit-request (agent) replay and the agent trace generator have only run against fake chat servers. Nor has `--arrival-rate`, or the idle tail and NVML energy-counter reading behind it: they are tested against simulated telemetry only, and every joules-per-token figure on this page is closed-loop, a server that never idles. The room SGLang's second model is given outside its reservation is an assumption: whether SGLang 0.5.19 already subtracts the draft's weights when it sizes its KV pool was not verified.
- The search changes one setting at a time and combines only changes that paid on their own, so it can miss interactions. Trying speculation first catches the kind found so far, settings that pay only with a given speculation method (the 4090's draft model with an int8 cache); others would still be missed. At 8 users a p95 rests on 32 requests, so its second-slowest can decide; a level too close to its ceiling to call is measured again with as many requests, which no Llama calibration needed. The budget's new order has not been measured with the current warm-up.
- Until 14 November 2026 one load-generator process used httpx's default pool of 100 connections and started each request's clock before it had one, so at 128 users (the busiest level of `high-concurrency`) up to 28 requests counted their wait for a connection as time to first token. The single-GPU `high-concurrency` results on this page were measured that way, so their 128-user level may have looked slower than the engine was; they have not been re-measured. Above 100 users each user now has its own connection, and 100 or fewer are driven exactly as before. Multi-GPU layouts drive each level from two processes per GPU, none of them above 100 users, and were not affected.
- The client has been checked on the development laptop only, and it fails there. `rigtune selfcheck` (fake engine: 20 ms to the first token, then a token every 10 ms, 128 tokens; two requests per user) on an Intel Core i5-9300HF (4 cores, 8 threads), Windows 11, Python 3.13, httpx 0.28.1, two runs on 14 November 2026: at 1 user the client's p95 time to first token was under 2 ms above the engine's and its throughput 0.95–0.97 of the engine's; at 32 users 62–284 ms above and 0.81–0.87; at 64, 123–143 ms and 0.84–0.87; at 128, 5.1–5.2 s and 0.93–0.95, with the event loop up to 6.3 s late. Profiled at 128 users, about 40% of the client's time went to httpcore matching queued requests to pooled connections, work that grows with users times connections. Windows sleeps in steps of about 15 ms, so the fake engine itself sent its first token 3–9 ms late there. None of this has been measured on a Linux GPU host, where calibrations run; until it has, read any time to first token measured at 32 or more users as an upper bound.
- Calibration evaluates answer quality only under `--eval-set`, which is off by default and unmeasured. The comparison's answer check (`compare --check-answers`) has run on hardware once, on the A100 in November 2026. Every other quality result here comes from a separate script, run by hand, and all of them use one task, GSM8K. Since 14 November 2026 the configuration served is gated as well, its KV-cache quantization and speculative decoding included, falling back to a certified configuration or failing; that has run against fake engines only. Gated runs before then gated the weight precision alone.
- Measured on four model families (Qwen2.5, Llama 3.1 8B, Qwen3.5 — including the Qwen3.5-35B-A3B MoE model on an H200 — and Gemma 4, plus Qwen3-8B for Hub drafter search) on the machines [listed above](#hardware-and-engines-measured), for speed; answer quality on Qwen2.5, Qwen3.5-9B, Qwen3.5-35B-A3B and Gemma 4 12B.
- Goals stated with `--optimise` and `--limit` ([usage](usage.md#stating-your-own-goal)) and the trade-off table have been exercised only on fake runners and recorded calibration tables. That the four presets rank, stop early and key their profiles exactly as before is shown on every recorded table and on seeded synthetic trials; nothing about a custom goal's picks is measured. The table is a reading of recorded trials, so each "without this limit" figure is a floor, not a prediction of what a search without the limit would find. `cost_per_mtok` counts output tokens only.
- The text-only retry for a multimodal model whose vLLM multimodal profiling fails at start-up (`--language-model-only`, [usage](usage.md#search-options)) has been exercised by tests only. It is a safety net for an engine and transformers pair that mismatch. Observed on an A40 pod on 14 November 2026 (UTC), with these exact versions: vLLM 0.29.0 with transformers 5.23.0 fails `google/gemma-4-12B-it`'s multimodal profiling at start-up (`ValueError: Found 2048 <|video|> tokens in the text but no videos were passed.`, raised by transformers' own processor check, then `ValueError: Failed to apply Gemma4UnifiedProcessor on data=...`). vLLM 0.29.0 declares only `transformers>=5.10.4`, so the pod resolved a transformers released the day before; later vLLM releases pin transformers below 5.21. This does not show that vLLM cannot serve the model. On the same pod SGLang 0.5.19 failed to load the model (`AttributeError: 'Gemma4UnifiedForConditionalGeneration' object has no attribute 'lm_head_is_tied'`), a known SGLang bug for Gemma 4 unified models, fixed in SGLang 0.5.21; calibration records it as a load failure with a note and does not retry it.
- Suffix decoding failed to start in every trial of the A40 pod session of 14 November 2026 (UTC; vLLM 0.29.0, torch 2.13.0+cu130, transformers 5.23.0, Python 3.12; Qwen2.5-7B and Qwen3.5-9B), so that session measured none of it. The pod's setup had installed arctic-inference 0.1.1 from its source distribution, reported success in 67 s, and passed its own check, `import arctic_inference`. The calibration log said only `spec vllm/bf16/ctx16384/b64/gmu0.95/sd=suffix:24  FAILED: failed to start (rc=1)`, and the engine logs were lost with the pod, so **the cause was not captured**. What was established afterwards, on a CPU-only machine: rerunning that install step in the pod's image (`runpod/pytorch:1.4.1-cu1300-torch2130-ubuntu2404`, which carries Python 3.9 to 3.13 side by side) with `/usr/bin` first on `PATH`, as the pod's scripts set it, every one of those checks passed while CMake built the suffix tree for Python 3.13 (`_C.cpython-313-x86_64-linux-gnu.so`, after `Found Python: /usr/bin/python3.13`), which vLLM's Python 3.12 cannot import (`ModuleNotFoundError: No module named 'arctic_inference.suffix_decoding._C'`), and vLLM 0.29.0's own check, which imports only the top-level package, still passed. With the image's default `PATH` the same step built for 3.12 and vLLM 0.29.0's suffix proposer was constructed. A build for the wrong interpreter is therefore the likely cause, unconfirmed: the reproduction cannot start an engine without a GPU, and the September runs that installed the same version and succeeded did not record their image or `PATH`. rigtune now checks, in vLLM's own Python, that the suffix tree loads before it offers the method, says why in the profile when it does not, and names the cause from the engine log when a suffix trial fails to start anyway ([usage](usage.md#suffix-decoding), with the install line that fixed the build).
- Calibration takes half an hour to an hour per workload: 22–56 minutes for Llama 3.1 8B on four cards, 30–46 for Qwen2.5, against 53–78 before trials measured their busiest level first. With speculation first it took 28–43 minutes over 20–24 trials on the three cards re-measured, against 29–31 trials and 44–66 minutes in the same order before. Where the pick beat the fastest stock setup by 20% or more, that time was repaid within 0.4–3.4 hours of busy serving (0.5–2.6 for Llama on held-out prompts), and at 5–10% within 4–13 hours; a tie never repays it ([break-even](#when-a-calibration-pays-for-itself)). `--budget 10m` caps it further, at the price of skipped trials.

## Not yet measured

These are gaps, not claims. In rough order of how much they would change the conclusions. `benchmarks/next_session_plan.py` writes the phases the next GPU session runs for items 5, 16, 18 and 19 and the comparisons against other tuners, and `benchmarks/gpu_pull.py` copies each phase off the pod as it ends; none of it has run on a GPU yet ([runbook](gpu-session.md)):

1. **Task quality beyond one benchmark.** On GSM8K, quantization cost Qwen2.5-3B 2–5 points and Qwen2.5-7B about one, within noise, and fp8 with activation quantization on Ada cost 7B nothing. Other tasks (code, long-context retrieval), other model families, llama.cpp's GGUF formats and Hopper are ungraded, so whether 4-bit checkpoints could return to `--quant auto` for larger models is still open.
2. **Long-context traffic where memory binds.** The model half of this gap is now measured: Qwen2.5-14B in fp8 on a 24 GB RTX 4090 left 2 of 54 configurations feasible, stock vLLM unable to start, and the staged search 4.4% ahead of random sampling ([Qwen2.5-14B where memory binds](#qwen25-14b-where-memory-binds)). What remains untested is long-context traffic at high concurrency, and a model without grouped-query attention, where the KV cache rather than the weights is what fills the card.
3. **Other accelerators.** An A100, an H100 NVL and an RTX 4090 ran Llama 3.1 8B on 15 September ([Llama 3.1 8B on four GPUs](#llama-31-8b-on-four-gpus)); an A30 and a pre-Turing card (GTX 1080) are untested, so the compute-capability branch in the selector has never run on real hardware. SGLang 0.5.19 has run on an A40, an A100 and an RTX 4090, on Dolly and OpenAssistant prompts, and never with speculative decoding. `--speculative all` (opt-in) now offers it there (n-gram lookup, an EAGLE3 head verified by its config, and a draft model, with the memory fraction lowered to leave the second model room), offers vLLM the same EAGLE3 head, and chooses which engines to keep tuning after that stage; none of it has run on a GPU, and the default search is unchanged. The test planned for one RTX 4090 with Llama 3.1 8B and held-out Dolly prompts: (1) start SGLang fp8 at fractions 0.93, 0.86 and 0.79 with the head and with Llama 3.2 1B, and read the KV pool size each reports (the planner does not count the draft's own KV cache) and any start-up failure; start fp8 with the head on both engines and check that it starts and that the weights' memory is what fp8 alone uses (whether `--quantization fp8` reaches the head is unverified); (2) calibrate with `--speculative all`; (3) `compare` the pick, SGLang's best speculation, SGLang without it, stock SGLang and the previous vLLM pick, 3 interleaved runs on 300 held-out prompts. *Prediction, not a measurement:* SGLang fp8 with the head at least 1.25x its 777 tok/s without speculation at 8 users with p95 time to first token under 500 ms, the 1B draft at least 1.15x, n-gram within −10% to +15%, and a pick of at least 1020 tok/s (the default search's pick re-measured at 994 in calibration). The design is refuted if the head gains under 1.10x, if any SGLang speculation trial the planner approved runs out of memory at start-up even after its retries, or if the pick falls below 1000.
4. **Beating an expert, not just the defaults.** Where the pick won big, it chose what an informed user could also pass by hand: fp8 on the L4, a draft model on `extract`, a draft model or suffix decoding on Dolly prompts. Someone who already knows the winning flags for a card and its traffic ties rigtune. Someone who follows a fixed rule of thumb does not, because the winning flags changed from card to card: the rule lost to the pick by 15–97% on three cards ([Llama 3.1 8B on four GPUs](#llama-31-8b-on-four-gpus)). Whether a human expert's guess, rather than a written rule, would do better has not been measured. `rigtune compare --expert` now adds rows with settings the engines' own documentation recommends (three for vLLM, four for SGLang, [which](usage.md#cli)); none has run on a GPU. Rows from two other tuners, BentoML llm-optimizer and NVIDIA AIConfigurator, can be added with `benchmarks/competitor_rows.py`; neither tool has been run for rigtune yet, and its adapter has read only hand-built samples of each tool's output ([details](gpu-session.md#competitor-rows)). The search can also miss: on `extract` the ablation found a configuration 19% faster than the pick, and only then did the combination stage learn to undo adopted changes (a rerun found it). Given the same time, random search over the same settings matched the staged search on an A40 (two seeds) and an A100 and beat it by 29% on an RTX 4090, where it found an interaction the one-change-at-a-time stages cannot see. Trying speculative decoding first, then the other settings on each of the two best speculation methods, matched random search's best on the 4090 in 43 minutes against 66, where random draws around the leader (`--explore on`) had not. On the A40 and A100 it kept that tie (506 tok/s against 505, and 1155 against 1160) while reaching the same picks in two-thirds of the time, and on a 14B where memory binds it beat random sampling by 4.4% in a 104-configuration space while tying in a 788-configuration one on the same card ([details](#qwen25-14b-where-memory-binds)).
5. **Energy tuning on real hardware.** `--power` has only run against a simulated NVML. It needs root on the host, so it has to be measured on a machine you control; `benchmarks/measure_power.sh` runs the whole measurement in one command and restores the GPU afterwards. Whether the energy-optimal point sits near 70% of full power for these workloads, and whether it differs between prefill-heavy `rag` and decode-heavy `generation`, is still a prediction.
6. **Disaggregated prefill and decode at a scale where it could pay.** On two PCIe-linked A40s with a 3B model it ran end to end but lost to one engine (102 against 105 tok/s, time to first token 3.1 s against 1.3 s), and one of the two pairs tried failed a quarter of its requests with KV blocks the decode engine never pulled. Published gains come from larger models, NVLink or RDMA between the engines, and heavier prefill contention. Two of those have since been available — a 32B on two NVLinked A100s ([above](#two-nvlinked-a100s-with-a-32b)) — but that run measured layouts, not disaggregation, so prefill/decode splitting remains untested anywhere it could plausibly pay.
7. **Speculative decoding by load.** On real text on the A40 (vLLM 0.29, fp8 cache on FlashInfer) n-gram speculation made one user up to 80% faster and collapsed from four users up; on the L4 (vLLM 0.11, native fp8 cache) it neither helped nor collapsed on `sharegpt`. Which part of the A40 setup causes the collapse is unmeasured. One candidate: vLLM 0.29 runs its CPU n-gram proposer without async scheduling. On `extract` its GPU proposer (`ngram_gpu`), which keeps it, did not collapse, and suffix decoding was faster still ([The p95 search on hardware](#the-p95-search-on-hardware-and-the-new-options)); both have since run inside calibrations, and suffix decoding was the pick for Qwen2.5-3B on Dolly prompts on an A40 and for Llama 3.1 8B on an RTX 4090 ([Llama 3.1 8B on four GPUs](#llama-31-8b-on-four-gpus)). A draft model paid on `extract`. A server that switches speculation on only at low load would get the single-user gain without the collapse; rigtune picks one setting per workload. llama.cpp's `ngram-mod` has not been measured on real text.
8. **Memory outside vLLM's reservation.** At batch 512 with the fp8 cache and 95% memory utilization, vLLM 0.11 ran out of memory at start-up twice; vLLM 0.29 started that shape every time it was tried. The planner does not model that memory, and the evidence gives no single size for it, so calibration now retries such a failure with 5 points less memory reserved (down to 0.85) instead. The retry has fired twice since, on SGLang with a 16k prefill budget at 93%, and started at 88% both times. A planner term would need start-up logs from several engine versions.
9. **More calibrations at p95.** Dolly prompts (Qwen2.5-3B, and Llama 3.1 8B on four cards) and `sharegpt` on an L4 have been calibrated and compared at p95 ([The p95 search on hardware](#the-p95-search-on-hardware-and-the-new-options), [Llama 3.1 8B on four GPUs](#llama-31-8b-on-four-gpus)); the other tables are re-scored from runs judged by the median. The budget's new order has only run with the old warm-up. W8A8 weights have run as single trials on one workload, not inside a calibration. And at 8 users a p95 rests on 32 requests, so the second-slowest can decide whether a level meets the ceiling; a level whose ceiling falls inside its p95's interval is now measured again with as many requests. At 32 requests that interval carries about 81% confidence rather than 95% (the slowest sample bounds a p95 with probability 1 − 0.95³²), so passing the screen is not a 95% certificate; 59 requests per level would make the upper bound a true one-sided 95%, and 72 a two-sided one. Across the Llama calibrations on four cards no p95 came near the ceiling, so it has not fired yet.
10. **The labelled accuracy gate on a GPU.** `--eval-set` has only run against scripted grades and a fake chat server. One RTX 4090 session of about four hours would test it. Everything below is a *prediction*; the bounds in it are computed from counts in `tests/test_paired.py`, not measured. The runs take no `--budget`: grading spends the budget's wall clock (five 200-item passes of up to 460 s each on the 14B), so a budgeted gated run would get fewer trials than the ungated runs it is compared with. Where a prediction assumes fp8 is the reference, the run is pinned to `--backend vllm`.
    - Qwen2.5-14B-Instruct on Dolly prompts, `--backend vllm --eval-set gsm8k --eval-items 200 --max-accuracy-loss 3`: bf16 does not fit, so fp8 is vLLM's reference and answers twice, and GPTQ, AWQ and W8A8 are each gated against it on the same engine. GPTQ scores 92–94% with 3–6 problems lost and 0–1 gained, a lower bound between −3.9 and −6.4 points, so it is refused, as are AWQ and W8A8. The pick is fp8 at about 365–385 tok/s. The note prices the refused GPTQ from its untuned stage-1 trial, so above 1× and below the 3.9× it reached once tuned. The fp8 reference changes 1–4% of its own grades between its two passes.
    - The same at `--max-accuracy-loss 6`: GPTQ is admitted (at every one of those counts but 6 lost and none gained, whose bound is −6.4), and the pick is near 1400 tok/s. With `--eval-items 0`, all 1319 problems, at 3 points: GPTQ's rate on 200 problems would be 26 lost and none gained, a bound of −2.9, so it is admitted.
    - The same 14B without `--backend`, at 3 points: if SGLang's fp8 fails to start again, as it did before, SGLang's GPTQ has no reference on its own engine, is gated against vLLM's fp8 with a note saying the comparison is cross-engine, and is refused like vLLM's GPTQ; if SGLang's fp8 starts, it is SGLang's reference and its gap to vLLM's fp8 is noted, not gated.
    - Qwen2.5-3B-Instruct, `--backend vllm` with 300 items, at 3 points and then 6: bf16 is the reference, and fp8 and the 4-bit checkpoints are gated against it. At the rates measured on all 1319 problems, fp8 would lose about 15 and gain 8 (65 and 34 there), a bound of −5.8: refused at 3, admitted at 6. AWQ would lose about 27 and gain 12 (119 and 53), a bound of −9.3: refused at both, and GPTQ likewise.
    - `benchmarks/task_quality.py --limit 200` on the same pod: each precision's accuracy falls inside the Wilson interval the gate recorded for it.

    Refuted if 4-bit is admitted on the 3B at 3 points, if the reference changes more than 8% of its own grades, if `task_quality.py` disagrees with the gate beyond the intervals, or if grading adds more than 25% to calibration time at 300 items.
11. **Hybrid-attention memory planning.** The per-layer-type planner for Qwen3.5 and Gemma 4/3 (sliding windows, linear-attention state) has not run on hardware. Its rules were read from vLLM 0.29 and SGLang 0.5.19's source; the predictions and what would refute them are in [the design](writeup.md#2-memory-planner). The performance predictor (`rigtune/predict.py`) still counts every layer as full attention when it prices KV reads, so it overstates decode memory traffic for these models and leaves out reading the recurrent state.
12. **Multi-turn traffic.** A flat `--workload-file` sends each conversation as one prompt, so calibration never sees a turn resending the history before it; the shared-prefix ablations (+129% on `chat-system`, +409% on `rag-shared`) say that reuse can decide a pick. [Session files](usage.md#conversations-session-files) replay conversations turn by turn, at a fixed turn budget per level, and record the reuse each trial achieved, but have run in tests only. The run that would settle it: an A40, Qwen2.5-3B, vLLM 0.29 and SGLang 0.5.19, `--workload chat --objective balanced`. `make_oasst_prompts.py --sessions --turns 6 --system <300-token prompt>` writes OpenAssistant conversations with at least three user turns and, beside them, the same conversations flattened with the same system prompt, so the two calibrations differ only in whether the history is resent turn by turn: (1) calibrate on the sessions; (2) calibrate on the flattened file with `--report-reuse`, so its reuse is measured the same way; (3) ablate prefix caching on each (`ablate_strategies.py`, 3 repeats); (4) measure the sessions pick at `--session-pool` equal to the concurrency and at 8 times it; (5) run one held-out session file through `compare --eval-workload-file`. A pool needs turns as well as sessions: at 8 users a pool of 64 asks for 192 turns per level (three per live session) from at least 128 sessions, and every level and re-measure needs its own, so run (4) on a file of at least 800 sessions, and read `effective_pool`, `reuse_distance` (63 at a full pool of 64) and `idle_gap` (56) to confirm the pool was reached; a smaller file says so and records the pool it reached. Check that `mean_in_flight` stays near each level's concurrency. **Prediction, not a measurement:** on sessions, `prefix_reuse_later` (the history) is at least 60% of later turns' prompt tokens with one session per slot, `prefix_reuse_first` is close to the system prompt's share of first turns, and time to first token is flat beyond turn 2; on the flattened file `prefix_reuse` is about the system prompt's share alone, well under the sessions' later-turn figure; turning prefix caching off costs at least 25% of tok/s at 8 users and at least doubles time to first token from turn 3 on sessions, and stays within 5% on the flattened file; the two calibrations pick differently; and the 8x pool lowers `prefix_reuse_later` by at least 15 points on the smallest-memory configuration and not on the largest. Refuted if `prefix_reuse_later` is under 20% on sessions (a template that does not re-render turns identically), if it is 60% or more while prefix on/off differs by under 5%, or if the two picks coincide (to be recorded as "changes the numbers, not the decision"). `--layout replicas` has no session affinity, so none of this carries over to replicas.
13. **Agent traffic.** Session replay assumes each turn appends to the last; an agent rewrites its prompt (memory edited in place, old messages summarised away) and chains tool-call follow-ups. [Explicit-request files](usage.md#agent-traces-explicit-requests) send every request's message list as written, in windows of each session, keep chains back to back, and record `refill_behind_edit`, `reuse_by_kind` and `chain_latency_ms`, but have run only against fake chat servers, as has `make_agent_trace.py`, which models MemGPT's published design (Packer et al. 2023) and records no agent framework. What is known is a property of the files: by the generator's token estimate, 11.7 to 12.3% of the default files' prompt tokens sit behind an edit (seeds 0 to 2, 200 sessions each) and 3.2 to 3.6% of the same events rendered with `--layout append`, where only eviction rewrites; nothing below predicts those shares, which replay only reweights.

    The run: an A40, vLLM 0.29, Llama 3.1 8B (Qwen2.5-3B prefills 6k tokens too fast for the ceiling to bind), `--workload chat --objective balanced` (500 ms at p95), on `make_agent_trace.py -n 200 --seed S` for S = 0, 1, 2 (A0 to A2) and the same with `--layout append` (B0 to B2): (1) calibrate on A0 and on B0; (2) `compare` the A0 pick, the B0 pick and stock vLLM on each of the six files; (3) the A0 pick at `--session-pool 8` (one per slot at 8 users) and `--session-pool 64` on `make_agent_trace.py -n 768` (a pool of 64 asks a level for 448 requests from 128 sessions of its own, and every level and re-measure needs its own: 128 x 6 = 768, about 420 MB). Read the 8-user level of every trial.

    **Cost, a prediction from a cost model, not a measurement.** The model: an answer takes about 4.5 s to decode, and the engine prefills what its cache does not hold at about 8000 tokens/s. A generated request holds about 4000 tokens, of which about 80% is a prefix of the request before it, so about 800 are prefilled: 0.1 s. A level sends a window per slot, 7 requests (a primer and 6 measured), plus chains run to their end: 62 at 8 users in a simulation of the scheduler, 31 at 4 and 8 at 1. At 8 users that is ceil(62 / 8) = 8 rounds x 4.5 s = 36 s of decoding and 62 x 800 / 8000 = 6 s of prefill, 42 s; at 4 users 8 x 4.5 + 3 = 39 s; at one user 8 x 4.5 + 1 = 37 s. A trial measures 42 s when its busiest level meets the ceiling and 118 s when it measures all three, on top of the 33 to 76 s of start-up and warm-up measured on A40 trials ([above](#measuring-the-busiest-level-first)): 75 to 194 s. (1) Two calibrations of about 24 trials: 2 x 24 x (75 to 194 s) = 60 to 155 min. (2) 3 configurations x 6 files = 18 trials of every level: 18 x (151 to 194 s) = 45 to 58 min. (3) At a pool of 8, one trial: 75 to 194 s. At a pool of 64 the 8-user level sends 448 requests plus chains (459 in simulation): ceil(459 / 8) = 58 rounds x 4.5 s = 261 s and 459 x 800 / 8000 = 46 s of prefill, 307 s; the pool is capped at 8 per slot, so the 4-user level sends 224 (about 274 s) and the 1-user level 56 (about 258 s), and the trial takes 340 to 383 s if 8 users meet the ceiling and up to 915 s if every level is measured. In all, 1.9 to 3.9 GPU hours.

    **Predictions, not measurements.** Each is confirmed or refuted by the stated test, with nothing in between; "the ratio" is the median time to first token of `core_edit` requests over that of `user` requests, from `reuse_by_kind` at 8 users.
    - P1, rewriting costs prefill: the median over A0 to A2 of the A0 pick's ratio is at least 3. Refuted if it is under 3.
    - P2, appending does not: the median over B0 to B2 of the A0 pick's ratio is under 2. Refuted if it is 2 or more.
    - P3, it reaches the tail: for the A0 pick at 8 users, the share of measured requests whose time to first token is over 500 ms is higher on A_S than on B_S for every seed S. Refuted if it is equal or lower on any seed. The level's p99 is reported beside it, and p95 is not used: at about 54 measured requests a level's p95 is its fourth-slowest request.
    - P4, the cache holds what the file allows: on A0 with one session per slot, `prefix_reuse` is at least 0.9 of `reuse_expected` for `append` requests. Refuted if it is under 0.9; under 0.7 points at a chat template that does not re-render a request's unchanged messages identically.
    - P5, layout changes the decision: the A0 and B0 calibrations pick different configurations, or the same one scored at different concurrencies. Refuted if they pick the same configuration at the same concurrency, to be recorded as "layout changes reuse, not the decision".
    - P6, a pool evicts: `prefix_reuse` of `append` requests for the A0 pick is at least 10 points lower at a pool of 64 than at a pool of 8. Refuted if it falls by less than 10 points.

    Public agent datasets on the Hugging Face Hub, such as `nebius/SWE-rebench-openhands-trajectories` and `nebius/SWE-agent-trajectories` (both CC-BY-4.0), hold final transcripts rather than the requests each step sent: replayed as growing prefixes they only append, a baseline for long tool outputs, not evidence of rewrites, and nothing here reads them yet.

14. **KV-cache tiers.** `--kv-tier auto` ([usage](usage.md#search-options), [why](decisions.md#why-try-a-kv-cache-tier-only-when-the-working-set-outgrows-the-gpu-pool)) is exercised by tests only and has not run on hardware; every engine rule it relies on was read from vLLM 0.29.0's and SGLang 0.5.19's source. LMCache is not searched ([why](decisions.md#why-native-tiers-rather-than-lmcache)), and neither is vLLM's disk tier, which has no size limit. The run planned for one RTX 4090, 6–8 GPU-hours, vLLM 0.29.0 and SGLang 0.5.19: first `df -h /dev/shm` (vLLM's CPU tier lives there and rigtune caps the tier by it; Docker's default is 64 MiB) and `cat /sys/fs/cgroup/memory.max`. Traffic: a session file of ~3k-token first prompts whose content is unique to each session (no shared padding, so the shared-prefix correction plays no part), `--history recorded`, 6 turns, 8 users, `--budget` set, and `--session-pool` 8, 16, 24, 48 and 64 as the dose-response, on a file large enough for each pool (above). Llama 3.1 8B in bf16 on both engines, three repeats at pools 16 and 64 with `ablate_strategies.py` (`-tier`), plus one Qwen3.5-9B calibration on vLLM at pool 48. Read the note saying why a tier was or was not tried, `cached_by_source`, `ttft_returning_ms`, `ttft_by_hit_ms`, `prefix_reuse` against `reuse_expected`, and the tier's own occupancy (`vllm:kv_offload_cpu_cache_usage_perc`, or SGLang's `sglang:hicache_host_used_tokens` with `--enable-metrics`), which is what checks the working-set estimate; on Qwen3.5-9B it is a lower bound, since how many recurrent states per session vLLM's tier holds was not read from its source. What the planner predicts, before any trial: Llama 3.1 8B holds 131,072 B of KV a token (2 × 32 layers × 8 heads × 128 × 2 B), and its pool at a 0.90 memory fraction is 0.90 × 24 GiB − 14.96 GiB of weights − 1.5 GiB of workspace = 5.14 GiB on vLLM (SGLang at 0.88, with 2.0 GiB of workspace: 4.16 GiB). A session's last prompt and answer average about 4,550 tokens across its 6 turns (3,000 + 500 per turn already taken, 2.5 on average, + a 300-token answer), so W = pool × 4,550 × 131,072 B: 4.4 GiB at pool 8 (0.86× vLLM's pool), 8.9 at 16 (1.73×), 13.3 at 24 (2.59×), 26.7 at 48 (5.18×) and 35.5 at 64 (6.91×); on SGLang 1.07×, 2.13×, 3.20×, 6.40× and 8.54×. The tier tried is 1.25 W where host RAM allows (5.6, 11.1, 16.7, 33.3 and 44.4 GiB; at 62 GiB free the budget is 47.8 GiB on vLLM and 45.8 GiB on SGLang, so no pool is cut), offered only at 1.2× the pool or more: at pool 8 that is 5.6 against vLLM's 6.2 GiB, so vLLM tries nothing there and SGLang (5.0 GiB needed) tries 5 GiB. Qwen3.5-9B on vLLM (8 of 32 layers full, 32,768 B a token in 528-token blocks, plus one 49.5 MiB state per session; 15.29 GiB of weights, a 4.81 GiB pool) gives W = 1.55, 3.09, 4.64, 9.28 and 12.38 GiB, 0.32× to 2.57×, so the gate skips pools 8 and 16 and opens from 24 on. **Prediction, not a measurement:** on vLLM GPU-only reuse falls at least 15 points short of expected from pool 16 on, and by at least 30 points at pool 64; with the host tier it comes within 5 points at every pool the tier is tried, returning turns' median time to first token at least halves from pool 24 on, tok/s rises at least 10% at pool 24 and 20% at pool 64, and the stage picks the tier from pool 16 on; at pool 8 the note says the tier would only mirror the pool and nothing is tried. The tier's occupancy at the end of a level is within 25% of 1.25 W, or of the tier size where that is smaller. Refuted if GPU-only reuse at pool 64 is already within 5 points of expected, if reuse recovers but returning turns' time to first token improves less than 1.3×, if a tier where the working set barely overflows (pool 16) costs more than 5%, or if the occupancy is under half of 1.25 W (the working set is overestimated). Also to check on that run, since source cannot settle them: whether either engine's tier works with an fp8 or int8 KV cache, and SGLang's with its speculative methods (no check refuses them; SGLang adds a host pool for a second model, which rigtune counts at the target's size); whether pinning host memory hits a memlock limit in a rootless container (vLLM then only warns that transfers may be slower; SGLang's behaviour is unknown); and that SGLang's `sglext.cached_tokens_details` chunk arrives as its source says. `offload_prompt_only: false` is a choice for sessions, where an answer is the next prompt; revert it if the repeats show the extra writes cost throughput.

15. **Energy at an arrival rate.** Every J/token here was measured with the GPU kept busy. `--arrival-rate` adds the card's idle draw and its wind-down after a burst, composed from the closed-loop levels ([usage](usage.md#energy-at-your-arrival-rate)); neither figure has been measured on any card, and no recorded calibration can say whether the rate-aware pick saves anything: see the [re-score](#energy-at-an-arrival-rate-re-scored-under-assumptions) for what the recorded data does and does not show. What one GPU session should do, about 2 GPU-hours, none of it run yet:

    - **Calibrate** with `--objective efficiency --arrival-rate λ` for λ = 0.05 and 0.3 req/s, on a synthetic preset such as `chat`, whose answers have a fixed length, so no configuration can differ by answering shorter. 1.0 req/s is left out on purpose: on a preset whose busiest level is 8 users it puts about 5.5 in flight, 95% of arrivals are then served with up to 11, and the model declines to judge a level it never measured.
    - **A/B, open-loop:** at each λ, measure the J/token pick and the J/request pick with Poisson arrivals at λ, alternating A, B, A, B, A, B (three repeats each, one launch per configuration), each window measured whole. This needs a small script that launches a configuration and runs `run_trial(arrival_rate=λ)` on it in turn; the rate check measures only the pick, and that script **is not built yet**.
    - **Idle readings:** with each engine loaded and no traffic, ten 1-second readings 30 s apart, to size the band within which configurations are scored at their engine's pooled idle.

    Predictions from the corrected model, stated before measuring: (a) engine-loaded idle of 50–80 W, within 10 W across one engine's configurations, so the idle band pools them; (b) at 0.05 req/s the two picks are the same configuration or within 3% of each other, and the A/B shows no difference beyond the repeat spread; (c) at 0.3 req/s the J/request pick measures at most 3% below the J/token pick, as the 4090's recorded calibration composes (2.5%): idle is charged for the time the server is empty, about a fifth of it at 1.5 in flight, but it is pooled per engine, so it separates two configurations only if their engines idle apart; (d) each open-loop J/request lands within ±15% of the prediction recomputed at its own tokens per request. Refuted if the A/B difference exceeds the repeat spread in the direction opposite to the prediction, if an open-loop J/request is more than 25% off its prediction, or if one engine's idle readings spread wider than 10 W. "No pick changed" or "the picks measured the same" will be reported as the results they are.

16. **A checkpoint's own MTP head.** `--speculative all` tries a Qwen3.5-family checkpoint's multi-token-prediction head on vLLM (`"method": "mtp"`) and on SGLang (`NEXTN`, top-k 1), each proposing 1 and 3 tokens ([usage](usage.md#search-options)). **Partly measured, November 2026:** on vLLM 0.33 with Qwen3.5-9B, MTP at 3 tokens was calibration's pick on an A40 and an A100 SXM and measured 1.9× stock on held-out prompts, with answers certified ([2026 models](#2026-models-on-current-engines)). On the A100, SGLang 0.5.23's MTP also started and ran 809–826 tok/s at 1 token and 937–948 at 3 in calibration. Still not run: the comparison against `--speculative on`, the RTX 4090, the fp8_e5m2 pair by hand, and the memory checks below. Every rule behind it was read from the source of vLLM 0.29.0 and 0.33.0 and SGLang 0.5.19 and 0.5.23: the launch flags, which architectures each engine rewrites to an MTP draft, and what the planner counts (the head's attention layer on both engines, one more recurrent state per speculative token on vLLM, an intermediate state per draft token for every request slot on SGLang, and on SGLang the draft's own copy of the embedding and output head, resident while its pools are sized). `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.6-35B-A3B` and `Qwen/Qwen3.8-27B` declare a one-layer head and ship its `mtp.*` tensors (0.49, 1.69 and 0.85 GB; read from their safetensors headers on 14 November 2026), and rigtune reads this again from each checkpoint at calibration time.

    The run, on an A40 (bf16, since vLLM 0.29 cannot run fp8 weights on Ampere) and a 24 GB RTX 4090 (bf16 and fp8), one engine release at a time with the versions recorded: `rigtune bench Qwen/Qwen3.5-9B --workload chat --objective throughput --speculative all`, vLLM first, then `--backend sglang`; then `rigtune compare` twice, once with `--speculative all` and once with `--speculative on`, `--repeats 3`, calibrating on 300 Dolly prompts and measuring on 300 more (`--workload-file`, `--eval-workload-file`, [usage](usage.md#your-own-prompts)), so both picks are measured on held-out real text against the same stock rows. `chat` is synthetic, and its answers probably repeat themselves more than real ones, as with n-gram, so its MTP gain is read as an upper bound and the held-out compare decides. On the A40 also run the pair rigtune never tries, once by hand: `vllm serve Qwen/Qwen3.5-9B --kv-cache-dtype fp8_e5m2 --attention-backend FLASHINFER --speculative-config '{"method":"mtp","num_speculative_tokens":1}'` with 64 requests at 8 users. Read each profile's notes (an MTP setting tried at a smaller batch, or not tried, says so) and each engine's log.

    What the planner says before any trial, at a 4,096-token context: with vLLM at 0.90, MTP at 1 and 3 tokens fits up to batch 129 and 71 in bf16 on the A40, and up to 68 and 37 in fp8 on the RTX 4090, where in bf16 it fits only below vLLM's smallest grid batch (6 and 3 at 0.90, 11 at 0.95 for 1 token) and is tried at a smaller batch than the leader's when that still covers the workload's 8 users. SGLang leaves the draft 4.55 GB outside its reservation (the fraction falls to 0.85 on the A40 and 0.71 on the RTX 4090) and with its radix cache on fits MTP up to batch 22 and 17 on the A40 in bf16 and 6 and 4 on the RTX 4090 in fp8, so on the RTX 4090 SGLang's MTP is not tried for `chat`'s 8 users. On vLLM the head's layer makes 9 full-attention layers against 24 linear ones, so the cache is regrouped in nines and the linear layers are padded to 27; with one speculative token a running sequence is planned two recurrent states of 58.4 MB against one of 51.9 MB without, and vLLM's start-up check, one request at the full context with prefix caching on (the default), counts 3 against 2.

    **Prediction, not a measurement**, with one comparator: the best MTP trial against the best trial without speculation at the same concurrency level in the same calibration, and the held-out compare of the `--speculative all` pick against the `--speculative on` pick. Predicted: on vLLM, on both cards, the best MTP trial is at least 1.05x the best trial without speculation, and the `--speculative all` pick uses MTP and measures at least 1.05x the `--speculative on` pick on the held-out prompts; n-gram is slower than no speculation; MTP starts on all four releases. Every outcome decides: MTP pays on an engine and card if both ratios are at least 1.05 and the answer check passes, and does not pay otherwise (a ratio under 1.05, even within noise, counts as not paying, and is published as such). It fails outright if it does not start on a release with the flags above. The planner is wrong if an MTP setting it admitted runs out of memory at start-up, or if SGLang caps an admitted MTP setting's running requests below its batch ("max_running_requests is capped to N by the mamba state cache"). The hand-run fp8_e5m2 pair either serves its 64 requests without a CUDA error, and the exclusion is lifted in a later change, or it does not, and the exclusion stays as measured rather than assumed. The answer check is required, since a speculation win can come from degraded output: `benchmarks/task_quality.py` (GSM8K, greedy, McNemar) on the MTP pick and on the `--speculative on` pick, and a significant McNemar difference means the speed result does not count (with greedy decoding, speculation should change no answer, so a difference is a bug to report). Also to check, since source cannot settle them: vLLM loads the draft's own copy of the embedding and output head before swapping in the target's, a transient of 4.07 GB for the 9B in bf16 at load that the planner does not count (compare the log's "Model loading took" with and without MTP); that vLLM's MTP layer joins the full-attention layers' cache group as planned (its log's KV cache groups); whether SGLang needs the room left outside its reservation for the draft; and whether fp8 weights, which both engines also apply to the head, cost acceptance.

17. **A quantized copy of the MTP output head.** Under `--speculative all`, vLLM 0.33+ may try `draft_lm_head_quantization="fp8"` for a checkpoint's own MTP head when its probe positively lists the field and the GPU supports fp8 linear kernels. It is not a draft-model quantization setting, and Gemma 4 assistants are excluded. NVFP4 is not offered. This remains unmeasured; compare `mtp:1` with and without the field on Qwen3.5-9B, including acceptance, memory and held-out throughput.

18. **Custom goals on a GPU.** Goals stated with `--optimise` and `--limit` have run on fakes and recorded tables only ([Limits](#limits)). One session on a card with NVML power readings (an RTX 4090 or an A40, Llama 3.1 8B or Qwen2.5-7B on `chat`), about 4 GPU-hours, none of it run yet; each is confirmed or refuted by its stated test:
    - G1, the power preflight: `rigtune bench <model> --optimise joules_per_token --limit "power_w<=250"` starts calibrating on bare metal, and on a pod whose NVML gives no power readings it is refused, with the reason, before any weights download. Refuted if it refuses on bare metal or downloads first on the pod.
    - G2, a goal a preset says is that preset: after `rigtune recalibrate <model> --objective efficiency`, `rigtune serve <model> --optimise joules_per_token --limit "tok_s>=50%best"` says "the efficiency preset" and serves from the cache without a calibration. Refuted if it calibrates.
    - G3, a limit's cost is a floor: calibrate `balanced`, read "without ttft_p95_ms<=…: X tok/s" from the table, then calibrate `throughput` on the same card. Confirmed if `throughput` picks at least X within 2%; refuted if it picks less.
    - G4, the custom early stop: `--optimise tok_s --limit "joules_per_token<=J"` (J near the `balanced` pick's J/tok), with and without `--all-levels`, picks the same configuration at the same level. Refuted if they differ.
    - G5, a power limit with `--power cap`: blocked on `--power` itself, which has never run on hardware (item 5).

19. **Why suffix decoding failed to start on 14 November.** The likely cause, a suffix tree built for the wrong Python, was reproduced only on a CPU ([Limits](#limits)). One A40 pod with the same image (`runpod/pytorch:1.4.1-cu1300-torch2130-ubuntu2404`) and vLLM 0.29.0 settles it in about an hour; copy every log off the pod as it is written:
    - Under the pod scripts' real `PATH` (`/usr/bin` first), `python3 -m pip install -v arctic-inference==0.1.1 2>&1 | tee arctic-build.log`; record `grep "Found Python" arctic-build.log`, `python3 -m pip show -f arctic-inference | grep _C`, and whether `/workspace/.cache/pip` (the image's `PIP_CACHE_DIR`) already held an `arctic_inference` wheel (`python3 -m pip cache list arctic_inference`) before the install, since pip would have reused it.
    - Start an engine on that build: `vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 16384 --max-num-seqs 64 --gpu-memory-utilization 0.95 --speculative-config '{"method": "suffix", "num_speculative_tokens": 24}' 2>&1 | tee suffix-broken.log`. Expected: `No module named 'arctic_inference.suffix_decoding._C'` in the engine core and exit code 1. Keep the log as a test fixture: it is the first real failing suffix log.
    - Rebuild with the [install line](usage.md#suffix-decoding), start the same engine into `suffix-fixed.log`, and send it a request.
    - Calibrate each way (`rigtune recalibrate Qwen/Qwen2.5-7B-Instruct --backend vllm --workload-file dolly.jsonl`): with the broken build the notes should say "suffix decoding not tried" and no suffix trial should launch; with the fixed one `suffix:24` should be tried.
    - Check that the Python rigtune asked is the one on the `vllm` command's `#!` line on that image (`head -1 $(command -v vllm)`; rigtune logs the interpreter it asked when the check fails).

    Confirmed if the first build reports Python 3.13, `suffix-broken.log` fails in the engine core with `No module named 'arctic_inference.suffix_decoding._C'`, and the fixed build starts and serves. Refuted if the first build already reports 3.12 or the engine fails with anything else; then that line, which rigtune now records in the trial's error and the profile, is the cause to chase.

20. **The engine probe on real installs.** `rigtune probe --engines` has run only against stub packages shaped like vLLM 0.29.0/0.33.0 and SGLang 0.5.19/0.5.23 at the module paths their sources were read at. On a GPU machine, with each engine in its own environment, run `rigtune probe --engines --reprobe --json` and record, per engine, how long it took, every key it left unanswered, and every feature check where the probe's answer and the source's differ; then `rigtune plan openai/gpt-oss-20b --json` should list configurations for both engines, which only the probe's architectures allow. Confirmed if every key is answered within the 120 s timeout with no GPU visible and no feature check disagrees; refuted for a key that errors (most likely SGLang's architectures, which imports every model module, or vLLM's offloading tier, whose module imports kernels), and for any disagreement, which is a bug in one of the two checks.

21. **A conformance run.** `rigtune conformance` has run only against a fake engine. On the GPU session, for each of vLLM 0.29.0, vLLM 0.33.0, SGLang 0.5.19 and SGLang 0.5.23 in its own environment: `rigtune conformance <engine> --hybrid-model Qwen/Qwen3.5-9B --multimodal-model <the Gemma 4 instruct checkpoint> --out conformance/` (about 15 launches each; record the wall time). Confirmed if 0.29.0 and 0.5.19, which rigtune has calibrated on, are certified (on SGLang C05 is skipped as not applying, since rigtune reads none of its metrics, and that does not hold certification back); then the 0.33.0 and 0.5.23 records are committed under `rigtune/data/conformance/` with whatever they show. Refuted for any check that fails on 0.29.0 or 0.5.19 where a calibration worked: that is a bug in the check, to fix before reading the newer releases' results. C07 reserves 90% of the card, not more: vLLM refuses at start-up, with a ValueError and not an out-of-memory error, when free memory is under the fraction asked of the whole card (`vllm/v1/worker/utils.py`, the check at line 761 at v0.33.0 and 525 at v0.29.0), which at 99% is every card; such a refusal is recorded as a skip. Whether batch 1024 with a 32768-token prefill budget then runs a 24 GB card out of memory is itself unmeasured: C07 is skipped when the card starts the configuration, which is expected on a 48 GB card with a 0.5B model, and it fails if the start-up fails with anything else; C10 records the pools later work on vLLM 0.33's hybrid plan needs, and C11 records whether fp8 weights start on that card (run on an Ampere card, it says whether vLLM 0.33 still fails them).


### Draft coverage: not yet measured (G1–G8)

| Check | Evidence required | Refuted when |
|---|---|---|
| G1 | Gemma 4 12B assistant on vLLM 0.33: C06-assist and accepted tokens | It cannot start or acceptance stays zero |
| G2 | Same on SGLang 0.5.23: NEXTN promoted to FROZEN_KV_MTP | Startup OOM or pool differs from estimate by >10% |
| G3 | Llama 3.1 8B with 3.2 1B on SGLang/4090, verified all search | No STANDALONE trial reaches the ledger |
| G4 | SGLang Llama pair's logged KV-token capacity | Fewer than 90% of planned tokens |
| G5 | vLLM verified draft on a 24 GB card, weights budget and peak memory | An admitted pair hits startup OOM or free-memory refusal |
| G6 | Every pair whose check is ok starts on both engines | Any checked pair is draft_refused; record the engine release |
| G7 | Qwen3.5-9B MTP k=1 with/without fp8 output head | Cannot start, or slower outside run-to-run variation |
| G8 | Engine startup revision versus recorded second-model sha | Engine loads main or another commit |

As a separate manual G6 negative control, launch Gemma E2B as a plain draft for
12B: both engines are expected to start despite the mismatched row. RigTune must
refuse it before launch. Recheck the engine assumption if SGLang refuses its map.
None of this series proves new speedups. Predictions in the planning notes are
hypotheses; publish measured acceptance, memory and quality beside any speed claim.


### Kernel settings and start-up cost: not yet measured (K0-K5)

`--kernel`, the start-up record and every rule behind them have run only against fake engines and hand-made log
lines. The predictions below were written before any measurement. The session plan runs K0 to K4
(`benchmarks/next_session_plan.py`); each check prints confirmed, refuted or undecided.

| Check | Evidence required | Refuted when |
|---|---|---|
| K0 | Every launched trial has start-up seconds in the ledger; every vLLM trial that became ready has its graph-capture line read. Predicted: cold vLLM start 60-240 s, capture 5-40 s and 0.2-1.5 GiB | A ready vLLM trial with no line read: the patterns do not match the installed release |
| K1 | The CUDA-graph modes vLLM said it changed, by release and speculation. Predicted: none under speculation on 0.33 below SM90; PIECEWISE on 0.29 with FlashInfer | A change `rigtune/kernels.py` calls impossible, or none where it expects one |
| K2 | SGLang with `cgmax=64` against its leader at 64 users, on a 35-60 GB card (default cap 32). Predicted: +10% or more at 64 users, peak memory up by under 0.3 GiB | Under 3% at 64 users; out of memory at the same fraction; peak memory up by more than twice the planned term |
| K3 | vLLM 0.33 with `attn=TRITON_ATTN` against its leader. Predicted: within 5% and not adopted | Adopted with more than 5%; or it cannot start with the leader's KV cache (then that is a rule to add) |
| K4 | A configuration launched twice: the second launch loads its compiled graphs from vLLM's cache, except under `ngram_gpu` on the V1 runner. `O=1` within noise of the default | A second launch of one configuration that compiled again |
| K5 | By hand: vLLM's `benchmarks/kernels/benchmark_moe.py --tune` on a card with no shipped MoE config finishes within 60 minutes and writes a config | Over 60 minutes, or no file |

**K0 and K1 confirmed, November 2026:**
- On the A40, 39 start-ups were timed (median 132 s), and vLLM changed no CUDA-graph mode.
- On the A100 SXM, 25 start-ups were timed (median 92 s; vLLM's graph capture had a median of 9 s), and nothing changed in 9 vLLM start-ups, with speculation or without.

K2–K4 have not run.

The automatic search over kernel settings and the MoE tuner are not built. They are built only if K2 shows 3% or
more, K3 more than 5%, or a config from K5 gains 2% or more by hand; otherwise this table, filled in, closes the
question and `--kernel` stays as the manual instrument. Also unmeasured: SGLang's start-up log lines (only its
start-up seconds are recorded), the doubled graph term with a second model, and Triton attention with an fp8 KV
cache on Ampere.
