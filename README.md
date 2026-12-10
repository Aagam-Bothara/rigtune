# rigtune

[![tests](https://github.com/Aagam-Bothara/rigtune/actions/workflows/tests.yml/badge.svg)](https://github.com/Aagam-Bothara/rigtune/actions/workflows/tests.yml)

I got tired of guessing serving flags. Every guide says something different, and what's fastest on one GPU is often slower on another. So I built a tool that just measures. Put `rigtune` in front of the command you already run:

```bash
pip install rigtune "vllm==0.33.0"
rigtune vllm serve Qwen/Qwen3.5-9B --max-model-len 32768     # your command, your flags, your port
```

The first run measures your command and changes to it on your card for up to 20 minutes (batching, memory, prefill budget, and speculative decoding, the model's own MTP head and the drafters the Hugging Face Hub has for it included), then serves the one with the most tok/s on the same port. Later runs start straight away from the cache.
- **Never measured slower than yours.** Your command is measured next to every change, and a change only wins when it's faster by more than the noise. The one exception: if your command breaks the per-token latency limit, a slower pick that meets it can win.
- **It keeps what you chose.** Your weight precision, KV-cache type and at least your context length stay, unless you pass `--quant`, `--kv-quant`, `--eval-set`, `--workload`, `--workload-file` or `--keep`.
- **Nothing breaks.** A command it can't tune runs exactly as you typed it. `--as-is` serves yours untouched, and `rigtune explain MODEL` says what changed and why.

On an A100, `rigtune vllm serve Qwen/Qwen3.5-9B --max-model-len 32768` served **1,136 tok/s against 651 for the same command without rigtune (+74%)** on held-out prompts with 8 users. It kept your bf16, KV cache and context, and drafted with the model's own MTP head. The first start took 22 minutes, calibration included, and the second took 105 s against 245 s for the bare command ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/dropin-qwen9b-a100-r2/)). Only 8 trials fit in the 20 minutes. An earlier run on an A100 PCIe, before a fix that tries the model's own head first, found +43% ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/dropin-qwen9b-a100/)).

To let it also choose the engine and the weight precision, run it on its own: `rigtune serve Qwen/Qwen3.5-9B --speculative all`. That's how the results below were measured.

In November 2026 I tested it against everything I could find: stock vLLM and SGLang, vLLM's own `auto_tune`, BentoML's llm-optimizer, and the settings each engine's docs recommend. On Qwen3.5-9B it ran at least 1.8× faster than all of them. On Gemma 4 12B it found a completely different trick and beat the best expert setting by 1.5–1.7×. On Qwen3.5-35B-A3B, a mixture-of-experts model, on an H200, it ran 2.26× faster than stock vLLM. The answers held up every time, graded on GSM8K.

| Held-out prompts, 8 users, output tok/s | rigtune | stock vLLM | best other tool | best expert setting | answers vs stock (95% bound, −3 allowed) |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B (MoE), H200 141 GB | **2018–2076** | 912 | not run ‡ | 934 (vLLM fp8 KV) | −2.0 points |
| Qwen3.5-9B, A100 SXM 80 GB | **1067–1071** | 565 | 581 (llm-optimizer, SGLang) | 581 (SGLang fp8 KV) | −0.9 points |
| Qwen3.5-9B, A40 48 GB | **478–479** | 252 | 262 (llm-optimizer, vLLM) | 260 (vLLM fp8 KV) | −1.16 points |
| Gemma 4 12B, A40 48 GB | **996–1143** | 175 | 175 (auto_tune, llm-optimizer) | 667 (vLLM n-gram) | −0.83 points |

‡ The H200 run was vLLM only, against stock, bare stock, stock with fp8 weights (1,233 tok/s) and vLLM's expert rows. Its answers were graded on 300 GSM8K items, the others on all 1,319.

In December I measured busier servers, against stock vLLM, vLLM launched bare (model and port only) and the expert settings, three interleaved rounds on held-out prompts:

| Held-out prompts, output tok/s | rigtune | stock vLLM | best expert setting | answers vs stock (95% bound, −3 allowed) |
|---|---|---|---|---|
| Qwen4-35B-A3B-FP8 (MoE), H100 80 GB, 64 users | **4461–4559** | 3293 | 3280 (batched tokens 16384) | 198/200 vs 198/200, −1.9 points |
| Qwen3.5-9B, A100 SXM 80 GB, 32 users | **2179–2251** | 1576 | 1610 (vLLM fp8 KV) | 289/300 vs 285/300, +0.1 points |

That's +37.1% on Qwen4 and +40.7% on Qwen3.5-9B over stock vLLM. Qwen4 needed only `--trust-remote-code`, no Qwen4-specific code, and the pick was an fp8 KV cache, a 16,384-token prefill budget and the model's MTP head drafting one token. Bare vLLM scored 196/200 on the same items, a loss the answer check flags ([Qwen4 session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/hc-kernels-qwen4-35b-a3b-h100/), [Qwen3.5 session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/hc-answers-qwen35-9b-a100/)).

**What won.** On Qwen it was the model's own multi-token-prediction (MTP) head, which sits in the checkpoint and is off by default. On the H200 it added fp8 weights and an fp8 KV cache, which the Ampere runs left out. On Gemma it was suffix decoding, which reuses text from the prompt. Different model and card, different winner. That's the whole reason to measure instead of guess.

**New, and not yet a head-to-head.** Most models have no MTP head, so rigtune now searches the Hugging Face Hub for drafters built for your model (EAGLE3 heads, DFlash and DSpark drafters), checks each one's config against what vLLM and SGLang will actually load, and picks how many tokens a drafter guesses from the engine's own acceptance counts. On Qwen3-8B on an A100 it found a DeepSeek DSpark drafter that no list of mine included and served **1,822 tok/s against 705 for stock vLLM (2.58×)** on Dolly prompts, at lower time-to-first-token. That's one calibration run with one measurement per trial and ungraded answers, not the comparison above ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-11/modal-roundc-qwen3-8b/)). SGLang, calibrated the same way, picked the same DSpark drafter: 1,682 tok/s against 710 for stock SGLang (2.37×).

**Before you get excited, here's what this doesn't show:**
- **On Qwen, most of the gain is MTP.** You could turn it on yourself if you read the model card, and none of the expert rows did. With it on, SGLang reached 937–948 tok/s in the A100 calibration, so a careful engineer would close much of the gap by hand.
- **The Gemma gain depends on your prompts.** Suffix decoding shines when answers copy from their context, so expect less on open-ended chat.
- **The other tools only ran at 8 users.** At that load the batch settings they search can't really kick in yet, and the 32–64-user runs compared stock vLLM and the expert settings, not auto_tune or llm-optimizer.
- **A handful of models and cards, one session each.** If you've got different hardware, I'd honestly love to see where it breaks.

**How it was measured.** vLLM 0.33.0 and SGLang 0.5.23. rigtune tuned on 300 Dolly prompts, then every row was measured three times, interleaved, on 300 prompts it never saw. Every other tool got the same card, the same hour and the same latency limits. I tried AIConfigurator too, but it had no data for the A40 or for Qwen3.5's hybrid layers, so it couldn't give an answer. The H200 run is one command on [Modal](https://github.com/Aagam-Bothara/rigtune/blob/main/benchmarks/modal_calibrate.py), about $10, if you want to check it yourself ([how](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-11/h200-qwen3.5-35b-a3b/)).

**Why the answer check matters.** On my first run every row scored about 18% on GSM8K, stock included. Qwen3.5 thinks by default, and every answer ran out of tokens mid-thought. I nearly read that as "the speedup breaks accuracy". rigtune now turns thinking off for grading when the chat template has a switch for it. The A100 answers were graded by the comparison itself. The A40 ones were graded by scripts committed next to the results, because that run happened before the fix.

Raw files are in [benchmarks/sessions/2026-11](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-11/). The full method and limits are in [docs/benchmarks.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md#2026-models-on-current-engines).

## When your GPU is full: overflow to a cloud API

*New since 0.4.0: on `main` now (`pip install git+https://github.com/Aagam-Bothara/rigtune`), and in the next release.*

`rigtune serve` can keep your GPU at the load it handles within its latency limits and send the requests past that to any OpenAI-compatible API instead of queueing them. A request marked `X-Rigtune-Policy: local-only` never leaves your machine, and a request the remote refuses is served locally instead of failing.

```bash
rigtune serve Qwen/Qwen3.5-9B --spillover-endpoint https://api.anthropic.com/v1@claude-haiku-5-5 \
  --spillover-key-env ANTHROPIC_API_KEY --spillover-omit temperature --spillover-max-local 32
```

On one A100 serving Qwen3.5-9B, up to 32 requests at a time and the rest to Claude Haiku 5.5 (held-out chat prompts, three interleaved rounds, 5,616 requests, none failed):

| | GPU alone | GPU + overflow to Haiku 5.5 |
|---|---|---|
| 64 users: p95 time to the whole answer | 9.6 s | **5.5 s** |
| 96 users: p95 time to the whole answer | 13.4 s | **5.2 s** |
| 96 users: output tok/s | 3,730 | **8,808** |
| GSM8K, 200 items at 64 users | 189/200 | **194/200** |

What it doesn't do: save money (at those loads it costs about twice the busy GPU's rate per token, $0.44–0.49 against $0.20–0.22 per million, though less than Haiku alone at $0.55), or speed up the first token (Haiku's p95 is about 0.85 s, the GPU's 0.2–0.7 s). It buys a latency bound at peaks without a second GPU. The limit of 32 was set by hand from an earlier measurement on this card, because the calibration's own measured limit only goes up to 8 users ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/overflow-qwen9b-haiku55-a100/)). I also tested routing each coding request between Haiku 5.5 and Sonnet 5.5, and it saved 24% for two fewer of 102 tasks solved, so I didn't build it ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/router-opportunity-polyglot-py/)).

## Earlier results on Llama 3.1 8B

On vLLM 0.29, rigtune beat a fixed rule of thumb (fp8 weights and KV cache, a short context, batch 256) by 56–97% on an RTX 4090, an A100 and an A40, and the rule itself was **slower than changing nothing** on both Ampere cards, because an fp8 KV cache costs throughput there ([full sessions](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md#llama-31-8b-on-four-gpus)).

A few other things I learned along the way:
- **Your traffic matters as much as your card.** On one A40 with Qwen2.5-3B the winner changed with the prompts: suffix decoding on Dolly (+122% over stock), a draft model on news-article extraction (+66.5%), an fp8 KV cache on real chat (+10%).
- **Calibration pays for itself fast.** It takes 22–56 minutes per model and workload, and that time comes back after 0.5–2.6 hours of busy serving.
- **Measuring matters more than search order.** Given the same time, random sampling matched rigtune's staged search on all three 8B cards. On a 14B model in fp8 the staged search won by 4.4% ([the evidence](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md#qwen25-14b-where-memory-binds)). I kept the staged search because it gives the same answer every run, tries every strategy at least once, and writes down what each setting was worth.

Every result, with methods, ablations, quality checks and limits: [docs/benchmarks.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md).

## How is this different from auto_tune, llm-optimizer and AIConfigurator?

- **vLLM's `auto_tune` and BentoML's llm-optimizer** sweep one engine's batching knobs, like the batch cap and the batched-token budget, to find the best setting under a latency target. I ran both head to head above. rigtune treats the engine itself as a variable too, alongside precision, KV-cache type and speculative decoding, and those are the dimensions that carried almost all the gain. It also finds draft models the engines don't know about: neither tool looks beyond the settings you give it. On an RTX 4090, SGLang led the early trials and vLLM only overtook it once speculative decoding and a quantized cache were tried. Tuning the early leader alone would have thrown away the eventual winner.
- **AIConfigurator** predicts a deployment from performance data it collected per GPU. It's very cheap because it launches nothing, but it can only answer for cards and model layers it has data for, which on these runs was none. rigtune measures instead. That costs 20–60 minutes per workload, but the answer is specific to your prompts. I also tried fitting my own predictor: it ranks the true winner at a median of 15th out of 25 measured configurations, so prediction is a filter here, never the decision ([why](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/decisions.md)).
- **The honest gap:** every result above is my own run. If you try rigtune, please post your card, model and what it picked in [Discussions](https://github.com/Aagam-Bothara/rigtune/discussions), good or bad, or [open an issue](https://github.com/Aagam-Bothara/rigtune/issues) if something broke.

## Quickstart

```bash
pip install rigtune            # 0.4: the prefix form and the Hub drafter search
pip install "vllm==0.33.0"     # ran on driver 595; 0.29.0 needs 580+; older drivers: "vllm==0.11.0" "transformers>=4.56,<5"
rigtune vllm serve Qwen/Qwen2.5-3B-Instruct        # or on its own: rigtune serve Qwen/Qwen2.5-3B-Instruct --workload chat
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-3B-Instruct","messages":[{"role":"user","content":"hi"}]}'
```

The first launch calibrates and caches the result for this machine, model, command, goal and workload. After that it serves straight away. The prefix form takes `rigtune serve`'s options before the command (`rigtune --budget 1h vllm serve ...`), enables `--speculative all` by default, and supports SGLang's `python -m sglang.launch_server ...` the same way. To tune for your own traffic, pass a sample of it with `--workload-file prompts.jsonl`, one prompt per line. For standalone `rigtune serve`, add `--speculative all` to also try a checkpoint's own MTP head, draft models, and the EAGLE3, DFlash and DSpark drafters the Hub has for it.

To skip the calibration on another machine with the same GPU, carry the result over: `rigtune bundle export <model> --out pick.tar.gz` packs the profile with every compiled kernel, and `rigtune bundle import pick.tar.gz` checks it against the new machine first. On fresh Modal A100s that started the pick in 135 s instead of 297 s cold ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-11/modal-bundle-e2e/)).

Optional extras:
- **Suffix decoding** needs arctic-inference built for the Python that runs vLLM: `CMAKE_ARGS="-DPython_EXECUTABLE=$(python -c 'import sys; print(sys.executable)')" python -m pip install --no-cache-dir --force-reinstall arctic-inference==0.1.1` ([why each part](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md#suffix-decoding)).
- **SGLang** can live in its own environment: set `SGLANG_PYTHON` to its `python`.
- **llama.cpp** needs `llama-server` built with CUDA, on `PATH` or in `LLAMA_SERVER`.

With Docker (built on the official vLLM image):

```bash
docker build -t rigtune .
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/.rigtune:/root/.rigtune rigtune serve Qwen/Qwen2.5-3B-Instruct
```

### Supported hardware

Linux, Python 3.10–3.14.
- **NVIDIA GPUs of compute capability 7.5 or newer** run vLLM, SGLang and llama.cpp. I've measured on an A40, A100, H100 NVL, H200, L4 and RTX 4090.
- **Older NVIDIA GPUs and x86 CPUs** run llama.cpp.
- **Never benchmarked:** vLLM-CPU and pre-Turing GPUs ([details](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md#hardware-and-engines-measured)).

Checked with vLLM 0.11.0, 0.29.0 and 0.33.0 and SGLang 0.5.19 and 0.5.23. `rigtune probe` lists them. Any other release gets a warning, not a refusal.

Opt-in calibration and serving controls: [safeguards](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/runtime-hardening.md).

## Learn more

- [docs/benchmarks.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md): every result, at a glance and in full, with methods, ablations, quality, limits and what's still unmeasured.
- [docs/usage.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md): how calibration works, workloads, objectives, every search option and the CLI.
- [docs/writeup.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/writeup.md): the design of the memory planner, calibration and the predictor, what the evidence does and doesn't support, and the roadmap.
- [docs/decisions.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/decisions.md): why each choice is the way it is, including why not just random search, with the measurement that settled it.
- [benchmarks/strategies/SUMMARY.md](https://github.com/Aagam-Bothara/rigtune/blob/main/benchmarks/strategies/SUMMARY.md): every table, regenerated from the raw JSON.
- [CONTRIBUTING.md](https://github.com/Aagam-Bothara/rigtune/blob/main/CONTRIBUTING.md): development setup, tests and adding a backend.

*rigtune used to be called PolyServe. I renamed it because a [2025 paper](https://arxiv.org/abs/2507.17769) already uses that name. Old profiles, results and settings still work ([details](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md#renamed-from-polyserve)).*

MIT licensed.
