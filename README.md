# rigtune

[![tests](https://github.com/Aagam-Bothara/rigtune/actions/workflows/tests.yml/badge.svg)](https://github.com/Aagam-Bothara/rigtune/actions/workflows/tests.yml) [![PyPI](https://img.shields.io/pypi/v/rigtune)](https://pypi.org/project/rigtune/) [![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Aagam-Bothara/rigtune/blob/main/LICENSE)

**Put `rigtune` in front of your `vllm serve` command. It measures your command and changes to it on your GPU, on your prompts, and serves the fastest one it measured.**

```bash
pip install rigtune "vllm==0.33.0"
rigtune vllm serve Qwen/Qwen3.5-9B --max-model-len 32768     # your command, your flags, your port
```

I got tired of guessing serving flags. Every guide says something different, and what's fastest on one GPU is often slower on another. So I built a tool that just measures.

On an A100, that command served **1,136 tok/s against 651 for the same command without rigtune (+74%)** on held-out prompts with 8 users. It kept the bf16 weights, KV cache and context, and drafted with the model's own MTP head. The first start took 22 minutes, measuring included; the second took 105 s, against 245 s for the bare command ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/dropin-qwen9b-a100-r2/)).

## How it works

- **It measures instead of predicting.** For up to 20 minutes it launches your command and changes to it on your card: batching, memory, prefill budget, and speculative decoding, including the model's own MTP head and the drafters the Hugging Face Hub has for it. Then it serves the one with the most tok/s on your port.
- **Never measured slower than yours.** Your command is measured next to every change, and a change only wins when it's faster by more than the noise. The one exception: if your command breaks the per-token latency limit, a slower pick that meets it can win.
- **It keeps what you chose.** Your weight precision, KV-cache type and at least your context length stay, unless you pass `--quant`, `--kv-quant`, `--eval-set`, `--workload`, `--workload-file` or `--keep`.
- **Nothing breaks.** A command it can't tune runs exactly as you typed it. `--as-is` serves yours untouched, and `rigtune explain MODEL` says what changed and why.
- **Later starts are instant.** The pick is cached per machine, model, command and workload, and `rigtune bundle export` carries it, compiled kernels included, to another machine with the same GPU (135 s to start instead of 297 s cold).

## Results

Run on its own, `rigtune serve MODEL --speculative all` also chooses the engine and the weight precision. That's how these were measured: against stock vLLM, vLLM's own `auto_tune`, BentoML's llm-optimizer and the settings each engine's docs recommend, three interleaved rounds on held-out prompts, with every row's answers graded on GSM8K against stock.

| Model, card, users | rigtune tok/s | stock vLLM | best other tool or expert setting | answers vs stock (95% bound, −3 allowed) |
|---|---|---|---|---|
| Qwen3.5-35B-A3B (MoE), H200, 8 users | **2018–2076** | 912 | 934 (vLLM fp8 KV) ‡ | −2.0 points |
| Qwen3.5-9B, A100 SXM, 8 users | **1067–1071** | 565 | 581 (llm-optimizer, SGLang) | −0.9 points |
| Qwen3.5-9B, A40, 8 users | **478–479** | 252 | 262 (llm-optimizer, vLLM) | −1.16 points |
| Gemma 4 12B, A40, 8 users | **996–1143** | 175 | 667 (vLLM n-gram) | −0.83 points |
| Qwen4-35B-A3B-FP8 (MoE), H100, 64 users | **4461–4559** | 3293 | 3280 (batched tokens 16384) | 198/200 vs 198/200, −1.9 points |
| Qwen3.5-9B, A100 SXM, 32 users | **2179–2251** | 1576 | 1610 (vLLM fp8 KV) | 289/300 vs 285/300, +0.1 points |

‡ The H200 run was vLLM only, against its expert rows and stock with fp8 weights (1,233 tok/s). Answers were graded on all 1,319 GSM8K items at 8 users (300 on the H200) and on the first 200 or 300 at 32–64. auto_tune and llm-optimizer ran at 8 users only; the 32- and 64-user runs compared stock vLLM, vLLM launched bare (model and port only) and the expert settings. Qwen4 needed only `--trust-remote-code`, no Qwen4-specific code.

**What won.** On Qwen3.5 it was the model's own multi-token-prediction (MTP) head, which sits in the checkpoint and is off by default. On the H200 it added fp8 weights and an fp8 KV cache. On Qwen4 it was an fp8 KV cache, a 16,384-token prefill budget and MTP drafting one token. On Gemma it was suffix decoding, which reuses text from the prompt. Different model and card, different winner. That's the whole reason to measure instead of guess.

**It finds drafters you don't know about.** Most models have no MTP head, so rigtune searches the Hub for EAGLE3, DFlash and DSpark drafters built for your model, checks each one against what vLLM and SGLang will actually load, and sets how many tokens it guesses from the engine's own acceptance counts. On Qwen3-8B on an A100 it found a DeepSeek DSpark drafter I had never listed: **1,822 tok/s against 705 for stock vLLM (2.58×)**, and 1,682 against 710 on SGLang. That was one calibration run with ungraded answers, not a head-to-head like the table ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-11/modal-roundc-qwen3-8b/)).

**What this doesn't show:**
- **On Qwen, most of the gain is MTP.** You could turn it on yourself if you read the model card, and none of the expert rows did. A careful engineer would close much of the gap by hand.
- **The Gemma gain depends on your prompts.** Suffix decoding shines when answers copy from their context, so expect less on open-ended chat.
- **A handful of models and cards, one session each, all my own runs.** If you've got different hardware, I'd honestly love to see where it breaks.

**How it was measured.** vLLM 0.33.0 and SGLang 0.5.23; rigtune tuned on 300 Dolly prompts, and every row was measured on 300 it never saw, on the same card, in the same hour, under the same latency limits. AIConfigurator had no data for these cards or for Qwen3.5's hybrid layers, so it couldn't give an answer. Qwen3.5 thinks by default, and graded that way every row scored about 18% because answers ran out of tokens mid-thought, so rigtune grades with thinking off when the chat template has a switch. The H200 run is one command on [Modal](https://github.com/Aagam-Bothara/rigtune/blob/main/benchmarks/modal_calibrate.py), about $10, if you want to check it yourself. Raw files are in [benchmarks/sessions](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/), and every result with its method and limits, the earlier Llama 3.1 8B runs included, is in [docs/benchmarks.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md).

## When your GPU is full: overflow to a cloud API

*New in 0.5.0.*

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

It buys a latency bound at peaks without a second GPU. It doesn't save money: at those loads it costs about twice the busy GPU's rate per token ($0.44–0.49 against $0.20–0.22 per million), though less than Haiku alone ($0.55). It doesn't speed up the first token either (Haiku's p95 is about 0.85 s, the GPU's 0.2–0.7 s). The limit of 32 was set by hand from an earlier measurement on this card ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/overflow-qwen9b-haiku55-a100/)). I also tested routing each coding request between Haiku 5.5 and Sonnet 5.5: it saved 24% for two fewer of 102 tasks solved, so I didn't build it ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/router-opportunity-polyglot-py/)).

## Several GPUs: replicas that keep each conversation's cache

*New in 0.5.0.*

With `--layout auto` on two or more GPUs, rigtune also measures one engine per GPU, replicas of tensor-parallel engines (on 4+) and tensor parallelism across all of them, and serves the fastest over every load level it measured, not only the busiest. Replicas sit behind a balancer that sends each request where its prompt's prefix is already cached, so a conversation's history isn't recomputed on another GPU.

On 4 GPUs, against each engine's own multi-GPU modes (held-out traffic, one run each, no request failed). tok/s at 64 users, then at 8 users measured twice, before and after the busy phase:

| Model, GPUs, engine, traffic | rigtune | stock tensor parallel ×4 | stock data parallel ×4 |
|---|---|---|---|
| Qwen4-35B-A3B-FP8, H100, vLLM, ShareGPT chats | **7,433** · 1,635 / 1,614 | 6,092 · 1,513 / 1,695 | 5,525 · 1,128 / 1,216 |
| Qwen3.5-9B, A100, vLLM, agent sessions | **2,771** · 655 / 824 | 1,909 · 772 / 935 | 2,054 · 404 / 510 |
| Qwen3.5-9B, A100, SGLang, agent sessions | **3,027** · 682 / 911 | 2,865 · 896 / 1,144 | 2,473 · 390 / 581 (its router) |

At 64 users rigtune was 22–45% faster than vLLM's tensor parallelism and 6% faster than SGLang's, and data parallelism trailed it at every level in every run. Its median first token was lower on the H100 (257 ms against 424) and on SGLang (597 against 1,025), but higher on the vLLM A100 run (917 against 350). On the H100 it picked one engine per GPU and tied at 8 users. On the A100s it picked two replicas of tp=2, the fastest at 64 users, and lost 12–24% at 8. That's fixed in 0.6.0: the pick now weighs every load level it measured alike, and on those runs' own numbers it serves tp=4, which measured 23% faster at 8 users and 4% slower at 64. The fix itself hasn't had a GPU run yet. One model per card, one run each ([H100](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/p5-qwen4-h100x4-sharegpt/), [A100 vLLM](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/p4-qwen3.5-9b-a100x4/), [A100 SGLang](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/p4s-qwen3.5-9b-a100x4/)).

**Agents' next turns first** (new in 0.6.0). With `--max-in-flight`, `rigtune serve` lets an agent's follow-up turns jump the queue ahead of new conversations, and requests marked `X-Rigtune-Priority: background` go last. On the A100s, with 32 bulk background users beside 64 agents, agent tasks finished in 29 s median (42 s p95) against 43 s (61 s) in arrival order.

## Quickstart

```bash
pip install rigtune            # 0.6: layouts picked over every load level, agents' next turns served first
pip install "vllm==0.33.0"     # ran on driver 595; 0.29.0 needs 580+; older drivers: "vllm==0.11.0" "transformers>=4.56,<5"
rigtune vllm serve Qwen/Qwen2.5-3B-Instruct        # or on its own: rigtune serve Qwen/Qwen2.5-3B-Instruct --speculative all
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-3B-Instruct","messages":[{"role":"user","content":"hi"}]}'
```

- **See it on your own card:** `rigtune compare Qwen/Qwen3-8B --workload sharegpt --speculative all --verdict` measures rigtune's pick against stock vLLM on real chat prompts and prints a win/tie/loss verdict ([how, and how to share it](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/try-it.md)).
- **Your own traffic:** pass a sample of it with `--workload-file prompts.jsonl`, one prompt per line.
- **The prefix form** takes `rigtune serve`'s options before the command (`rigtune --budget 1h vllm serve ...`), turns on `--speculative all`, and handles SGLang's `python -m sglang.launch_server ...` the same way.
- **Another machine with the same GPU:** `rigtune bundle export <model> --out pick.tar.gz`, then `rigtune bundle import pick.tar.gz` there, which checks the machine first.
- **Suffix decoding** needs arctic-inference built for the Python that runs vLLM ([how](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md#suffix-decoding)). **SGLang** can live in its own environment: set `SGLANG_PYTHON`. **llama.cpp** needs a CUDA `llama-server` on `PATH` or in `LLAMA_SERVER`.

With Docker (built on the official vLLM image):

```bash
docker build -t rigtune .
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/.rigtune:/root/.rigtune rigtune serve Qwen/Qwen2.5-3B-Instruct
```

## How is this different from auto_tune, llm-optimizer and AIConfigurator?

- **vLLM's `auto_tune` and BentoML's llm-optimizer** sweep one engine's batching knobs under a latency target, and I ran both head to head above. rigtune also treats the engine, the precision, the KV-cache type and speculative decoding as variables, and those carried almost all the gain. It finds draft models the engines don't know about, too.
- **AIConfigurator** predicts a deployment from data it collected per GPU. It's very cheap because it launches nothing, but it can only answer for cards and model layers it has data for, which on these runs was none. rigtune's measuring costs 20–60 minutes per workload, and the answer is specific to your prompts. A predictor I fitted myself ranked the true winner a median 15th of 25, so prediction is a filter here, never the decision ([why](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/decisions.md)).

## Supported hardware

Linux, Python 3.10–3.14.
- **NVIDIA GPUs of compute capability 7.5 or newer** run vLLM, SGLang and llama.cpp. I've measured on an A40, A100, H100, H100 NVL, H200, L4 and RTX 4090.
- **Older NVIDIA GPUs and x86 CPUs** run llama.cpp.
- **Never benchmarked:** vLLM-CPU and pre-Turing GPUs ([details](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md#hardware-and-engines-measured)).

Checked with vLLM 0.11.0, 0.29.0 and 0.33.0 and SGLang 0.5.19 and 0.5.23 (`rigtune probe` lists what you have); any other release gets a warning, not a refusal. Opt-in calibration and serving controls: [safeguards](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/runtime-hardening.md).

## Learn more

- [docs/benchmarks.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md): every result, with methods, ablations, quality, limits and what's still unmeasured.
- [docs/usage.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md): how calibration works, workloads, objectives, every search option and the CLI.
- [docs/writeup.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/writeup.md) and [docs/decisions.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/decisions.md): the design, and why each choice is the way it is, with the measurement that settled it.
- [CONTRIBUTING.md](https://github.com/Aagam-Bothara/rigtune/blob/main/CONTRIBUTING.md): development setup, tests and adding a backend.

**Every result here is my own run.** If you try rigtune, please post your card, model and what it picked in [Discussions](https://github.com/Aagam-Bothara/rigtune/discussions), good or bad, or [open an issue](https://github.com/Aagam-Bothara/rigtune/issues) if something broke.

*rigtune used to be called PolyServe. I renamed it because a [2025 paper](https://arxiv.org/abs/2507.17769) already uses that name. Old profiles, results and settings still work ([details](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md#renamed-from-polyserve)).* MIT licensed.
