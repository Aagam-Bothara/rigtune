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

- **It measures instead of predicting.** For up to 20 minutes it launches your command and changes to it on your card: batching, memory, prefill budget, and speculative decoding, including the model's own MTP head and Hub drafters. Then it serves the one with the most tok/s on your port.
- **Never measured slower than yours.** Your command is measured next to every change, and a change wins only when it's faster by more than the noise — except when your command breaks the per-token latency limit, where a slower pick that meets it can win.
- **It keeps what you chose.** Weight precision, KV-cache type and at least your context length stay, unless you pass `--quant`, `--kv-quant`, `--eval-set`, `--workload`, `--workload-file` or `--keep`.
- **Nothing breaks.** Commands it can't tune run as typed (`--as-is` serves yours untouched; `rigtune explain MODEL` shows what changed). Picks cache per machine, model, command and workload, and `rigtune bundle export` carries them, compiled kernels included, to another machine with the same GPU (135 s vs 297 s cold).

## Results

Run on its own, `rigtune serve MODEL --speculative all` also chooses the engine and weight precision. Measured against stock vLLM, vLLM's `auto_tune`, BentoML's llm-optimizer and each engine's doc-recommended settings, three interleaved rounds on held-out Dolly prompts, with answers graded on GSM8K against stock:

| Model, card, users | rigtune tok/s | stock vLLM | best other tool or expert setting | answers vs stock (95% bound, −3 allowed) |
|---|---|---|---|---|
| Qwen3.5-35B-A3B (MoE), H200, 8 users | **2018–2076** | 912 | 934 (vLLM fp8 KV) ‡ | −2.0 points |
| Qwen3.5-9B, A100 SXM, 8 users | **1067–1071** | 565 | 581 (llm-optimizer, SGLang) | −0.9 points |
| Qwen3.5-9B, A40, 8 users | **478–479** | 252 | 262 (llm-optimizer, vLLM) | −1.16 points |
| Gemma 4 12B, A40, 8 users | **996–1143** | 175 | 667 (vLLM n-gram) | −0.83 points |
| Qwen4-35B-A3B-FP8 (MoE), H100, 64 users | **4461–4559** | 3293 | 3280 (batched tokens 16384) | 198/200 vs 198/200, −1.9 points |
| Qwen3.5-9B, A100 SXM, 32 users | **2179–2251** | 1576 | 1610 (vLLM fp8 KV) | 289/300 vs 285/300, +0.1 points |

‡ H200 was vLLM only, against expert rows and stock fp8 (1,233 tok/s). GSM8K used all 1,319 items at 8 users (300 on H200) and 200–300 at 32–64. `auto_tune` and llm-optimizer ran at 8 users only. Qwen4 needed only `--trust-remote-code`.

**What won.** On Qwen3.5 it was the checkpoint's own MTP head (off by default); on H200 it added fp8 weights and fp8 KV cache; on Qwen4 it was fp8 KV cache, 16,384 batched tokens and 1-token MTP; on Gemma 12B it was suffix decoding. For models without MTP, rigtune searches the Hub for EAGLE3, DFlash and DSpark drafters: on Qwen3-8B (A100), it found an unlisted DSpark drafter (**1,822 vs 705 tok/s** stock vLLM, 2.58×; one calibration run, answers ungraded; [session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-11/modal-roundc-qwen3-8b/)).

**What this doesn't show:**
- **On Qwen, most of the gain is MTP.** You could turn it on yourself if you read the model card, and none of the expert rows did. A careful engineer would close much of the gap by hand.
- **The Gemma 12B gain depends on your prompts.** Suffix decoding shines when answers copy from their context, so expect less on open-ended chat.
- **A handful of models and cards, one session each, all my own runs.** Raw files: [benchmarks/sessions](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/); methods and limits: [docs/benchmarks.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md).

**How it was measured.** vLLM 0.33.0 and SGLang 0.5.23; tuned on 300 Dolly prompts and measured on 300 held-out prompts on the same card, same hour, same latency limits (thinking off where the chat template has a switch; AIConfigurator had no data for these cards or Qwen3.5's hybrid layers). The H200 run is one command on [Modal](https://github.com/Aagam-Bothara/rigtune/blob/main/benchmarks/modal_calibrate.py) (~$10).

### Comparing your own recipes (`rigtune recipes run`)

Give one JSON file of jobs and server commands; each starts once as written and runs every job, with optional `--check-answers gsm8k` and `--improve JOB` (`--improve` has not run on a GPU). On an RTX PRO 6000 Blackwell serving Gemma 4 26B-A4B FP8 over 510 real ~8,000-token US government reports at 64 users (3 rounds), the fp8-KV recipe (`--kv-cache-dtype fp8` with `--max-model-len 32768 --max-num-seqs 256 --gpu-memory-utilization 0.95`) ran **1,274–1,294 tok/s vs 960–971 stock (+33%)**, cut p95 first token from 14.1 to 10.6 s, and held GSM8K (291/300 vs 292/300, bound −2.1). Adding GPU n-gram drafting reached 1,626–1,662 tok/s (+70%) but missed the −3 GSM8K bound (289/300, −3.1) and relies on summaries copying from the report; short GSM8K prompts do not prove long-document answers hold ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/g4-26b-fp8-rtxpro6000/)).

## When your GPU is full: overflow to a cloud API

`rigtune serve` keeps your GPU within its latency limits and sends excess requests to any OpenAI-compatible API. `X-Rigtune-Policy: local-only` stays local; remote refusals fall back locally.

```bash
rigtune serve Qwen/Qwen3.5-9B --spillover-endpoint https://api.anthropic.com/v1@claude-haiku-5-5 \
  --spillover-key-env ANTHROPIC_API_KEY --spillover-omit temperature --spillover-max-local 32
```

On one A100 serving Qwen3.5-9B, up to 32 local requests and the rest to Claude Haiku 5.5 (3 interleaved rounds, 5,616 requests, none failed):

| | GPU alone | GPU + overflow to Haiku 5.5 |
|---|---|---|
| 64 / 96 users: p95 time to whole answer | 9.6 s / 13.4 s | **5.5 s / 5.2 s** |
| 96 users: output tok/s | 3,730 | **8,808** |
| GSM8K, 200 items at 64 users | 189/200 | **194/200** |

It buys a latency bound at peaks without a second GPU. It doesn't save money ($0.44–0.49/M vs $0.20–0.22/M busy GPU; Haiku alone $0.55) or speed up first token (Haiku p95 ~0.85 s vs GPU 0.2–0.7 s), and the limit of 32 was set by hand from an earlier measurement on this card ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/overflow-qwen9b-haiku55-a100/)). Coding routing between Haiku 5.5 and Sonnet 5.5 saved 24% for two fewer of 102 tasks solved, so I didn't build it ([session](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/router-opportunity-polyglot-py/)).

## Several GPUs, big models and Hub picks

With `--layout auto` on 2+ GPUs, rigtune compares one engine per GPU, replicas of tensor-parallel engines (on 4+) and tensor parallelism across all GPUs, serving the fastest over every load level it measured, not only the busiest, behind a prefix-aware balancer. On 4 GPUs (held-out traffic, one run each, no failures; tok/s at 64 users, then 8 users before/after):

| Model, GPUs, engine, traffic | rigtune | stock tensor parallel ×4 | stock data parallel ×4 |
|---|---|---|---|
| Qwen4-35B-A3B-FP8, H200, vLLM, ShareGPT chats | **7,433** · 1,635 / 1,614 | 6,092 · 1,513 / 1,695 | 5,525 · 1,128 / 1,216 |
| Qwen3.5-9B, A100, vLLM, agent sessions | **2,771** · 655 / 824 | 1,909 · 772 / 935 | 2,054 · 404 / 510 |
| Qwen3.5-9B, A100, SGLang, agent sessions | **3,027** · 682 / 911 | 2,865 · 896 / 1,144 | 2,473 · 390 / 581 (its router) |

At 64 users rigtune beat vLLM TP by 22–45% and SGLang by 6%, and DP trailed everywhere; median first token was lower on H200 (257 vs 424 ms) and SGLang (597 vs 1,025 ms), higher on vLLM A100 (917 vs 350 ms). On the A100s the 0.5 pick (two tp=2 replicas) lost 12–24% at 8 users; on those runs' own numbers 0.6.0's even-weight pick serves tp=4, 23% faster at 8 users and 4% slower at 64 (not yet re-run on a GPU; [H200](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/p5-qwen4-h100x4-sharegpt/), [A100 vLLM](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/p4-qwen3.5-9b-a100x4/), [A100 SGLang](https://github.com/Aagam-Bothara/rigtune/tree/main/benchmarks/sessions/2026-12/p4s-qwen3.5-9b-a100x4/)). With `--max-in-flight`, agents' follow-up turns jump the queue ahead of new tasks and `X-Rigtune-Priority: background` goes last (64 agents beside 32 background users on 4× A100: 29 s median / 42 s p95 vs 43 s / 61 s).

**Also new in 0.7 (not yet run on a GPU):** `rigtune search`/`push`/`pull` for Hub picks (not yet run on a GPU or against the real Hub; verifies fit and pins, refuses third-party drafts without `--allow-third-party-draft`, and recommends a pick only if it beats yours beyond noise — per GPU if wider — or if yours fails or misses limits; [docs/hub.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/hub.md)); `rigtune tune-agents` to measure how many concurrent agents finish within a deadline; multi-GPU calibration for models too big for one GPU, DeepSeek MLA sizing, and engine/model-checked DCP or attention-DP splits; replica `--kv-tier auto` with restart RAM checks; and `--routing sticky` (off by default; simulated only).

## Quickstart

```bash
pip install rigtune            # 0.7: recipes run, tune-agents, Hub push/pull, big models, --fast, req_s, MoE tables
pip install "vllm==0.33.0"     # ran on driver 595; 0.29.0 needs 580+; older drivers: "vllm==0.11.0" "transformers>=4.56,<5"
rigtune vllm serve Qwen/Qwen2.5-3B-Instruct        # or: rigtune serve Qwen/Qwen2.5-3B-Instruct --speculative all
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-3B-Instruct","messages":[{"role":"user","content":"hi"}]}'
```

- **Compare on your card:** `rigtune compare Qwen/Qwen3-8B --workload sharegpt --speculative all --verdict` ([try it](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/try-it.md)), or `rigtune recipes run recipes.json MODEL` for your own commands.
- **Your own traffic & prefix form:** `--workload-file prompts.jsonl` (one prompt per line); prefix form takes options before the command (`rigtune --budget 1h vllm serve ...`), enables `--speculative all`, and handles SGLang the same way.
- **Short answers (classifiers):** `--workload classify-shared --optimise req_s`, or per-line `max_tokens`, `labels` and `deadline_ms` in `--workload-file`; `--fast` tries a shorter single-GPU search and `--text-only` serves a multimodal model's text half (none yet run on a GPU; [usage](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md)).
- **Move a pick to another machine:** `rigtune bundle export <model> --out pick.tar.gz` and `rigtune bundle import pick.tar.gz`.
- **Extras:** suffix decoding needs arctic-inference ([how](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md#suffix-decoding)); SGLang can use `SGLANG_PYTHON`; llama.cpp needs a CUDA `llama-server` on `PATH` or `LLAMA_SERVER`.

With Docker (built on the official vLLM image):

```bash
docker build -t rigtune .
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/.rigtune:/root/.rigtune rigtune serve Qwen/Qwen2.5-3B-Instruct
```

## How is this different from auto_tune, llm-optimizer and AIConfigurator?

- **`auto_tune` and llm-optimizer** sweep one engine's batching knobs; rigtune also varies engine, precision, KV-cache type and speculative decoding, and finds Hub drafters.
- **AIConfigurator** predicts without launching, but only where it has per-GPU layer data (none here). rigtune measures 20–60 minutes on your prompts; my own fitted predictor ranked the true winner a median 15th of 25 ([why](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/decisions.md)).

## Supported hardware & learn more

Linux, Python 3.10–3.14. **NVIDIA cc ≥ 7.5** runs vLLM, SGLang and llama.cpp (measured on A40, A100, H100, H100 NVL, H200, L4, RTX 4090 and RTX PRO 6000 Blackwell). **Older NVIDIA GPUs and x86 CPUs** run llama.cpp; **never benchmarked:** vLLM-CPU and pre-Turing GPUs ([details](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md#hardware-and-engines-measured)). Checked with vLLM 0.11.0, 0.29.0 and 0.33.0 and SGLang 0.5.19 and 0.5.23 (`rigtune probe`); opt-in controls in [docs/runtime-hardening.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/runtime-hardening.md).

- [docs/benchmarks.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/benchmarks.md) · [docs/usage.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md) · [docs/hub.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/hub.md) · [docs/writeup.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/writeup.md) · [docs/decisions.md](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/decisions.md) · [CONTRIBUTING.md](https://github.com/Aagam-Bothara/rigtune/blob/main/CONTRIBUTING.md)

**Every result here is my own run.** Post your card, model and pick in [Discussions](https://github.com/Aagam-Bothara/rigtune/discussions) or [open an issue](https://github.com/Aagam-Bothara/rigtune/issues). *Formerly PolyServe (renamed for a [2025 paper](https://arxiv.org/abs/2507.17769); old profiles still work, [details](https://github.com/Aagam-Bothara/rigtune/blob/main/docs/usage.md#renamed-from-polyserve)).* MIT licensed.
