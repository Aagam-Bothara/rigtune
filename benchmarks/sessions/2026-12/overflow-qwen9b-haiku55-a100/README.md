# Overflow to Claude Haiku 5.5: Qwen3.5-9B on an A100 at 16-96 users (10 Dec 2026)

```bash
modal run --detach benchmarks/modal_overflow.py --name overflow-qwen9b-haiku55-a100 --spawn
modal run --detach benchmarks/modal_overflow.py --name overflow-qwen9b-haiku55-a100-answers \
    --source-run overflow-qwen9b-haiku55-a100 --rounds 0 --check-items 200 --hours 1.5 --spawn
python benchmarks/overflow_grade.py answers.jsonl --items 200
```

`rigtune serve Qwen/Qwen3.5-9B` with `--spillover-endpoint https://api.anthropic.com/v1@claude-haiku-5-5`: up to 32
requests at a time on the local engine, every request past that sent to Claude Haiku 5.5 through Anthropic's
OpenAI-compatible endpoint, with `temperature` left out of it (Haiku 5.5 refuses a temperature) and thinking turned off
on it, as it is on the local model. rigtune at `d86ac17`/`7d300a3`, vLLM 0.33.0, one A100-SXM4-80GB on Modal.

The 9 Dec pick for this model was made on an A100 PCIe; `serve --profile` refused it on this SXM card
(`profile-refused.log`), so `rigtune serve --workload chat --speculative all` calibrated here first: 22 trials in 49
minutes (`calibrate-and-serve.log`), picking `vllm/bf16/ctx16384/b138/gmu0.95/sd=mtp:3` (1,059 tok/s at 8 users,
re-measured).

**The load.** Three rows, measured in turn at each level, over three interleaved rounds (the row order rotates):
- **GPU only:** the same proxy with every request marked `X-Rigtune-Policy: local-only`, so nothing leaves the GPU;
  requests past what it can batch wait their turn.
- **GPU + overflow:** the same proxy, unmarked.
- **Haiku 5.5 only:** Anthropic's endpoint directly, with the same request edits.

Each user sends 3 held-out Dolly prompts (never seen by calibration) one after another as streamed chat completions,
`max_tokens` 512, natural stop, temperature 0 where the model takes it, thinking off on both models. Every request's
time to first token, total time, route and the token usage the server reported is in `requests.jsonl`: 5,616 requests,
0 failed, all with usage.

## Result

Medians of the three rounds, with the range in brackets (`results.json`). The GPU's limit is 32 requests at a time,
so at 64 and 96 users the overflow row sends the rest to Haiku.

| Users | Row | Sent to Haiku | p95 first token (s) | p95 whole answer (s) | Output tok/s | $ per 1M output tokens |
|---|---|---|---|---|---|---|
| 16 | GPU only | 0% | 0.19 (0.17-0.25) | 4.6 (4.6-4.7) | 1,662 (1,468-1,663) | 0.45 (0.45-0.51) |
| 16 | GPU + overflow | 0% | 0.19 (0.17-0.21) | 4.7 (4.5-4.7) | 1,653 (1,482-1,668) | 0.45 (0.45-0.50) |
| 16 | Haiku 5.5 only | all | 0.84 (0.64-0.90) | 3.8 (3.8-3.9) | 1,730 (1,488-1,780) | 0.54 (0.53-0.58) |
| 32 | GPU only | 0% | 0.27 (0.27-0.33) | 5.9 (5.7-6.2) | 2,525 (2,479-2,660) | 0.30 (0.28-0.30) |
| 32 | GPU + overflow | 0% | 0.26 (0.25-0.33) | 5.9 (5.7-6.0) | 2,516 (2,484-2,685) | 0.30 (0.28-0.30) |
| 32 | Haiku 5.5 only | all | 0.87 (0.83-0.89) | 3.8 (3.8-3.9) | 3,295 (3,050-3,325) | 0.55 (0.52-0.57) |
| 64 | GPU only | 0% | 0.49 (0.40-0.64) | 9.6 (9.3-9.7) | 3,392 (3,352-3,431) | 0.22 (0.22-0.22) |
| 64 | **GPU + overflow** | 60% | 0.79 (0.73-0.80) | **5.5 (5.3-5.7)** | **5,917 (5,844-5,919)** | 0.44 (0.44-0.44) |
| 64 | Haiku 5.5 only | all | 0.83 (0.83-0.91) | 4.0 (3.9-4.1) | 6,283 (5,177-6,494) | 0.55 (0.55-0.55) |
| 96 | GPU only | 0% | 0.67 (0.65-0.82) | 13.4 (13.2-13.7) | 3,730 (3,720-3,738) | 0.20 (0.20-0.20) |
| 96 | **GPU + overflow** | 74% | 0.89 (0.87-1.06) | **5.2 (5.0-5.3)** | **8,808 (8,591-8,925)** | 0.49 (0.48-0.49) |
| 96 | Haiku 5.5 only | all | 0.87 (0.85-0.92) | 4.1 (4.0-4.1) | 9,349 (9,230-9,404) | 0.55 (0.55-0.55) |

Cost: the GPU at Modal's A100 80 GB list price, $2.69 an hour (GPU only; CPU and memory are billed on top), for the
seconds each row ran, plus Haiku 5.5 at $0.10 / $0.50 per 1M input / output tokens on the usage it reported.

**Answers** (`answers.jsonl`, graded by `overflow_grade.py` with rigtune's GSM8K grader): the first 200 GSM8K items
through each row at 64 users, greedy where the model takes it, thinking off, at most 1,024 tokens.

| Row | Right | Cut off at 1,024 tokens |
|---|---|---|
| GPU only (Qwen3.5-9B) | 189 of 200 (94.5%) | 3 |
| GPU + overflow | 194 of 200 (97.0%): 63 of 65 on the GPU, 131 of 135 on Haiku | 1 |
| Haiku 5.5 only | 196 of 200 (98.0%) | 0 |

## What this shows

- **Below the limit, nothing leaves the GPU,** and its first token is about three times as fast as Haiku's (p95 0.19-0.27 s
  against 0.84-0.87 s).
- **At two and three times the limit, the overflow holds the whole answer's p95 at 5.2-5.5 s,** where the GPU alone
  queues to 9.6 s at 64 users and 13.4 s at 96, and serves 1.7x and 2.4x the tokens per second, with no failed request.
- **Answers did not get worse:** the overflow row scored 97.0% against 94.5% for the GPU alone, since most of its
  answers came from the stronger model.

## What this does not show

- **Cheaper serving.** Counting the GPU only for the seconds it was busy, the GPU alone is the cheapest row at every
  level ($0.20-0.22 per 1M output tokens at 64-96 users, while it queues), the overflow costs about twice that, and
  Haiku alone $0.55. A GPU rented around the clock costs the same when idle: at low average use, Haiku 5.5 alone is
  cheaper than the GPU. The overflow's case is a latency bound at peaks without a second GPU, and requests that must
  stay local (`X-Rigtune-Policy: local-only`), not a lower bill.
- **A faster first token under overflow.** A spilled request's first token comes from Haiku, so the overflow row's
  p95 first token (0.79-0.89 s) is worse than the GPU's alone (0.49-0.67 s) at the same load. The gain is in whole
  answers and capacity.
- **A better row than Haiku alone on latency.** Haiku alone finished whole answers faster than the overflow at every
  load (p95 3.8-4.1 s), because it streams faster per request than a 9B on a busy A100.
- **rigtune's own default limit.** The limit was set to 32 by hand (`--spillover-max-local 32`), where the 9 Dec run
  measured this pick within its limits (p95 time to first token 432 ms at 32 users). The profile calibrated here
  records 8, the most its calibration measured, which is what `--spillover-max-local measured` would use: too few for
  this card.
- **More than one shape of traffic.** Single-turn chat prompts, one model, one card, one remote, three rounds. Prompt
  caching played no part (Anthropic's OpenAI-compatible layer does not support it), and Anthropic documents that
  layer as meant for testing and comparison, not as a long-term production path.
- **The same answers.** The GPU and Haiku are different models: the answer check shows accuracy held, not that
  spilled answers match the local model's.

Cost of the session: about $3.05 of A100 time for the main run (68 minutes, calibration included), $0.48 of Haiku 5.5
for 1.77M output tokens, and well under $1 for the answer run.
