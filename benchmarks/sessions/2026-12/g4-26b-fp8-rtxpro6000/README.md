# Gemma 4 26B-A4B FP8 on an RTX PRO 6000 Blackwell (Server Edition), long prompts (16 Dec 2026)

`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` on vLLM 0.33.0, one card on Modal, for a user with prefill-heavy traffic.
rigtune's first runs on a Blackwell card and with this model.

## Real reports: what to quote (`reports/`)

510 US government reports (`ccdv/govreport-summarization`, test split), each cut to about 8,000 tokens and asked for a
summary. 64 users, 170 requests a round, three rounds a setup, one start each, through `rigtune recipes run` (branch
p5-cache at `603d379`, its first run on a GPU). Answers graded on 300 GSM8K questions against stock.

| setup | tok/s (3 rounds) | against stock | first token p50 / p95 | GSM8K |
|---|---|---|---|---|
| `vllm serve MODEL` | 960, 968, 971 | | 1.0 / 14.1 s | 292 of 300, the reference |
| fp8 KV cache | 1,274, 1,286, 1,294 | **+33%** | 0.8 / 10.6 s | 291: -0.3 points, could be -2.1 |
| fp8 KV cache + GPU n-gram drafting | 1,626, 1,662, 1,649 | +70% | 0.8 / 10.8 s | 289: -1.0, could be -3.1, over the 3-point limit |

- **The fp8 KV cache is the solid part:** one setting, no request failed, and the answers hold. The cache was never full (46% at most for
  stock), so the gain is less memory to read and write per token, in the prompt and in the answer.
- **The drafting part depends on the text.** A summary copies from its report. More questions are needed to say its answers hold.
- GSM8K prompts are short: they do not show that answers about long documents are unchanged. This run did not record
  whether answers repeat themselves; `recipes` does since `864811d`.

`recipes.json` holds the commands, `make_reports.py` makes the prompts. 1,469 s of GPU time, about $1.40.

## Made-up prompts: do not quote (`synthetic/`)

`rigtune compare MODEL --workload long-concurrent --speculative all --budget 55m --bare-stock --repeats 2 --verdict` (rigtune
0.6.1) tuned for 55 minutes and picked the fp8 KV cache with n-gram drafting, then measured 1,203 tok/s against 722 for
stock (+66.5%). **248 of 248 of its answers were loops, and 250 of 254 of stock's:** the preset's prompts are random words.
Drafting from text already seen accepts loops easily, so the gain is flattered. The verdict called the answers the same,
since the stock row looped as well; it now has a note.

What carries over: p95 of the first token fell from 15.2 to 11.7 s with the fp8 KV cache in every trial that had it, and
real reports showed the same. The search never tried the fp8 KV cache without drafting. `--speculative all` found EAGLE-3,
DFlash and DSpark drafters on the Hub for this repackaged checkpoint, but not Google's own assistant. 4,929 s, about $4.65.
