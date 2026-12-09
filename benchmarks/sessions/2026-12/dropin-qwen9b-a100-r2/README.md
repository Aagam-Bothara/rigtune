# The prefix form again, after the rule fix: Qwen3.5-9B on an A100 SXM 80GB (8 Dec 2026)

The same run as [dropin-qwen9b-a100](../dropin-qwen9b-a100/), on rigtune `354461e`: a rule's drafter is now tried at
the batch the engine fits it at, so the rule for Qwen3.5's own MTP head (3 draft tokens) ran right after the command
instead of being dropped.

```bash
modal run benchmarks/modal_dropin.py --name dropin-qwen9b-a100-r2 --gpu A100-80GB --hours 1.25 \
    --command "vllm serve Qwen/Qwen3.5-9B --max-model-len 32768"
```

Modal gave an A100-SXM4-80GB this time (the first run had an A100 80GB PCIe), driver 620.70.06, vLLM 0.33.0.

## Result

Load test as in the first run: 8 users, 96 held-out Dolly prompts after 8 warm-up ones, 256 output tokens each with
`ignore_eos`, temperature 0. One run each.

| | output tok/s | p50 request latency | launch to first healthy answer |
|---|---|---|---|
| `vllm serve Qwen/Qwen3.5-9B --max-model-len 32768` | 651 | 3.14 s | 245 s |
| `rigtune vllm serve ...`, first run (calibrates) | **1,136** (+74%) | 1.74 s | 1,301 s |
| `rigtune vllm serve ...`, second run (from the cache) | **1,121** (+72%) | 1.79 s | 105 s |

The pick (`explain.txt`): the command's bf16, KV cache, context (32,768) and memory fraction (0.90) kept, 92 requests
at once instead of vLLM's default 256, and the checkpoint's MTP head drafting 3 tokens. In calibration, on Dolly
prompts at its own scored level: the command 604 tok/s, the pick 864 (+43%; confirm runs).

Calibration trials (`ledger.jsonl`), in order: the precision stage's baseline, the command (611), the MTP rule at 92
requests (833), n-gram (530), EAGLE3 from the Hub (651), MTP with one token (819), then the confirm runs. Eight trials
fit in 20 minutes (five in the first run); ten were skipped, among them the Hub's DFlash drafter and the prefill and
batch sweeps.

## What this does not show

- **How much of the change from the first run is the fix.** The card changed too (SXM against PCIe), so the two runs'
  numbers are not a comparison; each is against its own bare command on its own card.
- **One card, one model, one run of each.** Answers were not graded; MTP drafts are checked by the model.
- **Start-up is still most of the calibration.** Launches took 103–225 s each.
