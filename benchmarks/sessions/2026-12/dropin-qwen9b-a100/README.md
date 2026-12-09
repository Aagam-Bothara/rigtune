# The prefix form, end to end: Qwen3.5-9B on an A100 80GB PCIe (8 Dec 2026)

The first run of `rigtune vllm serve ...` on hardware: the drop-in as a user types it, cold and then warm, and the
same command run bare, each under the same load test.

```bash
modal run benchmarks/modal_dropin.py --name dropin-qwen9b-a100 --gpu A100-80GB --hours 1.25 \
    --command "vllm serve Qwen/Qwen3.5-9B --max-model-len 32768"
```

rigtune at `d524ed1` (the drop-in keeps the command's precision, KV cache and context, aims for the most tok/s, tries
every speculation method, 20-minute budget), vLLM 0.33.0 (the `vllm/vllm-openai:v0.33.0` image), driver 620.70.06, on
Modal. Weights from the volume's Hugging Face cache; rigtune's home empty at the start (no profile, no kernel cache).

## Result

Load test: 8 users, 96 held-out Dolly prompts (`dolly-heldout.jsonl`, offset 300, which calibration never sees) after
8 warm-up ones, 256 output tokens each with `ignore_eos`, `/v1/completions`, temperature 0. One run each.

| | output tok/s | p50 request latency | launch to first healthy answer |
|---|---|---|---|
| `vllm serve Qwen/Qwen3.5-9B --max-model-len 32768` | 626 | 3.26 s | 245 s |
| `rigtune vllm serve ...`, first run (calibrates) | **893** (+43%) | 2.26 s | 1,251 s |
| `rigtune vllm serve ...`, second run (from the cache) | **894** (+43%) | 2.27 s | 105 s |

The pick (`explain.txt`): bf16 kept, KV cache kept, context 32,768 → 65,536 (kept: at least the command's), 64
requests at once instead of vLLM's default 256, memory fraction 0.95, and the checkpoint's own MTP head with one
draft token. In calibration, on Dolly prompts at its own scored level: the command 578 tok/s, the pick 714 (+23%).

## What this does not show

- **The budget cut the search short.** Five search trials and two confirm runs fit in 20 minutes; 13 were skipped
  (`ledger.jsonl`), among them MTP with three draft tokens, the Hub's DFlash drafter, a shorter EAGLE3 setting, the
  batch and the prefill sweeps. November's full calibration of this model (A100 SXM, Dolly) reached 1.89× stock.
- **Start-up is the cost.** Each launch took 136–238 s to answer: vLLM's engine init 63–147 s (torch.compile 22–31 s,
  CUDA graphs 13–28 s), weights 8–15 s, and about 55–75 s of process start, imports and API server. Stopping an engine
  took about 1 s.
- **One card, one model, one run of each.** Answers were not graded; MTP drafts are checked by the model.
- **An A100 PCIe,** not the SXM card of the November table.

Files: `results.json` (the table), `run.log`, `explain.txt`, `profile.json`, `ledger.jsonl` (every trial, with its
start-up record), the three servers' logs, and each trial's engine log in `logs/`.
