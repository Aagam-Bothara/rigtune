# Check rigtune on your own GPU

Every result in the README is my own run. This page is how you check one on your card, with your model, in one
command, and share what you got, good or bad.

## One command

```bash
pip install rigtune "vllm==0.33.0"   # needs a recent driver (595 ran it); older drivers: "vllm==0.11.0" "transformers>=4.56,<5"
rigtune compare Qwen/Qwen3-8B --workload sharegpt --speculative all --verdict
```

That calibrates rigtune's pick for your card on real chat prompts (ShareGPT, the dataset vLLM's and SGLang's own
serving benchmarks use), then measures the pick against stock `vllm serve` on the same prompts, the same way, and
prints a table and a verdict: win, tie or loss against each row. Stock SGLang is measured too if it's installed.
Expect 30 to 90 minutes, most of it calibration. Nothing else should use the GPU meanwhile.

Use a model that fits your card with room for its KV cache:

| Card | Try |
|---|---|
| 24 GB (RTX 3090, 4090, L4) | `Qwen/Qwen3-8B`, or `meta-llama/Llama-3.1-8B-Instruct` after `huggingface-cli login` |
| 48 GB (A40, L40S, RTX 6000) | `Qwen/Qwen3.5-9B`: rigtune tries its built-in MTP head |
| 80 GB and up (A100, H100, H200) | `Qwen/Qwen3.5-9B` or `Qwen/Qwen3.5-35B-A3B` |

On your own prompts, put a sample of them in a JSONL file (one prompt per line, or whole conversations) and pass
`--workload-file prompts.jsonl --eval-workload-file held-out.jsonl`: it calibrates on the first and measures on the
second, prompts it never saw.

## Share what you got

Post the verdict it prints in [Discussions, under Results](https://github.com/Aagam-Bothara/rigtune/discussions),
with your card, driver and vLLM version. A loss is as useful to me as a win: it shows where the search or the
measuring is wrong.

## No GPU of your own

The same two commands work on any rented GPU box. With [Modal](https://modal.com) and a checkout of this repo, one
command runs it on theirs (an A100 is about $2.70 an hour, so roughly $3 to $5):

```bash
modal run benchmarks/modal_calibrate.py --name my-check --gpu A100-80GB --hours 2 \
    --command "compare Qwen/Qwen3.5-9B --workload sharegpt --speculative all --verdict"
```

## What to expect, and when it won't help

What it found on my runs, all in the [README](../README.md#results) with their sessions:

- **One GPU, 8 users:** 1.7x to 2.3x stock on Qwen and Llama (about 6x on Gemma 4 12B, whose stock speed was
  low), mostly from speculative decoding stock leaves off. On Qwen3.5 that's the model's own MTP head; on Llama
  3.1 8B on a 4090, a 1B draft model (1,041 tok/s against 448 for stock SGLang, and stock vLLM didn't start: its
  default 131k context doesn't fit in 24 GB).
- **4 GPUs, 64 users:** 22 to 45% over stock vLLM's tensor parallelism, from picking the layout for the load.

It helps least when:

- **You already tuned your server**, especially if you turned on speculative decoding yourself.
- **Your traffic is one user at a time.** There's little to schedule and batch.
- **Your answers are open-ended and long.** Drafters guess less of them, so speculation gains less.
