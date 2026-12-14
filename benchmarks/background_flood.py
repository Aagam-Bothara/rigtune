"""Load an OpenAI-compatible server with bulk work beside the agents being measured: closed-loop users, each sending
one long prompt after another, marked `X-Rigtune-Priority: background`, for a fixed time.

The scheduler arm of the paid run starts `rigtune serve --max-in-flight N` once with `--queue-order fifo` and once
with `--queue-order priority`, runs this beside benchmarks/measure_endpoint.py's agent sessions
(`--finish-sessions`), and compares the agents' task times at the same cap; this reports what the bulk work got.

  python benchmarks/background_flood.py --url http://127.0.0.1:8000 --model Qwen/Qwen3-8B --users 16 \
      --prompt-words 3000 --max-tokens 256 --duration 900 --out flood.json

A user stops sending at the deadline, or as soon as --stop-file exists (the harness creates it when the agents'
measurement ends); its request in flight then finishes, and the results are written. A refused request (429: the queue was
full, or it waited too long) is counted and sent again after a second. Every prompt is drawn afresh, so the engine's
prefix cache serves none of them, as with documents arriving to be summarised.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

WORDS = ("report quarter revenue customer shipment delay invoice region forecast margin contract supplier audit "
         "policy claim balance ledger payment schedule inventory warehouse order return refund service ticket "
         "incident outage release version branch review meeting summary decision action owner deadline budget "
         "estimate risk issue status update team project milestone metric target growth churn segment").split()


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", required=True, help="the server's base URL, without /v1")
    p.add_argument("--model", required=True, help="the model name the server serves")
    p.add_argument("--users", type=int, default=16, help="requests kept in flight")
    p.add_argument("--prompt-words", type=int, default=3000, help="words in each prompt (about as many tokens)")
    p.add_argument("--max-tokens", type=int, default=256, help="tokens each answer runs to")
    p.add_argument("--duration", type=float, required=True, help="seconds to keep sending, at most")
    p.add_argument("--stop-file", type=Path, help="stop sending once this file exists (checked between requests "
                                                  "and every half second while a refusal is waited out)")
    p.add_argument("--priority", default="background",
                   help="the X-Rigtune-Priority header to send, or `none` for no header")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds a request may take")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.users < 1 or a.prompt_words < 1 or a.max_tokens < 1 or not a.duration > 0:
        p.error("--users, --prompt-words, --max-tokens and --duration must be above 0")
    return a


def _rank(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 3)


async def flood(a: argparse.Namespace) -> Dict[str, Any]:
    from rigtune.calibrate.measure import _client, _one_request
    from rigtune.calibrate.tokens import TokenCounter

    counter = TokenCounter()  # counts from the stream's usage, or its chunks
    url = a.url.rstrip("/") + "/v1/chat/completions"
    headers = {} if a.priority.lower() == "none" else {"X-Rigtune-Priority": a.priority}
    rng = random.Random(a.seed)
    outcomes: List[Any] = []
    refused = 0

    async with _client(a.users, headers=headers) as client:
        t0 = time.monotonic()  # once the client is made: that can take a second (its TLS context)
        deadline = t0 + a.duration

        def going() -> bool:
            return time.monotonic() < deadline and not (a.stop_file is not None and a.stop_file.exists())

        async def user() -> None:
            nonlocal refused
            while going():
                text = " ".join(rng.choice(WORDS) for _ in range(a.prompt_words))
                body = {"model": a.model, "max_tokens": a.max_tokens, "temperature": 0.0, "stream": True,
                        "ignore_eos": True, "stream_options": {"include_usage": True},
                        "messages": [{"role": "user", "content": f"Summarise these notes in a paragraph. {text}"}]}
                out = await _one_request(client, url, body, a.timeout, counter)
                if not out.ok and (out.error or "").startswith("HTTP 429"):
                    refused += 1
                    for _ in range(2):  # Retry-After: 1, in halves, so a stop is seen
                        if not going():
                            break
                        await asyncio.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
                    continue
                outcomes.append(out)

        await asyncio.gather(*(user() for _ in range(a.users)))
    wall = time.monotonic() - t0
    ok = [o for o in outcomes if o.ok]
    tokens = sum(o.tokens for o in ok)
    return {"url": a.url, "model": a.model, "users": a.users, "prompt_words": a.prompt_words,
            "max_tokens": a.max_tokens, "priority": a.priority, "duration_s": a.duration, "wall_s": round(wall, 2),
            "stopped_by_file": a.stop_file is not None and a.stop_file.exists(),
            "requests": len(outcomes), "ok": len(ok), "failed": len(outcomes) - len(ok), "refused_429": refused,
            "output_tokens": tokens, "tok_s": round(tokens / wall, 1) if wall > 0 else 0.0,
            # measured by the client: a request's wait in the server's queue is in its time to first token
            "ttft_p50_s": _rank([o.ttft_s for o in ok], 0.5), "ttft_p95_s": _rank([o.ttft_s for o in ok], 0.95),
            "latency_p50_s": _rank([o.duration_s for o in ok], 0.5),
            "latency_p95_s": _rank([o.duration_s for o in ok], 0.95),
            "latency_mean_s": round(statistics.fmean(o.duration_s for o in ok), 3) if ok else None,
            "errors": list(dict.fromkeys((o.error or "")[:200] for o in outcomes if not o.ok and o.error))[:3]}


def main(argv: Optional[List[str]] = None) -> int:
    a = parse(argv)
    result = asyncio.run(flood(a))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"background flood: {result['ok']} answered, {result['failed']} failed, {result['refused_429']} refused "
          f"(429), {result['tok_s']:.0f} tok/s, latency p95 {result['latency_p95_s']} s", flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
