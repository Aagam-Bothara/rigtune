"""Probe Anthropic's OpenAI-compatible endpoint the way rigtune's overflow uses it, before a GPU run depends on it.

  modal run benchmarks/probe_anthropic_compat.py --model claude-haiku-5-5

Runs on a Modal CPU container with the Modal secret `anthropic` (ANTHROPIC_API_KEY), so the key never leaves Modal.
Sends a handful of tiny chat completions to https://api.anthropic.com/v1/chat/completions and reports, for each: the
status, the error message on a refusal, the usage, the time to the first content token and to the end, and the
rate-limit headers. Nothing secret is printed: no request headers, no key. Costs well under a cent.

Questions it answers: does a streamed reply carry usage (stream_options.include_usage)? Is a temperature below 1
refused? Does `thinking: {"type": "disabled"}` pass through and cut the time to first token and the billed tokens?
What are the account's request and token rate limits for this model?
"""

import modal

app = modal.App("rigtune-probe-anthropic-compat")
image = modal.Image.debian_slim(python_version="3.12").pip_install("httpx")
BASE = "https://api.anthropic.com/v1"
PROMPT = "In two sentences, why does the sky look blue?"


@app.function(image=image, secrets=[modal.Secret.from_name("anthropic")], timeout=600)
def probe(model: str) -> dict:
    import json
    import os
    import time

    import httpx

    key = os.environ["ANTHROPIC_API_KEY"]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    keep = ("x-ratelimit", "retry-after", "anthropic-ratelimit", "request-id", "x-request-id")

    def limits(resp: httpx.Response) -> dict:
        return {k: v for k, v in resp.headers.items() if k.lower().startswith(keep)}

    def plain(label: str, extra: dict) -> dict:
        body = {"model": model, "max_tokens": 512, "messages": [{"role": "user", "content": PROMPT}], **extra}
        t0 = time.time()
        r = httpx.post(f"{BASE}/chat/completions", headers=headers, json=body, timeout=120)
        row = {"label": label, "status": r.status_code, "seconds": round(time.time() - t0, 2),
               "limits": limits(r)}
        try:
            data = r.json()
        except ValueError:
            data = {"raw": r.text[:300]}
        if r.status_code == 200:
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            row.update(usage=data.get("usage"), finish=(data.get("choices") or [{}])[0].get("finish_reason"),
                       reply_chars=len(msg.get("content") or ""), keys=sorted(msg))
        else:
            row["error"] = json.dumps(data)[:300]
        return row

    def streamed(label: str, extra: dict) -> dict:
        body = {"model": model, "max_tokens": 512, "stream": True, "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": PROMPT}], **extra}
        t0 = time.time()
        first = None
        usage = None
        chunks = 0
        text = ""
        with httpx.stream("POST", f"{BASE}/chat/completions", headers=headers, json=body, timeout=120) as r:
            row = {"label": label, "status": r.status_code, "limits": limits(r)}
            if r.status_code != 200:
                row["error"] = r.read().decode("utf-8", "replace")[:300]
                return row
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunks += 1
                event = json.loads(line[6:])
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if first is None:
                            first = time.time() - t0
                        text += piece
        row.update(ttft_s=round(first, 2) if first is not None else None, total_s=round(time.time() - t0, 2),
                   chunks=chunks, usage=usage, reply_chars=len(text))
        return row

    rows = [
        plain("plain, no temperature", {}),
        plain("temperature 0", {"temperature": 0}),
        plain("temperature 1", {"temperature": 1}),
        streamed("stream + include_usage", {}),
        streamed("stream + thinking disabled", {"thinking": {"type": "disabled"}}),
        plain("plain + thinking disabled", {"thinking": {"type": "disabled"}}),
        streamed("stream again (variance)", {}),
    ]
    for row in rows:
        print(json.dumps(row), flush=True)
    return {"model": model, "rows": rows}


@app.local_entrypoint()
def main(model: str = "claude-haiku-5-5") -> None:
    import json

    result = probe.remote(model)
    print(json.dumps(result, indent=2))
