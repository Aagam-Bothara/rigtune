"""The context a workload file needs (review items A and B): each request's own prompt plus its own cap, the largest
over requests, never the longest prompt plus the largest cap of two different requests. A line or request without a
cap is sent at the workload's own cap, as before. Agent traces cached by 0.7 keep their names and fingerprints, and
plan exactly as at c12f847 unless one request's own prompt and cap need more."""

from __future__ import annotations

import asyncio
import json

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import datasets
from rigtune.calibrate import measure as M
from rigtune.calibrate.workload import CTX_HEADROOM, workload_from_file
from rigtune.ledger import workload_summary

QWEN3_8B_MAX = 40960


def _trace(path, long_words, short_cap, long_cap, n=8):
    """The agent-trace shape: a long first request, a follow-up, and a short request, each with its own cap."""
    lines = []
    for k in range(n):
        sys_msg = {"role": "system", "content": "You are a careful coding agent. " * 20}
        big = {"role": "user", "content": ("token " * long_words) + f"task {k}"}
        small = {"role": "user", "content": f"short step {k}"}
        lines.append({"session": f"a{k}", "requests": [
            {"messages": [sys_msg, big], "max_tokens": long_cap},
            {"messages": [sys_msg, big, {"role": "assistant", "content": "ok"}, small], "max_tokens": 64},
            {"messages": [sys_msg, small], "max_tokens": short_cap}]})
    # Bytes, not text: written as text, Windows would end each line with \r\n and the file's hash, which names the
    # workload, would differ from Linux's.
    path.write_bytes("".join(json.dumps(x) + "\n" for x in lines).encode("utf-8"))
    datasets.pool.cache_clear()
    return path


def test_a_0_7_agent_trace_plans_names_and_fingerprints_exactly_as_at_c12f847(tmp_path):
    # Measured with c12f847's code on these very bytes.
    wl = workload_from_file(_trace(tmp_path / "trace07.jsonl", 2000, 300, 400))
    assert wl.name == "file-trace07-f9ce4806-sessions-explicit"
    assert workload_summary(wl)["fingerprint"] == "b93d23c07dabb4fb8c81a992ccbe13ab37c0275465ec95cd1257bddd044a11b6"
    assert (wl.min_ctx, wl.decode_tokens, wl.prefill_tokens) == (3904, 512, 3328)


def test_a_long_prompt_and_a_short_request_with_a_large_cap_still_fit_a_40k_model(tmp_path):
    # c12f847 planned 29,504; adding the longest prompt to the largest cap asked for 45,376, past Qwen3-8B's 40,960.
    wl = workload_from_file(_trace(tmp_path / "qwen.jsonl", 19000, 16384, 1024))
    assert wl.name == "file-qwen-bf0df8c3-sessions-explicit" and wl.decode_tokens == 512
    # The long first request's own prompt, 28,695 tokens at 4 characters a token, plus its own cap of 1,024: more than
    # the room c12f847 planned (28,928 + 512), so that is the plan; the short request's 16,384 never adds to it.
    assert wl.min_ctx == 28695 + 1024 + CTX_HEADROOM == 29783 < QWEN3_8B_MAX


def _flat(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def test_a_flat_files_uncapped_lines_keep_the_workloads_cap_and_its_context_is_planned_per_line(tmp_path):
    long_text = "word " * 4000  # about 5,000 tokens, uncapped
    lines = [{"prompt": long_text + f"q{k}"} for k in range(10)] + [{"prompt": "short", "max_tokens": 4096}]
    wl = workload_from_file(_flat(tmp_path / "f.jsonl", lines))
    assert wl.decode_tokens == 512  # the fallback, as before
    assert wl.min_ctx == max(wl.prefill_tokens + 512, 2 + 4096) + CTX_HEADROOM
    alone = workload_from_file(_flat(tmp_path / "g.jsonl", [{"prompt": "short", "max_tokens": 8000}] * 3))
    assert alone.min_ctx >= 8000 + 2 + CTX_HEADROOM


def test_uncapped_lines_are_sent_at_the_workloads_cap_beside_a_capped_one(tmp_path, monkeypatch):
    sent = []

    async def fake_one(client, url, body, timeout, counter, **kw):
        sent.append((body["prompt"], body["max_tokens"]))
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.02, tokens=1, token_source="usage")

    monkeypatch.setattr(M, "_one_request", fake_one)
    lines = [{"prompt": f"q{k}"} for k in range(23)] + [{"prompt": "capped", "max_tokens": 4096}]
    wl = workload_from_file(_flat(tmp_path / "h.jsonl", lines))
    wl.n_prompts = 24
    wl.ensure_prompts()
    asyncio.run(M._drive("http://x", LlmtraceHooks(), wl, 4, 5.0))
    assert {cap for prompt, cap in sent if prompt != "capped"} == {512}
    assert dict(sent).get("capped", 4096) == 4096
