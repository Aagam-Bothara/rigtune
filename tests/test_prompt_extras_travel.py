"""Each prompt carries its own line's cap, labels and deadline (review item C): an open-loop run draws prompts from
later levels and drops repeats, which shifted lists kept beside the prompts; carried by the prompt itself, they go
wherever it goes, into every sender, slice and load-generator process."""

from __future__ import annotations

import asyncio
import json
import pickle

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import datasets
from rigtune.calibrate import measure as M
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import workload_from_file


def _write(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def _small(tmp_path, n=5):
    """A few lines, each with its own cap, labels and deadline, told apart by its text."""
    lines = [{"prompt": f"report {k}", "max_tokens": k + 1, "labels": [f"L{k}"], "deadline_ms": 100.0 * (k + 1)}
             for k in range(n)]
    return _write(tmp_path / "small.jsonl", lines)


def _own(prompt):
    k = int(str(prompt).split()[-1])
    return k + 1, (f"L{k}",), 100.0 * (k + 1)


def test_a_prompt_carries_its_lines_extras_and_keeps_them_through_pickling(tmp_path):
    wl = workload_from_file(_small(tmp_path)).ensure_prompts()
    for p in wl.prompts:
        assert (p.max_tokens, p.labels, p.deadline_ms) == _own(p)
        back = pickle.loads(pickle.dumps(p))
        assert back == p and (back.max_tokens, back.labels, back.deadline_ms) == _own(p)


def test_open_loop_prompts_drawn_from_later_levels_keep_their_own_extras(tmp_path):
    wl = workload_from_file(_small(tmp_path)).ensure_prompts()
    prompts = M._open_loop_prompts(wl, 24, TokenCounter())
    assert len(prompts) == 24
    assert all((p.max_tokens, p.labels, p.deadline_ms) == _own(p) for p in prompts)


def test_every_open_loop_arrival_is_sent_and_judged_with_its_own_line(tmp_path, monkeypatch):
    seen = []

    async def fake_one(client, url, body, timeout, counter, keep_text=False):
        k = int(body["prompt"].split()[-1])
        seen.append((k, body["max_tokens"]))
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=1, token_source="usage",
                                text=f"L{k}" if keep_text else "")

    monkeypatch.setattr(M, "_one_request", fake_one)
    wl = workload_from_file(_small(tmp_path)).ensure_prompts()
    lw = wl.model_copy() if hasattr(wl, "model_copy") else wl
    lw.prompts = M._open_loop_prompts(wl, 12, TokenCounter())
    out, _, _ = asyncio.run(M._drive_open("http://x", LlmtraceHooks(), lw, [0.0] * 12, 0.0, 5.0))
    assert all(cap == k + 1 for k, cap in seen) and len(seen) == 12
    assert all(o.label_ok is True for o in out)


def test_a_file_without_extras_sends_plain_prompts(tmp_path):
    wl = workload_from_file(_write(tmp_path / "plain.jsonl", [{"prompt": f"q {k}"} for k in range(8)]))
    wl.ensure_prompts()
    assert all(type(p) is str for p in wl.prompts)
    assert wl.prompt_caps == [] and wl.prompt_labels == [] and wl.prompt_deadlines_ms == []


def test_a_prompt_cut_to_fit_keeps_its_lines_extras(tmp_path):
    lines = [{"prompt": f"report {k} " + "word " * 600, "max_tokens": k + 1, "labels": [f"L{k}"]} for k in range(6)]
    wl = workload_from_file(_write(tmp_path / "long.jsonl", lines), max_prompt_tokens=1000).ensure_prompts()
    wl.fit_prompts(TokenCounter(encode=len, name="chars"))  # a character a token: every prompt is cut to 1,000
    assert wl.prompts and all(len(p) <= 1000 for p in wl.prompts)
    for p in wl.prompts:
        k = int(p.split()[1])
        assert (p.max_tokens, p.labels) == (k + 1, (f"L{k}",))
    assert wl.fitted

    plain = workload_from_file(_write(tmp_path / "plain.jsonl", [{"prompt": "word " * 600}] * 6), max_prompt_tokens=1000)
    plain.ensure_prompts().fit_prompts(TokenCounter(encode=len, name="chars"))
    assert all(type(p) is str for p in plain.prompts)
