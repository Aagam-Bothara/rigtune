"""A labelled classifier on a model whose chat template thinks by default (review item D): its labelled session
requests are sent with thinking off, as answer grading sends them, when the template has the switch; an answer that
still arrives with its thinking is judged on what follows </think>."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import datasets
from rigtune.calibrate import measure as M
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import workload_from_file
from rigtune.introspect import ThinkingSwitch

OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def test_an_answer_is_judged_on_what_follows_its_thinking():
    assert M.label_matches("<think>The report cites the GAO twice.</think>\n\nCBO", ("GAO", "CBO"))
    assert not M.label_matches("<think>The report cites the GAO twice.</think>\n\nNASA", ("GAO", "CBO"))
    assert not M.label_matches("<think>still thinking about GAO", ("GAO", "CBO"))  # cut off mid-thought: no answer
    assert M.label_matches("GAO", ("GAO",))


def test_the_switch_is_the_one_answer_grading_reads_and_only_where_the_template_has_one():
    hooks = LlmtraceHooks(tokenizer_id="Qwen/Qwen3-8B")
    has = lambda spec: SimpleNamespace(thinking=ThinkingSwitch("enable_thinking", "on"))  # noqa: E731
    none = lambda spec: SimpleNamespace(thinking=None)  # noqa: E731
    assert M._thinking_off(hooks, inspect=has) == OFF
    assert M._thinking_off(hooks, inspect=none) is None
    assert M._thinking_off(LlmtraceHooks(), inspect=has) is None  # no model to read


def _write(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def _line(k, **extra):
    return {"session": f"r{k}", "request": 1, "max_tokens": 4, **extra,
            "messages": [{"role": "system", "content": "Label it."}, {"role": "user", "content": f"report {k}"}]}


def test_only_labelled_session_requests_are_sent_with_thinking_off(tmp_path, monkeypatch):
    bodies = []

    async def fake_one(client, url, body, timeout, counter, keep_text=False):
        bodies.append(body)
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=1, token_source="usage", text="GAO")

    monkeypatch.setattr(M, "_one_request", fake_one)
    lines = [_line(k, labels=["GAO"]) if k % 2 else _line(k) for k in range(24)]
    wl = workload_from_file(_write(tmp_path / "s.jsonl", lines)).ensure_prompts()
    wl.label_template_kwargs = OFF
    asyncio.run(M._drive("http://x", LlmtraceHooks(), wl, 2, 5.0))
    for body in bodies:
        k = int(body["messages"][-1]["content"].split()[-1])
        assert ("chat_template_kwargs" in body) == bool(k % 2)
        if k % 2:
            assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_trial_of_a_labelled_session_file_reads_the_switch_once(tmp_path, monkeypatch):
    seen, asked = [], []

    async def fake_drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        seen.append(workload.label_template_kwargs)
        return [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=1, token_source="usage")]

    monkeypatch.setattr(M, "_drive", fake_drive)
    monkeypatch.setattr(M, "_thinking_off", lambda hooks, inspect=None: asked.append(1) or OFF)
    labelled = workload_from_file(_write(tmp_path / "s.jsonl", [_line(k, labels=["GAO"]) for k in range(24)]))
    labelled.concurrencies = (1, 2)
    M.run_trial("http://x", LlmtraceHooks(), labelled, warmup=False, counter=TokenCounter())
    assert asked == [1] and seen and all(s == OFF for s in seen)
    seen.clear(), asked.clear()
    plain = workload_from_file(_write(tmp_path / "p.jsonl", [_line(k) for k in range(24)]))
    plain.concurrencies = (1,)
    M.run_trial("http://x", LlmtraceHooks(), plain, warmup=False, counter=TokenCounter())
    assert asked == [] and all(s is None for s in seen)
