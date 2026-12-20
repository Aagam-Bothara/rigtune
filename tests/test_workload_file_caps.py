"""A per-line "max_tokens" in --workload-file (PLAN-0.8 part F): a file of real requests caps each answer as production
does, where before every answer could run to 512 tokens unless the model stopped. The cap stays with its own prompt
through the pool's shuffle, each level's fresh prompts, fitting and the split between load-generator processes."""

from __future__ import annotations

import asyncio
import json

import pytest

from rigtune.calibrate import datasets
from rigtune.calibrate import measure as M
from rigtune.calibrate.workload import get_workload, workload_from_file
from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate.tokens import TokenCounter


def _write(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def _lines(n: int = 40):
    # Every form a flat line takes; the cap of line k is k % 3 + 1, and one line in five has none.
    out = []
    for k in range(n):
        text = f"report {k}: label the agency"
        cap = None if k % 5 == 0 else k % 3 + 1
        if k % 3 == 0:
            item = {"prompt": text}
        elif k % 3 == 1:
            item = {"text": text}
        else:
            item = {"messages": [{"role": "user", "content": text}]}
        if cap is not None:
            item["max_tokens"] = cap
        out.append((item, text, cap))
    return out


def _cap_of(lines):
    return {text: cap for _, text, cap in lines}


def test_each_prompt_keeps_its_own_cap_through_the_shuffle_and_every_level(tmp_path):
    lines = _lines()
    path = _write(tmp_path / "labels.jsonl", [item for item, _, _ in lines])
    caps = _cap_of(lines)
    wl = workload_from_file(path).ensure_prompts()
    assert wl.prompts and len(wl.prompt_caps) == len(wl.prompts)
    assert [caps[p] for p in wl.prompts] == wl.prompt_caps
    level = M._level_workload(wl, 1, TokenCounter())
    assert set(level.prompts).isdisjoint(wl.prompts)
    assert [caps[p] for p in level.prompts] == level.prompt_caps


def test_each_request_is_sent_with_its_own_cap_and_the_workloads_where_its_line_has_none(tmp_path, monkeypatch):
    lines = _lines()
    path = _write(tmp_path / "labels.jsonl", [item for item, _, _ in lines])
    caps = _cap_of(lines)
    sent = []

    async def fake_one(client, url, body, timeout, counter):
        sent.append((body["prompt"], body["max_tokens"]))
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.02, tokens=1, token_source="usage")

    monkeypatch.setattr(M, "_one_request", fake_one)
    wl = workload_from_file(path).ensure_prompts()
    asyncio.run(M._drive("http://x", LlmtraceHooks(), wl, 4, 5.0))
    assert len(sent) == len(wl.prompts)
    assert all(cap == (caps[prompt] or wl.decode_tokens) for prompt, cap in sent)
    assert any(cap == wl.decode_tokens for _, cap in sent) and any(cap == 1 for _, cap in sent)


def test_the_processes_of_a_level_each_get_their_prompts_caps(tmp_path):
    lines = _lines()
    path = _write(tmp_path / "labels.jsonl", [item for item, _, _ in lines])
    caps = _cap_of(lines)
    wl = workload_from_file(path).ensure_prompts()
    parts = M._level_parts(wl, clients=3, concurrency=7)
    assert sum(users for _, users in parts) == 7
    assert sorted(p for s, _ in parts for p in s.prompts) == sorted(wl.prompts)
    for s, _ in parts:
        assert s.prompt_caps and [caps[p] for p in s.prompts] == s.prompt_caps
    head = wl.head(10)
    assert head.prompts == wl.prompts[:10] and head.prompt_caps == wl.prompt_caps[:10]


def test_a_file_without_caps_is_sent_exactly_as_before(tmp_path, monkeypatch):
    path = _write(tmp_path / "plain.jsonl", [{"prompt": f"question {k}"} for k in range(12)])
    sent = []

    async def fake_one(client, url, body, timeout, counter):
        sent.append(body["max_tokens"])
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.02, tokens=1, token_source="usage")

    monkeypatch.setattr(M, "_one_request", fake_one)
    wl = workload_from_file(path).ensure_prompts()
    assert wl.prompt_caps == []
    asyncio.run(M._drive("http://x", LlmtraceHooks(), wl, 2, 5.0))
    assert sent and set(sent) == {wl.decode_tokens}
    assert get_workload("default").ensure_prompts().prompt_caps == []


def test_a_change_of_caps_is_a_different_workload(tmp_path):
    one = _write(tmp_path / "a.jsonl", [{"prompt": "classify this", "max_tokens": 2}])
    a = workload_from_file(one).name
    two = _write(tmp_path / "a.jsonl", [{"prompt": "classify this", "max_tokens": 3}])
    assert workload_from_file(two).name != a


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "2"])
def test_a_cap_that_is_not_a_positive_whole_number_is_refused_with_its_line(tmp_path, bad):
    path = _write(tmp_path / "bad.jsonl", [{"prompt": "fine"}, {"prompt": "classify", "max_tokens": bad}])
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: .*max_tokens"):
        datasets.read_prompt_file(path)


def test_chat_roles_and_caps_travel_together_on_explicit_request_lines(tmp_path):
    # A flat "messages" line is still joined into one prompt, as before; a request line keeps its roles.
    path = _write(tmp_path / "chat.jsonl", [
        {"session": f"r{k}", "request": 1, "max_tokens": 2,
         "messages": [{"role": "system", "content": "You label reports."},
                      {"role": "user", "content": f"report {k}"}]} for k in range(4)])
    sessions = datasets.read_sessions(path)
    step = sessions[0].steps[0]
    assert step.messages[0] == ("system", "You label reports.") and step.max_tokens == 2


def test_an_open_loop_arrival_is_sent_with_its_own_cap(tmp_path, monkeypatch):
    lines = _lines(12)
    path = _write(tmp_path / "labels.jsonl", [item for item, _, _ in lines])
    caps = _cap_of(lines)
    sent = []

    async def fake_one(client, url, body, timeout, counter):
        sent.append((body["prompt"], body["max_tokens"]))
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.02, tokens=1, token_source="usage")

    monkeypatch.setattr(M, "_one_request", fake_one)
    wl = workload_from_file(path).ensure_prompts()
    asyncio.run(M._drive_open("http://x", LlmtraceHooks(), wl, [0.0] * len(wl.prompts), 0.0, 5.0))
    assert len(sent) == len(wl.prompts)
    assert all(cap == (caps[prompt] or wl.decode_tokens) for prompt, cap in sent)
