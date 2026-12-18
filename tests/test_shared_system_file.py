"""A --workload-file every line of which starts with the same system message is a shared prefix too (PLAN-0.8 part F,
review item 5): its levels read the engine's prefix-cache counters and its first warm-up is its cold pass, as on a
synthetic shared-prefix workload. The prompts it sends are unchanged, flat lines still joined into one prompt; the
system prompt is never written to a profile."""

from __future__ import annotations

import json

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import datasets
from rigtune.calibrate import measure as M
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import workload_from_file

SYSTEM = "You label government reports by the agency that wrote them. Answer with the agency only. " * 4


def _write(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def _flat(n=24, system=SYSTEM):
    return [{"messages": [{"role": "system", "content": system}, {"role": "user", "content": f"report {k}"}]}
            for k in range(n)]


def _sessions(n=24, system=SYSTEM):
    return [{"session": f"r{k}", "request": 1, "max_tokens": 2,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": f"report {k}"}]}
            for k in range(n)]


def test_a_file_whose_every_line_starts_with_one_system_message_shares_it(tmp_path):
    assert datasets.common_system(_write(tmp_path / "a.jsonl", _flat())) == SYSTEM
    mixed = _flat()
    mixed[3]["messages"][0]["content"] = "Something else."
    assert datasets.common_system(_write(tmp_path / "b.jsonl", mixed)) == ""
    one_prompt = _flat() + [{"prompt": "no system here"}]
    assert datasets.common_system(_write(tmp_path / "c.jsonl", one_prompt)) == ""
    no_system = [{"messages": [{"role": "user", "content": f"q {k}"}]} for k in range(4)]
    assert datasets.common_system(_write(tmp_path / "d.jsonl", no_system)) == ""


def test_its_prompts_name_and_profile_are_as_before_and_the_prompt_is_never_recorded(tmp_path):
    path = _write(tmp_path / "a.jsonl", _flat())
    wl = workload_from_file(path).ensure_prompts()
    assert wl.shared_system == SYSTEM and wl.shared_prefix_tokens == 0
    assert wl.prompts and set(wl.prompts) <= set(datasets.read_prompt_file(path))
    assert all(p.startswith(SYSTEM.strip() + "\n\n") for p in wl.prompts)  # joined into one prompt, as before
    assert "label government reports" not in json.dumps(wl.spec())
    assert M._reads_prefix_counters(wl)


def _fake(monkeypatch):
    sent = []

    async def fake_drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        sent.append(list(workload.prompts))
        return [M.RequestOutcome(ok=True, ttft_s=1.0 if len(sent) == 1 else 0.05, duration_s=1.0, tokens=2,
                                 token_source="usage") for _ in workload.prompts]

    monkeypatch.setattr(M, "_drive", fake_drive)
    return sent


def test_its_warm_up_primes_the_shared_system_prompt_and_is_its_cold_pass(tmp_path, monkeypatch):
    sent = _fake(monkeypatch)
    wl = workload_from_file(_write(tmp_path / "a.jsonl", _flat()))
    wl.concurrencies = (2,)
    m = M.run_trial("http://x", LlmtraceHooks(), wl, warmup=True, counter=TokenCounter(), first_start=True)
    warm, measured = sent[0], sent[1]
    assert warm and all(p.startswith(SYSTEM.strip() + "\n\n") for p in warm)
    assert set(measured) <= set(datasets.read_prompt_file(tmp_path / "a.jsonl"))  # the file's own prompts
    assert m.cold_pass["requests"] == len(warm) and m.cold_pass["ttft_ms"] == 1000.0


def test_a_file_without_a_shared_system_prompt_has_no_cold_pass(tmp_path, monkeypatch):
    _fake(monkeypatch)
    wl = workload_from_file(_write(tmp_path / "a.jsonl", [{"prompt": f"q {k}"} for k in range(24)]))
    wl.concurrencies = (2,)
    m = M.run_trial("http://x", LlmtraceHooks(), wl, warmup=True, counter=TokenCounter(), first_start=True)
    assert wl.shared_system is None and m.cold_pass == {} and not M._reads_prefix_counters(wl)


def test_one_request_session_lines_sharing_a_system_prompt_get_a_cold_pass(tmp_path, monkeypatch):
    _fake(monkeypatch)
    wl = workload_from_file(_write(tmp_path / "s.jsonl", _sessions()))
    wl.concurrencies = (2,)
    assert wl.sessions and M._reads_prefix_counters(wl)
    m = M.run_trial("http://x", LlmtraceHooks(), wl, warmup=True, counter=TokenCounter(), first_start=True)
    assert m.cold_pass["requests"] >= 2
    _fake(monkeypatch)
    other = _sessions()
    other[0]["messages"][0]["content"] = "A different first system message."
    wl = workload_from_file(_write(tmp_path / "t.jsonl", other))
    wl.concurrencies = (2,)
    m = M.run_trial("http://x", LlmtraceHooks(), wl, warmup=True, counter=TokenCounter(), first_start=True)
    assert M._shared_system(wl) == "" and m.cold_pass == {}  # a cold pass only where a system prompt is shared


def test_the_ledger_fingerprints_a_shared_system_prompt_by_hash_and_others_as_before(tmp_path):
    from rigtune.ledger import workload_summary
    from rigtune.calibrate.workload import get_workload
    from tests.test_long_prompts import CHAT_FINGERPRINT

    assert workload_summary(get_workload("chat"))["fingerprint"] == CHAT_FINGERPRINT
    shared = workload_from_file(_write(tmp_path / "a.jsonl", _flat()))
    assert "label government" not in json.dumps(workload_summary(shared))
    other = workload_from_file(_write(tmp_path / "a.jsonl", _flat(system="Another instruction entirely.")))
    assert workload_summary(shared)["fingerprint"] != workload_summary(other)["fingerprint"]
