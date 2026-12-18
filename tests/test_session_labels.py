"""Labels and deadlines on one-request session lines (PLAN-0.8 part F): the form a classifier with a system prompt
uses to keep its roles, judged as a flat line's are."""

from __future__ import annotations

import asyncio
import json

import pytest

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import datasets
from rigtune.calibrate import measure as M
from rigtune.calibrate.workload import workload_from_file

SYSTEM = "You label reports by the agency that wrote them. Answer with the agency only."


def _write(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def _line(k, **extra):
    return {"session": f"r{k}", "request": 1, "max_tokens": 2, **extra,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"report {k}"}]}


def test_a_request_line_carries_its_labels_and_deadline(tmp_path):
    path = _write(tmp_path / "s.jsonl", [_line(0, labels=["GAO", "CBO"], deadline_ms=800), _line(1)])
    steps = {s.id: s.steps[0] for s in datasets.read_sessions(path)}
    assert steps["r0"].labels == ("GAO", "CBO") and steps["r0"].deadline_ms == 800.0
    assert steps["r1"].labels is None and steps["r1"].deadline_ms is None


@pytest.mark.parametrize("key,bad", [("labels", []), ("labels", "GAO"), ("deadline_ms", 0), ("deadline_ms", True)])
def test_a_bad_label_list_or_deadline_on_a_request_line_is_refused(tmp_path, key, bad):
    path = _write(tmp_path / "bad.jsonl", [_line(0), _line(1, **{key: bad})])
    with pytest.raises(ValueError, match=rf"bad\.jsonl:2.*{key}"):
        datasets.read_sessions(path)


def test_each_labelled_request_of_a_session_file_is_judged(tmp_path, monkeypatch):
    # Line k answers as k % 4 says: valid in time, invalid, valid but late, and unlabelled.
    said = ["GAO", "nonsense", "cbo.", "GAO"]
    expect = [(True, True), (False, None), (True, False), (None, None)]

    async def fake_one(client, url, body, timeout, counter, keep_text=False):
        k = int(body["messages"][-1]["content"].split()[-1])
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.1, tokens=1, token_source="usage",
                                text=said[k % 4])

    monkeypatch.setattr(M, "_one_request", fake_one)
    extras = [{"labels": ["GAO", "CBO"], "deadline_ms": 500}, {"labels": ["GAO", "CBO"]},
              {"labels": ["GAO", "CBO"], "deadline_ms": 50}, {}]
    lines = [_line(k, **extras[k % 4]) for k in range(48)]
    wl = workload_from_file(_write(tmp_path / "s.jsonl", lines)).ensure_prompts()
    out = [o for o in asyncio.run(M._drive("http://x", LlmtraceHooks(), wl, 2, 5.0))
           if not o.primer and o.skipped is None]
    assert len(out) >= 4
    for o in out:
        assert (o.label_ok, o.on_time) == expect[int(o.session[1:]) % 4]
    m = M._metrics_from(out, 1.0, 2)
    assert m.labelled_requests == sum(o.label_ok is not None for o in out)
    assert m.valid_labels == sum(bool(o.label_ok) for o in out)


def test_a_windows_primer_is_never_counted_among_the_labels():
    primer = M.RequestOutcome(ok=True, duration_s=0.1, tokens=1, label_ok=True, on_time=True, primer=True)
    measured = M.RequestOutcome(ok=True, duration_s=0.1, tokens=1, label_ok=False, on_time=False)
    m = M._metrics_from([primer, measured], 1.0, 1)
    assert (m.labelled_requests, m.valid_labels, m.deadline_requests, m.on_time_labels) == (1, 0, 1, 0)
