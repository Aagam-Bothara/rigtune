"""Judging a labelled prompt's answer (PLAN-0.8 part F): valid when it is one of the line's labels, ignoring case,
whitespace and punctuation around it; on time when valid and the whole answer came within the line's deadline. Each
level reports valid and on-time labels per second. The answer's text is kept only until it is judged."""

from __future__ import annotations

import asyncio
import json

import pytest

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure as M
from rigtune.calibrate.workload import Workload

LABELS = ("GAO", "CBO", "DOD")


@pytest.mark.parametrize("answer,labels,ok", [
    # Exact, ignoring case and whitespace.
    ("GAO", LABELS, True), ("  gao\n", LABELS, True), ("NASA", LABELS, False), ("", LABELS, False),
    # Wrapping and sentence characters around the answer, ASCII and their common Unicode forms.
    ("  gao. ", LABELS, True), ("Dod!\n", LABELS, True), ("'DOD'", LABELS, True), ('"cbo",', LABELS, True),
    ("(GAO)", LABELS, True), ("[CBO]", LABELS, True), ("{DOD};", LABELS, True), ("GAO?", LABELS, True),
    ("\u201cGAO\u201d", LABELS, True), ("\u2018CBO\u2019", LABELS, True), ("GAO\u3002", LABELS, True),
    ("\uff08CBO\uff09", LABELS, True), ("\u300cDOD\u300d", LABELS, True), ("\u300eGAO\u300f\uff01", LABELS, True),
    ("GAO\uff0c", LABELS, True), ("DOD\uff1f", LABELS, True), ("CBO\uff1a", LABELS, True), ("GAO\u3001", LABELS, True),
    # Never stripped: these are part of what an answer says.
    ("**CBO**", LABELS, False), ("G A O", LABELS, False), ("GAO is right", LABELS, False), ("GAO, CBO", LABELS, False),
    ("1", ("+1",), False), ("-1", ("+1",), False), ("+1", ("+1", "-1"), True), (" -1. ", ("+1", "-1"), True),
    ("C", ("C++",), False), ("C++", ("C++", "C"), True), ("C#", ("C",), False), ("c#", ("C#", "F#"), True),
    ("50", ("50%",), False), ("@here", ("here",), False), ("A&B", ("AB",), False), ("x/y", ("xy",), False),
    # A label is never altered, so one made of punctuation can match.
    ("?", ("?", "!"), True), ("...", ("...",), True), ("+", ("+", "-"), True), (" - ", ("+", "-"), True),
    ("GAO.", ("GAO.",), True), ("GAO", ("GAO.",), False),
])
def test_an_answer_is_valid_when_it_is_one_label_exactly_or_once_wrapping_is_stripped_from_it(answer, labels, ok):
    assert M.label_matches(answer, labels) is ok


def _labelled(prompts, labels, deadlines):
    wl = Workload(name="f", source="file:x.jsonl", natural_stop=True, n_prompts=len(prompts), decode_tokens=512)
    wl.prompts, wl.prompt_labels, wl.prompt_deadlines_ms = list(prompts), list(labels), list(deadlines)
    wl.prompt_caps = [2] * len(prompts)
    return wl


def test_each_labelled_request_is_judged_and_its_text_is_not_kept(monkeypatch):
    replies = {"p0": ("GAO", 0.1), "p1": ("nonsense", 0.1), "p2": ("cbo", 0.9), "p3": ("DOD", 0.2), "p4": ("x", 0.1)}
    kept = []

    async def fake_one(client, url, body, timeout, counter, keep_text=False):
        kept.append(keep_text)
        text, took = replies[body["prompt"]]
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=took, tokens=1, token_source="usage",
                                text=text if keep_text else "")

    monkeypatch.setattr(M, "_one_request", fake_one)
    wl = _labelled(["p0", "p1", "p2", "p3", "p4"], [LABELS, LABELS, LABELS, LABELS, None],
                   [500.0, 500.0, 500.0, None, 500.0])
    out = asyncio.run(M._drive("http://x", LlmtraceHooks(), wl, 2, 5.0))
    by = {o.label_ok: o for o in out}
    got = sorted(((o.label_ok, o.on_time) for o in out), key=str)
    assert got == sorted([(True, True), (False, False), (True, False), (True, None), (None, None)], key=str)
    assert kept.count(True) == 4  # only the labelled prompts' answers are read
    assert all(o.text == "" for o in out) and by


def test_answers_kept_for_answer_statistics_stay_kept(monkeypatch):
    async def fake_one(client, url, body, timeout, counter, keep_text=False):
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.1, tokens=1, token_source="usage",
                                text="GAO" if keep_text else "")

    monkeypatch.setattr(M, "_one_request", fake_one)
    wl = _labelled(["p0"], [LABELS], [None])
    out = asyncio.run(M._drive("http://x", LlmtraceHooks(), wl, 1, 5.0, keep_text=True))
    assert out[0].label_ok is True and out[0].text == "GAO"


def _outcome(label_ok, on_time, ok=True):
    return M.RequestOutcome(ok=ok, ttft_s=0.01, duration_s=0.1, tokens=1, token_source="usage", label_ok=label_ok,
                            on_time=on_time)


def test_a_level_reports_valid_and_on_time_labels_per_second():
    outcomes = [_outcome(True, True), _outcome(True, False), _outcome(False, False), _outcome(True, None),
                _outcome(None, None), _outcome(False, None, ok=False)]
    m = M._metrics_from(outcomes, 2.0, 4)
    assert (m.labelled_requests, m.valid_labels, m.valid_labels_s) == (5, 3, 1.5)
    assert (m.deadline_requests, m.on_time_labels, m.on_time_labels_s) == (3, 1, 0.5)


def test_a_level_without_labels_reports_none_of_it_and_writes_as_before():
    m = M._metrics_from([_outcome(None, None), _outcome(None, None)], 2.0, 2)
    assert m.valid_labels_s is None and m.on_time_labels_s is None and m.labelled_requests is None
    data = json.loads(m.model_dump_json())
    assert not {"labelled_requests", "valid_labels", "valid_labels_s", "deadline_requests", "on_time_labels",
                "on_time_labels_s"} & set(data)
    no_deadline = M._metrics_from([_outcome(True, None)], 1.0, 1)
    assert no_deadline.valid_labels_s == 1.0 and no_deadline.on_time_labels_s is None
    assert "on_time_labels_s" not in json.loads(no_deadline.model_dump_json())


def test_a_request_that_failed_never_gave_a_valid_label_even_with_text_streamed():
    broken = M.RequestOutcome(ok=False, duration_s=0.1, text="GAO", error="stream cut")
    M.judge_label(broken, LABELS, 500.0)
    assert broken.label_ok is False and broken.on_time is False
    fine = M.RequestOutcome(ok=True, duration_s=0.1, text="GAO")
    M.judge_label(fine, LABELS, 50.0)  # valid, but 100 ms against a 50 ms deadline
    assert fine.label_ok is True and fine.on_time is False
    unlabelled = M.RequestOutcome(ok=True, duration_s=0.1, text="GAO")
    M.judge_label(unlabelled, None, 500.0)
    assert unlabelled.label_ok is None and unlabelled.on_time is None
