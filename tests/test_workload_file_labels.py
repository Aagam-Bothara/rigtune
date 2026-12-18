"""Per-line "labels" and "deadline_ms" in --workload-file (PLAN-0.8 part F): the answers a classifier may give, and how
long its caller waits for one. Read and carried with each prompt, like its "max_tokens"; reported, never optimised."""

from __future__ import annotations

import json

import pytest

from rigtune.calibrate import datasets
from rigtune.calibrate import measure as M
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import workload_from_file

AGENCIES = ["GAO", "CBO", "DOD"]


def _write(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def _lines(n: int = 40):
    """Line k: labels on all but every fifth, a deadline on every other one."""
    out = []
    for k in range(n):
        text = f"report {k}: which agency wrote it?"
        item = {"prompt": text, "max_tokens": 2}
        labels = None if k % 5 == 0 else AGENCIES[: 2 + k % 2]
        deadline = float(500 + k) if k % 2 == 0 else None
        if labels is not None:
            item["labels"] = labels
        if deadline is not None:
            item["deadline_ms"] = deadline
        out.append((item, text, tuple(labels) if labels else None, deadline))
    return out


def test_labels_and_deadlines_stay_with_their_prompts_everywhere_they_go(tmp_path):
    lines = _lines()
    path = _write(tmp_path / "labels.jsonl", [item for item, *_ in lines])
    labels = {text: lab for _, text, lab, _ in lines}
    deadlines = {text: d for _, text, _, d in lines}
    wl = workload_from_file(path).ensure_prompts()
    assert [labels[p] for p in wl.prompts] == wl.prompt_labels
    assert [deadlines[p] for p in wl.prompts] == wl.prompt_deadlines_ms
    level = M._level_workload(wl, 1, TokenCounter())
    assert [labels[p] for p in level.prompts] == level.prompt_labels
    assert [deadlines[p] for p in level.prompts] == level.prompt_deadlines_ms
    head = wl.head(7)
    assert head.prompt_labels == wl.prompt_labels[:7] and head.prompt_deadlines_ms == wl.prompt_deadlines_ms[:7]
    for part, _ in M._level_parts(wl, clients=3, concurrency=7):  # each prompt carries its own
        assert all(getattr(p, "labels", None) == labels[p] for p in part.prompts)
        assert all(getattr(p, "deadline_ms", None) == deadlines[p] for p in part.prompts)


def test_a_file_without_labels_or_deadlines_carries_none(tmp_path):
    path = _write(tmp_path / "plain.jsonl", [{"prompt": f"q {k}", "max_tokens": 2} for k in range(10)])
    wl = workload_from_file(path).ensure_prompts()
    assert wl.prompt_labels == [] and wl.prompt_deadlines_ms == [] and wl.prompt_caps


@pytest.mark.parametrize("key,bad", [("labels", []), ("labels", "GAO"), ("labels", ["GAO", ""]), ("labels", [1, 2]),
                                     ("deadline_ms", 0), ("deadline_ms", -5), ("deadline_ms", True),
                                     ("deadline_ms", "500"), ("deadline_ms", float("inf"))])
def test_a_bad_label_list_or_deadline_is_refused_with_its_line(tmp_path, key, bad):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"prompt": "fine"}) + "\n" + json.dumps({"prompt": "classify", key: bad}) + "\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match=rf"bad\.jsonl:2: .*{key}"):
        datasets.read_prompt_file(path)


def test_a_change_of_labels_or_deadline_is_a_different_workload(tmp_path):
    names = set()
    for extra in ({}, {"labels": ["A", "B"]}, {"labels": ["A", "C"]}, {"deadline_ms": 800}):
        path = _write(tmp_path / "one.jsonl", [{"prompt": "classify this", **extra}])
        names.add(workload_from_file(path).name)
    assert len(names) == 4
