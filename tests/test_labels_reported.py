"""Valid and on-time labels per second in what rigtune shows (PLAN-0.8 part F): each comparison row's at its scored
level, in the results file, the report and the verdict's notes, only when the workload's lines carry labels."""

from __future__ import annotations

import importlib
import json

from rigtune.bench.compare import combine_runs, run_record
from rigtune.bench.verdict import score
from rigtune.calibrate.objectives import CUSTOM, Constraints
from rigtune.models import Config
from tests.test_req_s import _level

C = importlib.import_module("rigtune.bench.compare")  # the package exports a function of that name


def _labelled(level, valid, on_time=None):
    return level.model_copy(update={"labelled_requests": level.requests, "valid_labels": int(valid * level.duration_s),
                                    "valid_labels_s": valid,
                                    **({"deadline_requests": level.requests,
                                        "on_time_labels": int(on_time * level.duration_s),
                                        "on_time_labels_s": on_time} if on_time is not None else {})})


def _row(label, *levels, kind=None):
    by = {str(m.concurrency): m for m in levels}
    best = max(levels, key=lambda m: m.tok_s)
    row = C.ComparisonRow(label=label, runtime="vllm", config=Config(backend="vllm", quant="bf16"), config_key=label,
                          ok=True, kind=kind, metrics=best.model_copy(update={"by_concurrency": by}))
    return row


def _result(rows, goal="max req_s"):
    return C.ComparisonResult(rigtune_version="x", hardware_hash="h", gpu="GPU", cpu="c", model_id="m",
                              objective=CUSTOM, workload="file-labels", workload_spec={}, ttft_ceiling_ms=2000,
                              rows=rows, goal=goal)


def test_each_row_records_its_scored_levels_valid_and_on_time_labels():
    row = _row("rigtune", _labelled(_level(8, 40, 0, 20.0, 40), 1.8, 1.5),
               _labelled(_level(64, 150, 0, 50.0, 150), 2.9, 2.1))
    C._score_row(row, CUSTOM, Constraints(goal="max req_s"))
    assert row.scored_concurrency == 64
    assert (row.scored_valid_labels_s, row.scored_on_time_labels_s) == (2.9, 2.1)
    data = json.loads(row.model_dump_json())
    assert data["scored_valid_labels_s"] == 2.9 and data["scored_on_time_labels_s"] == 2.1
    record = run_record(row, 1, 1)
    assert (record.scored_valid_labels_s, record.scored_on_time_labels_s) == (2.9, 2.1)


def test_rows_of_a_workload_without_labels_write_none_of_it():
    row = _row("rigtune", _level(64, 150, 0, 50.0, 150))
    C._score_row(row, CUSTOM, Constraints(goal="max req_s"))
    assert row.scored_valid_labels_s is None
    assert not {"scored_valid_labels_s", "scored_on_time_labels_s"} & set(json.loads(row.model_dump_json()))
    assert "scored_valid_labels_s" not in json.loads(run_record(row, 1, 1).model_dump_json())
    md = C.to_markdown(_result([row]))
    assert "labels/s" not in md


def test_the_report_shows_labels_per_second_beside_req_s_when_there_are_labels():
    rows = [_row("rigtune", _labelled(_level(64, 150, 0, 50.0, 150), 2.9, 2.1)),
            _row("vllm-default", _labelled(_level(64, 100, 0, 50.0, 200), 1.9))]
    for r in rows:
        C._score_row(r, CUSTOM, Constraints(goal="max req_s"))
    md = C.to_markdown(_result(rows))
    header = next(line for line in md.splitlines() if line.startswith("| runtime"))
    assert "| req/s | valid labels/s | on-time labels/s |" in header
    assert "| 3.00 | 2.90 | 2.10 |" in md and "| 2.00 | 1.90 | - |" in md


def _runs(label, values, kind=None):
    each = []
    for req, valid, on_time in values:
        r = C.ComparisonRow(label=label, runtime="vllm", config=Config(backend="vllm", quant="bf16"), config_key=label,
                            ok=True, scored_concurrency=64, scored_tok_s=req, scored_req_s=req, meets_slo=True,
                            scored_valid_labels_s=valid, scored_on_time_labels_s=on_time)
        each.append(r)
    row = combine_runs(each)
    row.run_records = [run_record(r, i, 1) for i, r in enumerate(each, 1)]
    row.kind = kind
    return row


def test_the_verdict_notes_each_rows_labels_per_second_only_when_there_are_labels():
    rig = _runs("rigtune", [(3.0, 2.9, 2.0), (3.1, 3.0, 2.1), (3.2, 3.1, 2.2)])
    stock = _runs("vllm-default", [(2.0, 1.8, None), (2.05, 1.9, None), (2.1, 2.0, None)], kind="stock")
    notes = score(_result([rig, stock])).notes
    line = next(n for n in notes if n.startswith("labels"))
    assert "rigtune 3.00 valid labels/s (2.10 on time)" in line and "vllm-default 1.90 valid labels/s" in line
    plain = [_runs("rigtune", [(3.0, None, None)] * 3), _runs("vllm-default", [(2.0, None, None)] * 3, kind="stock")]
    assert not any(n.startswith("labels") for n in score(_result(plain)).notes)
