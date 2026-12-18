"""req_s in `rigtune compare` (PLAN-0.8 part E): each row's completed requests per second at its scored level, in the
results file, in every run's record and in the report, when the goal names req_s; a comparison under any other goal
is written exactly as before."""

from __future__ import annotations

import importlib
import json

from rigtune.calibrate.objectives import CUSTOM, Constraints
from rigtune.models import Config
from tests.test_req_s import _level

C = importlib.import_module("rigtune.bench.compare")  # the package exports a function of that name


def _row(label: str, *levels) -> C.ComparisonRow:
    by = {str(m.concurrency): m for m in levels}
    best = max(levels, key=lambda m: m.tok_s)
    cfg = Config(backend="vllm", quant="bf16", ctx=4096, batch=32, gpu_memory_utilization=0.9)
    return C.ComparisonRow(label=label, runtime="vllm", config=cfg, config_key=f"{label}-key", ok=True,
                           metrics=best.model_copy(update={"by_concurrency": by}))


def _result(goal, objective, rows):
    return C.ComparisonResult(rigtune_version="0.8.0", hardware_hash="hw", gpu="GPU", cpu="CPU", model_id="org/m",
                              objective=objective, workload="classify-shared", workload_spec={},
                              ttft_ceiling_ms=2000.0, rows=rows, goal=goal)


def test_a_req_s_goal_records_each_rows_req_s_at_its_scored_level_and_in_every_run():
    row = _row("rigtune", _level(8, 40, 0, 20.0, 80, ttft_p95=300.0), _level(64, 300, 0, 50.0, 600, ttft_p95=2500.0))
    C._score_row(row, CUSTOM, Constraints(goal="max req_s; ttft_p95_ms<=2000"))
    assert row.scored_concurrency == 8 and row.scored_req_s == 2.0
    assert json.loads(row.model_dump_json())["scored_req_s"] == 2.0
    record = C.run_record(row, 1, 1)
    assert record.scored_req_s == 2.0 and json.loads(record.model_dump_json())["scored_req_s"] == 2.0
    limited = _row("rigtune", _level(64, 150, 0, 50.0, 150))
    C._score_row(limited, CUSTOM, Constraints(goal="max tok_s; req_s>=1"))
    assert limited.scored_req_s == 3.0


def test_any_other_goal_writes_rows_and_runs_exactly_as_before():
    for objective, cons in (("throughput", Constraints()), (CUSTOM, Constraints(goal="max tok_s"))):
        row = _row("rigtune", _level(64, 150, 0, 50.0, 150))
        C._score_row(row, objective, cons)
        assert row.scored_req_s is None
        assert "scored_req_s" not in json.loads(row.model_dump_json())
        assert "scored_req_s" not in json.loads(C.run_record(row, 1, 1).model_dump_json())


def test_the_report_shows_req_s_only_when_the_goal_names_it():
    rows = [_row("rigtune", _level(64, 150, 0, 50.0, 150)), _row("vllm-default", _level(64, 100, 0, 50.0, 200))]
    goal = "max req_s"
    for r in rows:
        C._score_row(r, CUSTOM, Constraints(goal=goal))
    text = C.to_markdown(_result(goal, CUSTOM, rows))
    header = next(line for line in text.splitlines() if line.startswith("| runtime"))
    assert "req/s" in header
    assert "| 3.00 |" in text and "| 2.00 |" in text
    plain = [_row("rigtune", _level(64, 150, 0, 50.0, 150))]
    C._score_row(plain[0], "throughput", Constraints())
    assert "req/s" not in C.to_markdown(_result(None, "throughput", plain))
