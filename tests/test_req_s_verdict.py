"""The verdict under a goal that optimises req_s (PLAN-0.8 part E): every win, tie and loss weighs each run's completed
requests per second, as it weighs tok/s under every other goal it takes. A tok/s verdict reads exactly as before."""

from __future__ import annotations

import json

import pytest

from rigtune.bench.compare import ComparisonResult, ComparisonRow, combine_runs, run_record
from rigtune.bench.verdict import counted, score, to_markdown
from rigtune.models import Config


def _row(label, runs, kind=None):
    """A row of three runs, each (tok/s, req/s): one-token answers make tok/s and req/s disagree."""
    each = [ComparisonRow(label=label, runtime="vllm", config=Config(backend="vllm", quant="bf16"),
                          config_key=label, ok=True, scored_concurrency=64, scored_tok_s=tok, scored_req_s=req,
                          meets_slo=True) for tok, req in runs]
    row = combine_runs(each)
    row.run_records = [run_record(r, i, 1) for i, r in enumerate(each, 1)]
    row.kind = kind
    return row


def _result(goal, *rows):
    return ComparisonResult(rigtune_version="x", hardware_hash="h", gpu="RTX PRO 6000", cpu="c", model_id="m",
                            objective="custom", workload="classify-shared", workload_spec={},
                            ttft_ceiling_ms=2000, rows=list(rows), goal=goal)


# rigtune answers in one token, stock in two: stock looks faster on tok/s, rigtune finishes half as many again.
RIG = [(3.3, 3.0), (3.4, 3.1), (3.5, 3.2)]  # (tok/s, req/s): a few answers end in two tokens
STOCK = [(4.0, 2.0), (4.1, 2.05), (4.2, 2.1)]


def test_a_req_s_goal_weighs_completed_requests_per_second():
    v = score(_result("max req_s; ttft_p95_ms<=2000", _row("rigtune", RIG), _row("vllm-default", STOCK)))
    assert v.metric == "req_s"
    assert v.rigtune["median_req_s"] == 3.1 and v.rigtune["range_req_s"] == (3.0, 3.2)
    assert v.rigtune["runs_req_s"] == [3.0, 3.1, 3.2] and not {"median_tok_s", "runs_tok_s", "range_tok_s"} & set(v.rigtune)
    row = v.rows[0]
    assert row.median_req_s == 2.05 and row.range_req_s == (2.0, 2.1) and row.runs_req_s == [2.0, 2.05, 2.1]
    assert row.median_tok_s is None and row.runs_tok_s == [] and row.range_tok_s is None
    assert row.gain == pytest.approx(3.1 / 2.05 - 1)
    assert row.overlap is False and row.worst_paired_gain == pytest.approx(3.0 / 2.0 - 1)
    data = json.loads(v.to_json())
    assert data["metric"] == "req_s"
    assert data["rows"][0]["median_req_s"] == 2.05 and "median_tok_s" not in data["rows"][0]
    assert not any(k.endswith("_tok_s") for k in data["rows"][0]) and "median_tok_s" not in data["rigtune"]
    md = to_markdown(v)
    assert "median 3.10 req/s at 64 users" in md and "| Median req/s |" in md and "tok/s" not in md


def test_the_same_runs_under_a_tok_s_goal_put_rigtune_behind_and_read_as_before():
    v = score(_result("max tok_s; req_s>=1", _row("rigtune", RIG), _row("vllm-default", STOCK)))
    assert v.metric == "tok_s" and v.rows[0].gain < 0
    data = json.loads(v.to_json())
    assert "metric" not in data and "_req_s" not in v.to_json()
    # The keys a tok/s verdict has always written, in their order.
    assert list(data["rows"][0]) == ["label", "kind", "config_key", "threshold", "outcome", "reason", "median_tok_s",
                                     "runs_tok_s", "range_tok_s", "gain", "worst_paired_gain", "overlap",
                                     "counted_runs", "lean", "answers", "workload_answers", "graded"]
    assert list(data["rigtune"])[:5] == ["config_key", "median_tok_s", "scored_concurrency", "counted_runs",
                                         "runs_tok_s"]
    assert "| Median tok/s |" in to_markdown(v)


def test_counted_reads_the_verdicts_metric_from_each_run():
    row = _row("rigtune", RIG)
    assert counted(row) == {1: 3.3, 2: 3.4, 3: 3.5}
    stock = _row("vllm-default", STOCK)
    assert counted(stock) == {1: 4.0, 2: 4.1, 3: 4.2}
    assert counted(stock, "req_s") == {1: 2.0, 2: 2.05, 3: 2.1}
    stock.run_records[1].scored_req_s = None  # a run without a measured window never counts
    assert counted(stock, "req_s") == {1: 2.0, 3: 2.1}


def test_a_goal_on_anything_else_is_still_refused():
    with pytest.raises(ValueError, match="tok/s or req/s"):
        score(_result("min ttft_p95_ms", _row("rigtune", RIG), _row("vllm-default", STOCK)))


def test_a_row_that_met_the_limits_without_a_req_s_says_so():
    stock = _row("vllm-default", STOCK)
    for record in stock.run_records:
        record.scored_req_s = None
    v = score(_result("max req_s", _row("rigtune", RIG), stock))
    assert v.rows[0].reason == "measured no req/s: 0, or no measured window"


def test_a_run_that_missed_the_limits_never_counts_on_req_s():
    stock = _row("vllm-default", STOCK)
    stock.run_records[0].meets_slo = False
    assert counted(stock, "req_s") == {2: 2.05, 3: 2.1}
    v = score(_result("max req_s", _row("rigtune", RIG), stock))
    assert v.rows[0].counted_runs == 2 and v.rows[0].runs_req_s == [None, 2.05, 2.1]
    assert "1 of 3 runs failed or missed the limits" in v.rows[0].reason


@pytest.mark.usefixtures("no_network", "tmp_home")
def test_compare_with_a_verdict_runs_end_to_end_under_a_req_s_goal(tmp_path, monkeypatch, hw_a100):
    import importlib

    from typer.testing import CliRunner

    from rigtune.cli import app
    from tests.test_compare import CompareRunner
    from tests.test_extra_rows import MODEL, _cli

    class Timed(CompareRunner):
        """The stand-in engine, with each level's measured window, so req/s is measured."""

        def run(self, cfg, stage):
            res = super().run(cfg, stage)
            for level in res.metrics.by_concurrency.values():
                level.duration_s = 2.0
            return res

    import rigtune.pipeline as pl
    from tests.test_objectives_and_search import FakeRunner

    _cli(monkeypatch, hw_a100)

    def cached_profile(spec, objective, force_backend=None, constraints=None, **kwargs):  # with the goal, as served
        candidates, reg = pl.select(hw_a100, spec, force=force_backend)
        planned = pl.prepare_and_plan(hw_a100, spec, candidates, reg)
        return pl.calibrate(hw_a100, spec, objective, planned, reg, constraints=constraints, runner=FakeRunner())

    monkeypatch.setattr(pl, "resolve_profile", cached_profile)
    cmp = importlib.import_module("rigtune.bench.compare")
    monkeypatch.setattr(cmp, "SubprocessTrialRunner", lambda **kwargs: Timed())
    out = tmp_path / "out"
    r = CliRunner().invoke(app, ["compare", MODEL, "--backend", "vllm", "--repeats", "2", "--verdict",
                                 "--optimise", "req_s", "--out", str(out)])
    assert r.exit_code == 0, r.output
    (verdict,) = out.glob("*.verdict.json")
    data = json.loads(verdict.read_text(encoding="utf-8"))
    assert data["metric"] == "req_s" and data["rigtune"]["median_req_s"] == 8.0
    assert all("median_req_s" in row and "median_tok_s" not in row for row in data["rows"])
    assert "Median req/s" in next(out.glob("*.verdict.md")).read_text(encoding="utf-8")
