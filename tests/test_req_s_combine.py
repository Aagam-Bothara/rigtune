"""Repeated runs of a row under a goal that optimises req_s (review item 8): the row stands for its run with the median
req/s, as it stands for the run with the median tok/s under any other goal, so the report's req/s is the median."""

from __future__ import annotations

import importlib

import pytest

from rigtune.models import Config

C = importlib.import_module("rigtune.bench.compare")  # the package exports a function of that name


def _runs():
    return [C.ComparisonRow(label="rigtune", runtime="vllm", config=Config(backend="vllm", quant="bf16"),
                            config_key="k", ok=True, scored_concurrency=64, scored_tok_s=tok, scored_req_s=req)
            for tok, req in ((4.0, 2.0), (3.0, 3.0), (5.0, 2.5))]


def test_a_req_s_row_stands_for_its_median_req_s_run():
    row = C.combine_runs(_runs(), "req_s")
    assert (row.scored_req_s, row.scored_tok_s) == (2.5, 5.0)
    assert row.runs_tok_s == [4.0, 3.0, 5.0] and row.repeats == 3


def test_any_other_row_still_stands_for_its_median_tok_s_run():
    row = C.combine_runs(_runs())
    assert (row.scored_tok_s, row.scored_req_s) == (4.0, 2.0)


@pytest.mark.parametrize("goal,metric", [(None, "tok_s"), ("max tok_s; req_s>=1", "tok_s"), ("max req_s", "req_s"),
                                         ("min ttft_p95_ms", "tok_s")])
def test_the_metric_a_row_is_combined_on_follows_what_the_goal_optimises(goal, metric):
    assert C.combined_on(goal) == metric


@pytest.mark.usefixtures("no_network", "tmp_home")
def test_compare_combines_each_rows_repeats_on_req_s_under_a_req_s_goal(tmp_path, monkeypatch, hw_a100):
    import json

    from typer.testing import CliRunner

    import rigtune.pipeline as pl
    from rigtune.cli import app
    from tests.test_compare import CompareRunner
    from tests.test_extra_rows import MODEL, _cli
    from tests.test_objectives_and_search import FakeRunner

    class Timed(CompareRunner):
        """Equal tok/s every run, but each configuration's runs take 1, 4 and 2 s: 16, 4 and 8 req/s."""

        def __init__(self):
            super().__init__()
            self.seen = {}

        def run(self, cfg, stage):
            res = super().run(cfg, stage)
            n = self.seen[cfg.key()] = self.seen.get(cfg.key(), 0) + 1
            for level in res.metrics.by_concurrency.values():
                level.duration_s = (1.0, 4.0, 2.0)[(n - 1) % 3]
            return res

    _cli(monkeypatch, hw_a100)

    def cached_profile(spec, objective, force_backend=None, constraints=None, **kwargs):
        candidates, reg = pl.select(hw_a100, spec, force=force_backend)
        planned = pl.prepare_and_plan(hw_a100, spec, candidates, reg)
        return pl.calibrate(hw_a100, spec, objective, planned, reg, constraints=constraints, runner=FakeRunner())

    monkeypatch.setattr(pl, "resolve_profile", cached_profile)
    runner = Timed()
    monkeypatch.setattr(C, "SubprocessTrialRunner", lambda **kwargs: runner)
    out = tmp_path / "out"
    r = CliRunner().invoke(app, ["compare", MODEL, "--backend", "vllm", "--repeats", "3", "--optimise", "req_s",
                                 "--verdict", "--out", str(out)])
    assert r.exit_code == 0, r.output
    (results,) = [p for p in out.glob("*.json") if not p.name.endswith((".verdict.json",))]
    rows = json.loads(results.read_text(encoding="utf-8"))["rows"]
    assert {row["scored_req_s"] for row in rows if row["ok"]} == {8.0}
    (runs,) = out.glob("*.runs.jsonl")  # read back from the runs file, as `rigtune verdict` does
    assert {row.scored_req_s for row in C.read_runs(runs).rows if row.ok} == {8.0}
