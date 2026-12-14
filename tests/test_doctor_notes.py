"""What the doctor found, said in the notes: a calibration's, a layout or phases stage's, a comparison row's, and in
`rigtune explain`."""

from __future__ import annotations

import pytest

from rigtune.calibrate import doctor
from rigtune.models import Remeasured, TrialMetrics


def _level(c, **kw):
    return TrialMetrics(tok_s=10.0, requests=4, output_tokens=40, concurrency=c, **kw)


def _trial(*levels, **kw):
    top = levels[-1]
    return top.model_copy(update={"by_concurrency": {str(x.concurrency): x for x in levels}, **kw})


def test_a_healthy_calibration_says_nothing():
    assert doctor.findings([_trial(_level(1), _level(8))]) == []


def test_each_finding_is_said_once_with_its_count_and_an_example():
    again = Remeasured(because=["at 8 users, the GPU slowed"], kept="again", other_tok_s=5.0)
    first = Remeasured(because=["at 4 users, the machine swapped"], kept="first", other_tok_s=5.0)
    trials = [
        _trial(_level(1), _level(8, remeasured=again)),
        _trial(_level(4, remeasured=first, suspect=["at 4 users, the machine swapped"]), _level(8, client_bound=True)),
        _trial(_level(8, client_bound=True)),
        _trial(_level(2, suspect=["ignored: a rate check"]), open_loop=True),
    ]
    assert doctor.findings(trials) == [
        "doctor: 2 level(s) measured again on the same engine, 1 of them keeping the second run; for one, at 8 users, "
        "the GPU slowed",
        "doctor: 1 level(s) left in doubt, their numbers possibly low; for one, at 4 users, the machine swapped",
        "doctor: 2 level(s) paced by the load generator rather than the engine (at 8 users): their tok/s is a floor",
    ]


def test_a_trial_without_levels_is_its_own_level_and_a_stage_is_named():
    assert doctor.findings([_level(4, client_bound=True)])[0].startswith("doctor: 1 level(s) paced")
    assert doctor.findings([_level(4, client_bound=True)], "layout stage")[0].startswith(
        "doctor (layout stage): 1 level(s) paced")


@pytest.mark.usefixtures("no_network")
def test_a_calibrations_notes_say_what_the_doctor_found(hw_a100, spec, monkeypatch):
    from rigtune import pipeline
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    seen = []
    monkeypatch.setattr(pipeline.doctor, "findings",
                        lambda trials, where=None: seen.append((len(trials), where)) or ["doctor: found"])
    candidates, reg = select(hw_a100, spec, force="vllm")
    p = calibrate(hw_a100, spec, "throughput", prepare_and_plan(hw_a100, spec, candidates, reg), reg,
                  runner=FakeRunner())
    at = p.notes.index("doctor: found")
    assert seen == [(len(p.calibration_table), None)] and p.notes[at + 1].startswith("calibration took")


@pytest.mark.usefixtures("no_network")
def test_a_comparison_says_each_rows_findings_over_every_repeat(tmp_path, hw_a100, spec, monkeypatch):
    import importlib

    C = importlib.import_module("rigtune.bench.compare")  # the package's `compare` is the function
    from rigtune.calibrate.workload import get_workload
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_compare import CompareRunner
    from tests.test_objectives_and_search import FakeRunner

    candidates, reg = select(hw_a100, spec, force="vllm")
    planned = prepare_and_plan(hw_a100, spec, candidates, reg)
    profile = calibrate(hw_a100, spec, "balanced", planned, reg, runner=FakeRunner())
    calls = []
    monkeypatch.setattr(C.doctor, "findings", lambda trials, where=None: calls.append(len(trials)) or [f"doctor ({where})"])
    result = C.compare(hw_a100, spec, profile, planned.prepared, reg, workload=get_workload("default"),
                       runner=CompareRunner(), repeats=2)
    assert calls == [2] * len(result.rows)  # each row: both of its runs
    assert [n for n in result.notes if n.startswith("doctor")] == [f"doctor ({r.label}, over 2 run(s))"
                                                                    for r in result.rows]


def test_a_trial_ledgers_wrapper_renews_the_runners_own_allowance():
    import rigtune.calibrate.search as S
    from rigtune.calibrate.workload import Workload
    from rigtune.ledger import LedgerRunner

    inner = S.SubprocessTrialRunner(backends={}, models={}, hw=None, workload=Workload())
    inner.redos.left = 0
    LedgerRunner(inner, ledger=None).renew_allowance()
    assert inner.redos.left == doctor.REDOS
    off = S.SubprocessTrialRunner(backends={}, models={}, hw=None, workload=Workload(), remeasure=False)
    off.renew_allowance()
    assert off.redos is None  # a runner that never measures again is not given an allowance


@pytest.mark.usefixtures("no_network", "ledger_on")
def test_each_confirm_run_has_its_own_allowance_through_the_trial_ledger(hw_a100, spec, monkeypatch):
    from tests.test_idle_tail import _calibrate

    profile, calls = _calibrate("throughput", hw_a100, spec, monkeypatch)
    confirms = sum(1 for r in profile.calibration_table if r.stage == "confirm")
    assert confirms > 1 and len({id(kw["redo"]) for kw in calls[-confirms:]}) == confirms


def test_explain_says_the_doctors_findings_for_a_plain_calibration(hw_a100, spec, no_network, tmp_path, monkeypatch):
    import io

    from rich.console import Console
    from typer.testing import CliRunner

    from rigtune import cli
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    candidates, reg = select(hw_a100, spec, force="vllm")
    p = calibrate(hw_a100, spec, "throughput", prepare_and_plan(hw_a100, spec, candidates, reg), reg,
                  runner=FakeRunner())
    p.notes.append("doctor: 1 level(s) left in doubt, their numbers possibly low; for one, at 8 users, hot")
    path = tmp_path / "profile.json"
    path.write_text(p.model_dump_json(), encoding="utf-8")
    out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=100_000))
    assert CliRunner().invoke(cli.app, ["explain", str(path)]).exit_code == 0
    assert "doctor: 1 level(s) left in doubt" in out.getvalue()
