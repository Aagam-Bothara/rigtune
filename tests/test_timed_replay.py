"""Offline budgets, stage gains and confirmation provenance."""

from pathlib import Path

import pytest

from benchmarks import timed_replay as tr
from rigtune import ledger

SESSIONS = Path(__file__).resolve().parents[1] / "benchmarks" / "sessions" / "2026-12"


def recording(suffix=""):
    path = SESSIONS / f"dropin-qwen9b-a100{suffix}" / "ledger.jsonl"
    cal, = ledger.calibrations(path)
    return cal


@pytest.mark.parametrize("suffix,launches,skips,seconds,slack", [
    ("", 7, 13, 1089.217, 110.725145), ("-r2", 8, 10, 1151.555, 48.386428),
])
def test_every_budget_decision_and_the_confirmed_winner(suffix, launches, skips, seconds, slack):
    cal = recording(suffix)
    trace = tr.audit(cal)
    assert trace.launches == launches and trace.skips == skips
    assert trace.duration == pytest.approx(seconds)
    assert trace.slack == pytest.approx(slack)
    assert trace.pick == ledger.rebuild(cal).config.key()
    assert trace.consumed == len(cal.trials)
    assert trace.problem is None
    for i in range(len(cal.trials)):
        # No answer past the last available decision, even for a duplicate key.
        cut = recording(suffix)
        cut.trials = cut.trials[:i]
        assert tr.audit(cut).pick is None


def test_trace_stops_at_first_changed_admission_or_incomplete_time():
    cal = recording()
    # Tiny budget. The first measurement and the user's own seed still run.
    trace = tr.audit(cal, budget=1)
    assert trace.consumed == 2 and trace.pick is None and "budget" in trace.problem
    # More budget makes a formerly skipped configuration an unknown result.
    trace = tr.audit(cal, budget=1500)
    assert trace.consumed == 5 and trace.pick is None
    cal.trials[2]["duration_s"] = None
    assert tr.audit(cal).consumed == 2
    cal.trials[2]["duration_s"] = -1
    assert tr.audit(cal).pick is None
    cal.record = None
    assert tr.audit(cal).pick is None


def test_durations_are_per_attempt_and_missing_measurements_are_never_reused():
    cal = recording()
    first, second = cal.trials[:2]
    first["trial"]["error"] = "start failed"
    first["outcome"]["kind"] = "startup"
    clock = tr.Clock([first, second])
    t1, t2 = (tr.result(r) for r in (first, second))
    assert not clock.run(t1.config, t1.stage).ok
    assert clock.seconds == first["duration_s"]
    with pytest.raises(tr.Missing):
        clock.run(t1.config, "confirm")
    assert clock.run(t2.config, t2.stage).ok
    assert clock.seconds == pytest.approx(first["duration_s"] + second["duration_s"])
    with pytest.raises(tr.Missing):
        clock.run(t2.config, t2.stage)


def test_incomplete_or_changed_ledger_cannot_certify_a_winner():
    cal = recording("-r2")
    cal.trials.pop()  # even the last budget skip has no table id
    cal.scan.unreadable = 1
    assert tr.audit(cal).pick is None
    cal = recording()
    cal.trials.pop(9)
    assert tr.audit(cal).pick is None
    cal = recording()
    cal.record["profile"]["config"]["batch"] = 999
    assert tr.audit(cal).pick is None
    cal = recording()
    cal.record["profile"]["calibration_seconds"] = 1201
    assert tr.audit(cal).slack == -1


def test_todays_search_consumes_only_exact_prefixes(monkeypatch):
    import socket

    monkeypatch.setattr(socket.socket, "connect", lambda *args: pytest.fail("network"))
    for suffix in ("", "-r2"):
        cal = recording(suffix)
        replay = tr.search(cal)
        assert replay.consumed >= 2
        if replay.pick:
            assert replay.consumed == len(cal.trials)
            assert replay.pick == ledger.rebuild(cal).config.key()
        else:
            assert replay.problem and replay.consumed < len(cal.trials)
        changed = tr.search(cal, budget=1)
        assert changed.pick is None and changed.consumed == 2


def test_split_times_exclude_overlapping_init_and_pair_only_same_settings():
    starts = [tr.startups(recording(s)) for s in ("", "-r2")]
    assert [len(x) for x in starts] == [7, 8]
    grouped = tr.startup_totals(starts[0] + starts[1])
    assert grouped == pytest.approx(dict(seconds=2159.296, weights=178.21, compile=260.28,
                                        warmup=162.50, capture=314.0, rest=1244.306))
    pairs = [pair for s in starts for pair in tr.matched(s)]
    assert len(pairs) == 4
    assert sum(a["seconds"] for a, _ in pairs) == pytest.approx(579.846)
    assert sum(b["seconds"] for _, b in pairs) == pytest.approx(428.642)
    partial = recording()
    partial.trials[0]["startup"].pop("capture_s")
    assert tr.startup_totals(tr.startups(partial))["rest"] is None
    assert tr.startup_totals(tr.startups(partial))["capture"] is None


def test_stage_gains_use_only_eligible_same_load_and_fresh_confirms():
    cal = recording("-r2")
    report = tr.stages(cal)
    assert report["spec"].launches == 3 and report["spec"].skips == 2
    assert report["spec"].gain[8] == 0
    assert report["rule"].gain[8] == pytest.approx(221.4, abs=0.1)
    assert report["confirm"].best[8] == pytest.approx(863.7, abs=0.1)
    assert report["confirm"].gain == {}
    assert report["confirm"].skips == 1 and report["confirm"].duration == pytest.approx(225.082)
    cal.trials[2]["trial"]["error"] = "launch failed"
    failed = tr.stages(cal)
    assert failed["rule"].failures == 1 and failed["rule"].best == {}
    assert failed["rule"].duration == 166.067


def test_no_cross_load_gain_or_imputed_durations_from_printed_summaries():
    logs = sorted(SESSIONS.glob("hc-*/calibrate.log"))
    reports = [tr.printed(p) for p in logs]
    assert [s for s, _ in reports] == [44, 143, 56, 806]
    assert [sum(x.launches for x in stages.values()) for _, stages in reports] == [16, 13, 32, 25]
    stages = reports[2][1]
    assert stages["batch"].launches == 2
    assert stages["batch"].best == {128: 3596.9} and stages["batch"].gain == {}
    assert stages["batch"].duration is None
    assert stages["spec"].gain == pytest.approx({64: 574.4, 128: 278.9})
    assert stages["combine"].gain == {128: 0}


def test_offline_command_covers_both_record_formats(capsys):
    inputs = [str(p) for p in sorted(SESSIONS.glob("dropin-*/ledger.jsonl"))]
    inputs.append(str(SESSIONS / "hc-kernels-qwen4-35b-a3b-h100" / "calibrate.log"))
    assert tr.main(inputs) == 0
    printed = capsys.readouterr().out
    for value in ("110.725", "48.386", "806", "107.16", "144.96", "1244.306", "confirm", "inconclusive"):
        assert value in printed


def test_failed_start_is_a_timed_attempt_even_with_launched_false():
    cal = recording()
    row = cal.trials[2]
    row["trial"].update(launched=False, error="failed to start", failure_kind="start_failed", metrics={})
    row["outcome"].update(launched=False, kind="start_failed")
    row.pop("startup")
    audit = tr.audit(cal)
    assert audit.problem is None
    assert audit.launches == 7 and audit.skips == 13
    stage = tr.stages(cal)["spec"]
    assert (stage.launches, stage.failures, stage.skips) == (3, 1, 6)
    assert stage.duration == pytest.approx(477.104)
    assert tr.startup_totals(tr.startups(cal))["seconds"] is None
    row["duration_s"] = None
    assert tr.audit(cal).pick is None


def test_budget_edges_and_failed_retries_never_get_free_time():
    # First check after the seed charges one mean trial and reserves one confirmation.
    cal = recording()
    assert tr.audit(cal, 781.811).consumed == 2
    assert tr.audit(cal, 781.812).consumed == 3
    cal.trials[0]["outcome"]["kind"] = "env_killed"
    trace = tr.search(cal)
    assert trace.pick is None and trace.consumed == 0


def test_ledger_and_search_disagreeing_about_a_skip_cannot_pass():
    cal = recording()
    cal.trials[5]["trial"]["failure_kind"] = "skipped_blocked"
    assert tr.audit(cal).pick is None
    cal = recording()
    cal.trials[5]["outcome"]["kind"] = "skipped_blocked"
    assert tr.audit(cal).pick is None


def test_startup_overlaps_cannot_cancel_out_across_launches():
    starts = tr.startups(recording())
    starts[0]["seconds"] = 1
    assert tr.startup_totals(starts)["rest"] is None


@pytest.mark.parametrize("wall", [None, 0, -1, float("nan"), float("inf")])
def test_absent_or_invalid_wall_time_is_not_an_unused_budget(wall):
    cal = recording()
    profile = cal.record["profile"]
    if wall is None:
        profile.pop("calibration_seconds")
    else:
        profile["calibration_seconds"] = wall
    assert tr.audit(cal).slack is None


def test_start_up_diagnostics_are_counted_only_as_the_engine_reported_them(capsys):
    cal = recording()
    assert tr.diagnostics(cal) == []  # recorded before part J: nothing is claimed
    rows = cal.trials
    rows[0]["timing"] = {"startup_diagnostics": {"aot_compile": "miss", "flashinfer_autotune": "unknown",
                                                 "weight_loader": "fastsafetensors", "io_backend": "unknown"}}
    rows[1]["timing"] = {"startup_diagnostics": {"aot_compile": "hit", "flashinfer_autotune": "unknown",
                                                 "weight_loader": "unknown", "io_backend": "unknown"}}
    found = tr.diagnostics(cal)
    assert len(found) == 2
    totals = tr.diagnostic_totals(found)
    assert totals["aot_compile"] == {"hit": 1, "miss": 1}
    assert totals["flashinfer_autotune"] == {"unknown": 2}
    assert totals["weight_loader"] == {"fastsafetensors": 1, "unknown": 1}
    tr._diagnose([(found, True)])
    printed = capsys.readouterr().out
    assert "Start-up diagnostics (2 timed attempts)" in printed and "aot_compile hit=1 miss=1" in printed


def _diagnosed_ledger(tmp_path, keep_order=True):
    """The first recorded calibration with diagnostics on its first trial. Each changed record's id is its content's,
    and the calibration record lists the changed trial's new id, so the recorded order still verifies; with
    keep_order False the calibration record is left listing the old id, as an interrupted ledger would."""
    import json

    src = SESSIONS / "dropin-qwen9b-a100" / "ledger.jsonl"
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    trial = next(r for r in rows if r.get("type") == "trial")
    old = trial["id"]
    trial["timing"] = {"startup_diagnostics": {"aot_compile": "hit", "weight_loader": "safetensors"}}
    trial["id"] = ledger.record_id(trial)  # a record is checked against its own content
    if keep_order:
        cal = next(r for r in rows if r.get("type") == "calibration")
        cal["trials"] = [trial["id"] if t == old else t for t in cal["trials"]]
        cal["id"] = ledger.record_id(cal)
    path = tmp_path / "dropin-diag" / "ledger.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_the_report_prints_recorded_diagnostics(tmp_path, capsys):
    assert tr.main([str(_diagnosed_ledger(tmp_path))]) == 0
    printed = capsys.readouterr().out
    assert "recorded order and pick verified" in printed
    assert "Start-up diagnostics (1 timed attempts)" in printed and "weight_loader safetensors=1" in printed
    assert "flashinfer_autotune unknown=1" in printed  # a status the record does not give is unknown, never a hit
    assert "recorded order inconclusive" not in printed and "whose recorded order is inconclusive" not in printed


def test_diagnostics_from_an_inconclusive_calibration_are_marked(tmp_path, capsys):
    assert tr.main([str(_diagnosed_ledger(tmp_path, keep_order=False))]) == 1
    printed = capsys.readouterr().out
    assert "recorded order inconclusive" in printed
    assert "Start-up diagnostics (1 timed attempts; 1 from calibrations whose recorded order is inconclusive)" in printed
