"""A budget cutoff can explain a decision. It cannot supply a new measurement."""

import copy
from pathlib import Path

import pytest

from benchmarks import decision_replay as dr
from rigtune import ledger


def recording(suffix=""):
    path = Path(__file__).resolve().parents[1] / "benchmarks/sessions/2026-12"
    cal, = ledger.calibrations(path / f"dropin-qwen9b-a100{suffix}/ledger.jsonl")
    return cal


@pytest.mark.parametrize("suffix,elapsed,events", [
    ("", 390.906, [2, 3, None, 5]), ("-r2", 366.782, [2, 4, None, 6]),
])
def test_first_changed_decision_and_reserve(suffix, elapsed, events):
    cal = recording(suffix)
    for budget, event in zip([600, 900, 1200, 1500], events):
        report = dr.replay(cal, budget)
        assert report.changed == event
        assert report.matched == (event if event is not None else len(cal.trials))
        assert report.calls[0].mean_s is None
        assert report.calls[1].reason == "seed"
        gate = report.calls[2]
        assert gate.elapsed_s == pytest.approx(elapsed)
        assert gate.mean_s == gate.held_s == pytest.approx(elapsed / 2)
        if event is None:
            assert report.calls[-1].held_s == 0
            assert report.calls[-1].skip == (suffix == "-r2")
        else:
            assert report.calls[-1].skip == (budget < 1200)
            assert len(report.calls) == event + 1


def test_cannot_look_past_the_decision_or_read_its_score():
    cal = recording()
    expected = dr.replay(cal, 600)
    # Only the proposal and the archived admission bit are known at the fork.
    del cal.trials[2]["trial"]["metrics"], cal.trials[2]["duration_s"]
    cal.trials[3] = {}
    cal.record["profile"].pop("config")
    cal.record["profile"].pop("calibration_seconds")
    del cal.record["trials"]
    assert dr.replay(cal, 600) == expected


def test_first_and_seed_are_exempt_even_at_a_tiny_cutoff():
    cal = recording()
    assert dr.replay(cal, 1).changed == 2
    for row in cal.trials:
        row["objective"]["options"]["rounds"] = "2"
    assert dr.replay(cal, 900).changed == 2
    assert dr.replay(cal, 900).calls[2].held_s == pytest.approx(390.906)
    for row in cal.trials:
        row["objective"]["options"]["confirm"] = "off"
    assert dr.replay(cal, 600).calls[2].held_s == 0


@pytest.mark.parametrize("budget", [-1, 0, float("nan"), float("inf")])
def test_invalid_limit(budget):
    with pytest.raises(dr.Missing):
        dr.replay(recording(), budget)


def test_failed_attempt_counts_but_holes_and_retries_are_unknown():
    cal = recording()
    row = cal.trials[0]
    row["trial"]["error"] = "start failed"
    row["outcome"]["kind"] = "crashed"
    assert dr.replay(cal, 600).calls[-1].mean_s == pytest.approx(195.453)
    row["outcome"]["kind"] = "env_killed"
    with pytest.raises(dr.Missing):
        dr.replay(cal, 600)
    for field, value in [("duration_s", None), ("duration_s", float("nan")),
                         ("seq", 12), ("config_key", "other"), ("calibration_id", "other")]:
        cal = recording()
        cal.trials[1][field] = value
        with pytest.raises(dr.Missing):
            dr.replay(cal, 600)


@pytest.mark.parametrize("suffix,seq,total,without", [
    ("", (0, 1, 4, 18, 19), 771.530, 689.440),
    ("-r2", (0, 1, 2, 15, 16), 757.931, 690.221),
])
def test_retrospective_is_by_role_and_needs_fresh_evidence(suffix, seq, total, without):
    cal = recording(suffix)
    result = dr.retained(cal)
    assert result.events == seq
    assert result.seconds == pytest.approx(total)
    assert result.without_compile_s == pytest.approx(without)
    del cal.trials[seq[-1]]["startup"]["compile_s"]
    assert dr.retained(cal).without_compile_s is None
    for field, value in [("gmu_before_spec", 0.87), ("gpu_memory_utilization", 0.901)]:
        changed = copy.deepcopy(cal)
        cfg = changed.trials[seq[-1]]["trial"]["config"]
        assert field in cfg
        cfg[field] = value
        with pytest.raises(dr.Missing):
            dr.retained(changed)
    cal.trials[seq[-1]]["trial"]["error"] = "failed confirm"
    with pytest.raises(dr.Missing):
        dr.retained(cal)


def test_cli_keeps_hindsight_separate_and_does_not_echo_arbitrary_text(capsys, tmp_path):
    cal = recording()
    assert dr.main([str(cal.path), "--budget", "600", "--budget", "1500"]) == 0
    out = capsys.readouterr().out
    assert "event 2" in out and "event 5" in out and "195.453" in out
    assert "unknown" in out and "retrospective" in out and "771.530" in out
    assert "689.440" in out and "no new winner" in out
    secret = "EXAMPLE_PRIVATE_PATH"
    path = tmp_path / secret
    path.write_text("broken", encoding="utf8")
    assert dr.main([str(path)]) == 1
    output = capsys.readouterr()
    assert secret not in output.out + output.err


def test_strict_refusal_duplicate_roles_and_impossible_compile_are_not_evidence():
    cal = recording()
    cal.record["profile"]["calibration_constraints"].update(strict=True, tpot_ceiling_ms=0.01)
    with pytest.raises(dr.Missing):
        dr.retained(cal)
    cal = recording()
    cal.trials[0]["trial"]["config"] = cal.trials[1]["trial"]["config"]
    cal.trials[0]["config_key"] = cal.trials[1]["config_key"]
    with pytest.raises(dr.Missing):
        dr.retained(cal)
    for value in [245, True, float("inf")]:
        cal = recording()
        cal.trials[0]["startup"]["compile_s"] = value
        assert dr.retained(cal).without_compile_s is None


def test_an_existing_block_is_not_a_runner_call_at_the_fork():
    cal = recording()
    row = cal.trials[2]
    row["duration_s"] = None
    row["outcome"].update(kind="skipped_blocked", launched=False)
    row["trial"].update(failure_kind="skipped_blocked", launched=False, error="skipped: blocked")
    with pytest.raises(dr.Missing):
        dr.replay(cal, 600)


def test_post_run_options_cannot_change_a_prior_decision():
    cal = recording()
    expected = dr.replay(cal, 900)
    cal.record["profile"]["options"]["rounds"] = "3"
    assert dr.replay(cal, 900) == expected
    with pytest.raises(dr.Missing):
        dr.retained(cal)


def test_discovery_and_both_confirms_must_belong_to_the_same_run():
    cal = recording()
    cal.record["profile"]["calibration_id"] = "unrelated"
    with pytest.raises(dr.Missing):
        dr.retained(cal)
    cal = recording()
    cal.trials[-1]["workload"]["fingerprint"] = "other traffic"
    with pytest.raises(dr.Missing):
        dr.retained(cal)
