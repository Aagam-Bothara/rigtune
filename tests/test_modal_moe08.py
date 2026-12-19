"""The 0.8 pilot's MoE block rehearsed offline: fallback vs the sibling card's table vs a table tuned here, on one
locked configuration, with rigtune's own load-evidence check. No GPU, Modal or network."""

import time

import pytest

from benchmarks import gpu08
from benchmarks import modal_moe08 as mm


@pytest.fixture(autouse=True)
def private_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGTUNE_HOME", str(tmp_path / "home"))


def _job(tmp_path, fault=None, seconds=2820):
    out = tmp_path / "results"
    out.mkdir(exist_ok=True)
    return gpu08.Job("moe", True, out, time.monotonic() + seconds, {}, fault)


def test_the_dry_run_finds_the_fallback_tries_both_tables_and_confirms_the_finalist(tmp_path):
    report = mm.run(_job(tmp_path))
    assert report["status"] == "PASS", report["summary"]
    trials = {t["label"]: t for t in report["trials"]}
    assert trials["control"]["moe_default"] and trials["control"]["ok"]
    assert trials["sibling"]["loaded"] and trials["tuned"]["loaded"]
    assert report["finalist"] in ("sibling", "tuned")
    fresh = [t for t in report["trials"] if t["label"].startswith("fresh-")]
    assert sorted(t["label"] for t in fresh) == ["fresh-control", "fresh-" + report["finalist"]]
    for t in report["trials"]:
        assert t["config"].startswith(report["locked"])  # one locked config; only the MoE table differs


def test_a_table_vllm_did_not_load_is_never_credited(tmp_path):
    report = mm.run(_job(tmp_path, "table"))
    sibling = next(t for t in report["trials"] if t["label"] == "sibling")
    assert not sibling["loaded"] and not sibling["ok"] and "did not log loading" in sibling["error"]
    assert report["finalist"] != "sibling"


def test_no_fallback_means_nothing_to_compare(tmp_path, monkeypatch):
    monkeypatch.setattr(mm.StandIn, "fallback", False)
    report = mm.run(_job(tmp_path))
    assert report["status"] == "INCONCLUSIVE" and "no fallback" in report["summary"]
    assert [t["label"] for t in report["trials"]] == ["control"]


def test_a_table_that_does_not_beat_the_control_is_a_measured_no(tmp_path, monkeypatch):
    monkeypatch.setattr(mm.StandIn, "gains", {"sibling": 1.01, "tuned": .99})
    report = mm.run(_job(tmp_path))
    assert report["status"] == "FAIL" and report["finalist"] is None
    assert "no MoE table beat the fallback" in report["summary"]


def test_a_finalist_that_does_not_hold_on_the_fresh_pair_is_not_promoted(tmp_path, monkeypatch):
    monkeypatch.setattr(mm.StandIn, "fresh_gain", 1.0)
    report = mm.run(_job(tmp_path))
    assert report["status"] == "FAIL" and not report["confirmed"]


def test_a_control_that_fails_to_start_is_inconclusive(tmp_path):
    report = mm.run(_job(tmp_path, "start"))
    assert report["status"] == "INCONCLUSIVE" and "control" in report["summary"]


def test_tuning_that_runs_out_of_time_is_skipped_with_its_reason(tmp_path):
    report = mm.run(_job(tmp_path, "timeout"))
    assert "tuned" not in {t["label"] for t in report["trials"]}
    assert any("tun" in s for s in report["skipped"])


def test_the_tuning_allowance_is_ten_minutes_and_leaves_room_for_the_trials(tmp_path):
    job = _job(tmp_path)
    room = mm.room_for(job)
    assert mm.TUNE_MINUTES == 10
    assert room(2) < room(1) <= job.left()


def test_tuning_gets_its_whole_ten_minutes_after_setup_the_control_and_the_sibling(tmp_path):
    # When tuning starts: the cap less the watchdog's grace, setup, and two trials already run.
    cap = gpu08.PLANS["moe"].seconds(gpu08.PLANS["moe"].hours)
    left = cap - gpu08.GRACE - mm.SETUP_S - 2 * mm.TRIAL_S
    job = gpu08.Job("moe", True, tmp_path, time.monotonic() + left, {}, None)
    assert mm.room_for(job)(1) >= mm.TUNE_MINUTES * 60  # the tuned trial and the fresh pair still fit after it
    assert mm.SETUP_S + 5 * mm.TRIAL_S + mm.TUNE_MINUTES * 60 + gpu08.GRACE == 2795 <= cap == 2820


def test_a_trial_is_long_enough_for_a_cold_start():
    assert mm.TRIAL_S >= 400


def test_the_block_never_reports_anything_about_fast_search(tmp_path):
    report = mm.run(_job(tmp_path))
    assert "fast" not in str(report).lower()


def test_too_little_time_is_inconclusive_and_saved(tmp_path):
    job = _job(tmp_path, seconds=30)
    report = mm.run(job)
    assert report["status"] == "INCONCLUSIVE" and (job.out / "progress.json").exists()


def test_the_card_is_freed_after_every_trial(tmp_path):
    report = mm.run(_job(tmp_path))
    assert [r["after"] for r in report["reaps"]] == [f"trial {t['label']}" for t in report["trials"]]


def test_a_card_that_stays_full_stops_the_block_inconclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(mm.StandIn, "reap", lambda self: {"killed": 0, "used_mib": 90000, "free": False})
    report = mm.run(_job(tmp_path))
    assert report["status"] == "INCONCLUSIVE" and "not free" in report["summary"]
    assert report["reaps"] and report["reaps"][-1]["free"] is False and report["reaps"][-1]["used_mib"] == 90000


def test_every_moe_trial_sends_the_same_whole_block_of_lines(tmp_path, monkeypatch):
    from benchmarks import modal_pilot08 as mp

    monkeypatch.setattr(mm.StandIn, "lines", lambda self, folder: _holdout(folder))
    report = mm.run(_job(tmp_path))
    assert report["status"] == "PASS" and len({t.get("requests") for t in report["trials"]}) == 1
    assert report["trials"][0]["requests"] == mp.HOLDOUT


def _holdout(folder):
    from benchmarks import pilot08_labels as pl

    class Tok:
        class Enc:
            def __init__(self, t):
                self.ids = range(len(t) // 6)
                self.offsets = [(6 * i, 6 * i + 6) for i in range(len(t) // 6)]

        def encode(self, t, add_special_tokens=False):
            return Tok.Enc(t)

    folder.mkdir(parents=True, exist_ok=True)
    _, hold = pl.build_lines(["x" * 20000 for _ in range(320)], Tok(), pl.system_prompt(), holdout=300)
    path = folder / "holdout.jsonl"
    pl.write_lines(path, hold)
    return path


def test_a_table_that_answers_faster_but_worse_cannot_be_the_finalist(tmp_path, monkeypatch):
    # The tuned table sends 9% more requests a second than the control and 3% more than the sibling, and still beats
    # the control on valid labels/s, but 14 more of its answers are not valid labels, which puts it behind the sibling.
    monkeypatch.setattr(mm.StandIn, "invalid", {"tuned": 14})
    report = mm.run(_job(tmp_path))
    rows = {t["label"]: t for t in report["trials"]}
    assert rows["tuned"]["req_s"] > rows["sibling"]["req_s"]
    assert rows["sibling"]["valid_labels_s"] > rows["tuned"]["valid_labels_s"] > rows["control"]["valid_labels_s"] * 1.02
    assert report["finalist"] == "sibling"


def test_beating_the_control_is_judged_on_valid_labels_not_requests():
    control = {"ok": True, "req_s": 10.0, "valid_labels_s": 10.0}
    assert not mm._beats({"ok": True, "req_s": 12.0, "valid_labels_s": 10.1}, control)
    assert mm._beats({"ok": True, "req_s": 10.0, "valid_labels_s": 10.3}, control)


def test_a_hub_revision_that_moved_stops_the_block_before_any_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(mm.StandIn, "hub_revision", lambda self: "f" * 40)
    report = mm.run(_job(tmp_path))
    assert report["status"] == "INCONCLUSIVE" and not report["trials"] and "pinned" in report["summary"]


def test_setup_past_its_allowance_stops_the_block_before_any_trial(tmp_path, monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(mm.time, "monotonic", lambda: clock["t"])
    real = mm.StandIn.prepare

    def slow(self, hw):
        clock["t"] += mm.SETUP_S + 1
        return real(self, hw)

    monkeypatch.setattr(mm.StandIn, "prepare", slow)
    job = gpu08.Job("moe", True, tmp_path, 2820, {}, None)
    report = mm.run(job)
    assert report["status"] == "INCONCLUSIVE" and not report["trials"] and "setup took longer" in report["summary"]
