"""The 0.8 base pilot rehearsed offline: the whole flow against stand-in engines, the pass rules, and each failure the
runbook lists. No GPU, Modal or network."""

import json
import time

import pytest

from benchmarks import gpu08
from benchmarks import modal_pilot08 as mp


def _job(tmp_path, fault=None, seconds=8100):
    out = tmp_path / "results"
    out.mkdir(exist_ok=True)
    env = {"RIGTUNE_HOME": str(out / "home")}
    return gpu08.Job("pilot", True, out, time.monotonic() + seconds, env, fault)


def test_the_dry_run_passes_end_to_end_and_records_every_proof(tmp_path):
    report = mp.run(_job(tmp_path))
    assert report["status"] == "PASS", report["summary"]
    s, v = report["searches"], report["validation"]
    assert set(s["order"]) == {"default", "fast"} and s["default"]["wall_s"] > s["fast"]["wall_s"] > 0
    labels = [x["label"] for x in v["launches"]]
    assert labels[0] == "stock" and sorted(labels[1:]) == ["default-1", "default-2", "default-3",
                                                           "fast-1", "fast-2", "fast-3"]
    for launch in v["launches"]:
        assert launch["ok"] and launch["users"] == 64 and launch["req_s"] > 0 and launch["valid_labels_s"] > 0
        assert launch["ttft_p95_ms"] > 0 and launch["prefix_reuse"] is not None and launch["cold_pass"]
        assert launch["overlap"] is not None
    assert len(v["pairs"]) == 3 and all(p["valid_labels_ratio"] > 0 for p in v["pairs"])
    assert v["agreement"]["default"]["share"] >= .97 and v["agreement"]["fast"]["share"] >= .97
    assert v["gsm8k"]["default"]["verdict"] == v["gsm8k"]["fast"]["verdict"] == "certified"
    assert report["workload"]["holdout_lines"] == mp.HOLDOUT and report["workload"]["search_lines"] > 0
    assert report["pin"]["revision"] == mp.REVISION


def test_searches_run_from_one_command_with_text_only_and_req_s_and_no_kernel_work(tmp_path):
    report = mp.run(_job(tmp_path))
    for arm, budget in (("default", "30m"), ("fast", "15m")):
        argv = report["searches"][arm]["argv"]
        assert argv[:3] == ["rigtune", "bench", mp.MODEL] and argv[argv.index("--seed") + 1] == mp.SEED
        assert "--text-only" in argv and argv[argv.index("--optimise") + 1] == "req_s"
        assert argv[argv.index("--budget") + 1] == budget and ("--fast" in argv) == (arm == "fast")
        assert "--kernel" not in argv and "--tune-kernels" not in argv  # G-I stay off in the base pilot
        assert argv[argv.index("--workload") + 1] == "classify-shared"


def test_each_search_starts_from_its_own_empty_home(tmp_path):
    report = mp.run(_job(tmp_path))
    homes = [report["searches"][arm]["home"] for arm in ("default", "fast")]
    assert homes[0] != homes[1] and all(h.endswith(("home-default", "home-fast")) for h in homes)


def test_picks_are_frozen_before_the_held_out_reports_exist(tmp_path):
    report = mp.run(_job(tmp_path))
    events = report["events"]
    assert events.index("picks frozen") < events.index("held-out file written")
    for arm in ("default", "fast"):
        assert len(report["searches"][arm]["profile_sha256"]) == 64


def test_telemetry_that_is_missing_stays_unknown_and_is_never_made_up(tmp_path):
    report = mp.run(_job(tmp_path, "telemetry"))
    for launch in report["validation"]["launches"]:
        assert launch["prefix_reuse"] is None and launch["overlap"] is None and not launch["cold_pass"]
    assert "unknown" in report["summary"]
    assert report["status"] == "PASS"  # missing diagnostics do not decide the claims; they are reported missing


def test_a_level_that_times_out_is_inconclusive_and_the_rest_is_kept(tmp_path):
    report = mp.run(_job(tmp_path, "timeout"))
    assert report["status"] == "INCONCLUSIVE"
    bad = [x for x in report["validation"]["launches"] if not x["ok"]]
    assert len(bad) == 1 and "timed out" in bad[0]["error"]
    assert len(report["validation"]["launches"]) == 7  # the others still ran and were saved
    assert "timed out" in report["summary"]


def test_an_engine_that_fails_to_start_is_inconclusive_not_a_loss(tmp_path):
    report = mp.run(_job(tmp_path, "start"))
    assert report["status"] == "INCONCLUSIVE"
    assert any("did not start" in (x["error"] or "") for x in report["validation"]["launches"])


def test_too_little_time_left_stops_cleanly_with_saved_progress(tmp_path):
    job = _job(tmp_path, seconds=60)
    report = mp.run(job)
    assert report["status"] == "INCONCLUSIVE" and "time" in report["summary"]
    assert json.loads((job.out / "progress.json").read_text())["stage"]


def _complete(**over):
    v = {"launches": [{"label": "stock", "ok": True}] + [{"label": f"{a}-{i}", "ok": True}
                                                        for i in (1, 2, 3) for a in ("default", "fast")],
         "pairs": [{"valid_labels_ratio": 1.0}] * 3,
         "agreement": {"default": {"share": .99}, "fast": {"share": .99}},
         "gsm8k": {"default": {"verdict": "certified"}, "fast": {"verdict": "certified"}}}
    s = {"default": {"wall_s": 1800.0, "pick": "a"}, "fast": {"wall_s": 900.0, "pick": "b"}}
    report = {"searches": s, "validation": v, "pin": {"same": True}}
    for key, value in over.items():
        target, name = key.split("__")
        (s if target == "s" else v)[name] = value
    return report


def test_the_pass_rules_hold_and_each_one_alone_can_fail_the_pilot():
    assert mp.verdict(_complete())["status"] == "PASS"
    slow = _complete()
    slow["searches"]["fast"]["wall_s"] = 0.56 * 1800
    assert mp.verdict(slow)["status"] == "FAIL"
    assert mp.verdict(_complete(v__pairs=[{"valid_labels_ratio": .96}] * 2 + [{"valid_labels_ratio": 1.2}]))[
        "status"] == "FAIL"
    disagree = _complete()
    disagree["validation"]["agreement"]["fast"]["share"] = .96
    assert mp.verdict(disagree)["status"] == "FAIL"
    worse = _complete()
    worse["validation"]["gsm8k"]["default"]["verdict"] = "worse"
    assert mp.verdict(worse)["status"] == "FAIL"


def test_the_wall_time_rule_is_at_most_fifty_five_percent_inclusive():
    edge = _complete()
    edge["searches"]["fast"]["wall_s"] = 0.55 * 1800
    assert mp.verdict(edge)["status"] == "PASS"


@pytest.mark.parametrize("change", ["missing launch", "no pick", "moved revision", "short pairs"])
def test_anything_incomplete_is_inconclusive_never_a_pass_or_a_loss(change):
    r = _complete()
    if change == "missing launch":
        r["validation"]["launches"][3]["ok"] = False
    elif change == "no pick":
        r["searches"]["fast"]["pick"] = None
    elif change == "moved revision":
        r["pin"]["same"] = False
    else:
        r["validation"]["pairs"] = r["validation"]["pairs"][:2]
    assert mp.verdict(r)["status"] == "INCONCLUSIVE"


def test_the_matched_ratio_uses_valid_labels_so_invalid_answers_cannot_raise_it():
    stock = {"valid_labels_s": 10.0, "req_s": 10.0}
    fast_but_wrong = {"valid_labels_s": 5.0, "req_s": 20.0}
    pair = mp.pair_ratio({"valid_labels_s": 10.0, "req_s": 10.0}, fast_but_wrong)
    assert pair["valid_labels_ratio"] == .5 and pair["req_s_ratio"] == 2.0
    assert mp.pair_ratio(stock, {"valid_labels_s": None, "req_s": 9.0})["valid_labels_ratio"] is None


def test_agreement_counts_only_items_stock_answered_validly():
    stock = ["A", "B", None, "C"]
    pick = ["A", "C", "A", None]
    got = mp.agreement(stock, pick)
    assert got == {"share": 1 / 3, "agreed": 1, "judged": 3}


def test_the_summary_names_the_claims_and_never_a_report_text(tmp_path):
    report = mp.run(_job(tmp_path))
    text = report["summary"]
    assert "fast wall" in text and "valid labels/s" in text and "agreement" in text and "GSM8K" in text
    saved = json.dumps(report)
    assert mp.pl.PREFACE.strip() not in saved and mp.pl.QUESTION.strip() not in saved


@pytest.mark.parametrize("order", [["default", "fast"], ["fast", "default"]])
def test_each_search_gets_its_budget_plus_four_minutes_even_when_setup_took_its_ten(order):
    left = gpu08.PLANS["pilot"].seconds(gpu08.PLANS["pilot"].hours) - gpu08.GRACE - mp.CAPS["setup"]
    first, second = order
    t1 = mp.search_timeout(first, [second], left)
    assert t1 == mp.CAPS[first] + mp.OVERHEAD_S == mp.CAPS[first] + 240
    t2 = mp.search_timeout(second, [], left - t1)
    assert t2 == mp.CAPS[second] + mp.OVERHEAD_S
    assert left - t1 - t2 >= mp.VALIDATE_NEED


def test_the_whole_plan_fits_the_135_minute_cap():
    assert mp.VALIDATE_NEED == 7 * mp.LAUNCH_S + 4 * mp.GSM8K_S == 4080
    cap = gpu08.PLANS["pilot"].seconds(gpu08.PLANS["pilot"].hours)
    used = (mp.CAPS["setup"] + mp.CAPS["default"] + mp.CAPS["fast"] + 2 * mp.OVERHEAD_S + mp.VALIDATE_NEED
            + gpu08.GRACE)
    assert cap == 8100 and used == 7905 <= cap


def test_the_launch_loop_needs_exactly_what_validation_reserves():
    need = sum(mp.LAUNCH_S + (mp.GSM8K_S * (2 if a == "stock" else 1) if a == "stock" or i == 1 else 0)
               for a, i in [("stock", 0)] + [(arm, i) for i in (1, 2, 3) for arm in ("default", "fast")])
    assert need == mp.VALIDATE_NEED


def test_a_search_that_cannot_get_its_whole_stop_is_not_started():
    left = 8100 - gpu08.GRACE - 600
    with pytest.raises(TimeoutError):
        mp.search_timeout("fast", [], mp.VALIDATE_NEED + mp.CAPS["fast"] + mp.OVERHEAD_S - 1)
    assert mp.search_timeout("default", ["fast"], left) == mp.CAPS["default"] + mp.OVERHEAD_S


def test_searches_spend_time_outside_their_budget_and_still_save_a_pick(tmp_path):
    report = mp.run(_job(tmp_path))
    for arm in ("default", "fast"):
        row = report["searches"][arm]
        assert row["wall_s"] > mp.CAPS[arm] and row["pick"]  # a stop at the budget alone would have lost it
    assert report["status"] == "PASS"


def test_a_search_that_overruns_its_stop_leaves_no_pick_and_is_inconclusive(tmp_path):
    report = mp.run(_job(tmp_path, "overrun"))
    fast = report["searches"]["fast"]
    assert fast["timed_out"] and not fast["pick"] and report["status"] == "INCONCLUSIVE"


def test_setup_that_overruns_its_ten_minutes_stops_before_any_search(tmp_path, monkeypatch):
    real = mp.StandIn.prepare
    clock = {"t": 0.0}
    monkeypatch.setattr(mp.time, "monotonic", lambda: clock["t"])

    def slow(self, hw):
        clock["t"] += mp.CAPS["setup"] + 1
        return real(self, hw)

    monkeypatch.setattr(mp.StandIn, "prepare", slow)
    job = gpu08.Job("pilot", True, tmp_path, 8100, {}, None)
    tmp_path.mkdir(exist_ok=True)
    report = mp.run(job)
    assert report["status"] == "INCONCLUSIVE" and "searches" not in report


def test_a_pick_is_found_where_rigtune_saves_it_and_only_when_there_is_exactly_one(tmp_path):
    report = mp.run(_job(tmp_path))
    for arm in ("default", "fast"):
        row = report["searches"][arm]
        assert row["profiles_saved"] == 1
        nested = mp.find_pick(tmp_path / "results" / f"home-{arm}")
        assert len(nested) == 1 and nested[0].parent.parent.parent.name == "profiles"


def test_a_search_that_saved_two_profiles_is_not_a_pick(tmp_path, monkeypatch):
    real = mp.StandIn.search

    def twice(self, arm, argv, home, timeout):
        out = real(self, arm, argv, home, timeout)
        if arm == "fast":
            extra = mp.find_pick(home)[0].with_name("another.json")
            extra.write_text(mp.find_pick(home)[0].read_text())
        return out

    monkeypatch.setattr(mp.StandIn, "search", twice)
    report = mp.run(_job(tmp_path))
    assert report["searches"]["fast"]["profiles_saved"] == 2 and not report["searches"]["fast"]["pick"]
    assert report["status"] == "INCONCLUSIVE"


def test_the_card_is_freed_after_every_engine_the_run_started(tmp_path):
    report = mp.run(_job(tmp_path))
    after = [r["after"] for r in report["reaps"]]
    assert len(after) == 2 + 2 + 7 and all(r["free"] for r in report["reaps"])
    assert after[:2] == [f"the {m} startup control" for m in report["startup"]["order"]]


def test_a_card_that_stays_full_stops_the_run_inconclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(mp.StandIn, "reap", lambda self: {"killed": 1, "used_mib": 90000, "free": False})
    report = mp.run(_job(tmp_path))
    assert report["status"] == "INCONCLUSIVE" and "not free" in report["summary"]
    assert report["reaps"] and report["reaps"][-1]["free"] is False and report["reaps"][-1]["used_mib"] == 90000


def test_a_missing_reap_would_be_caught_by_the_stand_in(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "_freed", lambda job, lab, after: None)
    report = mp.run(_job(tmp_path))
    assert report["status"] == "INCONCLUSIVE"


def test_both_searches_and_validation_bound_prompts_so_the_seeds_context_holds(tmp_path):
    report = mp.run(_job(tmp_path))
    for arm in ("default", "fast"):
        argv = report["searches"][arm]["argv"]
        assert argv[argv.index("--max-prompt-tokens") + 1] == str(mp.MAX_PROMPT) == "12800"
        assert "/ctx16384/" in report["searches"][arm]["pick"]
    assert report["status"] == "PASS"


def test_without_the_bound_rigtune_would_plan_past_the_seeds_context(tmp_path, monkeypatch):
    # The stand-in plans context as rigtune does, so a missing --max-prompt-tokens shows in the dry run.
    real = mp._search_argv
    monkeypatch.setattr(mp, "_search_argv", lambda arm, f: [a for a in real(arm, f)
                                                           if a not in ("--max-prompt-tokens", str(mp.MAX_PROMPT))])
    report = mp.run(_job(tmp_path))
    assert "/ctx32768/" in report["searches"]["default"]["pick"]


def test_each_startup_control_compiles_from_its_own_empty_cache(tmp_path):
    report = mp.run(_job(tmp_path))
    c = report["startup"]
    assert c["spawn"]["cold"] and c["fork"]["cold"]  # neither found the other's compiled kernels
    assert c["spawn"]["home"] != c["fork"]["home"]
    assert c["fork"]["seconds"] < c["spawn"]["seconds"]


def test_every_validation_launch_measures_every_held_out_line_with_no_re_measure(tmp_path):
    report = mp.run(_job(tmp_path))
    assert {x["requests"] for x in report["validation"]["launches"]} == {mp.HOLDOUT}


def test_a_hub_revision_that_moved_stops_setup_before_any_search(tmp_path, monkeypatch):
    monkeypatch.setattr(mp.StandIn, "hub_revision", lambda self: "f" * 40)
    report = mp.run(_job(tmp_path))
    assert report["status"] == "INCONCLUSIVE" and "searches" not in report and "pinned" in report["summary"]


def test_the_fetch_refuses_a_moved_revision_so_the_gpu_never_starts(monkeypatch):
    import huggingface_hub

    class Api:
        def __init__(self, token=None):
            pass

        def model_info(self, repo):
            from types import SimpleNamespace
            return SimpleNamespace(sha="f" * 40)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("downloaded"))
    out = mp.prefetch("unused")
    assert out["status"] == "INCONCLUSIVE" and "pinned" in out["summary"]


def test_gsm8k_that_cannot_be_settled_at_this_many_items_is_inconclusive_not_a_loss():
    unsure = _complete()
    unsure["validation"]["gsm8k"]["fast"]["verdict"] = "unsure"
    assert mp.verdict(unsure)["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("lost,gained,expected", [(2, 0, "certified"), (4, 0, "unsure"), (12, 2, "worse")])
def test_gsm8k_is_worse_only_when_the_point_estimate_is_past_three_points(lost, gained, expected):
    # The pick loses the first `lost` items stock got right and gains the last `gained` stock got wrong.
    ref = "1" * (300 - gained) + "0" * gained
    pick = "0" * lost + "1" * (300 - lost)
    got = mp._gsm8k(ref, pick, None)
    assert (got["lost"], got["gained"]) == (lost, gained) and got["verdict"] == expected


@pytest.mark.parametrize("update", [{"kernels": "moecfg=0123456789abcdef"}, {"long_prefill_token_threshold": 4096},
                                    {"long_prefill_token_threshold_adaptive": True},
                                    {"extra": {"max_num_active_seqs": 32}}])
def test_a_pick_carrying_any_part_g_to_i_setting_is_refused(tmp_path, monkeypatch, update):
    real = mp.StandIn.load_pick

    def load(self, path):
        pick = real(self, path)
        if "fast" in path.name:
            pick.config = type(pick.config).model_validate({**pick.config.model_dump(), **update})
        return pick

    monkeypatch.setattr(mp.StandIn, "load_pick", load)
    report = mp.run(_job(tmp_path))
    assert report["status"] == "INCONCLUSIVE" and not report["searches"]["fast"]["pick"]
    assert "refused" in report["searches"]["fast"]["error"]


def test_both_startup_controls_start_with_the_weights_in_the_page_cache(tmp_path):
    report = mp.run(_job(tmp_path))
    c = report["startup"]
    assert c["page_cache"]["complete"] and "page cache" in c["note"]
    assert c["spawn"]["page_cache"] == c["fork"]["page_cache"] == "warm"


def test_each_searchs_overhead_is_measured_and_the_search_only_ratio_reported_as_a_diagnostic(tmp_path):
    report = mp.run(_job(tmp_path))
    s = report["searches"]
    assert s["default"]["overhead_s"] == s["fast"]["overhead_s"] == mp.StandIn.overhead
    assert report["verdict"]["search_only_ratio"] == pytest.approx(0.5)
    assert "diagnostic, not the verdict" in report["summary"]


def test_a_wall_miss_from_fixed_overhead_alone_still_fails_and_says_so(tmp_path, monkeypatch):
    # 4 minutes outside each budget: (900 + 240) / (1800 + 240) = 56% end to end, 50% for the searches alone.
    monkeypatch.setattr(mp.StandIn, "overhead", mp.OVERHEAD_S)
    report = mp.run(_job(tmp_path))
    assert report["status"] == "FAIL" and report["verdict"]["wall_ratio"] == pytest.approx(1140 / 2040)
    assert report["verdict"]["search_only_ratio"] == pytest.approx(0.5)
    assert "comes from fixed overhead" in report["summary"]


def test_a_miss_that_is_not_overhead_does_not_blame_overhead():
    r = {"searches": {"default": {"wall_s": 1950.0, "overhead_s": 150.0, "pick": "a"},
                      "fast": {"wall_s": 1350.0, "overhead_s": 150.0, "pick": "b"}},
         "validation": {"launches": [{"label": "x", "ok": True}] * 7, "pairs": [{"valid_labels_ratio": 1.0}] * 3,
                        "agreement": {"default": {"share": 1.0}, "fast": {"share": 1.0}},
                        "gsm8k": {"default": {"verdict": "certified"}, "fast": {"verdict": "certified"}}},
         "pin": {"same": True}}
    v = mp.verdict(r)
    assert v["status"] == "FAIL" and "overhead_note" not in v and v["search_only_ratio"] == pytest.approx(1200 / 1800)
