"""Layouts judged one level of users at a time: which measured layout is best at each load, where another beat the
pick, and `rigtune explain` showing each layout's tok/s at each level (the data a load-following layout needs)."""

from __future__ import annotations

import io
import json
import re

import pytest
from rich.console import Console
from typer.testing import CliRunner

from rigtune import cli
from rigtune.calibrate.objectives import Constraints, rank_by_level
from rigtune.layout import repick_for_mix
from rigtune.models import Config, TrialMetrics, TrialResult
from tests.test_tpxdp import _gpus


@pytest.fixture
def four_gpus(no_network, spec):
    """A single-GPU calibration on a 4-GPU machine: what --layout auto starts from."""
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    hw = _gpus(4)
    candidates, reg = select(hw, spec, force="vllm")
    return hw, reg, calibrate(hw, spec, "throughput", prepare_and_plan(hw, spec, candidates, reg), reg,
                              runner=FakeRunner())


def _metrics(levels, ttft_p95=None):
    """A trial's metrics with one closed-loop level per {users: tok/s}; the top level stands for the whole."""
    per = {str(c): TrialMetrics(tok_s=t, concurrency=c, ttft_ms=40, ttft_p95_ms=(ttft_p95 or {}).get(c, 60),
                                tpot_ms=6, requests=48, output_tokens=6000) for c, t in levels.items()}
    top = per[str(max(levels))]
    return top.model_copy(update={"by_concurrency": per})


def _trial(tp, replicas, levels, batch=64, **kw):
    return TrialResult(config=Config(backend="vllm", quant="bf16", tp=tp, batch=batch), stage="layout",
                       metrics=_metrics(levels, **kw), replicas=replicas)


def test_each_level_ranks_the_trials_that_measured_it_and_names_the_trials_themselves():
    wide = _trial(4, 1, {8: 860, 64: 2500})
    split = _trial(2, 2, {8: 650, 64: 2850})
    late = _trial(1, 4, {64: 3000}, ttft_p95={64: 900})  # fastest at 64 users, but past the 500 ms ceiling
    by = rank_by_level([wide, split, late], "balanced", Constraints())
    assert sorted(by) == [8, 64]
    assert [x.result for x in by[8]] == [wide, split]  # `late` never ran 8 users: it is not ranked there
    assert by[64][0].result is split and by[64][-1].result is late and not by[64][-1].feasible
    assert by[64][0].metrics.concurrency == 64 and by[8][0].metrics.tok_s == 860


def test_an_arrival_rate_is_not_applied_to_closed_loop_levels():
    # `frugal` spends fewer joules per token, and its time to first token is past the 500 ms ceiling: closed-loop
    # efficiency limits neither, while efficiency at an arrival rate judges latency and would put it last.
    fast, frugal = _trial(4, 1, {8: 860}), _trial(2, 2, {8: 650}, ttft_p95={8: 900})
    fast.metrics.by_concurrency["8"].joules_per_token = 0.6
    frugal.metrics.by_concurrency["8"].joules_per_token = 0.4
    for cons in (Constraints(), Constraints(arrival_rate=6.0)):
        assert [x.result for x in rank_by_level([fast, frugal], "efficiency", cons)[8]] == [frugal, fast]


def _with_reference(base, levels, ttft_p95=None):
    """`base` with its single-GPU pick's trial measured at these levels (and TTFT p95, if given)."""
    from rigtune.layout import _single_reference

    ref = _single_reference(base)
    out = base.model_copy(deep=True)
    i = next(i for i, r in enumerate(base.calibration_table) if r is ref)
    out.calibration_table[i] = ref.model_copy(update={"metrics": _metrics(levels, ttft_p95=ttft_p95)})
    return out


class _LevelRunner:
    """Every layout measured at 8 and 64 users, each shape with its own speed (and TTFT p95, if given) at each."""

    def __init__(self, by_shape, ttft_by_shape=None):
        self.by_shape = by_shape  # (tp, replicas) -> {users: tok/s}
        self.ttft_by_shape = ttft_by_shape or {}  # (tp, replicas) -> {users: TTFT p95, ms}

    def _metrics(self, shape):
        return _metrics(self.by_shape[shape], ttft_p95=self.ttft_by_shape.get(shape))

    def run_replicas(self, cfg, gpus, stage):
        from rigtune.layout import gpu_groups

        groups = gpu_groups(gpus, max(1, cfg.tp))
        return TrialResult(config=cfg, stage=stage, metrics=self._metrics((cfg.tp, len(groups))),
                           replicas=len(groups))

    def run(self, cfg, stage):
        return TrialResult(config=cfg, stage=stage, metrics=self._metrics((cfg.tp, 1)))


def _calibrated(four_gpus, by_shape, ref_levels=None, objective="throughput", ttft_by_shape=None, layout="auto",
                tune_trials=0, ref_ttft=None):
    """--layout over a fake 4-GPU machine; untuned by default, as these tests judge the layouts as first measured."""
    from rigtune.layout import calibrate_layout

    hw, reg, base = four_gpus
    base = _with_reference(base, ref_levels or {8: 400, 64: 900}, ref_ttft)
    runner = _LevelRunner(by_shape, ttft_by_shape)
    return calibrate_layout(hw, objective, base, reg, layout, replica_runner=runner, tp_runner=runner,
                            tune_trials=tune_trials)


# Two replicas of tp=2 best at 64 users and over both levels weighed alike (89% of each level's best, against
# tp=4's 87%), tp=4 best at 8: the layout the pick serves, with another layout ahead at one level.
MEASURED = {(1, 4): {8: 470, 64: 2000}, (2, 2): {8: 665, 64: 2850}, (4, 1): {8: 860, 64: 2100}}


def test_the_profile_says_where_another_layout_beat_the_pick(four_gpus):
    p = _calibrated(four_gpus, MEASURED)
    assert p.replicas == 2 and p.config.tp == 2
    said = [n for n in p.notes if n.startswith("layout at ")]
    # Both tp=4 trials measured 860 at 8 users: the note names one of them by its batch, which tells them apart.
    batch = four_gpus[2].config.batch
    assert len(said) == 1 and re.fullmatch(rf"layout at 8 users: tp=4, batch ({batch}|{batch * 2}) beat the pick by "
                                           r"29% under throughput \(860 tok/s against the pick's 665\)", said[0])
    assert p.layout_reference == four_gpus[2].config.key()


def test_a_level_closer_than_the_margin_names_no_other_layout(four_gpus):
    close = {**MEASURED, (4, 1): {8: 720, 64: 2500}}  # 8% ahead at 8 users: within what cannot be told apart
    p = _calibrated(four_gpus, close)
    assert not any(n.startswith("layout at ") for n in p.notes)
    assert "layout by load: no other layout beat the pick by 10% or more at any level compared (8, 64 users)" in p.notes


def test_a_layout_that_meets_the_limits_where_the_pick_does_not_is_named_at_any_margin(four_gpus):
    # The busiest level's winner misses balanced's TTFT ceiling at 8 users; tp=4 is slower there but meets it, and
    # everything else misses it at 64 users: nothing meets the limits at every level, so the busiest level's winner
    # is served.
    p = _calibrated(four_gpus, {**MEASURED, (4, 1): {8: 600, 64: 2500}}, objective="balanced",
                    ttft_by_shape={(2, 2): {8: 900, 64: 300}, (4, 1): {64: 900}, (1, 4): {64: 900}},
                    ref_ttft={64: 900})
    assert p.replicas == 2 and p.config.tp == 2
    assert any(re.fullmatch(r"layout at 8 users: tp=4, batch \d+ met the balanced limits there and the pick did "
                            r"not \(600 tok/s against the pick's 665\)", n) for n in p.notes)
    assert ("layout pick: no layout met the balanced limits at every level of users measured (8, 64); the pick "
            "without weighing is served") in p.notes


def test_a_layout_that_meets_the_limits_at_every_level_is_served_over_one_that_misses_at_some(four_gpus):
    p = _calibrated(four_gpus, {**MEASURED, (4, 1): {8: 600, 64: 2500}}, objective="balanced",
                    ttft_by_shape={(2, 2): {8: 900, 64: 300}})
    assert p.replicas == 1 and p.config.tp == 4
    said = [n for n in p.notes if n.startswith("layout pick: ")]
    assert len(said) == 1 and re.fullmatch(
        r"layout pick: weighed alike over every level of users measured \(8, 64\), tp=4, batch \d+ does best \(94% "
        r"of each level's best, on average\) and is served; the pick without weighing, 2 replicas of tp=2, batch "
        r"\d+, scores 50% and missed the limits at 8 users \(`rigtune serve --traffic-mix 64=1` weighs the busiest "
        r"level alone\)", said[0]), said


# What the 4x A100 calibration of 14 Dec 2026 measured (Qwen3.5-9B, agent sessions, the tuned trials of each shape):
# two replicas of tp=2 fastest at 64 users, tp=4 at 8 and 32. The layout arm then measured tp=4 23% ahead at 8
# users, level at 32 and 4% behind at 64.
CALIBRATED_14_DEC = {(1, 4): {8: 459, 32: 1524, 64: 2313}, (2, 2): {8: 655, 32: 1948, 64: 2808},
                     (4, 1): {8: 834, 32: 1960, 64: 2536}}


def test_the_layout_best_over_every_level_is_served_not_the_busiest_levels_winner(four_gpus):
    p = _calibrated(four_gpus, CALIBRATED_14_DEC, ref_levels={64: 1072})  # one GPU measured 64 users only
    assert (p.config.tp, p.replicas) == (4, 1)
    said = [n for n in p.notes if n.startswith("layout pick: ")]
    assert len(said) == 1 and re.fullmatch(
        r"layout pick: weighed alike over every level of users measured \(8, 32, 64\), tp=4, batch \d+ does best "
        r"\(97% of each level's best, on average\) and is served; the pick without weighing, 2 replicas of tp=2, "
        r"batch \d+, scores 93% \(`rigtune serve --traffic-mix 64=1` weighs the busiest level alone\)", said[0]), said
    # of the two tp=4 trials, alike at every level, the one the busiest level's tie-break takes: the larger batch
    assert p.config.batch == 2 * four_gpus[2].config.batch
    # and the levels are set against what is now served, and explain shows why it is served
    assert any(n.startswith("layout at 64 users: 2 replicas of tp=2") for n in p.notes)
    from rigtune.explain import explain_layout

    assert said[0] in explain_layout(p)
    busy = repick_for_mix(p, {64: 1.0}, lambda cfg: ["vllm"])
    assert (busy.config.tp, busy.replicas) == (2, 2)


@pytest.mark.parametrize("at_8, served", [(820, (2, 2)), (760, (4, 1))])
def test_the_busiest_levels_winner_stays_within_the_noise_band_of_the_best_weighed(four_gpus, at_8, served):
    # weighed alike tp=4 scores 98%; the replicas 98% with 820 tok/s at 8 users (within 2%: they stay), 94% with 760
    p = _calibrated(four_gpus, {**MEASURED, (2, 2): {8: at_8, 64: 2850}, (4, 1): {8: 860, 64: 2750}})
    assert (p.config.tp, p.replicas) == served
    assert any(n.startswith("layout pick: ") for n in p.notes) == (served == (4, 1))


@pytest.mark.parametrize("one_gpu, served", [(2800, (2, 2)), (2400, (4, 1))])
def test_one_gpu_measured_at_one_level_overrules_the_weighing_where_it_beats_its_best(four_gpus, one_gpu, served):
    # one GPU measured 64 users only, so it cannot be weighed; tp=4, best weighed alike, serves only where one GPU
    # does not beat it there (on PCIe, tensor parallel can be slower than one GPU)
    p = _calibrated(four_gpus, {**MEASURED, (4, 1): {8: 860, 64: 2500}}, ref_levels={64: one_gpu})
    assert (p.config.tp, p.replicas) == served
    said = [n for n in p.notes if n.startswith("layout pick: ")]
    if served == (2, 2):
        assert len(said) == 1 and re.fullmatch(
            r"layout pick: weighed alike over every level of users measured \(8, 64\), tp=4, batch \d+ does best, but "
            r"one GPU, measured at 64 users and not at every level, beat it there by more than the noise band; the "
            r"pick without weighing, 2 replicas of tp=2, batch \d+, is served", said[0]), said
    else:
        assert len(said) == 1 and "tp=4, batch" in said[0] and "is served; the pick without weighing" in said[0]


def test_one_gpu_within_the_noise_band_of_the_best_weighed_does_not_overrule_it():
    from rigtune.layout import _layout_pick

    # at 64 users one GPU (2845) is 0.5% ahead of tp=4 (2830), whose token budget, a strategy, also puts it behind one
    # GPU in rank_by_level's tie-broken order: within the noise band, a tie, so tp=4, best weighed alike, is served
    one = _trial(1, 1, {64: 2845}, batch=64)
    split = _trial(2, 2, {8: 665, 64: 2850}, batch=128)
    wide = _trial(4, 1, {8: 860, 64: 2830}, batch=128).model_copy(deep=True)
    wide.config = wide.config.model_copy(update={"prefill_budget": 16384})
    assert _layout_pick([one, split, wide], "throughput", None)[0] is wide
    # 3% ahead of it is past the band: the pick without weighing, the replicas
    faster = _trial(1, 1, {64: 2840}, batch=64)
    slower = _trial(4, 1, {8: 860, 64: 2750}, batch=128)
    assert _layout_pick([faster, split, slower], "throughput", None)[0] is split
    # and one GPU that misses the limits where it measured overrules nothing
    late = _trial(1, 1, {64: 2840}, batch=64, ttft_p95={64: 900})
    assert _layout_pick([late, split, slower], "balanced", Constraints())[0] is slower


def test_under_auto_one_gpu_is_weighed_with_the_layouts(four_gpus):
    # one GPU sets the best at 8 users: tp=4's 860 is 86% of it there, not 100%
    p = _calibrated(four_gpus, {**MEASURED, (4, 1): {8: 860, 64: 2500}}, ref_levels={8: 1000, 64: 900})
    assert (p.config.tp, p.replicas) == (4, 1)
    assert any(n.startswith("layout pick: ") and "does best (87% of each level's best" in n for n in p.notes)


def test_the_layout_pick_alone():
    from rigtune.layout import _layout_pick

    wide, split = _trial(4, 1, {8: 860, 64: 2500}), _trial(2, 2, {8: 665, 64: 2850})
    assert _layout_pick([split, wide], "throughput", Constraints())[0] is wide
    assert _layout_pick([split, wide], "throughput", None)[0] is wide
    # efficiency at an arrival rate is judged at that rate, which closed-loop levels cannot weigh: the pick's own
    for t, j in ((wide, 0.5), (split, 0.4)):
        for m in t.metrics.by_concurrency.values():
            m.joules_per_token = j
        t.metrics.joules_per_token = j
    rate = Constraints(arrival_rate=1.0)
    assert _layout_pick([split, wide], "throughput", rate)[0] is wide  # a rate check alone changes no ranking
    slow = _trial(2, 2, {8: 300, 64: 2850})  # under half tp=4's tok/s at 8 users: below efficiency's floor there
    for m in [*slow.metrics.by_concurrency.values(), slow.metrics]:
        m.joules_per_token = 0.4
    assert _layout_pick([slow, wide], "efficiency", Constraints())[0] is wide
    assert _layout_pick([slow, wide], "efficiency", rate) == (slow, [])
    # nothing in `pool` measured every level: nothing to weigh
    assert _layout_pick([split, wide], "throughput", None, pool=[_trial(4, 1, {64: 2500})]) == (split, [])
    # nor where the busiest level's winner is not in `pool`: there is nothing to weigh it against
    assert _layout_pick([split, wide], "throughput", None, pool=[wide]) == (split, [])
    # the busiest level's winner missed the limits at a level: it is not kept on the noise band, however close
    late = _trial(2, 2, {8: 665, 64: 2850}, ttft_p95={8: 900})
    weak = _trial(4, 1, {8: 600, 64: 30})  # 50.5% of each level's best, against late's 50%
    assert _layout_pick([late, weak], "balanced", Constraints())[0] is weak
    # with no noise band, the busiest level's winner that is also the best weighed stays, and nothing is said
    assert _layout_pick([split, _trial(4, 1, {8: 500, 64: 2000})], "throughput",
                        Constraints(noise_tolerance=0.0)) == (split, [])
    # weighed over the levels the busiest level's winner measured: a trial with one more is no reason not to weigh
    extra = _trial(1, 1, {8: 100, 32: 200, 64: 300})
    assert _layout_pick([split, wide, extra], "throughput", None)[0] is wide
    # one level measured: nothing to weigh
    assert _layout_pick([_trial(2, 2, {64: 2850}), _trial(4, 1, {64: 2500})], "throughput", None)[1] == []
    assert _layout_pick([], "throughput", None) == (None, [])
    # `pool` sets the limits and the shares, and only `results` are chosen among: against a third far ahead at 8
    # users, tp=4's lead there counts for less (43% against 33% of the best) than its deficit at 64 (83% against 95%)
    third = _trial(1, 4, {8: 2000, 64: 3000})
    assert _layout_pick([split, wide], "throughput", None, pool=[split, wide, third])[0] is split


def test_the_pick_after_tuning_says_what_it_serves():
    from rigtune.layout import _pick_tuned

    split = _trial(2, 2, {8: 665, 64: 2850})
    small, large = _trial(4, 1, {8: 860, 64: 2500}, batch=64), _trial(4, 1, {8: 860, 64: 2500}, batch=128)
    # alike at every level: the larger batch, unless the tuning ended at the smaller
    assert _pick_tuned([split, small, large], "throughput", None, {})[0] is large
    served, said = _pick_tuned([split, small, large], "throughput", None, {(1, 4): small})
    assert served is small and len(said) == 1 and "tp=4, batch 64 does best" in said[0], said


def test_a_level_the_pick_never_measured_is_not_compared(four_gpus):
    p = _calibrated(four_gpus, {**MEASURED, (2, 2): {64: 2850}})
    assert p.replicas == 2 and p.config.tp == 2
    assert not any(n.startswith("layout at ") for n in p.notes)
    assert "layout by load: no other layout beat the pick by 10% or more at any level compared (64 users)" in p.notes


def test_one_gpu_can_be_the_best_at_a_level(four_gpus):
    p = _calibrated(four_gpus, MEASURED, ref_levels={8: 1000, 64: 900})
    assert "layout at 8 users: one GPU beat the pick by 50% under throughput (1000 tok/s against the pick's 665)" \
        in p.notes


def test_explain_shows_each_layout_at_each_level_beside_the_single_gpu_pick(four_gpus, tmp_path, monkeypatch):
    from rigtune.explain import explain_layout

    p = _calibrated(four_gpus, MEASURED)
    batch = four_gpus[2].config.batch
    lines = explain_layout(p)
    assert lines[0] == "layouts measured, tok/s at each level of users:"
    assert lines[1].split() == ["users", "8", "64"]
    table = [line for line in lines[2:] if line.startswith("  ") and not line.startswith("  (")]
    rows = {line.strip().split("  ")[0]: line.replace("<- served", "").split()[-2:] for line in table}
    assert len(table) == 6 and rows["one GPU"] == ["400", "900"] and rows["4 replicas"] == ["470", "2000"]
    assert rows[f"tp=4, batch {batch}"] == rows[f"tp=4, batch {batch * 2}"] == ["860", "2100"]
    served = [line for line in table if "<- served" in line]
    assert len(served) == 1 and served[0].strip().startswith(f"2 replicas of tp=2, batch {p.config.batch}")
    assert [n for n in p.notes if n.startswith("layout at ")][0] in lines

    path = tmp_path / "profile.json"
    path.write_text(p.model_dump_json(), encoding="utf-8")
    out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=100_000))
    result = CliRunner().invoke(cli.app, ["explain", str(path)])
    assert result.exit_code == 0, result.exception
    assert all(line in out.getvalue() for line in lines) and "x2" in out.getvalue()


def test_explain_by_model_name_takes_a_layout_profile_when_none_came_from_a_command(four_gpus, spec,
                                                                                  tmp_home, monkeypatch):
    from rigtune import cache

    plain = four_gpus[2]
    layouts = _calibrated(four_gpus, MEASURED)
    monkeypatch.setattr(cache, "list_profiles", lambda: [("a", plain), ("b", layouts)])
    out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=100_000))
    result = CliRunner().invoke(cli.app, ["explain", spec.hf_id.split("/")[1]])
    assert result.exit_code == 0, result.exception
    assert "layouts measured, tok/s at each level of users:" in out.getvalue()


def test_a_profile_written_before_the_reference_was_recorded_still_shows_its_layouts(four_gpus):
    from rigtune.explain import explain_layout

    p = _calibrated(four_gpus, MEASURED).model_copy(update={"layout_reference": None})
    lines = explain_layout(p)
    assert not any(line.strip().startswith("one GPU") for line in lines)
    assert "  (the single-GPU pick they were compared with is not recorded in this profile)" in lines


def test_the_reference_is_left_out_of_a_profile_file_without_one(four_gpus):
    hw, reg, base = four_gpus
    assert "layout_reference" not in json.loads(base.model_dump_json())
    p = _calibrated(four_gpus, MEASURED)
    assert type(p).model_validate_json(p.model_dump_json()).layout_reference == p.layout_reference


# _level_notes on its own: the pick, and what it is set against at each level.
def _notes(chosen, others, objective="throughput", cons=None):
    from rigtune.layout import _level_notes

    return _level_notes(chosen, [chosen, *others], objective, cons)


def test_the_note_names_the_largest_gain_not_the_tie_broken_leader():
    pick = _trial(2, 2, {8: 700})
    faster = _trial(4, 1, {8: 777}).model_copy(deep=True)
    faster.config = faster.config.model_copy(update={"kv_dtype": "fp8"})
    simpler = _trial(4, 1, {8: 763})  # within 2% of `faster` and without a quantized cache: ranked first
    assert _notes(pick, [faster, simpler]) == ["layout at 8 users: tp=4, KV fp8 beat the pick by 11% under throughput "
                                               "(777 tok/s against the pick's 700)"]


def test_a_twin_of_the_pick_is_named_by_what_sets_it_apart():
    pick, bigger = _trial(2, 2, {64: 2000}, batch=64), _trial(2, 2, {64: 2400}, batch=128)
    assert _notes(pick, [bigger]) == ["layout at 64 users: 2 replicas of tp=2, batch 128 beat the pick by 20% under "
                                      "throughput (2400 tok/s against the pick's 2000)"]


def test_efficiency_without_energy_readings_compares_on_tok_s_as_its_ranking_does():
    assert _notes(_trial(2, 2, {8: 700}), [_trial(4, 1, {8: 1300})], "efficiency") == [
        "layout at 8 users: tp=4 beat the pick by 86% under efficiency (1300 tok/s against the pick's 700; no energy "
        "reading: compared on tok/s)"]


def test_one_energy_reading_against_none_is_not_turned_into_an_amount():
    pick, other = _trial(2, 2, {8: 700}), _trial(4, 1, {8: 1300})
    pick.metrics.by_concurrency["8"].joules_per_token = 0.3  # the ranking puts a reading ahead of no reading
    assert _notes(pick, [other], "efficiency") == []
    pick.metrics.by_concurrency["8"].joules_per_token = None
    other.metrics.by_concurrency["8"].joules_per_token = 0.3
    assert _notes(pick, [other], "efficiency") == []


def test_a_metric_lower_is_better_counts_its_gain_the_other_way():
    pick, quick = _trial(2, 2, {8: 700}), _trial(4, 1, {8: 600})
    quick.metrics.by_concurrency["8"].tpot_ms = 3  # 40 + 3 x 124 ms a request, against the pick's 40 + 6 x 124
    assert _notes(pick, [quick], "latency") == [
        "layout at 8 users: tp=4 beat the pick by 47% under latency (request_latency_ms 412 against 784; 600 tok/s "
        "against the pick's 700)"]


def test_a_level_where_nothing_else_meets_the_limits_is_not_counted_as_compared():
    pick = _trial(2, 2, {8: 700, 16: 1200, 64: 2000}, ttft_p95={8: 60, 16: 900, 64: 300})
    other = _trial(4, 1, {8: 720, 16: 1300, 64: 3000}, ttft_p95={8: 60, 16: 900, 64: 900})
    assert _notes(pick, [other], "balanced", Constraints()) == [
        "layout by load: no other layout beat the pick by 10% or more at any level compared (8 users)"]


def test_nothing_is_said_where_nothing_else_was_measured_or_nothing_can_be_read():
    pick = _trial(2, 2, {8: 700})
    assert _notes(pick, []) == []
    assert _notes(pick, [_trial(4, 1, {8: float("nan")})]) == []


def test_efficiency_at_an_arrival_rate_says_its_levels_are_judged_otherwise_than_the_pick():
    pick, other = _trial(2, 2, {8: 700}), _trial(4, 1, {8: 720})
    for t, j in ((pick, 0.5), (other, 0.49)):
        t.metrics.by_concurrency["8"].joules_per_token = j
    said = ("layout by load: each level is judged as measured, closed loop; the pick was made on joules per request "
            "at 2 req/s")
    assert _notes(pick, [other], "efficiency", Constraints(arrival_rate=2.0))[-1] == said
    # Also where the only comparison is a level the pick missed the limits at: below half the best tok/s there.
    slow = _trial(2, 2, {8: 300})
    slow.metrics.by_concurrency["8"].joules_per_token = 0.3
    assert _notes(slow, [other], "efficiency", Constraints(arrival_rate=2.0)) == [
        "layout at 8 users: tp=4 met the efficiency limits there and the pick did not (720 tok/s against the pick's "
        "300)", said]


def test_a_requested_layout_is_still_set_against_one_gpu(four_gpus):
    p = _calibrated(four_gpus, MEASURED, ref_levels={8: 1000, 64: 900}, layout="tp")
    assert p.replicas == 1 and p.config.tp == 4
    assert "layout at 8 users: one GPU beat the pick by 16% under throughput (1000 tok/s against the pick's 860)" \
        in p.notes


def test_the_single_gpu_row_is_never_a_layout_trial_of_the_same_key(four_gpus):
    from rigtune.layout import layout_trials

    p = _calibrated(four_gpus, MEASURED)
    tp4 = next(r for r in p.calibration_table if r.stage == "layout" and r.config.tp == 4)
    rows = layout_trials(p.model_copy(update={"layout_reference": tp4.config.key()}))
    assert all(r.stage == "layout" for r in rows) and len(rows) == 5


def test_the_served_row_is_found_by_its_key(four_gpus):
    from rigtune.explain import explain_layout

    p = _calibrated(four_gpus, MEASURED)
    moved = p.model_copy(update={"config": p.config.model_copy(update={"gmu_before_spec": 0.5})})
    assert moved.config.key() == p.config.key() and moved.config != p.config
    assert sum("<- served" in line for line in explain_layout(moved)) == 1


def test_explain_says_where_the_layouts_are_when_the_commands_profile_is_shown(four_gpus, spec, tmp_home,
                                                                                monkeypatch):
    from pathlib import Path

    from rigtune import cache

    base = four_gpus[2]
    seeded = base.model_copy(update={"notes": [*base.notes, "seed measured as x", "seed: your flags were kept"]})
    layouts = _calibrated(four_gpus, MEASURED)
    elsewhere = layouts.model_copy(update={"model_id": layouts.model_id + "-other"})  # the name matches it too
    monkeypatch.setattr(cache, "list_profiles", lambda: [(Path("a.json"), seeded), (Path("c d.json"), elsewhere),
                                                         (Path("b d.json"), layouts)])
    out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=100_000))
    result = CliRunner().invoke(cli.app, ["explain", spec.hf_id.split("/")[1]])
    assert result.exit_code == 0, result.exception
    assert "your flags were kept" in out.getvalue()
    assert "layouts were measured in another cached profile: rigtune explain 'b d.json'" in out.getvalue()
