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


def _with_reference(base, levels):
    """`base` with its single-GPU pick's trial measured at these levels."""
    from rigtune.layout import _single_reference

    ref = _single_reference(base)
    out = base.model_copy(deep=True)
    i = next(i for i, r in enumerate(base.calibration_table) if r is ref)
    out.calibration_table[i] = ref.model_copy(update={"metrics": _metrics(levels)})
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
                tune_trials=0):
    """--layout over a fake 4-GPU machine; untuned by default, as these tests judge the layouts as first measured."""
    from rigtune.layout import calibrate_layout

    hw, reg, base = four_gpus
    base = _with_reference(base, ref_levels or {8: 400, 64: 900})
    runner = _LevelRunner(by_shape, ttft_by_shape)
    return calibrate_layout(hw, objective, base, reg, layout, replica_runner=runner, tp_runner=runner,
                            tune_trials=tune_trials)


# The 4x A100 run of 13 Dec 2026 in miniature: two replicas of tp=2 best at 64 users, tp=4 best at 8.
MEASURED = {(1, 4): {8: 470, 64: 2000}, (2, 2): {8: 665, 64: 2850}, (4, 1): {8: 860, 64: 2500}}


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
    # The pick's 8-user level misses balanced's TTFT ceiling; tp=4 is slower there but meets it.
    p = _calibrated(four_gpus, {**MEASURED, (4, 1): {8: 600, 64: 2500}}, objective="balanced",
                    ttft_by_shape={(2, 2): {8: 900, 64: 300}})
    assert p.replicas == 2 and p.config.tp == 2
    assert any(re.fullmatch(r"layout at 8 users: tp=4, batch \d+ met the balanced limits there and the pick did "
                            r"not \(600 tok/s against the pick's 665\)", n) for n in p.notes)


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
    assert rows[f"tp=4, batch {batch}"] == rows[f"tp=4, batch {batch * 2}"] == ["860", "2500"]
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
