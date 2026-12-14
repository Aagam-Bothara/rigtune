"""Each multi-GPU layout tuned for itself: the layouts best at some level of users get their own KV cache, kernels,
batch and token budget, one setting at a time, within a few trials (on 4x A100 the single-GPU pick's settings left
one tensor-parallel engine at 912 ms to a first token where stock vLLM took 244)."""

from __future__ import annotations

import pytest

from rigtune.calibrate.objectives import Constraints
from rigtune.models import TrialResult
from tests.test_layout_by_level import _metrics, _trial
from tests.test_tpxdp import _gpus

# (tp, replicas) -> {users: tok/s}: two replicas of tp=2 best at 64 users and over both levels weighed alike, one
# tp=4 engine best at 8.
MEASURED = {(1, 4): {8: 470, 64: 2000}, (2, 2): {8: 665, 64: 2850}, (4, 1): {8: 860, 64: 2100}}


@pytest.fixture
def four_gpus(no_network, spec):
    """A single-GPU calibration on a 4-GPU machine whose pick has an fp8 KV cache, as on the 13 Dec A100s."""
    from rigtune.layout import _single_reference
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    hw = _gpus(4)
    candidates, reg = select(hw, spec, force="vllm")
    base = calibrate(hw, spec, "throughput", prepare_and_plan(hw, spec, candidates, reg), reg, runner=FakeRunner())
    ref = _single_reference(base)
    out = base.model_copy(deep=True)
    out.config = base.config.model_copy(update={"kv_dtype": "fp8_e5m2"})
    i = next(i for i, r in enumerate(base.calibration_table) if r is ref)
    out.calibration_table[i] = ref.model_copy(update={"config": out.config, "metrics": _metrics({8: 400, 64: 900})})
    return hw, reg, out


class _TunedRunner:
    """Each shape's speed at each level, times a factor for each setting given one."""

    def __init__(self, gains=None, fail=(), tpot=None):
        self.gains = gains or {}  # (tp, replicas, field, value) -> factor, or {users: factor}
        self.tpot = tpot or {}  # (tp, replicas, field, value) -> ms per output token at every level (else 6)
        self.fail = fail  # (tp, field, value): trials that do not start
        self.calls = []  # (tp, replicas, kv_dtype, batch, prefill_budget) of each trial, in order

    def _result(self, cfg, replicas, stage):
        self.calls.append((cfg.tp, replicas, cfg.kv_dtype, cfg.batch, cfg.prefill_budget))
        if any(tp == cfg.tp and getattr(cfg, field) == value for tp, field, value in self.fail):
            return TrialResult(config=cfg, stage=stage, metrics=_metrics({8: 1.0}).model_copy(update={"requests": 0}),
                               replicas=replicas, error="engine did not start")
        levels = dict(MEASURED[(cfg.tp, replicas)])
        for (tp, reps, field, value), g in self.gains.items():
            if tp == cfg.tp and reps == replicas and getattr(cfg, field) == value:
                levels = {c: t * (g.get(c, 1.0) if isinstance(g, dict) else g) for c, t in levels.items()}
        m = _metrics(levels)
        for (tp, reps, field, value), ms in self.tpot.items():
            if tp == cfg.tp and reps == replicas and getattr(cfg, field) == value:
                m = m.model_copy(update={"tpot_ms": ms, "by_concurrency": {
                    k: v.model_copy(update={"tpot_ms": ms}) for k, v in m.by_concurrency.items()}})
        return TrialResult(config=cfg, stage=stage, metrics=m, replicas=replicas)

    def run_replicas(self, cfg, gpus, stage):
        from rigtune.layout import gpu_groups

        return self._result(cfg, len(gpu_groups(gpus, max(1, cfg.tp))), stage)

    def run(self, cfg, stage):
        return self._result(cfg, 1, stage)


def _rebase(four_gpus, **update):
    """The same machine with the single-GPU pick (and its trial) changed."""
    from rigtune.layout import _single_reference

    hw, reg, base = four_gpus
    ref = _single_reference(base)
    out = base.model_copy(deep=True)
    out.config = base.config.model_copy(update=update)
    i = next(i for i, r in enumerate(base.calibration_table) if r is ref)
    out.calibration_table[i] = ref.model_copy(update={"config": out.config})
    return hw, reg, out


def _calibrate(four_gpus, runner, **kw):
    from rigtune.layout import calibrate_layout

    hw, reg, base = four_gpus
    return calibrate_layout(hw, "throughput", base, reg, "auto", replica_runner=runner, tp_runner=runner, **kw)


def _tuning(p):
    return [n for n in p.notes if n.startswith("layout tuning of ")]


def test_the_layout_the_pick_would_serve_is_the_best_over_every_level(four_gpus, monkeypatch):
    from rigtune.layout import _single_reference, calibrate_layout

    # weighed alike tp=4 scores 94% of each level's best, the replicas 89%: tp=4 is tuned as the pick judges, the
    # replicas at 64 users, where they are best
    monkeypatch.setitem(MEASURED, (4, 1), {8: 860, 64: 2500})
    p = _calibrate(four_gpus, _TunedRunner())
    said = _tuning(p)
    assert said[0].startswith("layout tuning of tp=4 (the layout the pick would serve, judged as the pick is): ")
    assert said[1].startswith("layout tuning of 2 replicas of tp=2 (best at 64 users, judged there): ")
    assert (p.config.tp, p.replicas) == (4, 1)
    # one GPU, far ahead at 8 users, is best weighed alike (though the replicas beat it at 64): tp=4 is tuned as
    # the best layout
    hw, reg, base = four_gpus
    ref = _single_reference(base)
    base = base.model_copy(deep=True)
    i = next(i for i, r in enumerate(base.calibration_table) if r.config.key() == ref.config.key()
             and r.stage == ref.stage)
    base.calibration_table[i] = ref.model_copy(update={"metrics": _metrics({8: 2000, 64: 2600})})
    runner = _TunedRunner()
    p = calibrate_layout(hw, "throughput", base, reg, "auto", replica_runner=runner, tp_runner=runner)
    assert _tuning(p)[0].startswith("layout tuning of tp=4 (the best layout, one GPU measuring best, judged as the "
                                    "pick is): ")
    assert p.replicas == 1 and p.config.tp in (None, 1)


def test_the_layout_tuned_as_the_pick_is_the_one_it_serves_where_one_gpu_sets_a_levels_best(four_gpus, monkeypatch):
    # one GPU is fastest at 8 users (1300), so it sets that level's best and every layout's share there falls:
    # among the layouts alone tp=4 weighs best, with one GPU the replicas do. The replicas are tuned as the pick is,
    # and what their tuning keeps is what is served.
    from rigtune.layout import _single_reference, calibrate_layout

    monkeypatch.setitem(MEASURED, (4, 1), {8: 860, 64: 2500})
    hw, reg, base = four_gpus
    ref = _single_reference(base)
    base = base.model_copy(deep=True)
    i = next(i for i, r in enumerate(base.calibration_table) if r.config.key() == ref.config.key()
             and r.stage == ref.stage)
    base.calibration_table[i] = ref.model_copy(update={"metrics": _metrics({8: 1300, 64: 900})})
    runner = _TunedRunner(gains={(2, 2, "kv_dtype", "auto"): {8: 1.5, 64: 0.97}})
    p = calibrate_layout(hw, "throughput", base, reg, "auto", replica_runner=runner, tp_runner=runner)
    said = _tuning(p)
    assert said[0].startswith("layout tuning of 2 replicas of tp=2 (the layout the pick would serve, judged as the "
                              "pick is): the unquantized KV cache kept"), said
    assert (p.config.tp, p.replicas, p.config.kv_dtype) == (2, 2, "auto")


def test_tuning_is_overruled_where_the_pick_is_by_one_gpu_measured_at_one_level(four_gpus, monkeypatch):
    # one GPU measured 64 users only (2820): it beats the replicas' unquantized cache there (2736) by more than the
    # noise band, so the pick serves the replicas as they were, and their tuning, judged as the pick is, keeps it not
    from rigtune.layout import _single_reference, calibrate_layout

    monkeypatch.setitem(MEASURED, (4, 1), {8: 860, 64: 2500})
    hw, reg, base = four_gpus
    ref = _single_reference(base)
    base = base.model_copy(deep=True)
    i = next(i for i, r in enumerate(base.calibration_table) if r.config.key() == ref.config.key()
             and r.stage == ref.stage)
    base.calibration_table[i] = ref.model_copy(update={"metrics": _metrics({64: 2820})})
    runner = _TunedRunner(gains={(2, 2, "kv_dtype", "auto"): {8: 1.3, 64: 0.96}})
    p = calibrate_layout(hw, "throughput", base, reg, "auto", replica_runner=runner, tp_runner=runner)
    said = _tuning(p)
    assert said[0].startswith("layout tuning of 2 replicas of tp=2 (the layout the pick would serve, judged as the "
                              "pick is): the unquantized KV cache not kept"), said
    assert (p.config.tp, p.replicas, p.config.kv_dtype) == (2, 2, "fp8_e5m2")


def test_each_contending_layout_is_tuned_a_setting_at_a_time_and_a_tuned_layout_can_become_the_pick(four_gpus):
    runner = _TunedRunner(gains={(4, 1, "kv_dtype", "auto"): 1.2, (2, 2, "kv_dtype", "auto"): 0.95})
    p = _calibrate(four_gpus, runner)
    batch = four_gpus[2].config.batch
    # The layout the pick would serve (from its 512 twin, which the pick took), then tp=4 (from its first trial),
    # one setting each per round, four trials in all; a tie keeps the setting a layout had.
    assert runner.calls[5:] == [(2, 2, "auto", 2 * batch, None), (4, 1, "auto", batch, None),
                                (2, 2, "fp8_e5m2", 2 * batch, 16384), (4, 1, "auto", 2 * batch, None)]
    assert _tuning(p) == [
        "layout tuning of 2 replicas of tp=2 (the layout the pick would serve, judged as the pick is): the "
        "unquantized KV cache not kept; a larger token budget per step not kept",
        "layout tuning of tp=4 (best at 8 users, judged there): the unquantized KV cache kept; the next batch not "
        "kept; not reached within the tuning's trials: a larger token budget per step"]
    # Tuned, one tp=4 engine serves 3000 tok/s at 64 users, past the two replicas' 2850: it is served, at the batch
    # its tuning kept (its 512 trial tied, and the pick prefers where a tuning ended).
    assert (p.replicas, p.config.tp, p.config.kv_dtype, p.config.batch) == (1, 4, "auto", batch)
    assert "--tensor-parallel-size" in p.launch_args and p.calibration_trials == four_gpus[2].calibration_trials + 9


def test_the_trials_are_capped_and_a_layout_not_reached_says_so(four_gpus):
    runner = _TunedRunner()
    p = _calibrate(four_gpus, runner, tune_trials=1)
    assert len(runner.calls) == 6
    assert _tuning(p)[1] == ("layout tuning of tp=4 (best at 8 users, judged there): not reached within the tuning's "
                             "trials: the unquantized KV cache, a larger token budget per step")
    runner = _TunedRunner()
    p = _calibrate(four_gpus, runner, tune_trials=0)
    assert len(runner.calls) == 5 and not _tuning(p)


def test_a_layout_best_at_no_level_is_not_tuned(four_gpus):
    runner = _TunedRunner()
    _calibrate(four_gpus, runner)
    assert [c for c in runner.calls if c[:2] == (1, 4)] == [runner.calls[0]]  # one engine per GPU: measured once


def test_when_one_gpu_is_best_everywhere_the_best_layout_is_tuned_over_every_level(four_gpus):
    hw, reg, base = four_gpus
    from rigtune.layout import _single_reference

    ref = _single_reference(base)
    i = next(i for i, r in enumerate(base.calibration_table) if r is ref)
    base.calibration_table[i] = ref.model_copy(update={"metrics": _metrics({8: 5000, 64: 9000})})
    runner = _TunedRunner()
    p = _calibrate((hw, reg, base), runner)
    assert {c[:2] for c in runner.calls[5:]} == {(2, 2)}
    # The unquantized cache ties, and is kept as the simpler.
    assert _tuning(p) == ["layout tuning of 2 replicas of tp=2 (the best layout, one GPU measuring best, judged as "
                          "the pick is): the unquantized KV cache kept; a larger token budget per step not kept"]
    assert p.replicas == 1 and p.config.tp in (None, 1)  # one GPU still measured best: served


def test_a_change_that_fails_to_start_is_said_and_not_kept(four_gpus):
    runner = _TunedRunner(fail=((4, "kv_dtype", "auto"),))
    p = _calibrate(four_gpus, runner)
    assert _tuning(p)[1].startswith("layout tuning of tp=4 (best at 8 users, judged there): the unquantized KV cache "
                                    "failed; ")
    # The replicas' unquantized cache tied with fp8: kept as the simpler, and served.
    assert "the unquantized KV cache kept" in _tuning(p)[0]
    assert p.replicas == 2 and p.config.tp == 2 and p.config.kv_dtype == "auto"


def test_a_change_the_engine_refuses_or_that_cannot_fit_costs_no_trial(four_gpus, monkeypatch):
    hw, reg, base = four_gpus
    monkeypatch.setattr(reg["vllm"], "known_failure", lambda cfg: "refused" if cfg.kv_dtype == "auto" else None)
    runner = _TunedRunner()
    p = _calibrate(four_gpus, runner)
    assert all(kv == "fp8_e5m2" for _, _, kv, _, _ in runner.calls)
    assert len(runner.calls) == 7 and all("KV cache" not in n for n in _tuning(p))
    import rigtune.memory as memory

    real = memory.estimate
    monkeypatch.setattr(reg["vllm"], "known_failure", lambda cfg: None)
    monkeypatch.setattr(memory, "estimate", lambda hw, m, cfg, mm: real(hw, m, cfg, mm).model_copy(
        update={"feasible": real(hw, m, cfg, mm).feasible and cfg.prefill_budget is None}))
    runner = _TunedRunner()
    p = _calibrate(four_gpus, runner)
    assert all(budget is None for *_, budget in runner.calls)


def test_a_change_is_kept_where_it_wins_most_of_its_layouts_levels():
    from rigtune.layout import _ahead

    old = _trial(4, 1, {8: 860, 16: 1200})

    def beats(new, home):
        return _ahead(new, old, home, "throughput", None, [old, new])

    assert beats(_trial(4, 1, {8: 950, 16: 1300}), [8, 16])
    assert not beats(_trial(4, 1, {8: 950, 16: 1100}), [8, 16])  # one of two: not most
    assert not beats(_trial(4, 1, {8: 950}), [8, 16])  # 16 users not measured: old's
    assert beats(_trial(4, 1, {8: 950}), [8])


def test_a_change_is_held_to_the_floor_the_whole_pool_sets():
    # Latency within a throughput floor of half the best tok/s: four replicas at 2000 set it at 1000, which the
    # quicker change (950) misses, though against the old trial alone (1100) the floor would be 550.
    from rigtune.layout import _ahead as _beats

    old, quick, wide = _trial(4, 1, {8: 1100}), _trial(4, 1, {8: 950}), _trial(1, 4, {8: 2000})
    quick.metrics.by_concurrency["8"].tpot_ms = 3
    quick.metrics = quick.metrics.model_copy(update={"tpot_ms": 3})
    assert _beats(quick, old, None, "latency", None, [old, quick])
    assert not _beats(quick, old, None, "latency", None, [wide, old, quick])
    assert _beats(quick, old, [8], "latency", None, [old, quick])
    assert not _beats(quick, old, [8], "latency", None, [wide, old, quick])
    # A floor given in tok/s is the floor, whatever the best.
    assert _beats(quick, old, None, "latency", Constraints(tok_s_floor_abs=500), [wide, old, quick])


def test_the_floor_rises_with_each_trial_the_tuning_runs(four_gpus):
    # Latency: the unquantized cache doubles tok/s but answers slower, so it is not kept; yet it lifts the floor
    # (half the best tok/s) to 2500. The larger token budget answers quicker at 2000 tok/s, under that floor: not
    # kept either, and the pick, held to the same floor, serves neither.
    from rigtune.layout import calibrate_layout

    hw, reg, base = four_gpus
    runner = _TunedRunner(gains={(4, 1, "kv_dtype", "auto"): 2.0, (4, 1, "prefill_budget", 16384): 0.8},
                          tpot={(4, 1, "kv_dtype", "auto"): 8, (4, 1, "prefill_budget", 16384): 3})
    p = calibrate_layout(hw, "latency", base, reg, "tp", replica_runner=runner, tp_runner=runner)
    assert _tuning(p)[0].endswith("the unquantized KV cache not kept; a larger token budget per step not kept")
    assert p.config.kv_dtype == "fp8_e5m2" and p.config.prefill_budget is None


def test_a_tie_on_a_larger_batch_serves_the_batch_the_tuning_kept(four_gpus):
    from rigtune.layout import calibrate_layout

    hw, reg, base = _rebase(four_gpus, batch=64, kv_dtype="auto")
    runner = _TunedRunner()
    p = calibrate_layout(hw, "throughput", base, reg, "tp", replica_runner=runner, tp_runner=runner)
    # The pick took tp=4's 128 trial; 256 tied, so the tuning kept 128, and the pick serves it (its own tie-break
    # alone would take the larger).
    assert "the next batch not kept" in _tuning(p)[0] and p.config.batch == 128


def test_a_layout_tuned_at_its_own_levels_that_wins_as_the_pick_judges_says_what_is_served(four_gpus):
    # tp=4, best at 8 users, keeps the unquantized cache (faster at 8 and at 64) and then a larger token budget,
    # faster at 8 but slower at 64, where the pick judges it: the pick serves an earlier tp=4 trial, and says so.
    runner = _TunedRunner(gains={(4, 1, "kv_dtype", "auto"): {8: 1.06, 64: 1.2},
                                 (4, 1, "prefill_budget", 16384): {8: 1.1, 64: 0.9}})
    p = _calibrate(four_gpus, runner, tune_trials=6)
    assert "the unquantized KV cache kept" in _tuning(p)[1] and "a larger token budget per step kept" in _tuning(p)[1]
    assert p.config.tp == 4 and p.config.prefill_budget is None
    said = [n for n in p.notes if n.startswith("layout served: ")]
    assert len(said) == 1 and said[0].startswith("layout served: tp=4") and "token budget 16384" in said[0]


def test_explain_tells_tuned_trials_of_one_shape_apart(four_gpus):
    from rigtune.explain import explain_layout

    p = _calibrate(four_gpus, _TunedRunner(gains={(4, 1, "kv_dtype", "auto"): 1.2}))
    rows = [line.strip().split("  ")[0] for line in explain_layout(p)[2:] if line.startswith("  ")
            and not line.startswith("  (")]
    assert len(rows) == len(set(rows)) == 10
    assert f"tp=4, batch {four_gpus[2].config.batch}, KV auto" in rows  # its tuned trial, by what differs


def test_a_layout_below_the_top_of_the_batch_ladder_tries_the_next_batch(four_gpus):
    runner = _TunedRunner()
    p = _calibrate(_rebase(four_gpus, batch=64, kv_dtype="auto"), runner)
    # tp_candidates measured each tensor-parallel shape at 64 and 128. The pick took the replicas' 128 trial: the
    # next rung of vLLM's ladder is 256. tp=4's tuning starts from its 64 trial, whose next rung is the 128 trial.
    assert runner.calls[5][:2] == (2, 2) and runner.calls[5][3] == 256
    assert _tuning(p)[0].startswith("layout tuning of 2 replicas of tp=2 (the layout the pick would serve, judged as "
                                    "the pick is): the next batch not kept")
    assert len(runner.calls) == len(set(runner.calls))


def test_a_token_budget_already_at_the_largest_is_not_changed(four_gpus):
    runner = _TunedRunner()
    _calibrate(_rebase(four_gpus, prefill_budget=16384, kv_dtype="auto"), runner)
    assert {budget for *_, budget in runner.calls} == {16384}


def test_a_change_already_measured_is_not_measured_again(four_gpus):
    # tp=4 measured faster at batch 256 than at 512: tuning starts there, and its next batch is the 512 trial.
    runner = _TunedRunner(gains={(4, 1, "batch", 256): 1.05})
    _calibrate(_rebase(four_gpus, kv_dtype="auto"), runner)
    assert len(runner.calls) == len(set(runner.calls))


def test_the_served_layout_keeps_what_the_pick_would_serve(four_gpus):
    # tp=4 alone (--layout tp), its tuning judged as the pick is: over both levels of users weighed alike. Kept and
    # served, or neither: the note and the profile agree.
    from rigtune.layout import calibrate_layout

    hw, reg, base = four_gpus
    for gains, kept in (({8: 0.95, 64: 1.2}, True), ({8: 1.2, 64: 0.95}, True),
                        # 5% faster at 64 users, the busiest level alone would keep it; 20% slower at 8
                        ({8: 0.8, 64: 1.05}, False)):
        runner = _TunedRunner(gains={(4, 1, "kv_dtype", "auto"): gains})
        p = calibrate_layout(hw, "throughput", base, reg, "tp", replica_runner=runner, tp_runner=runner)
        assert ("the unquantized KV cache kept" if kept else "the unquantized KV cache not kept") in _tuning(p)[0]
        assert p.config.kv_dtype == ("auto" if kept else "fp8_e5m2"), gains
    # A tie: the simpler cache is kept and served, as a quantized cache that only ties is everywhere in rigtune.
    runner = _TunedRunner()
    p = calibrate_layout(hw, "throughput", base, reg, "tp", replica_runner=runner, tp_runner=runner)
    assert "the unquantized KV cache kept" in _tuning(p)[0] and p.config.kv_dtype == "auto"
    # A tie on a setting that is no simpler keeps what the layout had, and the pick serves that.
    runner = _TunedRunner()
    p = calibrate_layout(hw, "throughput", base.model_copy(update={"config": base.config.model_copy(
        update={"kv_dtype": "auto"})}), reg, "tp", replica_runner=runner, tp_runner=runner)
    assert "a larger token budget per step not kept" in _tuning(p)[0] and p.config.prefill_budget is None


def test_a_layouts_tuning_starts_from_its_best_trial_at_its_levels(four_gpus):
    batch = four_gpus[2].config.batch
    runner = _TunedRunner(gains={(4, 1, "batch", 2 * batch): 1.1})  # tp=4's doubled batch: 10% faster
    _calibrate(four_gpus, runner)
    assert next(c for c in runner.calls[5:] if c[0] == 4) == (4, 1, "auto", 2 * batch, None)


def test_a_change_the_search_knows_cannot_run_is_not_tried(four_gpus, monkeypatch):
    import rigtune.pipeline as pipeline

    real = pipeline.combination_fits

    def no_budgets(hw, reg, plan):
        fits = real(hw, reg, plan)
        return lambda c: fits(c) and c.prefill_budget is None  # as SGLang's on a 24 GB card

    monkeypatch.setattr(pipeline, "combination_fits", no_budgets)
    runner = _TunedRunner()
    _calibrate(four_gpus, runner)
    assert all(budget is None for *_, budget in runner.calls)


def test_a_chain_of_ties_may_simplify_a_layout_but_not_take_it_below_where_it_started():
    from rigtune.layout import _beats

    def trial(tok_s, **update):
        t = _trial(4, 1, {64: tok_s})
        t.config = t.config.model_copy(update=update)
        return t

    start = trial(1000, kv_dtype="fp8_e5m2", prefill_budget=128)
    simpler = trial(985, kv_dtype="auto", prefill_budget=128)  # 1.5% down, one strategy fewer: a tie, kept
    assert _beats(simpler, start, start, None, "throughput", None, [start, simpler])
    simplest = trial(970, kv_dtype="auto", prefill_budget=None, batch=256)  # a tie with `simpler`, 3% below start
    pool = [start, simpler, simplest]
    assert not _beats(simplest, simpler, start, None, "throughput", None, pool)
    assert _beats(simplest, simpler, simpler, None, "throughput", None, pool)  # held to `simpler` alone, it ties
    # A tie on a setting that is no simpler keeps what the layout had; a measurable gain is always kept.
    assert not _beats(trial(1005, kv_dtype="fp8_e5m2", prefill_budget=4096), start, start, None, "throughput", None,
                      pool)
    assert _beats(trial(1100, kv_dtype="fp8_e5m2", prefill_budget=4096), start, start, None, "throughput", None,
                  pool)


def test_a_tuning_does_not_drift_below_where_it_started(four_gpus):
    # tp=4 from batch 128 with a 128-token budget and an fp8 cache: the unquantized cache ties 1.5% down and is kept
    # (simpler); the next batch (256, the budget left to the engine, simpler again) ties with that 1.5% further down,
    # 3% below the start: not kept, and the pick serves batch 128.
    from rigtune.layout import calibrate_layout

    hw, reg, base = _rebase(four_gpus, batch=64, prefill_budget=128)
    runner = _TunedRunner(gains={(4, 1, "kv_dtype", "auto"): 0.985, (4, 1, "batch", 256): 0.985})
    p = calibrate_layout(hw, "throughput", base, reg, "tp", replica_runner=runner, tp_runner=runner)
    assert "the unquantized KV cache kept; the next batch not kept" in _tuning(p)[0]
    assert (p.config.kv_dtype, p.config.batch) == ("auto", 128)


def test_a_layout_stage_says_what_the_doctor_found_over_its_own_trials(four_gpus, monkeypatch):
    from rigtune.calibrate import doctor

    seen = []
    monkeypatch.setattr(doctor, "findings", lambda trials, where=None: seen.append((len(trials), where)) or ["found"])
    p = _calibrate(four_gpus, _TunedRunner())
    layout_trials = sum(1 for r in p.calibration_table if r.stage == "layout")
    assert p.notes[-1] == "found" and seen == [(layout_trials, "layout stage")]


def test_explain_says_what_the_doctor_found(four_gpus, tmp_path, monkeypatch):
    import io

    from rich.console import Console
    from typer.testing import CliRunner

    from rigtune import cli

    p = _calibrate(four_gpus, _TunedRunner())
    p.notes.append("doctor: 1 level(s) paced by the load generator rather than the engine (at 64 users)")
    path = tmp_path / "profile.json"
    path.write_text(p.model_dump_json(), encoding="utf-8")
    out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=100_000))
    assert CliRunner().invoke(cli.app, ["explain", str(path)]).exit_code == 0
    assert "doctor: 1 level(s) paced by the load generator rather than the engine (at 64 users)" in out.getvalue()
