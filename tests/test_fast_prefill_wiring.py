"""Part H in the fast search: proposed only under a first-token limit the user set, scored by its own check."""

from __future__ import annotations

import dataclasses

import pytest

from rigtune import pipeline
from rigtune.calibrate.objectives import Constraints
from rigtune.calibrate.workload import Workload, get_workload
from rigtune.models import Config, TrialMetrics, TrialResult, TrialTiming
from rigtune.pipeline import SearchOptions

BASE = Config(backend="vllm", quant="bf16", ctx=16384, batch=64, gpu_memory_utilization=.9, prefill_budget=8192)


def _trial(cfg: Config, short_ttft: float, long_ttft: float, users: int = 8, errors: int = 0) -> TrialResult:
    """A level at `users` with 12 short (~200-token) and 12 long (~4000-token) uncached prompts."""
    samples = [(200 + i, 0, short_ttft + i, 2, True) for i in range(12)]
    samples += [(4000 + 10 * i, 0, long_ttft + i, 2, True) for i in range(12)]
    samples += [(300, 0, None, 0, False)] * errors
    timing = TrialTiming()
    timing.prefill_samples[str(users)] = samples
    level = TrialMetrics(tok_s=100, ttft_ms=short_ttft, requests=24 + errors, failed=errors, output_tokens=48,
                         concurrency=users, duration_s=10.0)
    return TrialResult(config=cfg, stage="prefill", timing=timing,
                       metrics=level.model_copy(update={"by_concurrency": {str(users): level}}))


def test_only_a_first_token_limit_the_user_set_counts():
    w = get_workload("default")
    opts = SearchOptions(fast=True)
    default = pipeline.default_constraints(w, opts)
    assert pipeline.user_ttft_limit("balanced", default, w, opts) == (None, [])
    mine = dataclasses.replace(default, ttft_ceiling_ms=800.0)
    assert pipeline.user_ttft_limit("balanced", mine, w, opts) == (800.0, [])
    assert pipeline.user_ttft_limit("throughput", mine, w, opts) == (800.0, [])
    goal = Constraints(goal="max tok_s; ttft_p95_ms<=900")
    limit, metrics = pipeline.user_ttft_limit("custom", goal, w, opts)
    assert limit == 900.0 and "ttft_p95_ms" in metrics


def test_no_long_prefill_hooks_without_fast_or_without_a_user_limit():
    w = get_workload("default")
    mine = dataclasses.replace(pipeline.default_constraints(w, SearchOptions()), ttft_ceiling_ms=800.0)
    assert pipeline.fast_prefill_fns(None, "balanced", mine, w, SearchOptions()) == (None, None)
    default = pipeline.default_constraints(w, SearchOptions(fast=True))
    assert pipeline.fast_prefill_fns(None, "balanced", default, w, SearchOptions(fast=True)) == (None, None)
    propose, judge = pipeline.fast_prefill_fns(None, "balanced", mine, w, SearchOptions(fast=True))
    assert callable(propose) and callable(judge)


def _hooks(limit=800.0, workload=None):
    w = workload or get_workload("default")
    mine = dataclasses.replace(pipeline.default_constraints(w, SearchOptions(fast=True)), ttft_ceiling_ms=limit)
    return pipeline.fast_prefill_fns(None, "balanced", mine, w, SearchOptions(fast=True))


def test_proposes_one_adaptive_threshold_holding_the_budget(monkeypatch):
    from rigtune.calibrate import prefill_limit

    monkeypatch.setattr(prefill_limit, "_vllm_flags_supported", lambda: (True, "supported"))
    propose, _ = _hooks()
    leader = _trial(BASE, short_ttft=700, long_ttft=900)
    cand = propose(leader, 8)
    assert cand is not None and cand.long_prefill_token_threshold_adaptive
    assert 0 < cand.long_prefill_token_threshold < 4000 and cand.prefill_budget == BASE.prefill_budget
    uniform = _trial(BASE, short_ttft=700, long_ttft=900)
    uniform.timing.prefill_samples["8"] = [(1000 + i, 0, 700.0 + i, 2, True) for i in range(24)]
    assert propose(uniform, 8) is None  # one prompt length: nothing competes


def test_unknown_cached_tokens_on_a_reused_prefix_propose_nothing(monkeypatch):
    from rigtune.calibrate import prefill_limit

    monkeypatch.setattr(prefill_limit, "_vllm_flags_supported", lambda: (True, "supported"))
    propose, _ = _hooks(workload=Workload(shared_prefix_tokens=1000, concurrencies=(8,)))
    leader = _trial(BASE, short_ttft=700, long_ttft=900)
    leader.timing.prefill_samples["8"] = [(p, None, t, o, ok) for p, _, t, o, ok in leader.timing.prefill_samples["8"]]
    assert propose(leader, 8) is None


@pytest.mark.parametrize("cand_short,cand_long,errors,keep", [
    (300, 950, 0, True),     # short prompts' p95 much lower, long ones barely slower
    (300, 2000, 0, False),   # long prompts starved
    (300, 950, 3, False),    # more errors
    (690, 900, 0, False),    # no real gain for short prompts
])
def test_the_check_judges_the_trial_against_the_leader(monkeypatch, cand_short, cand_long, errors, keep):
    from rigtune.calibrate import prefill_limit

    monkeypatch.setattr(prefill_limit, "_vllm_flags_supported", lambda: (True, "supported"))
    propose, judge = _hooks()
    leader = _trial(BASE, short_ttft=700, long_ttft=900)
    cand = propose(leader, 8)
    trial = _trial(cand, short_ttft=cand_short, long_ttft=cand_long, errors=errors)
    kept, why = judge(leader, trial, 8)
    assert kept is keep
    assert "short p95" in why and "long p95" in why and "completed" in why and "errors" in why


def test_a_trial_that_was_not_proposed_or_has_no_samples_cannot_be_judged():
    _, judge = _hooks()
    leader = _trial(BASE, short_ttft=700, long_ttft=900)
    with pytest.raises(ValueError):
        judge(leader, _trial(BASE.model_copy(update={"batch": 32}), 300, 950), 8)


@pytest.mark.usefixtures("no_network", "tmp_home")
@pytest.mark.parametrize("fast,ceiling,wired", [(True, 800.0, True), (True, None, False), (False, 800.0, False)])
def test_calibrate_hands_the_hooks_to_the_search(monkeypatch, hw_a100, spec, fast, ceiling, wired):
    from rigtune.calibrate import deadline

    monkeypatch.setattr(deadline, "deadline_supported", lambda: True)
    seen = {}

    class Reached(Exception):
        pass

    def capture(**kwargs):
        seen.update(kwargs)
        raise Reached

    monkeypatch.setattr(pipeline, "StagedSearch", capture)
    candidates, reg = pipeline.select(hw_a100, spec)
    plan = pipeline.prepare_and_plan(hw_a100, spec, candidates, reg)
    w = get_workload("default")
    cons = pipeline.default_constraints(w, SearchOptions(fast=fast))
    if ceiling is not None:
        cons = dataclasses.replace(cons, ttft_ceiling_ms=ceiling)
    with pytest.raises(Reached):
        pipeline.calibrate(hw_a100, spec, "balanced", plan, reg, workload=w, constraints=cons, runner=object(),
                           options=SearchOptions(fast=fast))
    assert callable(seen["fast_prefill"]) is wired and callable(seen["fast_prefill_judge"]) is wired
