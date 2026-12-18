"""req_s: completed requests per second at a measured level (PLAN-0.8 part E). A classifier answering in one or two
tokens is judged by how many requests it finishes, not by output tokens per second, where an answer of two tokens
looks twice as fast as one of one."""

from __future__ import annotations

import math

import pytest

from rigtune import goals
from rigtune.calibrate.objectives import (
    CUSTOM,
    METRICS,
    Constraints,
    Limit,
    enough_level,
    format_goal,
    parse_goal,
    rank,
    resolve_goal,
)
from rigtune.models import Config, TrialMetrics, TrialResult


def _level(c: int, requests: int, failed: int, duration_s: float, tokens: int, ttft_p95: float = 100.0):
    return TrialMetrics(tok_s=tokens / duration_s if duration_s > 0 else 0.0, ttft_ms=ttft_p95 / 2,
                        ttft_p95_ms=ttft_p95, concurrency=c, requests=requests, failed=failed,
                        duration_s=duration_s, output_tokens=tokens)


def _trial(batch: int, *levels: TrialMetrics) -> TrialResult:
    cfg = Config(backend="vllm", quant="bf16", ctx=4096, batch=batch, gpu_memory_utilization=0.9)
    by = {str(m.concurrency): m for m in levels}
    best = max(levels, key=lambda m: m.tok_s)
    return TrialResult(config=cfg, stage="t", metrics=best.model_copy(update={"by_concurrency": by}))


def test_req_s_is_completed_requests_over_the_whole_measured_window():
    req_s = METRICS["req_s"]
    assert (req_s.sense, req_s.load, req_s.optimisable) == ("max", "improves", True)
    # Failures take time but are not completions: 80 done in 40 s.
    assert req_s.read(_level(8, 100, 20, 40.0, 160)) == 2.0
    # Nothing finished in a measured window is a measured zero.
    assert req_s.read(_level(8, 10, 10, 5.0, 0)) == 0.0


@pytest.mark.parametrize("duration", [0.0, -1.0, math.inf, math.nan])
def test_a_level_without_a_measured_window_has_no_req_s(duration):
    assert METRICS["req_s"].read(TrialMetrics(requests=50, duration_s=duration, output_tokens=50)) is None


def test_req_s_goals_and_limits_parse_and_write_back():
    goal = parse_goal("max req_s; ttft_p95_ms<=2000")
    assert goal.optimise == "req_s" and format_goal(goal) == "max req_s; ttft_p95_ms<=2000"
    assert parse_goal("max tok_s; req_s>=3").limits == (Limit("req_s", ">=", 3.0),)
    assert goals.check_optimise("req_s") == "req_s"
    assert goals.parse_limit("req_s>=2.5") == Limit("req_s", ">=", 2.5)
    with pytest.raises(goals.GoalError, match="%best"):
        goals.parse_limit("req_s>=50%best")
    with pytest.raises(goals.GoalError, match="better higher"):
        goals.parse_limit("req_s<=4")
    with pytest.raises(ValueError, match="better higher"):
        parse_goal("min req_s")


def test_req_s_picks_the_trial_finishing_more_requests_where_tok_s_would_not():
    # Two-token answers: 100 requests in 50 s is 4 tok/s but 2 req/s.
    two = _trial(16, _level(64, 100, 0, 50.0, 200))
    # One-token answers: 150 requests in 50 s is 3 tok/s but 3 req/s.
    one = _trial(32, _level(64, 150, 0, 50.0, 150))
    assert rank([two, one], "throughput")[0].result is two
    by_req = rank([two, one], CUSTOM, Constraints(goal="max req_s"))
    assert by_req[0].result is one and by_req[0].score == -3.0


def test_a_trial_without_timing_never_wins_on_req_s_and_misses_a_req_s_floor():
    timed = _trial(16, _level(8, 40, 0, 20.0, 40))
    untimed = _trial(32, TrialMetrics(tok_s=500.0, concurrency=8, requests=400, output_tokens=400))
    ranked = rank([untimed, timed], CUSTOM, Constraints(goal="max req_s"))
    assert ranked[0].result is timed and ranked[1].score == math.inf
    floor = rank([untimed], CUSTOM, Constraints(goal="max tok_s; req_s>=1"))
    assert not floor[0].feasible


def test_req_s_scores_each_trial_at_its_best_level_and_can_stop_at_the_busiest_meeting_the_limits():
    t = _trial(64, _level(8, 40, 0, 20.0, 80, ttft_p95=300.0), _level(64, 300, 0, 50.0, 600, ttft_p95=2500.0))
    within = rank([t], CUSTOM, Constraints(goal="max req_s; ttft_p95_ms<=2000"))[0]
    assert within.concurrency == 8 and within.feasible and within.score == -2.0
    stop = enough_level(CUSTOM, Constraints(goal="max req_s; ttft_p95_ms<=2000"))
    assert stop is not None and stop(t.metrics.by_concurrency["8"]) and not stop(t.metrics.by_concurrency["64"])


def test_presets_are_unchanged_by_req_s():
    cons = Constraints(ttft_ceiling_ms=300.0)
    for objective in ("throughput", "balanced", "latency", "efficiency"):
        goal = resolve_goal(objective, cons)
        assert "req_s" not in (goal.optimise, *(lim.metric for lim in goal.limits))


def test_the_command_line_takes_optimise_req_s_with_a_limit():
    r = goals.resolve(None, "req_s", ["ttft_p95_ms<=2000", "req_s>=1"], ttft_ceiling=None, ttft_percentile=95,
                      tok_s_floor=None, tpot_ceiling=None, workload_ttft_ms=1000.0,
                      workload_tpot_ms=None)
    assert r.objective == CUSTOM
    assert r.constraints.goal == "max req_s; req_s>=1; ttft_p95_ms<=2000"

