"""Small deterministic task panels and measured, paired admission decisions."""

import pytest

from rigtune import agent_tuner as tuner


def test_levels_allow_tail_fillers_but_never_estimate_from_a_small_file():
    assert list(tuner.levels(80, 32)) == [(32, 32), (16, 20), (8, 20), (4, 20), (2, 20), (1, 20)]
    assert list(tuner.levels(20, 16)) == [(16, 20), (8, 20), (4, 20), (2, 20), (1, 20)]
    with pytest.raises(ValueError, match="20"):
        list(tuner.levels(19, 8))


def test_all_starts_count_and_the_exact_deadline_and_95_percent_are_inclusive():
    row = tuner.score(4, None, "search", 20, [1.0] * 19 + [None], 1.0)
    assert (row.on_time, row.started, row.passed) == (19, 20, True)
    assert not tuner.score(4, None, "search", 20, [1.0] * 18 + [1.001, None], 1.0).passed
    assert not tuner.score(4, None, "search", 24, [0.1] * 20, 1.0).passed


async def test_paired_comparison_checks_fresh_tasks_and_measures_defaults_lower():
    calls = []

    async def trial(tasks, users, limits):
        calls.append((tuple(tasks), users, limits))
        missed = 4 if users == 8 and not limits.active else 0
        return [None] * missed + [1.0] * (len(tasks) - missed)

    answer = await tuner.search(list(range(48)), 8, 1.0, float("inf"), trial)
    assert (answer.default, answer.chosen.users, answer.chosen.slots) == (7, 8, 4)
    calls = calls[1:]  # discard warm-up
    assert [c[0] for c in calls[:4]] == [tuple(range(20))] * 2 + [tuple(range(28, 48))] * 2
    assert [c[2].max_in_flight for c in calls[:4]] == [None, 4, 4, None]
    assert calls[1][2].queue == 8 and calls[1][2].order == "priority"
    assert [r.stage for r in answer.runs[:4]] == ["search", "search", "holdout", "holdout"]
    assert min(calls[-1][0]) >= 24


@pytest.mark.parametrize("misses", [(5, 5, 0, 2), (2, 2, 1, 1), (3, 2, 1, 0)])
async def test_failed_holdout_or_overlapping_margin_falls_back_to_passing_defaults(misses):
    async def trial(tasks, users, limits):
        second = int(tasks[0] != 0)
        lost = misses[2 * int(limits.active) + second] if users == 4 else 0
        return [0.1] * (len(tasks) - lost) + [None] * lost

    answer = await tuner.search(list(range(40)), 4, 1.0, float("inf"), trial)
    assert answer.default == answer.chosen.users == 3
    assert answer.chosen.slots is None


async def test_small_file_repeats_instead_of_claiming_confirmation():
    async def trial(tasks, users, limits):
        return [0.1] * len(tasks)

    answer = await tuner.search(list(range(20)), 4, 2, float("inf"), trial)
    assert answer.chosen.slots is None and answer.default == 4
    assert [r.stage for r in answer.runs] == ["search", "search", "repeat", "repeat"]


async def test_budget_keeps_verified_win_and_counts_incomplete_wave_as_started(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(tuner, "monotonic", lambda: now[0])

    async def trial(tasks, users, limits):
        if users < 4:
            now[0] = 1.0
            return [0.1, None]
        return [0.1 if limits.active else None] * len(tasks)

    answer = await tuner.search(list(range(40)), 4, 1, 1.0, trial)
    assert answer.timed_out and answer.default is None
    assert (answer.chosen.users, answer.chosen.slots) == (4, 2)
    assert (answer.runs[-1].on_time, answer.runs[-1].started, answer.runs[-1].passed) == (1, 2, False)


async def test_deadline_before_first_trial_no_calls_and_no_invented_capacity():
    answer = await tuner.search(list(range(40)), 4, 1, 0, None)
    assert answer.timed_out and not answer.runs and answer.chosen is None and answer.default is None


async def test_no_setting_passed():
    async def trial(tasks, users, limits):
        return [None] * len(tasks)

    answer = await tuner.search(list(range(40)), 4, 1, float("inf"), trial)
    assert not answer.timed_out and answer.chosen is None and answer.default is None
    assert [r.users for r in answer.runs] == [4, 4, 2, 2, 1]


async def test_cold_engine_is_warmed_once_at_the_top_without_using_a_recorded_task():
    calls = []

    async def trial(tasks, users, limits):
        calls.append((tasks, users, limits))
        return [10.0 if len(calls) == 1 else 0.1] * len(tasks)

    answer = await tuner.search(list(range(64)), 32, 1, float("inf"), trial)
    assert answer.default == answer.chosen.users == 32
    warm, level, limits = calls[0]
    assert level == len(warm) == 32 and not limits.active
    assert len({s.steps[0].user for s in warm}) == 32
    assert len(calls) == 1 + len(answer.runs)
    assert all(r.started == r.on_time == 32 for r in answer.runs)


@pytest.mark.parametrize("base,tuned", [(17, 17), (24, 24), (31, 31), (17, 24)])
async def test_refine_the_gap_for_both_policies_without_replaying_a_load(base, tuned):
    async def trial(tasks, users, limits):
        cap = tuned if limits.active else base
        return [0.1 if users <= cap else 2.0] * len(tasks)

    result = await tuner.search(list(range(256)), 32, 1, float("inf"), trial)
    assert result.default == base and result.chosen.users == tuned
    assert result.next_load == tuned + 1
    assert not result.chosen.slots if base == tuned else result.chosen.slots == tuned // 2
    loads = [r.users for r in result.runs if r.stage == "search" and r.slots is None]
    assert len(loads) == len(set(loads)) and tuned + 1 in loads


def test_deadline_misses_separate_late_and_cancelled_starts():
    row = tuner.score(2, None, "search", 20, [1.0] * 18 + [1.01, None], 1.0)
    assert row.misses == {"too slow": 1, "unfinished": 1}
