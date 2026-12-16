"""Small deterministic task panels and measured, paired admission decisions."""

import pytest

from rigtune import agent_tuner as tuner
from rigtune.agent_replay import Timings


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
    assert [c[0] for c in calls[:6]] == [tuple(range(20))] * 3 + [tuple(range(28, 48))] * 3
    assert [c[2].max_in_flight for c in calls[:6]] == [None, 4, 6, 6, 4, None]
    assert calls[1][2].queue == 8 and calls[1][2].order == "priority"
    assert [r.stage for r in answer.runs[:6]] == ["search"] * 3 + ["holdout"] * 3
    assert calls[-1][0] == tuple(range(20)) and answer.runs[-1].stage == "repeat"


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


async def test_a_tuned_setting_whose_fillers_failed_cannot_win():
    async def trial(tasks, users, limits):
        out = Timings([0.1 if limits.active or users < 4 else None] * len(tasks))
        if limits.active and users == 4:
            out.filler_error = "HTTP 500"  # the load was not kept up, so finishing on time proves nothing
        return out

    answer = await tuner.search(list(range(80)), 4, 1, float("inf"), trial)
    assert not any(r.passed for r in answer.runs if r.users == 4)
    assert answer.chosen.users == 3 and answer.rejected[4] == "missed"


async def test_no_setting_passed():
    async def trial(tasks, users, limits):
        return [None] * len(tasks)

    answer = await tuner.search(list(range(40)), 4, 1, float("inf"), trial)
    assert not answer.timed_out and answer.chosen is None and answer.default is None
    assert [r.users for r in answer.runs] == [4, 4, 4, 2, 2, 1]


async def test_cold_engine_is_warmed_once_at_the_top_without_using_a_recorded_task():
    calls = []

    async def trial(tasks, users, limits):
        calls.append((tasks, users, limits))
        return [10.0 if len(calls) == 1 else 0.1] * len(tasks)

    answer = await tuner.search(list(range(64)), 32, 1, float("inf"), trial)
    assert answer.default == answer.chosen.users == 32
    warm, level, limits = calls[0]
    assert level == len(warm) == 32 and not limits.active
    assert len({s.steps[0].user.split()[0] for s in warm}) == 32  # no prompt starts like another
    assert all(1600 < len(s.steps[0].user) < 2400 for s in warm)  # about 500 tokens, as calibration's warm-up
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


@pytest.mark.parametrize("measured,winning", [(3, 3), (4, 6), (16, 6)])
async def test_add_distinct_rivals_only_when_useful_and_confirm_the_same_slots(measured, winning):
    slots = []

    async def trial(tasks, users, limits):
        if users == 8 and isinstance(tasks[0], int):
            slots.append(limits.max_in_flight)
        ok = users < 8 or limits.max_in_flight == winning
        return [0.5 if ok else 5.0] * len(tasks)

    result = await tuner.search(list(range(100)), 8, 1, float("inf"), trial, measured=measured)
    assert result.chosen.users == 8 and result.chosen.slots == winning
    options = [None, 4, 6] + ([3] if measured == 3 else [])
    assert slots == options + options[::-1]


async def test_do_not_join_different_winning_settings_across_panels():
    async def trial(tasks, users, limits):
        slots = 4 if tasks[0] == 0 else 6
        return [0.1 if users < 8 or limits.max_in_flight == slots else 10.0] * len(tasks)

    result = await tuner.search(list(range(80)), 8, 1, float("inf"), trial)
    assert [r.slots for r in result.runs if r.users == 8] == [None, 4, 6, 6, 4, None]
    assert result.default == result.chosen.users == 7


async def test_narrow_challenger_miss_also_tries_three_quarters():
    async def trial(tasks, users, limits):
        lost = 2 if limits.max_in_flight == 4 else 0
        return [2.0] * lost + [0.1] * (len(tasks) - lost)

    result = await tuner.search(list(range(80)), 8, 1, float("inf"), trial)
    assert [r.slots for r in result.runs] == [None, 4, 6, 6, 4, None]
    assert result.chosen.slots is None


@pytest.mark.parametrize("size,fresh", [(84, True), (83, False)])
async def test_failed_confirmation_spends_its_tasks_but_search_misses_do_not(size, fresh):
    panels = {}

    async def trial(tasks, users, limits):
        if not limits.active and isinstance(tasks[0], int):
            panels.setdefault(users, []).append(list(tasks))
        ok = users <= 16 or (users == 32 and tasks[0] == 0)
        return [0.1 if ok else 2.0] * len(tasks)

    result = await tuner.search(list(range(size)), 32, 1, float("inf"), trial)
    assert result.chosen.users == 16
    assert panels[32][1] == list(range(size - 32, size))
    assert panels[16][1] == (list(range(32, 52)) if fresh else list(range(20)))
    assert result.chosen.stage == ("holdout" if fresh else "repeat")


async def test_no_confirmation_means_the_first_holdout_is_still_available():
    panels = []

    async def trial(tasks, users, limits):
        if users in (16, 20) and not limits.active:
            panels.append(list(tasks))
        return [0.1 if users <= 20 else 2.0] * len(tasks)

    result = await tuner.search(list(range(52)), 32, 1, float("inf"), trial)
    assert panels[1] == list(range(32, 52)) and result.chosen.stage == "repeat"
    assert panels[3] == list(range(20))
