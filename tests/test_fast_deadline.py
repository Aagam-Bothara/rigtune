"""A slow optional worker cannot borrow the incumbent's fresh verification time."""

from contextlib import contextmanager

import pytest

from rigtune.calibrate import deadline, search
from tests.test_fast_search import BASE, SEED, Rig
from tests.test_trial_timing import runner_for


def test_capped_calibration_fails_closed_without_timer(monkeypatch):
    runner = runner_for(monkeypatch, ["on"])
    monkeypatch.setattr(deadline, "deadline_supported", lambda: False)
    s = search.StagedSearch("throughput", runner, fast=True, budget_s=200, confirm_top=3)
    winner, notes = s.run([BASE])
    assert not winner and "Linux" in str(notes) and not s.results


@pytest.mark.parametrize("expire", [False, True])
def test_deadlines_leave_pair_time_and_late_work_cannot_win(monkeypatch, expire):
    rig = Rig(scores=[100, 150, 100, 150])
    runner = runner_for(monkeypatch, ["on"])
    seen = []

    @contextmanager
    def guard(when):
        seen.append(when)
        yield
        if expire and len(seen) == 2:
            raise deadline.TrialExpired("too late")

    def attempt(cfg, stage, arrival_rate, timing, trial):
        result = rig.run(cfg, stage)
        timing.levels = result.timing.levels
        return result

    monkeypatch.setattr(runner, "_run", attempt)
    monkeypatch.setattr(deadline, "trial_deadline", guard)
    monkeypatch.setattr(deadline, "deadline_supported", lambda: True)
    s = search.StagedSearch("throughput", runner, fast=True, budget_s=80, confirm_top=3, seed=SEED,
                            clock=lambda: rig.clock)
    winner, _ = s.run([BASE])
    assert seen[:2] == [80, 56]
    assert winner.config == (SEED if expire else BASE)
    assert winner.stage == "confirm"
    if expire:
        assert not s.results[1].ok and "deadline" in s.results[1].error


def test_healthy_launch_is_counted_when_measurement_expires(monkeypatch):
    from contextlib import nullcontext

    from tests.test_startup_record import CFG

    def expire(*args, **kwargs):
        raise deadline.TrialExpired("slow request")

    runner = runner_for(monkeypatch, ["on"])
    runner.require_load = True
    runner.deadline = 200
    monkeypatch.setattr(deadline, "trial_deadline", lambda when: nullcontext())
    monkeypatch.setattr(search, "run_trial", expire)
    result = runner.run(CFG, "batch")
    assert result.timing.healthy and result.timing.stop_end_s is not None
    assert result.launched and not result.ok and "deadline" in result.error
