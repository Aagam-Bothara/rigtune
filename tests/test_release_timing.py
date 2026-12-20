"""A stopped API process can leave GPU memory in use, including after a failed start."""

import pytest

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import doctor, search
from rigtune.calibrate.workload import Workload
from tests.test_failure_kind import _Live, _LiveBackend
from tests.test_startup_record import CFG, GOOD


def trial(monkeypatch, readings, *, healthy=True, timing=True, wait_s=2.):
    clock = [100.0]
    stopped = []
    calls = []

    def spend(seconds):
        clock[0] += seconds

    def memory(ids):
        assert list(ids) == [3]
        calls.append(bool(stopped))
        return readings[len(calls) - 1]

    class Process(_Live):
        def wait_ready(self, timeout):
            spend(5)
            return healthy

        def stop(self):
            spend(2)
            stopped.append(True)

    class Backend(_LiveBackend):
        def workload_hooks(self, hw, model):
            return LlmtraceHooks(gpu_ids=[3])

        def launch(self, *args, **kwargs):
            return Process()

    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1" if timing else "0")
    monkeypatch.setattr(search.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(search, "run_trial", lambda *args, **kwargs: GOOD)
    monkeypatch.setattr(search, "device_used_mb", lambda ids: None)
    monkeypatch.setattr(doctor, "per_gpu_used_mb", memory)
    monkeypatch.setattr(doctor, "MEMORY_WAIT_S", wait_s)
    runner = search.SubprocessTrialRunner(
        backends={"vllm": Backend("")}, models={"vllm": None}, hw=None, workload=Workload())
    runner.memory_floor = doctor.MemoryFloor({3: 600.0})
    runner.sleep = spend
    result = runner.run(CFG, "batch")
    assert stopped and result.ok is healthy
    assert result.startup.stop_s == 2
    return result.timing, runner.memory_floor.floors, calls


@pytest.mark.parametrize("healthy", [True, False])
def test_release_after_stop_including_failed_health(monkeypatch, healthy):
    # The current reading (950) is within slack of the floor (600). Using it as
    # a fresh baseline would count 1300 as released one second too early.
    timing, floors, calls = trial(monkeypatch, [{3: 950}, {3: 1300}, {3: 850}], healthy=healthy)
    assert timing.released is True and calls == [False, True, True]
    assert timing.stop_end_s == timing.release_start_s == 7
    assert timing.release_end_s == 8 and floors == {3: 600}


def test_release_timeout_pays_once_across_consecutive_launches(monkeypatch):
    # The last reading can differ from both the original floor and earlier polls.
    timing, floors, calls = trial(monkeypatch, [{3: 600}] + [{3: 19000}] * 60 + [{3: 20000}], wait_s=60.)
    assert timing.released is False and calls == [False] + [True] * 61
    assert timing.release_end_s - timing.release_start_s == 60
    shared = doctor.MemoryFloor(floors)
    baseline = {}
    waited = shared.wait([3], lambda s: None, read=lambda ids: {3: 20000}, release_floor=baseline)
    assert waited == 0 and baseline == {3: 20000}
    # A later real drop still reduces the floor.
    assert shared.wait([3], lambda s: None, read=lambda ids: {3: 600}) == 0
    assert shared.floors == {3: 600}


def test_lost_telemetry_is_unknown(monkeypatch):
    timing, floors, calls = trial(monkeypatch, [{3: 600}, {3: 20000}, None])
    assert floors == {3: 600}
    assert timing.released is None and calls == [False, True, True]
    assert timing.release_end_s - timing.release_start_s == 1


@pytest.mark.parametrize("readings", [[None], [{3: 20000}] * 3])
def test_no_check_without_verified_prelaunch_floor(monkeypatch, readings):
    timing, _, calls = trial(monkeypatch, readings)
    assert timing.released is timing.release_start_s is timing.release_end_s is None
    assert calls == [False] * len(readings)


def test_untimed_trials_do_not_poll_after_stopping(monkeypatch):
    timing, _, calls = trial(monkeypatch, [{3: 600}], timing=False)
    assert timing is None and calls == [False]
