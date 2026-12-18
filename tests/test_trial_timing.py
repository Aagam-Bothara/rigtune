"""Optional parent-clock offsets live beside a trial in the ledger only."""

from types import SimpleNamespace

import pytest

from rigtune import ledger
from rigtune.calibrate import search
from rigtune.calibrate.workload import Workload
from tests.test_failure_kind import _Live, _LiveBackend
from tests.test_startup_record import CFG, GOOD, _ledger


def runner_for(monkeypatch, mode):
    now = [100.0]

    def spend(seconds):
        now[0] += seconds

    monkeypatch.setattr(search.time, "monotonic", lambda: now[0])

    class Process(_Live):
        started_at = None
        ready_at = None

        def wait_ready(self, timeout):
            spend(7)
            if mode[0] == "raise":
                raise RuntimeError("health failed")
            if mode[0] == "dead":
                return False
            self.ready_at = now[0]
            return True

        def stop(self):
            spend(6)

    class Backend(_LiveBackend):
        def launch(self, *args, **kwargs):
            spend(3)
            if mode[0] == "missing":
                raise RuntimeError("no process")
            process = Process()
            process.started_at = now[0]
            return process

    runner = search.SubprocessTrialRunner(
        backends={"vllm": Backend("")}, models={"vllm": None}, hw=None, workload=Workload())
    runner.memory_floor = SimpleNamespace(wait=lambda *args: spend(2))
    runner.quality = SimpleNamespace(record=lambda *args: spend(4))
    runner.gate = SimpleNamespace(record=lambda *args: spend(5))

    def measure(*args, **kwargs):
        spend(11)
        if mode[0] == "measure":
            raise RuntimeError("measure failed")
        if mode[0] == "off":
            assert "timing" not in kwargs
        else:
            assert kwargs["timing"].elapsed() == 23
        return GOOD

    monkeypatch.setattr(search, "run_trial", measure)
    return runner


@pytest.mark.usefixtures("no_network")
def test_offsets_on_one_clock_and_ledger_only(monkeypatch, tmp_path, hw_a100, spec):
    mode = ["off"]
    book = _ledger(hw_a100, spec, tmp_path)
    monkeypatch.delenv("RIGTUNE_TRIAL_TIMING", raising=False)
    runner = runner_for(monkeypatch, mode)
    plain = runner.run(CFG, "batch")
    assert plain.ok and plain.timing is None
    book.trial(plain, 38)
    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1")
    mode[0] = "on"
    result = runner.run(CFG, "batch")
    assert result.ok and result.startup == plain.startup
    assert result.startup.seconds == 7 and result.startup.stop_s == 6
    assert result.model_copy(update={"started_at": plain.started_at}).model_dump_json() == plain.model_dump_json()
    book.trial(result, 38)
    before, after = ledger.read(book.path)
    assert "timing" not in before and "timing" not in after["trial"]
    assert before["startup"] == after["startup"]
    assert after["duration_s"] == 38
    assert after["timing"] == {
        "memory_start_s": 0, "memory_end_s": 2, "launch_start_s": 2, "launch_end_s": 5,
        "health_end_s": 12, "healthy": True, "measure_start_s": 12, "measure_end_s": 23,
        "quality_start_s": 23, "quality_end_s": 27, "gate_start_s": 27, "gate_end_s": 32,
        "stop_start_s": 32, "stop_end_s": 38,
    }


def test_failures_keep_partial_stamps_and_cannot_reuse_success(monkeypatch):
    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1")
    mode = ["on"]
    runner = runner_for(monkeypatch, mode)
    assert runner.run(CFG, "seed").ok
    for case in ["missing", "dead", "raise", "measure"]:
        mode[0] = case
        result = runner.run(CFG, "confirm")
        assert not result.ok
        t = result.timing
        assert t.launch_start_s == 2 and t.measure_end_s is None and t.gate_start_s is None
        if case == "missing":
            assert result.startup is None and t.exception_s == 5
            assert t.launch_end_s is t.health_end_s is t.stop_start_s is None
        else:
            assert t.launch_end_s == 5 and t.stop_end_s - t.stop_start_s == 6
            if case in {"raise", "dead"}:
                assert result.startup.seconds is None
            if case == "raise":
                assert t.healthy is t.health_end_s is None and t.exception_s == 12
            elif case == "dead":
                assert t.healthy is False and t.health_end_s == 12 and t.exception_s is None
            else:
                assert t.healthy is True and t.measure_start_s == 12 and t.exception_s == 23


@pytest.mark.parametrize("success", [False, True])
def test_first_workload_success_does_not_count_short_warmup_or_wait_for_drain(monkeypatch, success):
    from contextlib import nullcontext

    from rigtune.backends.base import LlmtraceHooks
    from rigtune.calibrate import measure
    from rigtune.calibrate.tokens import TokenCounter
    from rigtune.models import TrialTiming

    seen = []
    now = [9]
    monkeypatch.setattr(TrialTiming, "elapsed", lambda self: now[0])
    monkeypatch.setattr(measure, "_client", lambda *args, **kwargs: nullcontext(object()))

    async def respond(client, url, body, timeout, counter):
        count = body["max_tokens"]
        seen.append((count, body["prompt"]))
        now[0] += 2
        ok = count == 16 or (success and sum(n == 32 for n, _ in seen) > 1)
        return measure.RequestOutcome(ok=ok, tokens=count if ok else 0, duration_s=2, ttft_s=1,
                                      token_source="usage", error=None if ok else "fail")

    monkeypatch.setattr(measure, "_one_request", respond)
    levels = []

    def run(**kwargs):
        workload = Workload(n_prompts=4, prefill_tokens=64, decode_tokens=32, concurrencies=(1,))
        measure.run_trial("http://unused", LlmtraceHooks(), workload,
                          counter=TokenCounter(encode=lambda s: len(s.split()), name="words"),
                          on_level=lambda c, rows: levels.append((c, len(rows))), **kwargs)

    trace = TrialTiming()
    run(timing=trace)
    assert [n for n, _ in seen] == [16, 16, 32, 32, 32, 32]
    assert (trace.warmup_start_s, trace.warmup_end_s) == (9, 13)
    if success:
        assert (trace.first_request_start_s, trace.first_request_end_s) == (15, 17)
    else:
        assert trace.first_request_start_s is trace.first_request_end_s is None
    sent = seen.copy()
    seen.clear()
    run()
    assert sent == seen and levels == [(1, 4), (1, 4)]


@pytest.mark.parametrize("backend,width,stage", [
    ("vllm-cpu", 1, "batch"), ("llamacpp-cpu", 1, "quant"), ("vllm", 1, "compare:my-command"),
    ("vllm", 1, "layout"), ("sglang", 2, "spec"),
])
def test_calibration_switch_leaves_other_runs_alone(monkeypatch, backend, width, stage):
    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1")
    runner = runner_for(monkeypatch, ["off"])
    runner.backends[backend] = runner.backends["vllm"]
    runner.models[backend] = None
    result = runner.run(CFG.model_copy(update={"backend": backend, "tp": width}), stage)
    assert result.ok and result.timing is None


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_timed_default_and_fast_request_the_same_cache_polling(monkeypatch, backend):
    mode = ["off"]
    runner = runner_for(monkeypatch, mode)
    runner.backends[backend] = runner.backends["vllm"]
    runner.models[backend] = None
    cfg = CFG.model_copy(update={"backend": backend})
    monkeypatch.delenv("RIGTUNE_TRIAL_TIMING", raising=False)
    assert runner.run(cfg, "batch").timing is None
    mode[0] = "on"
    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1")
    default = runner.run(cfg, "batch")
    monkeypatch.delenv("RIGTUNE_TRIAL_TIMING")
    runner.require_load = True
    fast = runner.run(cfg, "batch")
    assert default.timing.poll_cache is fast.timing.poll_cache is True


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("starts,expected", [
    ([], None), ([True], "cache polling was on"), ([False], "cache polling was unavailable"),
    ([True, False], "cache polling was on for some"),
])
def test_polling_disclosed_in_profile_and_stage_report(capsys, hw_a100, spec, tmp_path, starts, expected):
    from benchmarks import timed_replay
    from rigtune.models import TrialTiming
    from tests.test_startup_record import FakeRunner, _calibrate

    class Runner(FakeRunner):
        def run(self, cfg, stage):
            trial = super().run(cfg, stage)
            if starts:
                trial.timing = TrialTiming(levels={str(i): {"cache_polling": ok} for i, ok in enumerate(starts, 1)})
            return trial

    book = _ledger(hw_a100, spec, tmp_path)
    profile = _calibrate(hw_a100, spec, Runner(), book)
    capsys.readouterr()
    timed_replay.main([str(book.path)])
    for report in (" ".join(profile.notes), capsys.readouterr().out):
        if expected:
            assert report.count("cache polling") == 1 and expected in report
        else:
            assert "cache polling" not in report
