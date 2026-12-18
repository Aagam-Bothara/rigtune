"""Live level evidence is side data. Do not change the scored measurements."""

import pytest

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import Workload
from rigtune.models import TrialTiming


@pytest.mark.parametrize("second,valid", [(4, True), (2, False), (None, None)])
def test_level_windows_stay_separate(monkeypatch, second, valid):
    polls = []

    class Watch:
        def __init__(self, *args):
            pass

        def start(self):
            polls.append(True)

        def stop(self):
            pass

        def paired(self, windows):
            polls.append(windows)
            return {"samples": 2, "high_and_waiting": 1}

    monkeypatch.setattr(measure, "CacheWatch", Watch)
    monkeypatch.setattr(measure.doctor, "read_host", lambda: measure.doctor.HostCounters(t=0))

    def run(timing=None):
        rows = iter([(100, 4), (110, second)])

        async def drive(*args, **kwargs):
            base, count = next(rows)
            return [measure.RequestOutcome(ok=True, started_s=base + i // 2 if count else None,
                                           duration_s=1, tokens=4, ttft_s=.1, text="secret")
                    for i in range(count or 4)]

        monkeypatch.setattr(measure, "_drive", drive)
        return measure.run_trial("http://unused", LlmtraceHooks(), Workload(
            n_prompts=4, prefill_tokens=64, decode_tokens=32, concurrencies=(2,)),
            counter=TokenCounter(encode=lambda s: len(s.split()), name="words"),
            warmup=False, timing=timing, close_call=lambda m: True)

    plain = run()
    assert not polls
    trace = TrialTiming(poll_cache=True)
    scored = run(trace)
    data = trace.model_dump(exclude_none=True)
    assert "levels" in data and "poll_cache" not in data and "secret" not in str(data)
    assert trace.valid_load(2) is valid and trace.valid_load(1) is None
    level = data["levels"]["2"]
    assert [r["completed"] for r in level["windows"]] == [4, second or 4]
    assert level["windows"][0]["time_at_target_s"] == 2
    if second:
        assert polls == [True, [(100, 102), (110, 110 + second // 2)]]
        assert level["pressure"] == {"samples": 2, "high_and_waiting": 1}
    else:
        assert polls == [True] and not level["pressure"]
    assert plain.by_concurrency["2"].cache_pressure == scored.by_concurrency["2"].cache_pressure == {}
    assert plain.requests == scored.requests == 4 + (second or 4)


@pytest.mark.parametrize("state", ["on", "no_metrics", "failed_start"])
def test_cache_polling_is_optional_and_records_actual_start(monkeypatch, state):
    from types import SimpleNamespace

    from rigtune.calibrate import pressure

    closed = []

    class Client:
        def __init__(self, **kwargs):
            pass

        def close(self):
            closed.append(True)

    class Thread:
        ident = None

        def __init__(self, **kwargs):
            pass

        def start(self):
            if state == "failed_start":
                raise RuntimeError("cannot start sampler")
            self.ident = 1

        def join(self):
            assert self.ident is not None

    async def drive(*args, **kwargs):
        return [measure.RequestOutcome(ok=True, started_s=10, duration_s=1, tokens=4, ttft_s=.1)]

    monkeypatch.setattr(measure, "_drive", drive)
    monkeypatch.setattr(pressure, "httpx", SimpleNamespace(Client=Client))
    monkeypatch.setattr(pressure, "threading", SimpleNamespace(Thread=Thread, Event=pressure.threading.Event))
    monkeypatch.setattr(pressure.CacheWatch, "_balancer", lambda self: False)
    monkeypatch.setattr(pressure.CacheWatch, "_read", lambda self: {} if state == "no_metrics"
                        else {"cache_peak": {"0": .3}})
    trace = TrialTiming(poll_cache=True)
    metrics = measure.run_trial("http://unused", LlmtraceHooks(), Workload(
        n_prompts=1, prefill_tokens=64, decode_tokens=32, concurrencies=(1,)),
        counter=TokenCounter(encode=lambda s: len(s.split()), name="words"), warmup=False, timing=trace)
    assert metrics.requests == 1 and metrics.failed == 0
    assert closed == [True]
    assert trace.levels["1"]["cache_polling"] is (state == "on")
    assert trace.levels["1"]["pressure"] == {}  # polling need not produce a complete pair


@pytest.mark.parametrize("timing", [None, TrialTiming(poll_cache=False)], ids=["untimed", "no-cache-polling"])
def test_overload_propagates_sampler_start_errors_without_timed_polling(monkeypatch, timing):
    def fail_start(self):
        raise RuntimeError("cache sampler failed")

    async def drive(*args, **kwargs):
        return [measure.RequestOutcome(ok=True, started_s=10, duration_s=1, tokens=4, ttft_s=.1)]

    monkeypatch.setattr(measure.CacheWatch, "start", fail_start)
    monkeypatch.setattr(measure, "_drive", drive)
    workload = Workload(n_prompts=1, prefill_tokens=64, decode_tokens=32, concurrencies=(1,), overload=2)
    with pytest.raises(RuntimeError, match="cache sampler failed"):
        measure.run_trial("http://unused", LlmtraceHooks(), workload, warmup=False, timing=timing,
                          counter=TokenCounter(encode=lambda s: len(s.split()), name="words"))


def test_timed_levels_keep_each_requests_prefill_sample_in_memory_only(monkeypatch):
    """The fast proposer's long-prefill check (part H) reads each request's prompt, cached tokens and first-token
    time at a level: kept beside the timing while the trial runs, never written to a file."""
    monkeypatch.setattr(measure.doctor, "read_host", lambda: measure.doctor.HostCounters(t=0))

    async def drive(*args, **kwargs):
        rows = [measure.RequestOutcome(ok=True, started_s=100 + i, duration_s=1, tokens=2, ttft_s=.25 * (i + 1),
                                       prompt_tokens=100 * (i + 1), cached_tokens=10 * i, text="secret")
                for i in range(3)]
        rows.append(measure.RequestOutcome(ok=False, error="boom", started_s=104, duration_s=1))
        rows.append(measure.RequestOutcome(ok=True, primer=True, started_s=99, duration_s=1, prompt_tokens=7))
        return rows

    monkeypatch.setattr(measure, "_drive", drive)

    def run(timing=None):
        return measure.run_trial("http://unused", LlmtraceHooks(), Workload(
            n_prompts=4, prefill_tokens=64, decode_tokens=32, concurrencies=(2,)),
            counter=TokenCounter(encode=lambda s: len(s.split()), name="words"),
            warmup=False, timing=timing, close_call=lambda m: True)

    trace = TrialTiming()
    run(trace)
    samples = trace.prefill_samples["2"]
    assert samples[:3] == [(100, 0, 250.0, 2, True), (200, 10, 500.0, 2, True), (300, 20, 750.0, 2, True)]
    assert samples[3][4] is False and samples[3][2] is None  # a failed request: no first-token time
    assert all(s[0] != 7 for s in samples)  # a primer is never measured
    assert "prefill_samples" not in trace.model_dump() and "secret" not in str(trace.model_dump())
