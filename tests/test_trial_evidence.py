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
