"""The doctor: a level measured while the GPU's own hardware slowed it down is marked as in doubt, from the clock-event
reasons the telemetry already reads; SW thermal slowdown and the power cap, the normal operating points, are not."""

from __future__ import annotations

import json
import time
from enum import Enum
from types import SimpleNamespace

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import doctor
from rigtune.calibrate import measure as M
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import Workload
from rigtune.models import TrialMetrics
from tests.test_energy_counter import _fake_drive, _telemetry, fake_nvml


class Reason(Enum):  # llmtrace.data_plane.gpu_sampler.ThrottleReason's shape
    NONE = "none"
    SW_POWER_CAP = "sw_power_cap"
    HW_SLOWDOWN = "hw_slowdown"
    SW_THERMAL = "sw_thermal"
    HW_THERMAL = "hw_thermal"
    HW_POWER_BRAKE = "hw_power_brake"
    UNKNOWN = "unknown"


def test_only_the_hardwares_own_slowdowns_count():
    assert doctor.reasons_from_bits(0x8 | 0x4 | 0x2) == {"hw_slowdown"}  # SW power cap, application clocks: not
    assert doctor.reasons_from_bits(0x20 | 0x40 | 0x80) == {"sw_thermal", "hw_thermal", "hw_power_brake"}
    assert doctor.reasons_from_bits(0) == frozenset() and doctor.reasons_from_bits(None) is None
    assert doctor.reasons_from_llmtrace([Reason.SW_POWER_CAP, Reason.HW_THERMAL]) == {"sw_power_cap", "hw_thermal"}
    assert doctor.reasons_from_llmtrace([Reason.UNKNOWN]) is None and doctor.reasons_from_llmtrace(None) is None


def test_a_sustained_hardware_slowdown_marks_the_level_and_sw_thermal_does_not():
    hw, sw, calm = frozenset({"hw_thermal"}), frozenset({"sw_thermal"}), frozenset()
    assert doctor.slowdown_suspect([hw, hw, calm, None]) is None  # two ticks: a blip
    # Blips scattered through a long level (a clock change now and then) are not a slowdown, nor is a run broken
    # by a tick that read nothing.
    assert doctor.slowdown_suspect(([hw, calm, calm] * 40) + [hw, hw, None, hw]) is None
    said = doctor.slowdown_suspect([calm, hw, hw, frozenset({"hw_power_brake"}), calm, None])
    assert said == ("the GPU was slowed down by its hardware (hw_power_brake, hw_thermal) in 3 of 5 telemetry "
                    "samples, 3 in a row")
    assert doctor.slowdown_suspect([sw] * 50) is None  # a passively cooled card's steady state
    assert doctor.shares([hw, sw, calm, None]) == (1 / 3, 1 / 3) and doctor.shares([None]) == (None, None)


def test_any_gpus_slowdown_is_the_engines_and_a_gpu_unread_leaves_the_tick_unread():
    assert doctor.union([frozenset(), frozenset({"hw_slowdown"})]) == {"hw_slowdown"}
    assert doctor.union([frozenset({"hw_slowdown"}), None]) is None and doctor.union([]) is None


def _s(t, gpu, reasons):
    return SimpleNamespace(timestamp=1000.0 + t, monotonic=t, gpu_id=gpu, power_draw_watts=300.0,
                           memory_used_mb=1000.0, gpu_utilization_pct=90.0, sm_clock_mhz=1400.0,
                           throttle_reasons=reasons)


class _Sampler:
    def __init__(self, raw):
        self.raw = raw

    def stop(self):
        pass

    def drain(self):
        return self.raw


def test_llmtraces_reasons_reach_the_window_summary_over_every_gpu():
    calm, hot = [Reason.SW_POWER_CAP], [Reason.HW_THERMAL]
    raw = [x for k in range(10) for x in (_s(k * 0.1, 0, calm), _s(k * 0.1 + 0.001, 1, hot if k < 4 else calm))]
    tel = M.Telemetry(LlmtraceHooks(gpu_ids=[0, 1]), interval_ms=100)
    tel._llmtrace_sampler, tel._source = _Sampler(raw), "llmtrace"
    tel.stop()
    assert tel.summary.hw_slowdown_share == 0.4 and tel.summary.sw_thermal_share == 0.0
    assert tel.summary.slowdown == ("the GPU was slowed down by its hardware (hw_thermal) in 4 of 10 telemetry samples, "
                                    "4 in a row")


def test_a_tick_missing_a_gpu_or_unreadable_on_one_reads_nothing():
    hot, calm = [Reason.HW_SLOWDOWN], [Reason.NONE]
    raw = [_s(0.0, 0, hot), _s(0.001, 1, calm),  # read on both: hot
           _s(0.1, 0, hot),  # GPU 1's read failed: not read
           _s(0.2, 0, hot), _s(0.201, 1, [Reason.UNKNOWN]),  # GPU 1 could not read its reasons: not read
           _s(0.3, 0, calm), _s(0.301, 1, calm)]
    assert [x.reasons for x in M._per_tick(raw, [0, 1])] == [{"hw_slowdown", "none"}, None, None, {"none"}]


def test_the_idle_tail_is_not_the_levels_health():
    raw = [_s(k * 0.1, 0, [Reason.HW_THERMAL] if k >= 5 else [Reason.NONE]) for k in range(10)]
    tel = M.Telemetry(LlmtraceHooks(gpu_ids=[0]), interval_ms=100, clock=lambda: 0.45)
    tel._llmtrace_sampler, tel._source = _Sampler(raw), "llmtrace"
    tel.mark()  # the active part ends at 0.45 s: the hot ticks are the tail's
    tel.stop()
    assert tel.summary.slowdown is None and tel.summary.hw_slowdown_share == 0.0


def _sampled(monkeypatch, nv, ticks=6):
    """A pynvml Telemetry window that ran at least `ticks` reads."""
    with _telemetry(monkeypatch, nv) as tel:
        deadline = time.monotonic() + 10
        while len(tel._samples) < ticks and time.monotonic() < deadline:
            time.sleep(0.01)
    assert tel.summary.samples >= ticks
    return tel.summary


def test_the_pynvml_fallback_reads_the_same_reasons(monkeypatch):
    nv = fake_nvml(counter_mj=None)
    nv.nvmlDeviceGetCurrentClocksEventReasons = lambda h: 0x40 | 0x4  # HW thermal, and the power cap
    s = _sampled(monkeypatch, nv)
    assert s.hw_slowdown_share == 1.0 and s.slowdown is not None
    del nv.nvmlDeviceGetCurrentClocksEventReasons
    nv.nvmlDeviceGetCurrentClocksThrottleReasons = lambda h: 0x20  # an older nvidia-ml-py's name
    s = _sampled(monkeypatch, nv)
    assert (s.hw_slowdown_share, s.sw_thermal_share, s.slowdown) == (0.0, 1.0, None)
    del nv.nvmlDeviceGetCurrentClocksThrottleReasons
    s = _sampled(monkeypatch, nv)  # neither: not read, which is not healthy either
    assert s.hw_slowdown_share is None and s.slowdown is None


def test_an_older_driver_without_the_newer_call_is_read_through_the_older(monkeypatch):
    nv = fake_nvml(counter_mj=None)

    def missing(h):
        raise RuntimeError("NVML_ERROR_FUNCTION_NOT_FOUND")

    nv.nvmlDeviceGetCurrentClocksEventReasons = missing
    nv.nvmlDeviceGetCurrentClocksThrottleReasons = lambda h: 0x8
    assert _sampled(monkeypatch, nv).hw_slowdown_share == 1.0


class _HotSecondLevel:
    """Telemetry inside run_trial whose second window saw a hardware slowdown."""

    windows = 0

    def __init__(self, hooks, pid=None, interval_ms=100):
        type(self).windows += 1
        hot = type(self).windows == 2
        self.summary = M.TelemetrySummary(source="pynvml", power_w=300.0, energy_j=600.0, samples=20,
                                          hw_slowdown_share=0.5 if hot else 0.0, sw_thermal_share=0.1,
                                          slowdown="slowed" if hot else None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


def test_a_trial_carries_each_levels_doubts_and_says_them_on_the_whole(monkeypatch):
    _HotSecondLevel.windows = 0
    monkeypatch.setattr(M, "Telemetry", _HotSecondLevel)
    monkeypatch.setattr(M, "_drive", _fake_drive)
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(1, 4))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter())
    assert m.by_concurrency["1"].suspect == [] and m.by_concurrency["4"].suspect == ["at 4 users, slowed"]
    assert m.suspect == ["at 4 users, slowed"] and m.hw_slowdown_share == 0.5 and m.sw_thermal_share == 0.1


def test_a_trial_without_doubts_is_written_as_before():
    data = json.loads(TrialMetrics(tok_s=1.0).model_dump_json())
    assert not {"suspect", "hw_slowdown_share", "sw_thermal_share"} & set(data)
    kept = TrialMetrics(tok_s=1.0, suspect=["slowed"], hw_slowdown_share=0.5)
    assert TrialMetrics.model_validate_json(kept.model_dump_json()) == kept


def test_the_rate_check_carries_its_windows_doubts(monkeypatch):
    _HotSecondLevel.windows = 1  # its one window is the hot one
    monkeypatch.setattr(M, "Telemetry", _HotSecondLevel)

    async def drive_open(base_url, hooks, workload, times, window, timeout, counter):
        return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100, token_source="usage")] * 4, 10.0, 2

    monkeypatch.setattr(M, "_drive_open", drive_open)
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(1,))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(),
                    arrival_rate=1.0)
    assert m.open_loop and m.suspect == ["at 1 requests a second, slowed"] and m.hw_slowdown_share == 0.5
