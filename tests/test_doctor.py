"""The doctor: a level measured while the GPU's own hardware slowed it down is marked as in doubt, from the clock-event
reasons the telemetry already reads; SW thermal slowdown and the power cap, the normal operating points, are not."""

from __future__ import annotations

import asyncio
import json
import time
from enum import Enum
from types import SimpleNamespace

import pytest
from fastapi import Request  # module level: FastAPI reads the route's annotation from the module's globals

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


# ---------------------------------------------------------------------------------------------- the host
PSI = "some avg10=0.00 avg60=0.00 avg300=0.00 total={some}\nfull avg10=0.00 avg60=0.00 avg300=0.00 total={full}\n"


def _tree(root, v2=True, v1=False, cpu=(0, 0), mem=(0, 0), periods=(0, 0), oom=0, v1_oom=0, vmstat=(0, 0)):
    """/proc and /sys/fs/cgroup as Linux lays them out, under `root`: a cgroup v2 container's own directory, a cgroup
    v1 memory controller, and the machine's counters (vmstat = (oom_kill, pswpin))."""
    proc = root / "proc"
    (proc / "self").mkdir(parents=True, exist_ok=True)
    (proc / "pressure").mkdir(exist_ok=True)
    (proc / "pressure" / "cpu").write_text(PSI.format(some=1e6, full=0))  # the machine's: "full" undefined here
    (proc / "pressure" / "memory").write_text(PSI.format(some=1e6, full=1e6))
    (proc / "vmstat").write_text(f"nr_free_pages 100\noom_kill {vmstat[0]}\npswpin {vmstat[1]}\n")
    lines = (["0::/box.slice"] if v2 else []) + (["4:memory:/docker/abc"] if v1 else [])
    (proc / "self" / "cgroup").write_text("\n".join(lines) + "\n")
    if v2:
        cg = root / "sys" / "fs" / "cgroup" / "box.slice"
        cg.mkdir(parents=True, exist_ok=True)
        (cg / "cgroup.controllers").write_text("cpu memory\n")
        (cg / "cpu.pressure").write_text(PSI.format(some=cpu[0], full=cpu[1]))
        (cg / "memory.pressure").write_text(PSI.format(some=mem[0], full=mem[1]))
        (cg / "cpu.stat").write_text(f"usage_usec 5\nnr_periods {periods[0]}\nnr_throttled {periods[1]}\n"
                                     "throttled_usec 999999999\n")
        (cg / "memory.events").write_text(f"low 0\nhigh 0\nmax 0\noom 0\noom_kill {oom}\n")
    if v1:
        mem_dir = root / "sys" / "fs" / "cgroup" / "memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "memory.oom_control").write_text(f"oom_kill_disable 0\nunder_oom 0\noom_kill {v1_oom}\n")


def _read(root, container, clock=None):
    return doctor.read_host(root, clock=clock or (lambda: 0.0), windows=False, container=container)


@pytest.mark.real_host
def test_a_containers_own_counters_are_read_never_the_machines(tmp_path):
    clock = iter([10.0, 20.0])
    _tree(tmp_path, vmstat=(7, 100))
    before = _read(tmp_path, True, lambda: next(clock))
    _tree(tmp_path, cpu=(4e6, 2e6), mem=(1e6, 1e6), periods=(1000, 300), oom=1, vmstat=(9, 900))
    after = _read(tmp_path, True, lambda: next(clock))
    assert (after.source, before.oom_kills, after.oom_kills, after.swap_in_pages) == ("cgroup", 0, 1, None)
    host, why = doctor.host_pressure(before, after)  # a 10 s window
    # Throttled in 30% of the quota's periods (throttled_usec, summed over CPUs, is not a share and is not read).
    assert host == {"cpu_some_share": 0.4, "cpu_full_share": 0.2, "memory_stall_share": 0.1,
                    "cpu_quota_share": 0.3, "oom_kills": 1}
    assert why == ["the kernel killed 1 process(es) in the container for memory",
                   "every task in the container stalled on memory 10% of the time",
                   "every task in the container waited for a CPU 20% of the time"]  # the quota: recorded only


@pytest.mark.real_host
def test_a_cgroup_v1_container_reads_its_own_kills_and_nothing_of_the_machines(tmp_path):
    _tree(tmp_path, v2=False, v1=True, v1_oom=2, vmstat=(50, 50))
    c = _read(tmp_path, True)
    assert (c.source, c.oom_kills, c.cpu_some_us, c.mem_full_us, c.swap_in_pages) == ("cgroup", 2, None, None, None)


@pytest.mark.real_host
def test_a_container_whose_own_counters_are_hidden_reads_nothing(tmp_path):
    _tree(tmp_path, v2=False, vmstat=(50, 50))  # another tenant's kills would be in /proc/vmstat
    c = _read(tmp_path, True)
    assert c.source is None and c.oom_kills is None and doctor.host_pressure(c, c) == ({}, [])


@pytest.mark.real_host
def test_outside_a_container_the_machines_counters_are_read(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor.os, "sysconf", lambda name: 65536, raising=False)  # a 64 KiB-page ARM host
    clock = iter([0.0, 1.0])
    _tree(tmp_path, v2=False, vmstat=(3, 0))
    before = _read(tmp_path, False, lambda: next(clock))
    _tree(tmp_path, v2=False, vmstat=(3, 2048))
    after = _read(tmp_path, False, lambda: next(clock))
    assert (after.source, after.cpu_some_us, after.cpu_full_us, after.oom_kills) == ("system", 1e6, None, 3)
    host, why = doctor.host_pressure(before, after)
    assert host["swap_in_mb"] == 128.0 and "cpu_full_share" not in host
    assert why == ["the machine swapped in 128 MB"]


@pytest.mark.real_host
def test_windows_reads_nothing(tmp_path):
    _tree(tmp_path, vmstat=(3, 0))
    assert _read(tmp_path, False).source is not None
    c = doctor.read_host(tmp_path, windows=True, container=False)
    assert (c.source, c.cpu_some_us, c.oom_kills) == (None, None, None)


def test_two_readings_from_different_places_are_not_compared():
    a = doctor.HostCounters(t=0.0, source="cgroup", oom_kills=0)
    b = doctor.HostCounters(t=1.0, source="system", oom_kills=412)
    assert doctor.host_pressure(a, b) == ({}, [])


def test_each_reason_has_its_own_bar_and_the_quota_is_never_one():
    def window(**after):
        start = doctor.HostCounters(t=0.0, source="cgroup", cpu_full_us=0, mem_full_us=0, periods=0,
                                    throttled_periods=0, oom_kills=0, swap_in_pages=0)
        return doctor.host_pressure(start, doctor.HostCounters(t=1.0, source="cgroup", **after))[1]

    calm = dict(cpu_full_us=1e5, mem_full_us=5e4, periods=100, throttled_periods=100, oom_kills=0,
                swap_in_pages=64 * 256)
    assert window(**calm) == []  # 10%, 5%, no kill, 64 MB: each at its bar; throttled in every period: recorded
    assert len(window(**{**calm, "cpu_full_us": 1.1e5})) == 1
    assert len(window(**{**calm, "mem_full_us": 6e4})) == 1
    assert len(window(**{**calm, "oom_kills": 1})) == 1
    assert len(window(**{**calm, "swap_in_pages": 65 * 256})) == 1
    # A counter that went backwards (a cgroup recreated between the readings) reads as nothing, not a negative.
    backwards = doctor.host_pressure(doctor.HostCounters(t=0.0, source="cgroup", mem_full_us=5e5),
                                     doctor.HostCounters(t=1.0, source="cgroup", mem_full_us=0.0))
    assert backwards == ({"memory_stall_share": 0.0}, [])


def test_a_level_under_host_pressure_is_in_doubt_and_says_so(monkeypatch):
    _HotSecondLevel.windows = 10  # no GPU slowdown in any window
    monkeypatch.setattr(M, "Telemetry", _HotSecondLevel)
    monkeypatch.setattr(M, "_drive", _fake_drive)
    readings = iter([doctor.HostCounters(t=t, source="system", mem_full_us=us)
                     for t, us in ((0.0, 0), (1.0, 0), (2.0, 0), (3.0, 2e5))])
    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: next(readings))
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(1, 4))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter())
    assert m.by_concurrency["1"].suspect == [] and m.by_concurrency["1"].host.memory_stall_share == 0.0
    said = "at 4 users, every task in the machine stalled on memory 20% of the time"
    assert m.by_concurrency["4"].suspect == [said] and m.suspect == [said]
    assert m.host.memory_stall_share == 0.2  # the worst level, whichever level the trial reports


def test_a_host_that_read_nothing_is_written_as_before():
    from rigtune.models import HostPressure

    assert "host" not in json.loads(TrialMetrics(tok_s=1.0).model_dump_json())
    assert json.loads(HostPressure(oom_kills=0).model_dump_json()) == {"oom_kills": 0}


def test_with_client_processes_the_level_starts_once_they_are_up(monkeypatch):
    events = []
    monkeypatch.setattr(M, "Telemetry", _HotSecondLevel)
    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: events.append("read") or doctor.HostCounters(t=0.0))

    def clients(base_url, hooks, workload, concurrency, timeout, n, keep_text=False, on_go=None, load=None):
        events.append("processes up")
        on_go()
        events.append("requests")
        return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100, token_source="usage")] * 4, 1.0

    monkeypatch.setattr(M, "_drive_clients", clients)
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(4,))
    M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(), clients=2)
    assert events == ["processes up", "read", "requests", "read"]


def test_the_rate_checks_last_reading_is_inside_its_window(monkeypatch):
    events = []

    class Window(_HotSecondLevel):
        def __exit__(self, *exc):
            events.append("window closed")

    monkeypatch.setattr(M, "Telemetry", Window)
    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: events.append("read") or doctor.HostCounters(t=0.0))

    async def drive_open(base_url, hooks, workload, times, window, timeout, counter):
        return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100, token_source="usage")] * 4, 10.0, 2

    monkeypatch.setattr(M, "_drive_open", drive_open)
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(1,))
    M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(), arrival_rate=1.0)
    assert events == ["read", "read", "window closed"]


def test_the_client_processes_say_when_they_go_before_any_request_is_sent():
    from tests.test_measure_and_proxy import _Server
    from tests.test_strategies import _counting_engine

    app = _counting_engine("a")
    seen = []
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=2, concurrencies=(4,))
    with _Server(app) as s:
        outcomes, _ = M._drive_clients(s.url, LlmtraceHooks(), wl, 4, 30.0, clients=2,
                                       on_go=lambda: seen.append(app.state.count))
    assert seen == [0] and app.state.count == 4 and all(o.ok for o in outcomes)


def test_a_close_call_measured_again_keeps_the_levels_first_reading(monkeypatch):
    reads = []
    monkeypatch.setattr(M, "Telemetry", _HotSecondLevel)
    monkeypatch.setattr(M, "_drive", _fake_drive)
    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: reads.append(len(reads)) or doctor.HostCounters(t=0.0))
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(4,))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(),
                    close_call=lambda metrics: True)
    assert m.by_concurrency["4"].resampled and reads == [0, 1]  # its start, its end: not again for the re-measure


@pytest.mark.real_host
def test_a_cgroup_v1_machine_outside_a_container_reads_the_machine(tmp_path):
    _tree(tmp_path, v2=False, v1=True, v1_oom=2, vmstat=(50, 0))
    assert (_read(tmp_path, False).source, _read(tmp_path, False).oom_kills) == ("system", 50)


def test_a_trials_host_is_its_worst_levels_not_only_the_one_it_reports(monkeypatch):
    def drive(base_url, hooks, workload, concurrency, timeout, counter=None):
        async def run():  # 4 users serve far more: the trial reports that level
            return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100 * 1000 ** (concurrency > 1),
                                     token_source="usage")] * 4
        return run()

    _HotSecondLevel.windows = 10
    monkeypatch.setattr(M, "Telemetry", _HotSecondLevel)
    monkeypatch.setattr(M, "_drive", drive)
    readings = iter([doctor.HostCounters(t=t, source="system", mem_full_us=us)
                     for t, us in ((0.0, 0), (1.0, 2e5), (2.0, 0), (3.0, 0))])  # 1 user: under pressure
    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: next(readings))
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(1, 4))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter())
    assert m.concurrency == 4 and m.host.memory_stall_share == 0.2
    assert m.suspect == ["at 1 users, every task in the machine stalled on memory 20% of the time"]


# ---------------------------------------------------------------------------------------------- the load generator
def test_lag_is_read_as_its_p99_and_max_and_a_p99_needs_a_hundred_wake_ups():
    assert doctor.lag_stats([]) == (None, None)
    assert doctor.lag_stats([float(x) for x in range(1, 101)]) == (100.0, 100.0)
    assert doctor.lag_stats([1.0] * 199 + [50.0]) == (1.0, 50.0)  # one late wake-up in 200 is not the p99
    assert doctor.lag_stats([1.0] * 98 + [50.0]) == (None, 50.0)  # 99 wake-ups: a p99 would be the max


def test_a_client_is_bound_when_its_loop_is_on_the_cpu_nearly_all_the_time():
    assert not doctor.client_bound(None) and not doctor.client_bound(0.89) and doctor.client_bound(0.9)
    assert doctor.busiest(doctor.ClientLoad(busy_shares=[0.2, 0.95, 0.5])) == 0.95
    assert doctor.busiest(doctor.ClientLoad()) is None


def _blocking(seconds):
    """A load generator whose loop is held without using the CPU (e.g. a starved process): late, not busy."""
    async def run():
        await asyncio.sleep(0)
        time.sleep(seconds)
        await asyncio.sleep(0.06)
        return "done"
    return run()


def _spinning(seconds):
    """A load generator at its ceiling: its loop on the CPU the whole time."""
    async def run():
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            sum(range(1000))
        await asyncio.sleep(0)
        return "done"
    return run()


def test_the_watcher_tells_a_late_loop_from_a_busy_one():
    # Real clocks: a machine busy with other work may not schedule the spinning thread all the time, so the spin is
    # measured up to three times and held only to being clearly busier than a loop that sleeps.
    result, lags, late_busy = asyncio.run(M._watched(_blocking(0.2)))
    assert result == "done" and max(lags) >= 100 and late_busy < 0.5
    for _ in range(3):
        result, lags, spin_busy = asyncio.run(M._watched(_spinning(0.8)))
        if spin_busy > 0.6:
            break
    assert result == "done" and spin_busy > 0.6 and spin_busy > late_busy + 0.3


def _fixed_watch(busy_for):
    """M._watched reporting busy_for(result) as the busy share, and 150 wake-ups 5 ms late."""
    async def watched(work):
        result = await work
        return result, [5.0] * 150, busy_for(result)
    return watched


def test_a_level_whose_generator_was_at_its_ceiling_is_client_bound_and_not_in_doubt(monkeypatch):
    def drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        async def run():  # 4 users: the client at its ceiling, serving far more (the level reported)
            return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100 * 1000 ** (concurrency > 1),
                                     token_source="usage")] * 4
        return run()

    _HotSecondLevel.windows = 10
    monkeypatch.setattr(M, "Telemetry", _HotSecondLevel)
    monkeypatch.setattr(M, "_drive", drive)
    monkeypatch.setattr(M, "_watched", _fixed_watch(lambda result: 0.95 if result[0].tokens > 1000 else 0.2))
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(1, 4))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter())
    calm, bound = m.by_concurrency["1"], m.by_concurrency["4"]
    assert not calm.client_bound and calm.client_busy_share == 0.2
    assert bound.client_bound and bound.client_busy_share == 0.95 and bound.suspect == []
    assert (bound.client_lag_p99_ms, bound.client_lag_max_ms) == (5.0, 5.0)
    assert m.concurrency == 4 and m.client_bound and m.client_busy_share == 0.95


def test_a_client_process_sends_what_it_measured_of_itself_with_its_answers(monkeypatch):
    import queue
    import threading

    def drive(base_url, hooks, workload, concurrency, timeout, **kw):
        async def run():
            return ["answer"]
        return run()

    monkeypatch.setattr(M, "_drive", drive)
    monkeypatch.setattr(M, "_watched", _fixed_watch(lambda result: 0.97))
    ready, out, go = queue.Queue(), queue.Queue(), threading.Event()
    go.set()
    M._client_main(3, "http://x", LlmtraceHooks(), Workload(n_prompts=1), 1, 5.0, ready, go, out)
    assert out.get_nowait() == (3, ["answer"], [5.0] * 150, 0.97)


def _slow_engine():
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    app = FastAPI()

    async def completions(req: Request):
        await req.json()

        async def gen():
            await asyncio.sleep(0.3)  # long enough for every client's watcher to wake a few times
            yield 'data: {"choices": [{"text": "x"}]}\n\n'
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    app.add_api_route("/v1/completions", completions, methods=["POST"])
    return app


def test_every_client_process_measures_itself_for_the_level():
    from tests.test_measure_and_proxy import _Server

    load = doctor.ClientLoad()
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=2, concurrencies=(2,))
    with _Server(_slow_engine()) as s:
        outcomes, _ = M._drive_clients(s.url, LlmtraceHooks(), wl, 2, 30.0, clients=2, load=load)
    assert all(o.ok for o in outcomes)
    assert len(load.busy_shares) == 2 and all(0.0 <= b < 0.9 for b in load.busy_shares)  # both waited on the engine
    assert len(load.lags_ms) >= 8  # 0.6 s of requests each: both processes woke several times


def test_the_rate_check_records_its_generators_lag(monkeypatch):
    _HotSecondLevel.windows = 10
    monkeypatch.setattr(M, "Telemetry", _HotSecondLevel)

    async def drive_open(base_url, hooks, workload, times, window, timeout, counter):
        return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100, token_source="usage")] * 4, 10.0, 2

    monkeypatch.setattr(M, "_drive_open", drive_open)
    monkeypatch.setattr(M, "_watched", _fixed_watch(lambda result: 0.93))
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(1,))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(),
                    arrival_rate=1.0)
    assert m.client_bound and m.client_busy_share == 0.93 and m.client_lag_max_ms == 5.0


def test_a_generator_that_kept_up_is_written_as_before():
    data = json.loads(TrialMetrics(tok_s=1.0).model_dump_json())
    assert not {"client_lag_p99_ms", "client_lag_max_ms", "client_busy_share", "client_bound"} & set(data)


# ---------------------------------------------------------------------------------------------- measuring again
class _Windows:
    """Telemetry inside run_trial whose windows, in order, saw a hardware slowdown or not (`hot`)."""

    hot: list = []
    opened = 0

    def __init__(self, hooks, pid=None, interval_ms=100):
        i = type(self).opened
        type(self).opened += 1
        hot = type(self).hot[i] if i < len(type(self).hot) else False
        self.summary = M.TelemetrySummary(source="pynvml", power_w=300.0, energy_j=600.0 + i, samples=20,
                                          hw_slowdown_share=0.5 if hot else 0.0, sw_thermal_share=0.0,
                                          slowdown=f"slowed in window {i}" if hot else None)
        self.idle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def mark(self):
        pass

    def mark_idle(self):
        pass


def _counting_drive(seen):
    """_drive recording which prompt set each run used (its first prompt), every run 4 answers."""
    def drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        seen.append((concurrency, workload.prompts[0]))

        async def run():
            return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100, token_source="usage")] * 4
        return run()
    return drive


def _trial(monkeypatch, hot, redo, levels=(1, 4), **kw):
    seen, slept = [], []
    _Windows.hot, _Windows.opened = hot, 0
    monkeypatch.setattr(M, "Telemetry", _Windows)
    monkeypatch.setattr(M, "_drive", _counting_drive(seen))
    monkeypatch.setattr(doctor, "slowdown_now", lambda gpu_ids: False)
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=levels)
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(), redo=redo,
                    sleep=slept.append, **kw)
    return m, seen, slept


def test_a_level_in_doubt_is_measured_again_on_prompts_of_its_own_and_the_healthy_run_is_kept(monkeypatch):
    redo = doctor.Redos(left=3)
    m, seen, slept = _trial(monkeypatch, hot=[False, True, False], redo=redo)
    four = m.by_concurrency["4"]
    assert [c for c, _ in seen] == [1, 4, 4] and seen[1][1] != seen[2][1]  # fresh prompts for the second run
    assert four.suspect == [] and four.remeasured.kept == "again"
    assert four.remeasured.because == ["at 4 users, slowed in window 1"] and redo.left == 2
    assert m.suspect == [] and m.by_concurrency["1"].remeasured is None
    assert four.joules_per_token == 602.0 / 400  # the kept window's energy, not the dropped one's
    assert slept == [doctor.CALM_MIN_S] + [doctor.CALM_PERIOD_S] * doctor.CALM_READS  # then three calm reads


def test_between_two_runs_in_doubt_the_one_in_less_is_kept(monkeypatch):
    # Equally in doubt: the run measured again is kept, and says the machine stayed unwell.
    m, _, _ = _trial(monkeypatch, hot=[True, True], redo=doctor.Redos(), levels=(4,))
    four = m.by_concurrency["4"]
    assert four.remeasured.kept == "again" and four.suspect == ["at 4 users, slowed in window 1"]
    assert four.remeasured.other_suspect == ["at 4 users, slowed in window 0"]
    # Measured again into more doubt (a slowdown and the machine swapping): the first run is kept.
    readings = iter([doctor.HostCounters(t=t, source="system", swap_in_pages=p)
                     for t, p in ((0.0, 0), (1.0, 0), (2.0, 0), (3.0, 10**6))])
    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: next(readings))
    m, _, _ = _trial(monkeypatch, hot=[True, True], redo=doctor.Redos(), levels=(4,))
    four = m.by_concurrency["4"]
    assert four.remeasured.kept == "first" and four.suspect == ["at 4 users, slowed in window 0"]
    assert len(four.remeasured.other_suspect) == 2 and four.remeasured.because == four.suspect


@pytest.mark.usefixtures("no_network")
def test_a_calibrations_trials_share_one_allowance_and_each_confirm_run_has_its_own(hw_a100, spec, monkeypatch):
    from tests.test_idle_tail import _calibrate

    profile, calls = _calibrate("throughput", hw_a100, spec, monkeypatch)
    confirms = sum(1 for r in profile.calibration_table if r.stage == "confirm")
    searched = {id(kw["redo"]) for kw in calls[:-confirms]}
    assert len(searched) == 1 and isinstance(calls[0]["redo"], doctor.Redos) and confirms > 1
    # Each confirm run its own allowance: every configuration compared is treated alike.
    assert len({id(kw["redo"]) for kw in calls[-confirms:]}) == confirms


def test_without_an_allowance_or_once_it_is_spent_nothing_is_measured_again(monkeypatch):
    m, seen, _ = _trial(monkeypatch, hot=[True], redo=None, levels=(4,))
    assert len(seen) == 1 and m.by_concurrency["4"].remeasured is None and m.suspect
    spent = doctor.Redos(left=1)
    m, seen, _ = _trial(monkeypatch, hot=[True, False, True], redo=spent)
    assert [c for c, _ in seen] == [1, 1, 4] and spent.left == 0  # the second doubtful level is kept as it is
    assert m.by_concurrency["4"].suspect and m.by_concurrency["4"].remeasured is None


def test_a_client_bound_level_is_not_measured_again(monkeypatch):
    monkeypatch.setattr(M, "_watched", _fixed_watch(lambda result: 0.97))
    m, seen, _ = _trial(monkeypatch, hot=[False], redo=doctor.Redos(), levels=(4,))
    assert len(seen) == 1 and m.by_concurrency["4"].client_bound and m.by_concurrency["4"].remeasured is None


def test_the_level_kept_is_the_one_enough_and_on_level_see(monkeypatch):
    calls = []
    m, seen, _ = _trial(monkeypatch, hot=[True, False], redo=doctor.Redos(), levels=(1, 4),
                        enough=lambda metrics: not metrics.suspect, on_level=lambda c, outcomes: calls.append(c))
    # Busiest first: 4 users in doubt, measured again and healthy, so `enough` stops there; on_level heard it once.
    assert [c for c, _ in seen] == [4, 4] and calls == [4] and list(m.by_concurrency) == ["4"]


def test_settling_waits_for_the_gpu_or_a_few_seconds():
    slept = []
    reads = iter([True, True, False, True, False, False, False])
    doctor.settle([0], True, slept.append, slowing=lambda ids: next(reads))
    # The minimum, then three calm reads in a row, after the slowdown came back once.
    assert slept == [doctor.CALM_MIN_S] + [doctor.CALM_PERIOD_S] * 7
    slept.clear()
    doctor.settle([0], False, slept.append, slowing=lambda ids: True)  # the host, not the GPU
    assert slept == [doctor.SETTLE_S]
    slept.clear()
    doctor.settle([0], True, slept.append, slowing=lambda ids: None)  # NVML cannot say
    assert slept == [doctor.CALM_MIN_S, doctor.SETTLE_S]
    slept.clear()
    doctor.settle([0], True, slept.append, slowing=lambda ids: True)
    assert sum(slept) == doctor.CALM_WAIT_S  # a slowdown that never ends: waited no longer than the cap


def test_a_remeasured_level_is_written_and_read_back():
    m = TrialMetrics(tok_s=1.0, remeasured={"because": ["x"], "kept": "again", "other_tok_s": 2.0})
    assert TrialMetrics.model_validate_json(m.model_dump_json()) == m
    assert "remeasured" not in json.loads(TrialMetrics(tok_s=1.0).model_dump_json())


def _capturing(seen):
    def run_trial(url, hooks, workload, **kw):
        seen.append(kw.get("redo"))
        return TrialMetrics(tok_s=10.0, requests=2, output_tokens=8, concurrency=1)
    return run_trial


def test_the_power_sweep_never_measures_again(monkeypatch):
    """A point's fresh prompts would be the next point's, which it then replays on a warm engine."""
    import rigtune.calibrate.search as S
    from rigtune.power import PowerSetting
    from tests.test_failure_kind import CFG, _LiveBackend

    seen = []
    monkeypatch.setattr(S, "run_trial", _capturing(seen))
    runner = S.SubprocessTrialRunner(backends={"vllm": _LiveBackend("")}, models={"vllm": None}, hw=None,
                                     workload=Workload())
    runner.sweep(CFG, [PowerSetting(), PowerSetting()], "power")
    assert seen == [None, None] and runner.redos is not None


class _Router:
    url = "http://router"

    def __init__(self, *args, **kw):
        pass

    def start(self):
        return self

    def stop(self):
        pass


def test_a_replicas_runner_measures_again_from_its_allowance(monkeypatch):
    import rigtune.layout as L
    from rigtune.models import Config
    from tests.conftest import make_hw
    from tests.test_supervisor import FakeBackend

    seen = []
    monkeypatch.setattr(L, "launch_replicas", lambda *a, **k: (SimpleNamespace(urls=["http://a", "http://b"],
                                                                                stop=lambda: None), None))
    monkeypatch.setattr(L, "ProcessServer", _Router)
    monkeypatch.setattr(L, "run_trial", _capturing(seen))
    runner = L.LayoutTrialRunner(FakeBackend(), None, make_hw("cpu"), Workload())
    cfg = Config(backend="fake", quant="none", ctx=128, batch=1)
    runner.run_replicas(cfg, [0, 1], "layout")
    runner.run_replicas(cfg, [0, 1], "layout")
    assert seen == [runner.redos, runner.redos]


def test_a_disaggregated_runner_measures_again_from_its_allowance(monkeypatch):
    from rigtune import disagg as D
    from tests.conftest import make_hw
    from tests.test_phases import FakePDBackend, _pd_spec

    class Pair:
        prefill_url, decode_url = "http://p", "http://d"
        prefill_urls, decode_urls = ["http://p"], ["http://d"]

        def stop(self):
            pass

    seen = []
    monkeypatch.setattr(D, "launch_pair", lambda *a, **kw: (Pair(), None))
    monkeypatch.setattr(D, "ProcessServer", _Router)
    monkeypatch.setattr(D, "run_trial", _capturing(seen))
    runner = D.DisaggTrialRunner(FakePDBackend(), None, make_hw("cpu"), Workload(n_prompts=2, concurrencies=(1,)))
    runner.run(_pd_spec(), "pd")
    runner.run(_pd_spec(), "pd")
    assert seen == [runner.redos, runner.redos]


def test_compare_measures_no_row_again_so_every_row_is_measured_alike():
    import rigtune.calibrate.search as S
    import rigtune.disagg as D
    import rigtune.layout as L
    from tests.conftest import make_hw
    from tests.test_phases import FakePDBackend
    from tests.test_supervisor import FakeBackend

    assert S.SubprocessTrialRunner(backends={}, models={}, hw=None, workload=Workload(), remeasure=False).redos is None
    assert L.LayoutTrialRunner(FakeBackend(), None, make_hw("cpu"), Workload(), remeasure=False).redos is None
    assert D.DisaggTrialRunner(FakePDBackend(), None, make_hw("cpu"), Workload(), remeasure=False).redos is None
    src = open(__import__("rigtune.bench.compare", fromlist=["x"]).__file__, encoding="utf-8").read()
    assert src.count("remeasure=False") == 3  # each runner compare builds


def test_a_disaggregated_sweep_never_measures_again(monkeypatch):
    from rigtune import disagg as D
    from rigtune.power import PowerSetting
    from tests.conftest import make_hw
    from tests.test_phases import FakePDBackend, _pd_spec

    class Pair:
        prefill_url, decode_url = "http://p", "http://d"
        prefill_urls, decode_urls = ["http://p"], ["http://d"]

        def stop(self):
            pass

    seen = []
    monkeypatch.setattr(D, "launch_pair", lambda *a, **kw: (Pair(), None))
    monkeypatch.setattr(D, "ProcessServer", _Router)
    monkeypatch.setattr(D, "run_trial", _capturing(seen))
    runner = D.DisaggTrialRunner(FakePDBackend(), None, make_hw("cpu"), Workload(n_prompts=2, concurrencies=(1,)),
                                 power_for_gpu=lambda i: None)
    runner.sweep(_pd_spec(), [PowerSetting(), PowerSetting()], "pd-power")
    assert seen == [None, None]


class _Level:
    def __init__(self, ok=True, suspect=(), tok_s=10.0, answers=None):
        self.m = TrialMetrics(tok_s=tok_s, requests=4 if ok else 0, output_tokens=40 if ok else 0,
                              suspect=list(suspect), answers=answers)
        self.summary, self.idle, self.outcomes = None, None, []


def test_a_second_run_that_failed_never_replaces_a_first_that_did_not():
    first, again = _Level(suspect=["hot"]), _Level(ok=False)
    assert M._healthier(first, again) is first and first.m.remeasured.kept == "first"
    first, again = _Level(ok=False), _Level(suspect=["hot"])
    assert M._healthier(first, again) is again  # a run that served is kept over one that failed, doubts or not


def test_a_kept_second_run_carries_the_first_runs_answer_stats():
    from rigtune.models import AnswerStats

    own = AnswerStats(answers=4, mean_tokens=10.0)
    first, again = _Level(suspect=["hot"], answers=own), _Level(answers=AnswerStats(answers=4, mean_tokens=99.0))
    assert M._healthier(first, again).m.answers == own


def test_only_a_workload_with_fresh_prompts_to_spare_is_measured_again(monkeypatch):
    from rigtune.calibrate import datasets

    assert M._fresh_room(Workload(n_prompts=8, concurrencies=(1, 4)), 8)  # synthetic: unbounded
    monkeypatch.setattr(datasets, "pool", lambda source: list(range(63)))
    small = Workload(n_prompts=8, concurrencies=(1, 4))
    small.source = "dolly"
    assert not M._fresh_room(small, 8) and len(datasets.pool("dolly")) == 63
    monkeypatch.setattr(datasets, "pool", lambda source: list(range(64)))
    assert M._fresh_room(small, 8)

    def broken(source):
        raise OSError("gone")

    monkeypatch.setattr(datasets, "pool", broken)
    assert not M._fresh_room(small, 8)


def test_without_fresh_prompts_to_spare_a_doubtful_level_is_kept_as_it_is(monkeypatch):
    seen_room = []
    monkeypatch.setattr(M, "_fresh_room", lambda workload, sets: seen_room.append(sets) or False)
    redo = doctor.Redos()
    m, seen, _ = _trial(monkeypatch, hot=[True], redo=redo, levels=(4,))
    assert len(seen) == 1 and m.by_concurrency["4"].suspect and redo.left == doctor.REDOS and seen_room == [4]


# ---------------------------------------------------------------------------------------------- telemetry windows
class _Logged:
    """Telemetry inside run_trial that logs when each window opens and closes, with energy 600 J each."""

    log: list = []

    def __init__(self, hooks, pid=None, interval_ms=100):
        self.summary = M.TelemetrySummary(source="pynvml", power_w=300.0, energy_j=600.0, samples=10,
                                          counter_energy_j=630.0, peak_mem_mb=1000.0 + len(type(self).log))
        self.idle = M.IdleSummary(idle_power_w=50.0 + len(type(self).log), tail_s=0.5)  # which window: by the log

    def __enter__(self):
        type(self).log.append("window opened")
        return self

    def __exit__(self, *exc):
        type(self).log.append("window closed")

    def mark(self):
        type(self).log.append("tail")

    def mark_idle(self):
        pass


def _client_processes(log):
    def drive(base_url, hooks, workload, concurrency, timeout, n, keep_text=False, on_go=None, load=None):
        log.append("processes up")
        on_go()
        log.append("requests")
        return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100, token_source="usage")] * 4, 1.0
    return drive


def test_a_window_opens_once_the_client_processes_are_up(monkeypatch):
    _Logged.log = []
    monkeypatch.setattr(M, "Telemetry", _Logged)
    monkeypatch.setattr(M, "_drive_clients", _client_processes(_Logged.log))
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(4,))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(), clients=2)
    assert _Logged.log == ["processes up", "window opened", "requests", "window closed"]
    assert m.by_concurrency["4"].joules_per_token == 600.0 / 400


def test_a_close_call_from_client_processes_gets_a_window_of_its_own_and_the_tail_is_the_last(monkeypatch):
    _Logged.log = []
    monkeypatch.setattr(M, "Telemetry", _Logged)
    monkeypatch.setattr(M, "_drive_clients", _client_processes(_Logged.log))
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(4,))
    m = M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(), clients=2,
                    close_call=lambda metrics: True, idle_tail_s=0.5, sleep=lambda s: None)
    assert _Logged.log == ["processes up", "window opened", "requests", "window closed",  # the first run's
                           "processes up", "window opened", "requests", "tail", "window closed"]
    four = m.by_concurrency["4"]
    assert four.resampled and four.joules_per_token == 1200.0 / 800 and four.counter_energy_j == 1260.0
    assert m.idle_power_w == 55.0  # the second window's (made after 5 log lines; the first's would be 51): the tail's


def test_windows_merge_into_one_level():
    a = M.TelemetrySummary(source="pynvml", peak_mem_mb=100.0, gpu_util_pct=80.0, power_w=300.0, sm_clock_mhz=1400.0,
                           energy_j=600.0, samples=30, counter_energy_j=630.0, hw_slowdown_share=0.0,
                           sw_thermal_share=0.5, slowdown=None)
    b = M.TelemetrySummary(source="pynvml", peak_mem_mb=120.0, gpu_util_pct=40.0, power_w=200.0, sm_clock_mhz=1200.0,
                           energy_j=200.0, samples=10, counter_energy_j=None, hw_slowdown_share=1.0,
                           sw_thermal_share=None, slowdown="slowed")
    s = M._merged([a, b])
    assert (s.energy_j, s.counter_energy_j, s.peak_mem_mb, s.samples) == (800.0, None, 120.0, 40)
    assert s.power_w == 275.0 and s.gpu_util_pct == 70.0 and s.hw_slowdown_share == 0.25
    assert s.sw_thermal_share == 0.5 and s.slowdown == "slowed" and s.source == "pynvml"
    assert M._merged([a]) is a and M._merged([]).source == "none"


def test_windows_are_merged_over_the_samples_that_read_each_field():
    a = M.TelemetrySummary(power_w=300.0, samples=30, read={"power_w": 10})  # 30 ticks, 10 read power
    b = M.TelemetrySummary(power_w=200.0, samples=10, read={"power_w": 10})
    assert M._merged([a, b]).power_w == 250.0  # as one window over all 20 readings would have it


def test_summarize_counts_the_samples_that_read_each_field():
    samples = [M._Sample(t=0.0, power_w=300.0), M._Sample(t=0.1), M._Sample(t=0.2, power_w=310.0, util=50.0,
                                                                            reasons=frozenset())]
    s = M._summarize(samples, "pynvml")
    assert s.read == {"gpu_util_pct": 1, "power_w": 2, "sm_clock_mhz": 0, "hw_slowdown_share": 1,
                      "sw_thermal_share": 1}


def test_an_in_process_close_call_closes_its_first_window_before_preparing_its_prompts(monkeypatch):
    _Logged.log = []
    monkeypatch.setattr(M, "Telemetry", _Logged)
    real = M._level_workload

    def prepare(workload, k, counter):
        if k:
            _Logged.log.append("prepare")
        return real(workload, k, counter)

    def drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        async def run():
            _Logged.log.append("requests")
            return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=1.0, tokens=100, token_source="usage")] * 4
        return run()

    monkeypatch.setattr(M, "_level_workload", prepare)
    monkeypatch.setattr(M, "_drive", drive)
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(4,))
    M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter(),
                close_call=lambda metrics: True)
    assert _Logged.log == ["window opened", "requests", "window closed", "prepare",
                           "window opened", "requests", "window closed"]


def test_a_run_that_fails_leaves_no_window_open(monkeypatch):
    _Logged.log = []
    monkeypatch.setattr(M, "Telemetry", _Logged)

    def drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        async def run():
            raise RuntimeError("engine gone")
        return run()

    monkeypatch.setattr(M, "_drive", drive)
    wl = Workload(n_prompts=4, prefill_tokens=16, decode_tokens=4, concurrencies=(4,))
    with pytest.raises(RuntimeError, match="engine gone"):
        M.run_trial("http://x", LlmtraceHooks(gpu_ids=[0]), wl, warmup=False, counter=TokenCounter())
    assert _Logged.log == ["window opened", "window closed"]


def test_a_window_whose_stop_fails_is_not_stopped_again():
    stops = []

    class Broken:
        def __exit__(self, *exc):
            stops.append(1)
            raise OSError("sampler gone")

    windows, closed = [Broken()], []
    with pytest.raises(OSError):
        M._close(windows, closed)
    M._close(windows, closed)  # the finally that follows
    assert stops == [1]
