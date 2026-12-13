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
    # Real clocks: a busy CI machine may not schedule the spinning thread all the time, so only the order is held to.
    result, lags, late_busy = asyncio.run(M._watched(_blocking(0.2)))
    assert result == "done" and max(lags) >= 100 and late_busy < 0.5
    result, lags, spin_busy = asyncio.run(M._watched(_spinning(0.8)))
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
