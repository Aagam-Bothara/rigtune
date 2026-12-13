"""A multi-GPU engine's power, memory and energy from llmtrace's samples (one per GPU each tick): totals over its
GPUs, as the pynvml sampler reads them, not one GPU's average."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure as M


def _s(t, gpu, power=None, mem=None, util=None, clock=None):
    return SimpleNamespace(timestamp=1000.0 + t, monotonic=t, gpu_id=gpu, power_draw_watts=power,
                           memory_used_mb=mem, gpu_utilization_pct=util, sm_clock_mhz=clock)


def test_each_tick_is_one_sample_over_every_gpu():
    raw = [_s(0.000, 2, 300, 1000, 90, 1400), _s(0.002, 3, 280, 2000, 70, 1300),  # both GPUs
           _s(0.100, 2, 310, 1000, 95, 1400),  # GPU 3's read failed
           _s(0.200, 2, 320, 1000, 95, 1400), _s(0.202, 3, 290, 2100, 80, 1300),
           _s(0.302, 3, 295, 2100, 80, 1300),  # GPU 2's read failed
           _s(0.400, 2, 305, 1100, 85, 1500), _s(0.401, 3, None, 2000, 75, 1300)]  # no power from GPU 3
    out = M._per_tick(raw, [2, 3])
    assert [x.t for x in out] == [0.0, 0.1, 0.2, 0.302, 0.4]
    assert [x.power_w for x in out] == [580.0, None, 610.0, None, None]
    assert [x.mem_mb for x in out] == [3000.0, None, 3100.0, None, 3100.0]
    assert out[0].util == 80.0 and out[0].clock_mhz == 1350.0 and out[4].util == 80.0


def test_a_sample_from_another_gpu_is_not_counted():
    raw = [_s(0.0, 9, 500), _s(0.001, 0, 100), _s(0.002, 1, 200), _s(0.1, 0, 110), _s(0.101, 9, 500), _s(0.102, 1, 210)]
    assert [x.power_w for x in M._per_tick(raw, [0, 1])] == [300.0, 320.0]


@pytest.mark.parametrize("read_s,interval_s", [(0.03, 0.25), (0.03, 0.0)])
def test_a_tick_whose_reads_take_long_is_still_one_tick(read_s, interval_s):
    """Eight GPUs read 30 ms apart (a busy driver, the load generator holding the GIL) span longer than half an
    interval, and a sampler that fell behind reads tick after tick with no wait between: still one tick each."""
    raw = [_s(k * (8 * read_s + interval_s) + g * read_s, g, 100.0, 10.0, 50.0, 1000.0)
           for k in range(3) for g in range(8)]
    assert [x.power_w for x in M._per_tick(raw, list(range(8)))] == [800.0] * 3


def test_one_gpu_is_read_as_before():
    raw = [_s(0.0, 0, 300, 1000, 90, 1400), _s(0.1, 0, 310, 1000, 95, 1410)]
    assert [(x.t, x.power_w, x.mem_mb, x.util, x.clock_mhz) for x in M._per_tick(raw, [0])] == \
        [(0.0, 300.0, 1000.0, 90.0, 1400.0), (0.1, 310.0, 1000.0, 95.0, 1410.0)]


class _Sampler:
    def __init__(self, raw):
        self.raw = raw

    def stop(self):
        pass

    def drain(self):
        return self.raw


@pytest.mark.parametrize("gpus", [1, 4])
def test_a_trials_power_and_energy_count_every_gpu(gpus):
    """Four GPUs at 300 W each for 1 s draw 1200 W and 1200 J, not 300 W and 300 J."""
    raw = [_s(k * 0.1 + g * 0.001, g, 300.0, 1000.0, 90.0, 1400.0) for k in range(11) for g in range(gpus)]
    tel = M.Telemetry(LlmtraceHooks(gpu_ids=list(range(gpus))), interval_ms=100)
    tel._llmtrace_sampler, tel._source = _Sampler(raw), "llmtrace"
    tel.stop()
    assert tel.summary.power_w == pytest.approx(300.0 * gpus)
    assert tel.summary.energy_j == pytest.approx(300.0 * gpus * 1.0)
    assert tel.summary.peak_mem_mb == pytest.approx(1000.0 * gpus)
