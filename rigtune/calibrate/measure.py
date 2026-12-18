"""Measure one trial: drive the workload over HTTP while sampling device telemetry.

Telemetry priority: llmtrace GPUSampler (NVML) -> bare pynvml -> psutil RSS (+ RAPL energy on Linux).
Request timing (TTFT / TPOT / tok/s) is measured at the HTTP client, which is the only vantage point
shared by all backends.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import math
import os
import queue
import random
import re
import statistics
import string
import threading
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import httpx

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import doctor
from rigtune.calibrate.datasets import CHARS_PER_TOKEN, Session, Step
from rigtune.calibrate.deadline import client_cleanup, client_group
from rigtune.calibrate.load_evidence import evidence
from rigtune.calibrate.pressure import CacheWatch, LayoutWatch
from rigtune.calibrate.tokens import TokenCounter, worst_source
from rigtune.calibrate.workload import TURN_OVERHEAD, Workload
from rigtune.models import AnswerStats, HostPressure, Remeasured, TrialMetrics, TrialTiming

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- telemetry


@dataclass
class TelemetrySummary:
    source: str = "none"
    peak_mem_mb: Optional[float] = None
    gpu_util_pct: Optional[float] = None
    power_w: Optional[float] = None
    sm_clock_mhz: Optional[float] = None
    energy_j: Optional[float] = None
    samples: int = 0
    # The same window's energy from NVML's total-energy counter (Volta and newer, where the driver reports it),
    # or None. Sampled power on an A100 is a ~1 s board average read every 100 ms: its
    # integral is right over a long window and smears anything shorter, which the counter does not.
    counter_energy_j: Optional[float] = None
    # NVML's clock-event reasons over the window (calibrate/doctor.py): the share of ticks that read them with a
    # hardware slowdown, and with SW thermal slowdown; and why the window is in doubt, if it is.
    hw_slowdown_share: Optional[float] = None
    sw_thermal_share: Optional[float] = None
    slowdown: Optional[str] = None
    # How many samples read each averaged field: what a level's windows are weighted by when merged (_merged).
    read: Dict[str, int] = field(default_factory=dict)


@dataclass
class _Sample:
    t: float
    mem_mb: Optional[float] = None
    util: Optional[float] = None
    power_w: Optional[float] = None
    clock_mhz: Optional[float] = None
    reasons: Optional[frozenset] = None  # NVML clock-event reasons by name (doctor.py); None where not read


def _summarize(samples: List[_Sample], source: str, extra_energy: Optional[float] = None) -> TelemetrySummary:
    s = TelemetrySummary(source=source, samples=len(samples))
    mems = [x.mem_mb for x in samples if x.mem_mb is not None]
    utils = [x.util for x in samples if x.util is not None]
    powers = [(x.t, x.power_w) for x in samples if x.power_w is not None]
    clocks = [x.clock_mhz for x in samples if x.clock_mhz is not None]
    if clocks:
        s.sm_clock_mhz = statistics.fmean(clocks)
    if mems:
        s.peak_mem_mb = max(mems)
    if utils:
        s.gpu_util_pct = statistics.fmean(utils)
    if powers:
        s.power_w = statistics.fmean(p for _, p in powers)
        energy = 0.0
        for (t0, p0), (t1, p1) in zip(powers, powers[1:]):
            energy += 0.5 * (p0 + p1) * max(0.0, t1 - t0)
        s.energy_j = energy if len(powers) > 1 else None
    if extra_energy is not None:
        s.energy_j = extra_energy
    s.read = {"gpu_util_pct": len(utils), "power_w": len(powers), "sm_clock_mhz": len(clocks),
              "hw_slowdown_share": sum(1 for x in samples if x.reasons is not None)}
    s.read["sw_thermal_share"] = s.read["hw_slowdown_share"]
    reasons = [x.reasons for x in samples]
    s.hw_slowdown_share, s.sw_thermal_share = doctor.shares(reasons)
    s.slowdown = doctor.slowdown_suspect(reasons)
    return s


def _per_tick(raw: Sequence[Any], gpu_ids: Sequence[int]) -> List[_Sample]:
    """llmtrace's samples, one per GPU each tick, as one sample per tick over all of the engine's GPUs, the way the
    pynvml sampler takes them: power and memory summed, utilisation and SM clock averaged, each None in a tick where
    a GPU did not report it (llmtrace leaves a GPU whose read failed out of that tick). Averaging the per-GPU samples
    instead read a multi-GPU engine's power at about 1/N of its draw. llmtrace reads the GPUs in `gpu_ids` order, so
    a tick ends where that order starts again or a GPU comes round again. Not by time: one GPU's read is several NVML
    calls, which a busy driver or the load generator holding the GIL stretches to tens of milliseconds, and a
    sampler that fell behind runs ticks back to back. Two ticks that each lost a different GPU may read as one."""

    def stamp(x: Any) -> float:
        return x.monotonic if x.monotonic is not None else x.timestamp

    order = {g: i for i, g in enumerate(gpu_ids)}
    ticks: List[List[Any]] = []
    for x in raw:
        pos = order.get(x.gpu_id)
        if pos is None:  # not one of the engine's GPUs: never counted in its totals
            continue
        last = ticks[-1] if ticks else None
        if last is None or pos <= max(order[y.gpu_id] for y in last):  # the order starts again, or a GPU repeats
            ticks.append([])
        ticks[-1].append(x)
    every = max(1, len(gpu_ids))

    def reported(tick: List[Any], name: str) -> Optional[List[float]]:
        values = [getattr(y, name) for y in tick]
        if len(tick) < every or any(v is None for v in values):
            return None
        return [float(v) for v in values]

    out: List[_Sample] = []
    for tick in ticks:
        power, mem = reported(tick, "power_draw_watts"), reported(tick, "memory_used_mb")
        util, clock = reported(tick, "gpu_utilization_pct"), reported(tick, "sm_clock_mhz")
        reasons = (doctor.union([doctor.reasons_from_llmtrace(getattr(y, "throttle_reasons", None)) for y in tick])
                   if len(tick) >= every else None)
        out.append(_Sample(t=stamp(tick[0]),
                           mem_mb=sum(mem) if mem is not None else None,
                           util=statistics.fmean(util) if util is not None else None,
                           power_w=sum(power) if power is not None else None,
                           clock_mhz=statistics.fmean(clock) if clock is not None else None,
                           reasons=reasons))
    return out


@dataclass
class IdleSummary:
    """The card after the last request of a trial: its idle draw, and the wind-down ("hold") on the way to it.

    Closed-loop levels never let the GPU idle, so neither shows up in J/token; a server at a modest arrival rate
    pays both between requests. Measured on the tail of the window that measured the trial's last level.
    """

    idle_power_w: Optional[float] = None  # over the tail's last second, from the same source as hold_joules
    idle_power_sampled_w: Optional[float] = None  # the mean of the sampled power over that second, always
    hold_joules: Optional[float] = None  # energy above idle during the tail
    hold_s: Optional[float] = None  # time until sampled power came within 10% of the drop to idle
    truncated: bool = False  # power was still falling at the end of the tail, so idle reads high
    below_idle: bool = False  # the tail held less energy than idle x its length: noise; hold recorded as 0
    energy_source: str = "trapezoid"  # "nvml_counter" | "trapezoid": where idle_power_w and hold_joules came from
    tail_s: float = 0.0


IDLE_WINDOW_S = 1.0  # idle power is taken over the tail's final second
SETTLED = 0.10  # the hold is over once power is within this fraction of the drop from its start


def _idle_summary(points: List[Tuple[float, float]], t0: float, t_end: float, p_start: Optional[float],
                  counter_j: Optional[float], counter_idle_w: Optional[float] = None) -> Optional[IdleSummary]:
    """Idle power and hold energy from the power samples (t, W) taken after `t0`, the instant the last request
    finished. `p_start` is the last active sample's power; `counter_j` the energy counter over [t0, t_end] and
    `counter_idle_w` its mean power over the final second.

    Idle and hold come from one source, so the hold is a difference of like with like: the counter where the
    driver reports it (exact however short the hold), else the signed trapezoid of P - P_idle over the samples.
    NVML's power reading is a ~1 s average on A100-class boards, so the hold's duration as sampled is an upper
    bound while its energy is preserved. Nothing is clamped point by point, which would bias the hold upward by
    the noise above idle; a total below zero is recorded as 0 and flagged.
    """
    if len(points) < 2:
        return None
    tail_s = max(0.0, t_end - t0)
    last = [p for t, p in points if t >= t_end - IDLE_WINDOW_S] or [p for _, p in points[-2:]]
    sampled = statistics.fmean(last)
    p0 = p_start if p_start is not None else points[0][1]
    drop = max(0.0, p0 - sampled)
    settled_at = next((t - t0 for t, p in points if p - sampled <= SETTLED * drop), None)
    if counter_j is not None and counter_idle_w is not None:
        idle, source = counter_idle_w, "nvml_counter"
        hold = counter_j - idle * tail_s
    else:
        idle, source = sampled, "trapezoid"
        trace = [(t0, p0)] + points
        hold = sum(0.5 * ((a - idle) + (b - idle)) * max(0.0, tb - ta) for (ta, a), (tb, b) in zip(trace, trace[1:]))
    # Still falling: the first half of the final second sits clearly above the second half.
    window = [(t, p) for t, p in points if t >= t_end - IDLE_WINDOW_S]
    mid = t_end - IDLE_WINDOW_S / 2
    early, late = [p for t, p in window if t < mid], [p for t, p in window if t >= mid]
    falling = bool(early and late) and statistics.fmean(early) - statistics.fmean(late) > max(SETTLED * drop, 2.0)
    return IdleSummary(idle_power_w=idle, idle_power_sampled_w=sampled, hold_joules=max(0.0, hold),
                       hold_s=settled_at if settled_at is not None else tail_s, truncated=falling or settled_at is None,
                       below_idle=hold < 0, energy_source=source, tail_s=tail_s)


def _rapl_delta(start: Optional[float], end: Optional[float]) -> Optional[float]:
    return end - start if (start is not None and end is not None and end >= start) else None


class Telemetry:
    """Context manager sampling GPU (llmtrace/pynvml) or process (psutil) telemetry."""

    def __init__(self, hooks: LlmtraceHooks, pid: Optional[int] = None, interval_ms: int = 100,
                 clock: Callable[[], float] = time.monotonic):
        self.hooks = hooks
        self._clock = clock  # stamps the samples rigtune takes itself, and the marks; injectable for tests
        self.pid = pid
        self.interval_ms = interval_ms
        self._samples: List[_Sample] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._llmtrace_sampler: Any = None
        self._source = "none"
        self._rapl_start: Optional[float] = None
        self._nvml: Any = None  # pynvml, while the energy counter is open
        self._counter_handles: List[Any] = []
        self._counter_start: Optional[float] = None
        self._mark: Optional[Tuple[float, float, Optional[float], Optional[float]]] = None
        self._idle_mark: Optional[Tuple[float, float, Optional[float]]] = None
        self.summary = TelemetrySummary()
        self.idle: Optional[IdleSummary] = None  # set when mark() opened an idle tail

    # ---- start/stop

    def __enter__(self) -> "Telemetry":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def start(self) -> None:
        if self.hooks.gpu_ids:
            self._open_counter()
        if self.hooks.gpu_ids and self._start_llmtrace():
            return
        if self.hooks.gpu_ids and self._start_pynvml():
            return
        self._start_process()

    def mark(self) -> None:
        """End the active part of the window here; what follows until stop() is the idle tail (see IdleSummary).

        The summary then describes the active part alone, exactly as if the window had closed at the mark, and
        `idle` describes the tail.
        """
        self._mark = (self._clock(), time.time(), self._counter_now(),
                      _rapl_energy_j() if self._rapl_start is not None else None)

    def mark_idle(self) -> None:
        """Start of the tail's final second: the counter's reading from here to stop() gives idle power."""
        self._idle_mark = (self._clock(), time.time(), self._counter_now())

    def stop(self) -> None:
        end_mono, end_wall, counter_end = self._clock(), time.time(), self._counter_now()
        samples, wall_clock = self._stop_sampling()
        rapl_end = _rapl_energy_j() if self._rapl_start is not None else None
        if self._nvml is not None:
            _shutdown(self._nvml)
            self._nvml = None
        if self._mark is None:
            self.summary = _summarize(samples, self._source, _rapl_delta(self._rapl_start, rapl_end))
            self.summary.counter_energy_j = _counter_delta_j(self._counter_start, counter_end)
            return
        mono, wall, counter_mid, rapl_mid = self._mark
        split, t_end = (wall, end_wall) if wall_clock else (mono, end_mono)
        active = [x for x in samples if x.t <= split]
        self.summary = _summarize(active, self._source, _rapl_delta(self._rapl_start, rapl_mid))
        self.summary.counter_energy_j = _counter_delta_j(self._counter_start, counter_mid)
        before = [x.power_w for x in active if x.power_w is not None]
        tail = [(x.t, x.power_w) for x in samples if x.t > split and x.power_w is not None]
        counter_idle_w = None
        if self._idle_mark is not None:
            i_mono, i_wall, counter_idle = self._idle_mark
            last_s = (end_wall - i_wall) if wall_clock else (end_mono - i_mono)
            last_j = _counter_delta_j(counter_idle, counter_end)
            counter_idle_w = last_j / last_s if (last_j is not None and last_s > 0) else None
        self.idle = _idle_summary(tail, split, t_end, before[-1] if before else None,
                                  _counter_delta_j(counter_mid, counter_end), counter_idle_w)

    # ---- the energy counter, read beside whichever sampler runs

    def _open_counter(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
        except Exception:
            return
        try:
            handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.hooks.gpu_ids]
            start = _counter_mj(pynvml, handles)
        except Exception:
            start = None
        if start is None:
            _shutdown(pynvml)
            return
        self._nvml, self._counter_handles, self._counter_start = pynvml, handles, start

    def _counter_now(self) -> Optional[float]:
        return _counter_mj(self._nvml, self._counter_handles) if self._nvml is not None else None

    def _stop_sampling(self) -> Tuple[List[_Sample], bool]:
        """Stop the sampler; its samples, and whether their clock is wall time rather than monotonic."""
        if self._llmtrace_sampler is not None:
            samp = self._llmtrace_sampler
            samp.stop()
            raw = samp.drain()
            return _per_tick(raw, list(self.hooks.gpu_ids)), any(x.monotonic is None for x in raw)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self._samples, False

    # ---- backends

    def _start_llmtrace(self) -> bool:
        if importlib.util.find_spec("llmtrace") is None:
            return False
        try:
            from llmtrace.data_plane.gpu_sampler import GPUSampler  # type: ignore
            from llmtrace.models.config import GPUSamplerConfig  # type: ignore

            sampler = GPUSampler(GPUSamplerConfig(gpu_ids=list(self.hooks.gpu_ids), sample_interval_ms=self.interval_ms))
            sampler.start()
            if not sampler.available:
                logger.debug("llmtrace sampler unavailable: %s", sampler.unavailable_reason)
                return False
            self._llmtrace_sampler = sampler
            self._source = "llmtrace"
            return True
        except Exception as exc:
            logger.debug("llmtrace sampler failed: %s", exc)
            return False

    def _start_pynvml(self) -> bool:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.hooks.gpu_ids]
        except Exception:
            return False

        def reading(ask: Callable[[], float]) -> Optional[float]:
            # Each on its own: a GPU with no memory of its own (GB10) does not report memory, and lost its power,
            # utilisation and clock readings with it when one failure ended them all.
            try:
                return ask()
            except Exception:
                return None

        def read() -> _Sample:
            mem = reading(lambda: sum(pynvml.nvmlDeviceGetMemoryInfo(h).used for h in handles) / 2**20)
            util = reading(lambda: statistics.fmean(pynvml.nvmlDeviceGetUtilizationRates(h).gpu for h in handles))
            power = reading(lambda: sum(pynvml.nvmlDeviceGetPowerUsage(h) for h in handles) / 1000.0)
            clock = reading(lambda: statistics.fmean(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                                                     for h in handles))
            per_gpu = [doctor.reasons_from_bits(clock_events(h)) for h in handles]
            return _Sample(t=self._clock(), mem_mb=mem, util=util, power_w=power, clock_mhz=clock,
                           reasons=doctor.union(per_gpu))

        # nvidia-ml-py names the call ...ClocksEventReasons from 12.535 on, and an older driver may not have it
        # behind that name: the first that answers is kept, ...ThrottleReasons (llmtrace's) the other.
        asks = [getattr(pynvml, n) for n in ("nvmlDeviceGetCurrentClocksEventReasons",
                                              "nvmlDeviceGetCurrentClocksThrottleReasons") if hasattr(pynvml, n)]

        def clock_events(h: Any) -> Optional[int]:
            for ask in list(asks):
                try:
                    return ask(h)
                except Exception:
                    if len(asks) > 1:
                        asks.remove(ask)
            return None

        self._source = "pynvml"
        self._run_thread(read, on_stop=lambda: pynvml.nvmlShutdown())
        return True

    def _start_process(self) -> None:
        proc = None
        if self.pid is not None:
            try:
                import psutil

                proc = psutil.Process(self.pid)
            except Exception:
                proc = None
        self._rapl_start = _rapl_energy_j()
        if proc is None and self._rapl_start is None:
            self._source = "none"
            return

        def read() -> _Sample:
            mem = None
            if proc is not None:
                try:
                    rss = proc.memory_info().rss
                    for child in proc.children(recursive=True):
                        try:
                            rss += child.memory_info().rss
                        except Exception:
                            pass
                    mem = rss / 2**20
                except Exception:
                    pass
            return _Sample(t=self._clock(), mem_mb=mem)

        self._source = "psutil" if proc is not None else "rapl"
        self._run_thread(read)

    def _run_thread(self, read, on_stop=None) -> None:
        interval = self.interval_ms / 1000.0

        def loop() -> None:
            while not self._stop.is_set():
                try:
                    self._samples.append(read())
                except Exception as exc:  # pragma: no cover
                    logger.debug("telemetry read failed: %s", exc)
                self._stop.wait(interval)
            if on_stop:
                try:
                    on_stop()
                except Exception:
                    pass

        self._thread = threading.Thread(target=loop, name="rigtune-telemetry", daemon=True)
        self._thread.start()


def _counter_mj(nvml: Any, handles: List[Any]) -> Optional[float]:
    """Total energy since the driver loaded, summed over the devices, in millijoules; None if unsupported."""
    if not handles:
        return None
    try:
        return float(sum(nvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in handles))
    except Exception:  # NVMLError_NotSupported: pre-Volta, or a driver that does not report it
        return None


def _counter_delta_j(start: Optional[float], end: Optional[float]) -> Optional[float]:
    """A counter that did not advance (a driver reload resets it) is not trusted: the trapezoid stands."""
    if start is None or end is None or end <= start:
        return None
    return (end - start) / 1000.0


def _shutdown(nvml: Any) -> None:
    try:
        nvml.nvmlShutdown()
    except Exception:
        pass


def _rapl_energy_j() -> Optional[float]:
    """Package energy from Intel/AMD RAPL sysfs (Linux). Needs read permission; often root-only."""
    base = "/sys/class/powercap"
    if not os.path.isdir(base):
        return None
    total = 0.0
    found = False
    try:
        for name in os.listdir(base):
            if not name.startswith("intel-rapl:") or name.count(":") != 1:
                continue
            path = os.path.join(base, name, "energy_uj")
            with open(path, "r") as fh:
                total += int(fh.read().strip()) / 1e6
                found = True
    except (OSError, ValueError):
        return None
    return total if found else None


# --------------------------------------------------------------------------- HTTP driver


@dataclass
class RequestOutcome:
    ok: bool
    ttft_s: float = 0.0
    duration_s: float = 0.0
    tokens: int = 0
    token_source: str = "none"  # "usage" | "tokenizer" | "chunks"
    error: Optional[str] = None
    prompt_tokens: Optional[int] = None  # the engine's usage.prompt_tokens, when it reports one
    cached_tokens: Optional[int] = None  # usage.prompt_tokens_details.cached_tokens: served from the prefix cache
    # The cached tokens by where they came from (device, host, storage), for an engine that says so
    # (_cached_by_source; on tier trials only).
    cached_by_source: Dict[str, int] = field(default_factory=dict)
    # Session replay only (_SessionScheduler): which step of which session this was, when it was dispatched, and
    # what it shared with what the engine had already seen.
    session: Optional[str] = None
    turn: int = 0
    seq: int = -1  # dispatch order within the level
    distance: Optional[int] = None  # requests dispatched between this session's previous step and this one
    idle_gap: Optional[int] = None  # of those, the ones dispatched after its previous step had finished
    working_set: int = 0  # tokens the live sessions' last prompts and answers held when it was dispatched
    holding: int = 0  # the live sessions those were: one whose first answer has not come holds none yet
    tag: str = ""  # Step.tag
    chained: bool = False  # sent the moment the step before it finished (Step.chain), ahead of the queue
    primer: bool = False  # a window's primer (Step.primer): it loads the GPU like any request, but is not measured
    # Finish mode (Workload.finish_sessions): a step of a session started past the budget to hold the concurrency
    # while the counted ones finish. Measured like any request; its session is not an agent task.
    filler: bool = False
    lcp: Optional[float] = None  # an explicit step's Step.lcp and Step.new, from the file
    new: Optional[float] = None
    started_s: Optional[float] = None  # perf_counter when it was sent: for a chain's latency, and the load reached
    live: int = 0  # sessions live when it was dispatched
    request_chars: int = 0  # length of the request's messages, rendered for comparison
    reusable_chars: int = 0  # how much of that is a prefix of what the engine saw before (see _SessionScheduler)
    text: str = ""  # the answer, while the scheduler needs it for the next step's history
    skipped: Optional[str] = None  # not a request: "cut" (the next prompt would not fit) or "truncated" (budget spent)
    finish_reason: Optional[str] = None  # the last finish_reason the stream sent: "stop", "length", ...
    # A --workload-file line with "labels" (judge_label): whether its answer was one of them, and with "deadline_ms"
    # too, whether it was and the whole answer came within the deadline. None where the line gave nothing to judge.
    label_ok: Optional[bool] = None
    on_time: Optional[bool] = None


# What counts as generated output in a streamed choice, for the time to first token: the answer's text, or the
# reasoning or tool-call field an engine fills in its place. The serving proxy's observer (serve/streaming.py)
# applies the same rule, so live and calibrated TTFT time the same event. rigtune passes no --reasoning-parser or
# tool-call flags to vLLM or SGLang and no --reasoning-format to llama.cpp, and flat workloads go to
# /v1/completions, whose choices carry text only, so their measurements are unchanged. Session replay goes to
# /v1/chat/completions, where an engine can return reasoning separately without any flag: vLLM does for gpt-oss
# (its Harmony format), and llama-server's --reasoning-format defaults to auto, which separates a thinking model's
# reasoning. For those, a step's TTFT is now the first reasoning token, not the first answer token. Neither case
# has been checked with rigtune on a GPU.
OUTPUT_FIELDS = ("content", "reasoning", "reasoning_content", "tool_calls")


def generated(choice: Any) -> bool:
    if not isinstance(choice, dict):
        return False
    if choice.get("text"):
        return True
    delta = choice.get("delta")
    return isinstance(delta, dict) and any(delta.get(k) for k in OUTPUT_FIELDS)


def _parse_sse_line(line: str) -> Optional[Dict[str, Any]]:
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


async def _one_request(
    client: httpx.AsyncClient, url: str, body: Dict[str, Any], timeout: float, counter: TokenCounter,
    keep_text: bool = False,
) -> RequestOutcome:
    t0 = time.perf_counter()
    first: Optional[float] = None
    chunks = 0
    pieces: List[str] = []
    usage_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    by_source: Dict[str, int] = {}
    finish: Optional[str] = None

    def failed(why: str) -> RequestOutcome:  # it held its place in the load until now
        return RequestOutcome(ok=False, error=why, duration_s=time.perf_counter() - t0, started_s=t0)

    try:
        async with client.stream("POST", url, json=body, timeout=timeout) as resp:
            if resp.status_code != 200:
                text = (await resp.aread()).decode(errors="replace")[:300]
                return failed(f"HTTP {resp.status_code}: {text}")
            async for line in resp.aiter_lines():
                obj = _parse_sse_line(line)
                if obj is None:
                    continue
                if obj.get("error"):  # an engine that fails after its first token says so here, under HTTP 200
                    why = obj["error"]
                    return failed(f"stream error: {why.get('message') if isinstance(why, dict) else why}"[:300])
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    if first is None and generated(ch):
                        first = time.perf_counter()
                    finish = ch.get("finish_reason") or finish
                    text = ch.get("text")
                    if text is None and isinstance(ch.get("delta"), dict):
                        text = ch["delta"].get("content")
                    if text:
                        chunks += 1
                        pieces.append(text)
                usage = obj.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    usage_tokens = int(usage["completion_tokens"])
                if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens = usage["prompt_tokens"]
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                        cached_tokens = details["cached_tokens"]
                by_source = _cached_by_source(obj) or by_source
    except (httpx.HTTPError, asyncio.TimeoutError) as exc:
        return failed(f"{type(exc).__name__}: {exc}")
    end = time.perf_counter()
    if first is None:
        return failed("no tokens produced")
    # Exact count: server usage > model tokenizer > chunk count (approximate).
    if usage_tokens:
        tokens, source = usage_tokens, "usage"
    else:
        counted = counter.count("".join(pieces))
        if counted:
            tokens, source = counted, "tokenizer"
        else:
            tokens, source = chunks, "chunks"
    return RequestOutcome(ok=True, ttft_s=first - t0, duration_s=end - t0, tokens=tokens, token_source=source,
                          prompt_tokens=prompt_tokens, cached_tokens=cached_tokens,
                          cached_by_source=by_source, text="".join(pieces) if keep_text else "",
                          finish_reason=finish, started_s=t0)


REPEAT_GRAM = 4  # words per n-gram when measuring how much an answer repeats itself
REPEAT_MIN_WORDS = 8  # shorter answers are not judged: a few words cannot loop
LOOPING_SHARE = 0.5  # an answer at least half of whose 4-grams repeat earlier ones is counted as looping


def repeated_share(text: str) -> Optional[float]:
    """The share of an answer's word 4-grams that already occurred earlier in it; None under 8 words. Words,
    not tokens, so every engine's answers are measured alike without a tokenizer."""
    words = text.split()
    if len(words) < REPEAT_MIN_WORDS:
        return None
    grams = [tuple(words[i:i + REPEAT_GRAM]) for i in range(len(words) - REPEAT_GRAM + 1)]
    seen: set = set()
    repeated = 0
    for g in grams:
        repeated += g in seen
        seen.add(g)
    return repeated / len(grams)


def answer_stats(outcomes: List[RequestOutcome]) -> AnswerStats:
    """AnswerStats over a level's successful, measured requests."""
    ok = [o for o in outcomes if o.ok and o.skipped is None and not o.primer]
    stats = AnswerStats(answers=len(ok))
    if not ok:
        return stats
    tokens = [o.tokens for o in ok]
    stats.mean_tokens = statistics.fmean(tokens)
    stats.median_tokens = float(statistics.median(tokens))
    for o in ok:
        reason = o.finish_reason or "none"
        stats.finish_reasons[reason] = stats.finish_reasons.get(reason, 0) + 1
    shares = [s for s in (repeated_share(o.text) for o in ok if o.text) if s is not None]
    if shares:
        stats.repeated_4gram_share = statistics.fmean(shares)
        stats.looping_answers = sum(s >= LOOPING_SHARE for s in shares)
        stats.judged_for_repetition = len(shares)
    return stats


TIER_SOURCES = ("device", "host", "storage")


def _cached_by_source(chunk: Dict[str, Any]) -> Dict[str, int]:
    """SGLang's split of a reply's cached tokens by tier, asked for with return_cached_tokens_details:
    0.5.19's serving_chat.py streams it in a chunk of its own, with no choices, as
    sglext.cached_tokens_details {device, host[, storage, storage_backend]} (entrypoints/openai/protocol.py
    CachedTokensDetails). Empty for any other chunk, and for every engine that does not send one."""
    ext = chunk.get("sglext")
    details = ext.get("cached_tokens_details") if isinstance(ext, dict) else None
    if not isinstance(details, dict):
        return {}
    return {k: int(details[k]) for k in TIER_SOURCES if isinstance(details.get(k), int)}


# httpx.AsyncClient() pools at most 100 connections (httpx._config.DEFAULT_LIMITS), and _one_request starts its
# clock before asking the pool for one, so above 100 users the wait for a free connection was timed as time to
# first token. Up to 100 users the client is built exactly as before.
POOL_DEFAULT = 100


def _client(users: int, headers: Optional[Dict[str, str]] = None) -> httpx.AsyncClient:
    """An HTTP client with a connection for each of `users` requests in flight."""
    kw: Dict[str, Any] = {"headers": headers} if headers else {}
    if users <= POOL_DEFAULT:
        return httpx.AsyncClient(**kw)
    return httpx.AsyncClient(limits=httpx.Limits(max_connections=users, max_keepalive_connections=users), **kw)


async def _drive(
    base_url: str,
    hooks: LlmtraceHooks,
    workload: Workload,
    concurrency: int,
    timeout: float,
    counter: Optional[TokenCounter] = None,
    keep_text: bool = False,
    shared_open: Any = None,
    timing: Optional[TrialTiming] = None,
) -> List[RequestOutcome]:
    counter = counter or TokenCounter()
    if workload.sessions:
        return await _drive_sessions(base_url, hooks, workload, concurrency, timeout, counter,
                                     body_hook=_tier_body_hook(hooks), shared_open=shared_open)
    sem = asyncio.Semaphore(concurrency)
    url = base_url.rstrip("/") + hooks.completions_path
    results: List[RequestOutcome] = []

    async with _client(concurrency, headers=hooks.headers) as client:

        async def worker(i: int, prompt: str) -> None:
            body: Dict[str, Any] = {
                "model": hooks.model_name or "model",
                "prompt": prompt,
                "max_tokens": workload.cap_for(prompt),  # a --workload-file line's own cap, else the workload's
                "temperature": workload.temperature,
                "stream": True,
                # Fixed-length answers for synthetic prompts; real-text workloads stop when the model does.
                "ignore_eos": not workload.natural_stop,
            }
            if hooks.stream_usage:
                body["stream_options"] = {"include_usage": True}
            labels, deadline = getattr(prompt, "labels", None), getattr(prompt, "deadline_ms", None)
            async with sem:
                # The call is unchanged unless text is kept: for answer statistics, or to judge a labelled answer.
                texts = {"keep_text": True} if keep_text or labels is not None else {}
                # Only measured, single-client-process closed-loop traffic receives a clock.
                # Several calls can be in flight. The first success to return owns both offsets.
                start = timing.elapsed() if timing is not None and timing.first_request_end_s is None else None
                out = await _one_request(client, url, body, timeout, counter, **texts)
                if timing is not None and timing.first_request_end_s is None and out.ok:
                    timing.first_request_end_s = timing.elapsed()
                    timing.first_request_start_s = start
            judge_label(out, labels, deadline)
            if not keep_text:
                out.text = ""  # read only to be judged: no answer is kept past that
            results.append(out)

        await asyncio.gather(*(worker(i, p) for i, p in enumerate(workload.prompts)))
    return results


# What may wrap a classifier's answer, or end it as a sentence, and is stripped from the answer (never from a label)
# when it is not one exactly: ASCII and the common Unicode forms. Nothing that can be part of a label's meaning (+ - #
# * / % @ & and the rest) is in it, so "-1" never matches "+1", nor "C" "C++".
_WRAPPING = (".,;:!?'\"()[]{}" + "\u201c\u201d\u2018\u2019\u3002\u3001\uff0c\uff01\uff1f\uff1a\uff1b\uff08\uff09\u300c\u300d\u300e\u300f"
             + "\u00ab\u00bb\u201e\u2026\uff0e")  # \u00ab \u00bb guillemets, \u201e low quote, \u2026 ellipsis, \uff0e full stop


def label_matches(answer: str, labels: Sequence[str]) -> bool:
    """Whether an answer is one of the allowed labels. Labels are never altered. The answer, with case ignored and
    whitespace stripped, must equal one exactly; if none does, the wrapping and sentence characters around it
    (_WRAPPING, with whitespace) are stripped from it and it must equal one exactly then. "gao." and \u201cGAO\u201d
    are GAO; "**GAO**", "G A O" and "GAO, CBO" are not; "?" is a label like any other."""
    allowed = {label.strip().casefold() for label in labels}
    # What follows a thinking model's thinking; one cut off mid-thought still starts with <think>, and matches nothing.
    said = answer.rpartition("</think>")[2].strip().casefold()
    if said and said in allowed:
        return True
    bare = said.strip(_WRAPPING + string.whitespace)
    return bool(bare) and bare in allowed


def judge_label(o: RequestOutcome, labels: Optional[Sequence[str]], deadline_ms: Optional[float]) -> None:
    """Judge one request's answer against its line's labels and deadline (RequestOutcome.label_ok, on_time). A request
    that failed gave no valid label. Nothing to judge without labels: a deadline alone is not judged."""
    if labels is None:
        return
    o.label_ok = o.ok and label_matches(o.text, labels)
    if deadline_ms is not None:
        o.on_time = o.label_ok and o.duration_s * 1000 <= deadline_ms


OPEN_LOOP_REQUESTS = 24
OPEN_LOOP_MAX_S = 300.0  # no open-loop window is longer
OPEN_LOOP_MIN_S = 20.0  # nor shorter: at a high rate 24 arrivals would be over before the card's power settles
MIN_OPEN_LOOP_RATE = 1.0 / OPEN_LOOP_MAX_S  # below this even one arrival needs a window past the cap


def arrival_schedule(rate: float, n: int = OPEN_LOOP_REQUESTS, seed: int = 0, max_s: float = OPEN_LOOP_MAX_S,
                     min_s: float = OPEN_LOOP_MIN_S) -> Tuple[List[float], float]:
    """(send times from 0, window length) for Poisson arrivals at `rate` per second, deterministic per seed.

    At least `n` arrivals and a window of at least `min_s` (more arrivals at a high rate), but never a window past
    `max_s` (fewer arrivals at a low rate). The exponential gaps are rescaled so the window, which ends one gap after
    the last arrival, is exactly arrivals / rate: left raw, 24 arrivals realise a rate within about +-20% of the one
    asked for, and the idle term of J/request is proportional to the gap, so that spread would land in the
    comparison with the prediction.
    """
    if rate * max_s < 1 - 1e-9:
        raise ValueError(f"an open-loop check at {rate:g} req/s needs more than {max_s:.0f} s for one arrival; "
                         f"the lowest rate it can check is 1/{max_s:.0f} req/s")
    fit = min(max(n, math.ceil(min_s * rate - 1e-9)), max(1, math.floor(max_s * rate + 1e-9)))
    if fit < n:
        logger.warning("%d arrivals at %g/s would take %.0f s; sending %d to stay within %.0f s",
                       n, rate, n / rate, fit, max_s)
    rng = random.Random(seed)
    gaps = [rng.expovariate(rate) for _ in range(fit)]
    window = fit / rate
    scale = window / sum(gaps)
    times, t = [], 0.0
    for g in gaps:
        times.append(t)
        t += g * scale
    return times, window


async def _drive_open(base_url: str, hooks: LlmtraceHooks, workload: Workload, times: List[float], window: float,
                      timeout: float, counter: Optional[TokenCounter] = None) -> Tuple[List[RequestOutcome], float, int]:
    """Send prompt i at times[i] seconds whatever is still in flight, then wait out the window.

    Returns (outcomes, seconds from the first send to the later of the window's end and the last answer, peak
    number in flight)."""
    counter = counter or TokenCounter()
    url = base_url.rstrip("/") + hooks.completions_path
    results: List[RequestOutcome] = []
    in_flight, peak = 0, 0
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    # Open loop: every arrival can be in flight at once.
    async with _client(min(len(times), len(workload.prompts)), headers=hooks.headers) as client:

        async def one(i: int, at: float, prompt: str) -> None:
            nonlocal in_flight, peak
            await asyncio.sleep(max(0.0, t0 + at - loop.time()))
            body: Dict[str, Any] = {"model": hooks.model_name or "model", "prompt": prompt,
                                    "max_tokens": workload.cap_for(prompt), "temperature": workload.temperature,
                                    "stream": True, "ignore_eos": not workload.natural_stop}
            if hooks.stream_usage:
                body["stream_options"] = {"include_usage": True}
            labels, deadline = getattr(prompt, "labels", None), getattr(prompt, "deadline_ms", None)
            in_flight += 1
            peak = max(peak, in_flight)
            try:
                texts = {"keep_text": True} if labels is not None else {}  # read only to judge a labelled answer
                out = await _one_request(client, url, body, timeout, counter, **texts)
                judge_label(out, labels, deadline)
                out.text = ""
                results.append(out)
            finally:
                in_flight -= 1

        await asyncio.gather(*(one(i, at, p) for i, (at, p) in enumerate(zip(times, workload.prompts))))
    await asyncio.sleep(max(0.0, t0 + window - loop.time()))  # the last gap is idle the card pays for too
    return results, loop.time() - t0, peak


Messages = List[Dict[str, str]]


def _render(messages: Messages) -> str:
    """Messages as one string, so the prefix two requests share can be measured without a chat template."""
    return "".join(f"\x00{m['role']}\x01{m['content']}" for m in messages)


def _common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _count(text: str, counter: TokenCounter, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    return counter.count(text) or int(len(text) / chars_per_token) + 1


@dataclass
class _LiveSession:
    """A session being replayed: the conversation so far, and what the engine said it counted for the last step."""

    session: Session
    step: int = 0  # the next step to send
    history: Messages = field(default_factory=list)  # the conversation so far, without the system prompt
    seen: str = ""  # the last request and the engine's answer to it, rendered: what its cache can hold
    last_prompt_tokens: Optional[int] = None
    carried_tokens: int = 0  # tokens of the answer the next step carries
    last_seq: Optional[int] = None
    done_at: Optional[int] = None  # requests dispatched in the level when its last step finished
    footprint: int = 0  # its last prompt and answer, in tokens: what it holds in the cache while live
    counted: Optional[bool] = None  # set at its first step: started before the budget was spent (an agent task)

    @property
    def chained(self) -> bool:
        """Whether the step just finished asked for the next to follow at once (Step.chain)."""
        return self.step > 0 and self.session.steps[self.step - 1].chain

    def request(self) -> Messages:
        """The next step's messages: the conversation so far plus its user turn, or an explicit step's own."""
        step = self.session.steps[self.step]
        if step.explicit:
            return [{"role": r, "content": c} for r, c in step.messages]
        system = [{"role": "system", "content": self.session.system}] if self.session.system else []
        return system + self.history + [{"role": "user", "content": step.user}]

    def next_prompt_tokens(self, messages: Messages, counter: TokenCounter,
                           chars_per_token: float = CHARS_PER_TOKEN) -> int:
        """How long the next prompt will be: what the engine counted last step, plus the answer it carries and the
        new user turn; or, before the engine has reported anything (or for an explicit step), every message, at the
        file's own characters per token when no tokenizer counts them (Workload.chars_per_token)."""
        step = self.session.steps[self.step]
        if self.last_prompt_tokens is not None and not step.explicit:
            return self.last_prompt_tokens + self.carried_tokens + _count(step.user, counter) + 2 * TURN_OVERHEAD
        return sum(_count(m["content"], counter, chars_per_token) for m in messages) + TURN_OVERHEAD * len(messages)

    def advance(self, sent: Messages, out: "RequestOutcome", history: str, counter: TokenCounter) -> None:
        """Take in the answer to the step just sent. With recorded history the next step carries the file's answer;
        the engine still saw its own, so that is what `seen` keeps."""
        step = self.session.steps[self.step]
        recorded = step.answer if history == "recorded" and step.answer is not None else None
        carried = recorded if recorded is not None else out.text
        convo = sent[1:] if sent and sent[0]["role"] == "system" and not step.explicit and self.session.system \
            else list(sent)
        self.history = convo + [{"role": "assistant", "content": carried}]
        self.seen = _render(sent + [{"role": "assistant", "content": out.text}])
        self.last_prompt_tokens = out.prompt_tokens
        self.carried_tokens = _count(recorded, counter) if recorded is not None else out.tokens
        self.last_seq = out.seq
        self.step += 1


class _SessionScheduler:
    """Which session step goes next in a level of session replay. No I/O and no clock, so it is tested on its own.

    `pool` (P, at least the concurrency) sessions are live at once and take turns in a queue: a session whose step
    finishes goes to the back. In steady state P - 1 other requests are dispatched between two of its steps (its
    reuse distance), of which about P - c start while it sits idle, its previous step done (its idle gap); both are
    recorded per request. With P = c a session's next step follows its last at once, which keeps its cache entries
    the most recently used and can never show eviction. A session never has two steps in flight. A step marked
    `chain` (an agent's tool-call follow-up) puts its successor at the front of the queue instead.

    A level is a budget of steps, not of sessions: new sessions are admitted as others end for as long as the
    budget lasts, so the caller can keep its concurrency full until the budget is spent (a level that instead ran
    a fixed set of sessions to completion thinned out as its last sessions ended: in simulation it averaged 0.75 c
    at c = 8). Once the budget is spent no new step is issued, except to finish an open chain; sessions with steps
    left are counted truncated. The budget should give a pool's sessions several steps each (turn_budget).

    `finish` (Workload.finish_sessions): past the budget, the sessions started before it (counted) run to their end,
    and new sessions are still admitted, as fillers, to keep the concurrency up until the counted ones have ended;
    then the level stops as it would at the budget. A level that instead stopped admitting drained: in simulation
    the drain took about a third of the level, and lowered mean task time by up to 13% (p50 and p95 by 3-4%) or
    tok/s by up to about 30%, depending on how latency grows with load. A filler's steps are marked (filler) and its
    session is not an agent task. With several load-generator processes, `shared_open` (a multiprocessing Value)
    counts every process's open counted sessions and every process still within its budget (it starts at the number
    of processes, each giving back its own one when its budget is spent or it ends), so none stops filling while
    another is still measuring, however late that one started.

    A step whose prompt `fits` rejects stops its session and is recorded as cut rather than sent to fail; a failed
    step ends its session too, since the next one would carry no answer to it. `shared_system`, a system prompt
    several sessions share (and the warm-up sent), is what a session's first step can reuse."""

    def __init__(self, sessions: List[Session], concurrency: int, pool: int, budget: int,
                 fits: Callable[[_LiveSession, Messages], bool], history: str = "generated",
                 counter: Optional[TokenCounter] = None, shared_system: str = "", finish: bool = False,
                 shared_open: Any = None):
        self.waiting = list(reversed(sessions))  # pop() from the end, in the order the sessions were drawn
        self.finish = finish  # past the budget, started sessions still run to their end (Workload.finish_sessions)
        self.shared_open = shared_open  # open counted sessions over every load-generator process, when several
        self._present = shared_open is not None  # this process's own place in shared_open, until its budget is spent
        self.pool = max(concurrency, pool or 0)
        self.budget = budget
        self.fits = fits
        self.history = history
        self.counter = counter or TokenCounter()
        self.shared = _render([{"role": "system", "content": shared_system}]) if shared_system else ""
        self.ready: List[_LiveSession] = []  # a FIFO; small, so list.pop(0) is fine
        self.live = 0
        self.in_flight = 0
        self.dispatched = 0
        self.working_set = 0  # tokens the live sessions' last prompts and answers make up
        self.holding = 0  # how many sessions make it up
        self.open_counted = 0  # counted sessions not yet ended
        self.skipped: List[RequestOutcome] = []
        self._admit()

    @property
    def _going(self) -> bool:
        """Whether sessions are still admitted and queued: within the budget, or past it while counted ones run on
        (in any process)."""
        if self.dispatched < self.budget:
            return True
        if not self.finish:
            return False
        return (self.shared_open.value if self.shared_open is not None else self.open_counted) > 0

    def _budget_spent(self) -> None:
        """Give back this process's place in the shared count, once: its budget is spent, or it has ended."""
        if self._present:
            self._present = False
            self._count_open(-1, local=False)

    def _count_open(self, delta: int, local: bool = True) -> None:
        if local:
            self.open_counted += delta
        if self.shared_open is not None:
            with self.shared_open.get_lock():
                self.shared_open.value += delta

    def _admit(self) -> None:
        while self.waiting and self.live < self.pool and self._going:
            self.ready.append(_LiveSession(self.waiting.pop()))
            self.live += 1

    def _retire(self, state: _LiveSession) -> None:
        self.live -= 1
        self.working_set -= state.footprint
        self.holding -= state.footprint > 0
        if state.counted:
            self._count_open(-1)
        self._admit()

    def next(self) -> Optional[Tuple[_LiveSession, Messages, RequestOutcome]]:
        """The next step to dispatch, with its messages and its outcome's bookkeeping filled in; None when no
        session is ready (all live ones are in flight) or the budget is spent and no chain is open."""
        while self.ready and (self._going or self.ready[0].chained):
            state = self.ready.pop(0)
            messages = state.request()
            if not self.fits(state, messages):
                self.skipped.append(RequestOutcome(ok=False, skipped="cut", session=state.session.id,
                                                   turn=state.step + 1, tag=state.session.steps[state.step].tag,
                                                   error="session stopped: its next prompt would not fit"))
                self._retire(state)
                continue
            rendered = _render(messages)
            reusable = _common_prefix(state.seen, rendered) if state.seen else (
                len(self.shared) if self.shared and rendered.startswith(self.shared) else 0)
            step = state.session.steps[state.step]
            if state.counted is None:  # its first step
                state.counted = self.dispatched < self.budget
                if state.counted:
                    self._count_open(1)
            meta = RequestOutcome(ok=False, session=state.session.id, turn=state.step + 1, seq=self.dispatched,
                                  distance=None if state.last_seq is None else self.dispatched - state.last_seq - 1,
                                  idle_gap=None if state.done_at is None else self.dispatched - state.done_at,
                                  live=self.live, request_chars=len(rendered), reusable_chars=reusable,
                                  working_set=self.working_set, holding=self.holding, tag=step.tag,
                                  chained=state.chained,
                                  primer=step.primer, lcp=step.lcp, new=step.new, filler=not state.counted)
            self.dispatched += 1
            self.in_flight += 1
            if self.dispatched >= self.budget:
                self._budget_spent()
            return state, messages, meta

        return None

    def done(self, state: _LiveSession, messages: Messages, out: RequestOutcome) -> None:
        """A dispatched step finished: queue the session's next step (at the front when the step chains to it, even
        past the budget), or end the session."""
        self.in_flight -= 1
        if not out.ok or state.step + 1 >= state.session.turns:
            self._retire(state)
            return
        state.advance(messages, out, self.history, self.counter)
        footprint = (out.prompt_tokens or 0) + out.tokens
        self.working_set += footprint - state.footprint
        self.holding += (footprint > 0) - (state.footprint > 0)
        state.footprint, state.done_at = footprint, self.dispatched
        if state.chained:
            self.ready.insert(0, state)
        elif self._going:
            self.ready.append(state)
        else:
            self._truncate(state)

    def _truncate(self, state: _LiveSession) -> None:
        self.skipped.append(RequestOutcome(ok=False, skipped="truncated", session=state.session.id,
                                           turn=state.step + 1, error="turn budget spent",
                                           filler=self.finish and not state.counted))
        self._retire(state)

    def close(self) -> List[RequestOutcome]:
        """Markers for every session stopped early, once nothing is in flight."""
        self._budget_spent()  # a process that ran out of sessions before its budget is done measuring too
        while self.ready:
            self._truncate(self.ready.pop(0))
        return self.skipped


def _shared_system(workload: Workload) -> str:
    """The system prompt sessions share: the override, or one that more than one session uses. For explicit
    requests, the common start of every session's first system message: an agent's first message holds fixed
    instructions and then its own memory, so two first messages are rarely equal although most of each is shared.
    (The warm-up's own sessions are not explicit; they all carry the shared prompt, which the count below finds.)"""
    if workload.session_system:
        return workload.session_system
    if workload.session_list and all(s.steps[0].explicit for s in workload.session_list):
        firsts = [s.steps[0].messages[0] for s in workload.session_list]
        if len(firsts) < 2 or any(role != "system" for role, _ in firsts):
            return ""
        return os.path.commonprefix([text for _, text in firsts])
    counts = Counter(s.system for s in workload.session_list if s.system)
    return next((text for text, n in counts.most_common(1) if n > 1), "")


BodyHook = Callable[[Dict[str, Any], "_LiveSession", Messages], None]


def _tier_body_hook(hooks: LlmtraceHooks) -> Optional[BodyHook]:
    """On a tier trial, ask each request's reply for its cached tokens by tier (hooks.tier_details_field);
    None otherwise, so no other trial's requests change."""
    name = hooks.tier_details_field if hooks.tier_report else None
    if not name:
        return None

    def hook(body: Dict[str, Any], state: "_LiveSession", messages: Messages) -> None:
        body[name] = True

    return hook


async def _drive_sessions(base_url: str, hooks: LlmtraceHooks, workload: Workload, concurrency: int,
                          timeout: float, counter: TokenCounter,
                          body_hook: Optional[BodyHook] = None, shared_open: Any = None) -> List[RequestOutcome]:
    """Replay a level of a session file through the chat endpoint, `concurrency` steps in flight (_SessionScheduler
    decides which). A step's messages are the conversation so far, so the prefix the engine can reuse is exactly
    what it rendered before. Returns one outcome per step sent, then markers for sessions cut or truncated.
    `body_hook(body, state, messages)` may add fields to each request (an engine's cache-detail switch, say).
    `shared_open`: see _SessionScheduler."""
    url = base_url.rstrip("/") + hooks.chat_path

    def fits(state: _LiveSession, messages: Messages) -> bool:
        return state.next_prompt_tokens(messages, counter, workload.chars_per_token) <= workload.prefill_tokens

    sched = _SessionScheduler(workload.session_list, concurrency, workload.pool_at(concurrency),
                              workload.turn_budget(concurrency), fits, workload.history, counter,
                              _shared_system(workload), finish=workload.finish_sessions, shared_open=shared_open)
    results: List[RequestOutcome] = []

    async with _client(concurrency, headers=hooks.headers) as client:

        async def send(state: _LiveSession, messages: Messages) -> RequestOutcome:
            step = state.session.steps[state.step]
            body: Dict[str, Any] = {
                "model": hooks.model_name or "model",
                "messages": messages,
                "max_tokens": step.max_tokens or workload.decode_tokens,
                "temperature": workload.temperature,
                "stream": True,
                "ignore_eos": not workload.natural_stop,
            }
            if hooks.stream_usage:
                body["stream_options"] = {"include_usage": True}
            if step.labels is not None and workload.label_template_kwargs:  # a labelled answer, with thinking off
                body.update(workload.label_template_kwargs)
            if body_hook is not None:
                body_hook(body, state, messages)
            started = time.perf_counter()
            out = await _one_request(client, url, body, timeout, counter, keep_text=True)
            out.started_s = started
            judge_label(out, step.labels, step.deadline_ms)  # its text is the history, kept for that anyway
            return out

        pending: Dict[asyncio.Future, Tuple[_LiveSession, Messages, RequestOutcome]] = {}
        while True:
            while len(pending) < concurrency:
                item = sched.next()
                if item is None:
                    break
                pending[asyncio.ensure_future(send(item[0], item[1]))] = item
            if not pending:
                break
            finished, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for fut in sorted(finished, key=lambda f: pending[f][2].seq):
                state, messages, meta = pending.pop(fut)
                out = fut.result()
                for name in ("session", "turn", "seq", "distance", "idle_gap", "live", "request_chars",
                             "reusable_chars", "working_set", "holding", "tag", "chained", "primer", "lcp", "new",
                             "filler"):
                    setattr(out, name, getattr(meta, name))
                sched.done(state, messages, out)
                out.text = ""  # the history keeps the answer; the outcome need not
                results.append(out)
    return results + sched.close()


def _task_stats(outcomes: List[RequestOutcome]) -> Dict[str, Any]:
    """Agent task completion time over a level's sessions: from a session's first measured step sent (a window's
    primer loads the engine and is not counted) to its last answer received, for every task that finished with no
    step failed, cut or truncated; and how many did not finish. A task is a session that sent a measured step and
    was no filler (_SessionScheduler); one that never got that far was never begun, and is neither. Each session
    runs in one process, so its own clock times it. Nothing for a level without sessions."""
    by_session: Dict[str, List[RequestOutcome]] = {}
    for o in outcomes:
        if o.session is not None:
            by_session.setdefault(o.session, []).append(o)
    if not by_session:
        return {}
    times, unfinished = [], 0
    for steps in by_session.values():
        sent = [o for o in steps if o.skipped is None]
        if not any(not o.primer for o in sent) or any(o.filler or o.started_s is None for o in sent):
            continue
        measured = [o for o in sent if not o.primer]
        if len(sent) < len(steps) or not all(o.ok for o in sent):
            unfinished += 1
            continue
        times.append(max(o.started_s + o.duration_s for o in sent) - min(o.started_s for o in measured))
    out: Dict[str, Any] = {"tasks_done": len(times), "tasks_unfinished": unfinished}
    if times:
        ordered = sorted(times)
        out["task_p50_s"] = round(statistics.median(ordered), 3)
        out["task_p95_s"] = round(ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))], 3)
    return out


def _metrics_from(outcomes: List[RequestOutcome], wall_s: float, concurrency: int,
                  tier: bool = False) -> TrialMetrics:
    sessions = {**_session_stats(outcomes, wall_s), **_task_stats(outcomes)}
    tiers = _tier_stats(outcomes) if tier else {}  # a tier trial only (LlmtraceHooks.tier_report)
    outcomes = [o for o in outcomes if o.skipped is None]  # a session stopped early sent nothing for its rest
    ok = [o for o in outcomes if o.ok]
    m = TrialMetrics(
        requests=len(outcomes),
        failed=len(outcomes) - len(ok),
        concurrency=concurrency,
        duration_s=wall_s,
        output_tokens=sum(o.tokens for o in ok),
        **sessions,
        **tiers,
    )
    _label_stats(m, outcomes, wall_s)
    # A few distinct errors, so "12/48 requests failed" says why.
    m.errors = list(dict.fromkeys((o.error or "")[:200] for o in outcomes if not o.ok and o.error))[:3]
    if not ok:
        return m
    m.token_count_source = worst_source(o.token_source for o in ok)
    timed = [o for o in ok if not o.primer] or ok  # a window's primer loads the engine but is not measured
    ttfts = sorted(o.ttft_s * 1000 for o in timed)
    m.ttft_ms = statistics.median(ttfts)
    m.ttft_p95_ms = ttfts[min(len(ttfts) - 1, int(round(0.95 * (len(ttfts) - 1))))]
    m.ttft_samples_ms = [round(t, 1) for t in ttfts]
    tpots = [(o.duration_s - o.ttft_s) * 1000 / (o.tokens - 1) for o in timed if o.tokens > 1]
    m.tpot_ms = statistics.fmean(tpots) if tpots else None
    m.tok_s = m.output_tokens / wall_s if wall_s > 0 else 0.0
    return m


def _label_stats(m: TrialMetrics, outcomes: List[RequestOutcome], wall_s: float) -> None:
    """A level's labelled answers (judge_label): how many requests had labels, how many answered one, and per second of
    the level; then of those with a deadline too, how many answered one in time. Unset without labels, so a level of
    any other workload is recorded as before; the on-time figures likewise without deadlines."""
    judged = [o for o in outcomes if o.label_ok is not None and not o.primer]  # a primer is not measured
    if not judged or not wall_s > 0:
        return
    m.labelled_requests, m.valid_labels = len(judged), sum(o.label_ok for o in judged)
    m.valid_labels_s = m.valid_labels / wall_s
    timed = [o for o in judged if o.on_time is not None]
    if timed:
        m.deadline_requests, m.on_time_labels = len(timed), sum(o.on_time for o in timed)
        m.on_time_labels_s = m.on_time_labels / wall_s


def _session_stats(outcomes: List[RequestOutcome], wall_s: float) -> Dict[str, Any]:
    """What a level of session replay achieved, from the engine's own counts, beside what its structure allowed.

    Achieved: cached prompt tokens over prompt tokens. SGLang leaves the count out of a reply when nothing was
    cached, so once any reply in the level carried one a reply without it counts as zero; when none did, the level
    has no count at all (None), never a measured zero, and the engine's /metrics counters can stand in.
    Expected: each step's prompt tokens, scaled by the share of its messages that is a prefix of what the engine
    saw before (the previous step and the answer the engine generated, or for a first step a system prompt that
    sessions share; see _SessionScheduler). It is an estimate: it measures characters of the messages, not the
    engine's tokens, and ignores that engines cache whole blocks, so engines are better compared on the later
    steps' achieved share than on the gap between the two. With recorded history a later step carries the file's
    answer, which the engine never generated, so less is reusable. Both are also split into first steps (only a
    shared system prompt is reusable) and later steps (the history). A flat level (--report-reuse) records only the
    achieved share, from the replies that carry a count."""
    steps = [o for o in outcomes if o.session is not None]
    if not steps:
        flat = [o for o in outcomes if o.ok and o.prompt_tokens is not None]
        if not any(o.cached_tokens is not None for o in flat):
            return {}
        return _reuse(flat, "")
    sent = [o for o in steps if o.skipped is None]
    out: Dict[str, Any] = {"sessions": len({o.session for o in steps}),
                           "sessions_cut": sum(o.skipped == "cut" for o in steps),
                           # a finish-mode filler stopped at the level's end is not a session cut short
                           "sessions_truncated": sum(o.skipped == "truncated" and not o.filler for o in steps)}
    if sent and wall_s > 0:
        out["mean_in_flight"] = round(sum(o.duration_s for o in sent) / wall_s, 2)  # time-weighted, by Little's law
    sent = [o for o in sent if not o.primer] or sent  # the rest describes measured requests, not windows' primers
    if sent and wall_s > 0:
        out["effective_pool"] = round(statistics.fmean(o.live for o in sent), 1)
        peak = max(sent, key=lambda o: (o.working_set, o.holding))
        out["working_set_tokens"], out["working_set_sessions"] = peak.working_set, peak.holding or None
    for name in ("distance", "idle_gap"):
        values = [getattr(o, name) for o in sent if getattr(o, name) is not None]
        if values:
            out["reuse_distance" if name == "distance" else name] = statistics.median(values)
    served = [o for o in sent if o.ok and o.prompt_tokens is not None]
    if served:  # what live traffic will be compared with: a later step's prompt holds its history
        lengths = sorted(o.prompt_tokens for o in served)
        out["prompt_tokens_seen"] = {"p50": _nearest_rank(lengths, 50), "p90": _nearest_rank(lengths, 90),
                                     "max": lengths[-1], "mean": int(round(sum(lengths) / len(lengths)))}
    reached: Dict[str, int] = {}
    for o in sent:
        if o.ok:
            reached[o.session] = max(reached.get(o.session, 0), o.turn)
    if reached:
        out["turns_seen"] = {"mean": round(sum(reached.values()) / len(reached), 2), "max": max(reached.values())}
    out["prompt_tokens_total"] = 0
    if any(o.cached_tokens is not None for o in served):  # SGLang's way of saying zero, once it says anything
        out.update(_reuse(served, ""))
        for part, steps_ in (("_first", [o for o in served if o.turn == 1]),
                             ("_later", [o for o in served if o.turn > 1])):
            if steps_:
                out[f"prefix_reuse{part}"] = _reuse(steps_, part)[f"prefix_reuse{part}"]
    else:
        out["prompt_tokens_total"] = sum(o.prompt_tokens for o in served)
    for part, steps_ in (("", served), ("_first", [o for o in served if o.turn == 1]),
                         ("_later", [o for o in served if o.turn > 1])):
        total = sum(o.prompt_tokens for o in steps_)
        if total:
            expected = sum(o.prompt_tokens * o.reusable_chars / o.request_chars for o in steps_ if o.request_chars)
            out[f"reuse_expected{part}"] = round(expected / total, 4)
    out.update(_behind_edit(served))
    out.update(_by_kind(sent))
    ttfts: Dict[int, List[float]] = {}
    for o in sent:
        if o.ok:
            ttfts.setdefault(o.turn, []).append(o.ttft_s * 1000)
    out["ttft_by_turn_ms"] = {str(t): round(statistics.median(v), 1) for t, v in sorted(ttfts.items())}
    return out


def _behind_edit(served: List[RequestOutcome]) -> Dict[str, float]:
    """For explicit requests: the share of prompt tokens a session had sent before but placed behind a change, so
    the engine prefilled them again (1 - lcp - new of each request, from the file, weighted by the engine's prompt
    count). Not all of it is avoidable: an eviction refills what it kept whatever the layout, so only the difference
    between a rewriting layout and an appending one of the same events is what the layout costs. Agent replay only;
    nothing for a turn-by-turn level."""
    steps = [o for o in served if o.lcp is not None and o.new is not None]
    total = sum(o.prompt_tokens for o in steps)
    if not total:
        return {}
    refill = sum(o.prompt_tokens * max(0.0, 1.0 - o.lcp - o.new) for o in steps)
    return {"refill_behind_edit": round(refill / total, 4)}


def _by_kind(sent: List[RequestOutcome]) -> Dict[str, Any]:
    """For explicit requests, by tag (a request's kind unless the file tagged it): how many were sent, their prompt
    tokens, the reuse their structure allowed (reuse_expected) and the engine reported (prefix_reuse, when any reply
    in the level carried a count; a reply without one is zero, as in _session_stats), the avoidable share, and their
    median time to first token, so rewritten requests can be set beside appended ones. Also chain_latency_ms: the
    median time from a chain's first send to its last request's first token, which an agent waits through and no
    single request's time to first token shows. Report only: the constraint stays each request's TTFT."""
    steps = [o for o in sent if o.lcp is not None]
    if not steps:
        return {}
    served = [o for o in steps if o.ok and o.prompt_tokens is not None]
    counted = any(o.cached_tokens is not None for o in served)
    kinds: Dict[str, Dict[str, Any]] = {}
    for tag in sorted({o.tag for o in steps}):
        group = [o for o in served if o.tag == tag]
        total = sum(o.prompt_tokens for o in group)
        entry: Dict[str, Any] = {"requests": sum(o.tag == tag for o in steps), "prompt_tokens": total}
        ttfts = [o.ttft_s * 1000 for o in steps if o.tag == tag and o.ok]
        if ttfts:
            entry["ttft_ms"] = round(statistics.median(ttfts), 1)
        if total:
            entry["reuse_expected"] = round(sum(o.prompt_tokens * o.reusable_chars / o.request_chars
                                                for o in group if o.request_chars) / total, 4)
            if counted:
                entry["prefix_reuse"] = round(sum(o.cached_tokens or 0 for o in group) / total, 4)
            entry.update(_behind_edit(group))
        kinds[tag] = entry
    out: Dict[str, Any] = {"reuse_by_kind": kinds}
    by_session: Dict[str, List[RequestOutcome]] = {}
    for o in steps:
        by_session.setdefault(o.session, []).append(o)
    chains: List[float] = []
    for sid in sorted(by_session):
        run = sorted(by_session[sid], key=lambda o: o.turn)
        i = 0
        while i < len(run):
            j = i
            while j + 1 < len(run) and run[j + 1].chained and run[j + 1].turn == run[j].turn + 1:
                j += 1
            links = run[i:j + 1]
            if j > i and all(o.ok and o.started_s is not None for o in links):
                chains.append((links[-1].started_s + links[-1].ttft_s - links[0].started_s) * 1000)
            i = j + 1
    if chains:
        out["chain_latency_ms"] = round(statistics.median(chains), 1)
    return out


def _tier_stats(outcomes: List[RequestOutcome]) -> Dict[str, Any]:
    """What a level of a tier trial adds (TrialMetrics.cached_by_source, ttft_returning_ms, ttft_by_hit_ms):
    the replies' cached tokens by tier where the engine split them, and time to first token on returning steps
    (a session's second step on), overall and by where each one's cache hit came from. Returning steps are
    the ones a tier can speed up: a first step can reuse at most a shared system prompt."""
    served = [o for o in outcomes if o.ok and o.skipped is None and o.session is not None]
    out: Dict[str, Any] = {}
    split = [o for o in served if o.cached_by_source]
    if split:
        out["cached_by_source"] = {s: sum(o.cached_by_source.get(s, 0) for o in split) for s in TIER_SOURCES
                                   if any(s in o.cached_by_source for o in split)}
    returning = sorted(o.ttft_s * 1000 for o in served if o.turn > 1)
    if not returning:
        return out
    out["ttft_returning_ms"] = round(statistics.median(returning), 1)
    out["ttft_returning_p95_ms"] = round(returning[min(len(returning) - 1,
                                                       int(round(0.95 * (len(returning) - 1))))], 1)
    if split or any(o.cached_tokens is not None for o in served):  # SGLang leaves a zero out (_session_stats)
        kinds: Dict[str, List[float]] = {}
        for o in served:
            if o.turn > 1:
                kinds.setdefault(_hit_kind(o), []).append(o.ttft_s * 1000)
        out["ttft_by_hit_ms"] = {k: round(statistics.median(v), 1) for k, v in sorted(kinds.items())}
    return out


def _hit_kind(o: RequestOutcome) -> str:
    """Where a step's cache hit came from: the slowest tier any of its cached tokens came from, "hit" when the
    engine gives only the total, or "miss"."""
    if o.cached_by_source:
        return next((s for s in ("storage", "host", "device") if o.cached_by_source.get(s)), "miss")
    return "hit" if o.cached_tokens else "miss"


def _nearest_rank(ordered: List[int], pct: float) -> int:
    return int(ordered[min(len(ordered) - 1, max(0, int(round(pct / 100 * (len(ordered) - 1)))))])


def _reuse(served: List[RequestOutcome], part: str) -> Dict[str, Any]:
    """Achieved reuse over replies with a prompt count; a missing cached count is zero (see _session_stats)."""
    total = sum(o.prompt_tokens for o in served)
    cached = sum(o.cached_tokens or 0 for o in served)
    if part:
        return {f"prefix_reuse{part}": round(cached / total, 4) if total else None}
    return {"prompt_tokens_total": total, "cached_tokens_total": cached, "reuse_source": "usage",
            "prefix_reuse": round(cached / total, 4) if total else None}


Counters = Dict[Tuple[str, str], float]  # (metric name without _total, its labels as exposed) -> value
PREFIX_QUERIES, PREFIX_HITS = "vllm:prefix_cache_queries", "vllm:prefix_cache_hits"


def _prefix_counters(base_url: str, hooks: LlmtraceHooks) -> Optional[Counters]:
    """Every counter on the engine's /metrics, keyed by name and labels (a KV-tier experiment can read the ones by
    source), or None when there is no endpoint or it cannot be read."""
    if not hooks.metrics_path:
        return None
    try:
        text = httpx.get(base_url.rstrip("/") + hooks.metrics_path, timeout=10.0).text
    except httpx.HTTPError:
        return None
    out: Counters = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        # prometheus_client exposes a counter as <name>_total, with labels in braces before the value
        head, _, value = line.rpartition(" ")
        name, _, labels = head.partition("{")
        try:
            out[(name.strip().removesuffix("_total"), labels.rstrip("}"))] = float(value)
        except ValueError:
            continue
    return out


def _counter_sum(counters: Counters, name: str) -> Optional[float]:
    """One counter summed over its label sets (engines), or None when the engine does not expose it."""
    values = [v for (n, _), v in counters.items() if n == name]
    return sum(values) if values else None


def spec_counters(base_url: str, hooks: LlmtraceHooks) -> Optional[Tuple[float, ...]]:
    """vLLM's speculative-decoding counters now: (drafts, drafted tokens, accepted tokens), summed over engines, then
    the per-position accepted counts, position 0 first, summed over engines likewise (none when it is not exposed);
    None when the endpoint or any of the first three cannot be read (memlog.SPEC_* names their source)."""
    from rigtune.memlog import SPEC_ACCEPTED, SPEC_ACCEPTED_PER_POS, SPEC_DRAFT_TOKENS, SPEC_DRAFTS, position_of

    counters = _prefix_counters(base_url, hooks)
    if counters is None:
        return None
    sums = [_counter_sum(counters, name) for name in (SPEC_DRAFTS, SPEC_DRAFT_TOKENS, SPEC_ACCEPTED)]
    if any(s is None for s in sums):
        return None
    by_position: Dict[int, float] = {}
    for (name, labels), value in counters.items():
        position = position_of(labels) if name == SPEC_ACCEPTED_PER_POS else None
        if position is not None:
            by_position[position] = by_position.get(position, 0.0) + value
    if sorted(by_position) != list(range(len(by_position))):  # a gap: not a reading to divide
        by_position = {}
    return (sums[0], sums[1], sums[2], *(by_position[i] for i in range(len(by_position))))


def _cold_pass(outcomes: List[RequestOutcome], wall_s: float, users: int) -> Dict[str, Any]:
    """The warm-up of a shared-prefix workload as its first cold pass (TrialMetrics.cold_pass): one request per user at
    the busiest level, sent before the shared prefix is cached. It also pays for kernels compiling on first use."""
    m = _metrics_from(outcomes, wall_s, users)
    done = m.requests - m.failed
    return {"concurrency": users, "requests": m.requests, "failed": m.failed, "wall_s": round(wall_s, 3),
            "req_s": round(done / wall_s, 3) if wall_s > 0 and done else None,
            "ttft_ms": round(m.ttft_ms, 1) if m.ttft_ms is not None else None,
            "ttft_p95_ms": round(m.ttft_p95_ms, 1) if m.ttft_p95_ms is not None else None}


def _thinking_off(hooks: LlmtraceHooks, inspect: Optional[Callable[[Any], Any]] = None) -> Optional[Dict[str, Any]]:
    """The chat-template arguments that switch the served model's thinking off, as answer grading sends them
    (accuracy_gate.grading_template_kwargs); None for a template without the switch, or no model to read."""
    if not hooks.tokenizer_id:
        return None
    from rigtune.accuracy_gate import grading_template_kwargs
    from rigtune.models import ModelSpec

    spec = ModelSpec(hf_id=hooks.tokenizer_id, revision=hooks.tokenizer_revision,
                     trust_remote_code=hooks.trust_remote_code)
    kwargs, _ = grading_template_kwargs(spec, inspect=inspect)
    return kwargs


def _labelled_sessions(workload: Workload) -> bool:
    return bool(workload.sessions) and any(st.labels is not None for s in workload.session_list for st in s.steps)


def _reads_prefix_counters(workload: Workload) -> bool:
    """Whether a level reads the engine's prefix-cache counters around itself (_engine_reuse): a session file's, whose
    history is the prefix, and a workload whose prompts share one (a synthetic prefix, or a file's system prompt
    every line starts with), where the hits are what it measures."""
    return bool(workload.sessions or workload.shared_prefix_tokens > 0 or workload.shared_system)


def _cold_prefix(workload: Workload) -> bool:
    """Whether a workload's warm-up primes a prefix its prompts share, so it is the first cold pass: a synthetic shared
    prefix, a flat file's shared system prompt, or the system prompt a session file's sessions share."""
    if workload.sessions:
        return _one_whole_system(workload)
    return workload.shared_prefix_tokens > 0 or bool(workload.shared_system)


def _one_whole_system(workload: Workload) -> bool:
    """Whether every session starts with one and the same whole system message (or --session-system replaces them
    all): only then is the warm-up the first fill of a prompt every session shares. First messages that merely begin
    alike, an agent's fixed instructions and then its own memory, share none whole."""
    if workload.session_system:
        return True
    firsts = set()
    for s in workload.session_list:
        first = s.steps[0] if s.steps else None
        if first is not None and first.explicit:
            role, text = first.messages[0]
            firsts.add(text if role == "system" else "")
        else:
            firsts.add(s.system)
    return len(firsts) == 1 and bool(next(iter(firsts)))


def _system_warmup(workload: Workload, synthetic: Workload, counter: TokenCounter) -> Workload:
    """The warm-up of a flat file whose lines share a system prompt: the synthetic prompts, each starting with it as a
    flat line's joined prompt does, so the engine caches it, and about as long as the file's longest prompt."""
    prefix = (workload.shared_system or "").strip() + "\n\n"
    n = counter.count(prefix) if counter.available else None
    shared = min(n if n is not None else len(prefix) // CHARS_PER_TOKEN, max(1, synthetic.prefill_tokens - 8))
    return Workload(n_prompts=synthetic.n_prompts, prefill_tokens=synthetic.prefill_tokens,
                    decode_tokens=synthetic.decode_tokens, concurrencies=synthetic.concurrencies, seed=synthetic.seed,
                    shared_prefix_tokens=shared, prefix_text=prefix, prefix_fixed=True)


def _engine_reuse(m: TrialMetrics, before: Optional[Counters], after: Optional[Counters]) -> None:
    """Fall back to vLLM's prefix-cache counters for a level whose replies reported no cached tokens."""
    if m.reuse_source != "none" or before is None or after is None:
        return
    sums = [_counter_sum(c, n) for c in (before, after) for n in (PREFIX_QUERIES, PREFIX_HITS)]
    if any(s is None for s in sums):
        return
    for name in (PREFIX_QUERIES, PREFIX_HITS):  # a counter created anew during the level restarted: nothing to read
        if _created(before, name) != _created(after, name):
            return
    queries, hits = sums[2] - sums[0], sums[3] - sums[1]
    if queries > 0 and 0 <= hits <= queries:  # a count that fell, or more hits than lookups, is no reading either
        m.prefix_reuse, m.reuse_source = round(hits / queries, 4), "metrics"


def _created(counters: Counters, name: str) -> Dict[str, float]:
    """A counter's creation times by label set (prometheus_client's <name>_created), empty where it exposes none."""
    return {labels: v for (n, labels), v in counters.items() if n == name + "_created"}


PROMPT_BY_SOURCE = "vllm:prompt_tokens_by_source"
# vLLM 0.29 v1/metrics/stats.py PromptTokenStats.ALL_SOURCES, as rigtune names them: what came from the GPU's
# own prefix cache, and what a KV connector loaded (the offloading connector: host and disk tiers together).
VLLM_SOURCES = {"local_cache_hit": "device", "external_kv_transfer": "tier"}


def _engine_sources(m: TrialMetrics, before: Optional[Counters], after: Optional[Counters]) -> None:
    """A tier trial's cached tokens by source from vLLM's /metrics, for a level whose replies did not split
    them: the change over the level in vllm:prompt_tokens_by_source (v1/metrics/loggers.py, by source)."""
    if m.cached_by_source or before is None or after is None:
        return

    def by_source(counters: Counters) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for (name, labels), value in counters.items():
            source = re.search(r'source="([^"]*)"', labels) if name == PROMPT_BY_SOURCE else None
            if source and source.group(1) in VLLM_SOURCES:
                key = VLLM_SOURCES[source.group(1)]
                out[key] = out.get(key, 0.0) + value
        return out

    was, now = by_source(before), by_source(after)
    if now:
        m.cached_by_source = {k: max(0, int(round(now[k] - was.get(k, 0.0)))) for k in sorted(now)}


_TIER_FIELDS = ("cached_by_source", "ttft_returning_ms", "ttft_returning_p95_ms", "ttft_by_hit_ms")
_REUSE_FIELDS = ("prompt_tokens_total", "cached_tokens_total", "prefix_reuse", "prefix_reuse_first",
                 "prefix_reuse_later", "reuse_expected", "reuse_expected_first", "reuse_expected_later",
                 "reuse_source", "sessions", "sessions_cut", "sessions_truncated", "mean_in_flight", "effective_pool",
                 "reuse_distance", "idle_gap", "working_set_tokens", "working_set_sessions", "ttft_by_turn_ms",
                 "prompt_tokens_seen", "turns_seen")
_REUSE_FIELDS += ("refill_behind_edit", "reuse_by_kind", "chain_latency_ms")  # explicit requests (agent traces)


def _level_workload(workload: Workload, k: int, counter: TokenCounter) -> Workload:
    """The prompts for concurrency level k: fresh ones after the first level.

    Replaying the first level's prompts lets the engine's prefix cache serve every later level's
    prefill almost for free: on an A40 one configuration read 3638 tok/s with replayed prompts and
    1814 with fresh ones. A workload's shared prefix is kept; caching that is the point. A session file's levels
    get sessions of their own the same way, by offset into its shuffled pool.
    """
    if k == 0:
        return workload
    level = replace(workload, seed=workload.seed + 7_919 * k, prompts=[], fitted=False,
                    prefix_text=workload.prefix_text, prefix_fixed=True,
                    sample_offset=workload.sample_offset + k * workload.n_prompts).ensure_prompts()
    if counter.available:
        level.fit_prompts(counter)
    return level


def _session_warmup(workload: Workload, synthetic: Workload) -> Workload:
    """The warm-up for a session file: the synthetic prompts, each as a one-step session through the chat endpoint.

    They carry the system prompt sessions share, so it is cached as it would be in production, and nothing of any
    session: warming a session's own turns would flatter the level that replays it. A system prompt only one
    session uses is not shared, so it is left out too."""
    system = _shared_system(workload)
    users = [p[:max(64, min(512, workload.prefill_tokens) * CHARS_PER_TOKEN)] for p in synthetic.prompts]
    warm = [Session(id=f"warmup{i}", system=system, steps=(Step(user=u),)) for i, u in enumerate(users)]
    top = max(synthetic.concurrencies)
    return replace(workload, session_list=warm, prompts=[s.first_turn for s in warm], n_prompts=len(warm),
                   decode_tokens=synthetic.decode_tokens, concurrencies=synthetic.concurrencies, session_pool=0,
                   turns_per_slot=max(1, -(-len(warm) // top)), fitted=True)


async def _watched(work: Any) -> Tuple[Any, List[float], float]:
    """Await `work` beside a task that sleeps doctor.LAG_PERIOD_S and records how many ms late it woke each time:
    (work's result, those lags, the loop thread's CPU seconds over the wall seconds it took)."""
    lags: List[float] = []
    cpu0, wall0 = time.thread_time(), time.perf_counter()

    async def watch() -> None:
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(doctor.LAG_PERIOD_S)
            lags.append(max(0.0, (time.perf_counter() - t0 - doctor.LAG_PERIOD_S) * 1000))

    task = asyncio.ensure_future(watch())
    try:
        result = await work
        busy = (time.thread_time() - cpu0) / max(time.perf_counter() - wall0, 1e-9)
        return result, lags, busy
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


def _client_main(index: int, base_url: str, hooks: LlmtraceHooks, workload: Workload, concurrency: int,
                 timeout: float, ready: Any, go: Any, out: Any, keep_text: bool = False,
                 shared_open: Any = None) -> None:
    """One load-generator process (see _drive_clients). Module level so it pickles under spawn."""
    ready.put(index)
    go.wait()
    texts: Dict[str, Any] = {"keep_text": True} if keep_text else {}  # the call is unchanged unless answers are kept
    if shared_open is not None:
        texts["shared_open"] = shared_open
    outcomes, lags, busy = asyncio.run(_watched(_drive(base_url, hooks, workload, concurrency, timeout, **texts)))
    out.put((index, outcomes, lags, busy))


def _drive_clients(base_url: str, hooks: LlmtraceHooks, workload: Workload, concurrency: int, timeout: float,
                   clients: int, keep_text: bool = False, on_go: Optional[Callable[[], None]] = None,
                   load: Optional[doctor.ClientLoad] = None) -> Tuple[List[RequestOutcome], float]:
    """Drive one level from several processes, with the prompts and the concurrency split between them.

    One Python client tops out near 3000 streamed tokens/s (through the replica balancer on two A40s:
    2954 tok/s from one client, 3541 from four). The clock starts once every process is up, so
    process start-up is not measured. A process that dies counts its requests as failed.

    The level is split by _split_level: exactly its users, and each process's work in proportion to its users.
    """
    import multiprocessing as mp

    parts = _level_parts(workload, clients, concurrency)
    sharded = [w for w, _ in parts]
    ctx = mp.get_context("spawn")
    ready, out, go = ctx.Queue(), ctx.Queue(), ctx.Event()
    shared_open = _finish_count(ctx, workload, len(parts))
    shared = {"shared_open": shared_open} if shared_open is not None else {}
    procs = [ctx.Process(target=_client_main, daemon=True,
                         args=(i, base_url, hooks, sharded[i], u, timeout, ready, go, out, keep_text),
                         kwargs=shared)
             for i, (_, u) in enumerate(parts)]

    def close_clients(remaining: Callable[[], float]) -> None:
        # Signal every producer before joining any. A client may be stuck flushing a Queue.
        try:
            live = [p for p in procs if p.pid is not None and p.is_alive()]
            for p in live:
                p.kill()
            for p in live:
                p.join(timeout=remaining())
        finally:
            ready.close()
            out.close()

    # The guard owns cleanup for the whole list before the first child starts.
    with client_group(close_clients):
        for p in procs:
            with client_cleanup(spawning=True):
                p.start()
        started, deadline = 0, time.monotonic() + 180
        while started < len(procs) and time.monotonic() < deadline:
            try:
                ready.get(timeout=1)
                started += 1
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    break
        if on_go is not None:  # once every process is up: their start-up is not the level's
            on_go()
        t0 = time.perf_counter()
        go.set()
        results: Dict[int, List[RequestOutcome]] = {}
        while len(results) < len(procs):
            try:
                i, outcomes, late, busy = out.get(timeout=5)
                results[i] = outcomes
                if load is not None:  # what every process measured of itself
                    load.lags_ms.extend(late)
                    load.busy_shares.append(busy)
            except queue.Empty:
                if not any(p.is_alive() for p in procs) and out.empty():
                    break
        wall = time.perf_counter() - t0
        for p in procs:
            p.join(timeout=10)
    merged: List[RequestOutcome] = []
    for i, w in enumerate(sharded):
        died = RequestOutcome(ok=False, error="load-generator process died")
        merged += results.get(i) or [died] * (len(w.prompts) if not workload.sessions else
                                              min(sum(x.turns for x in w.session_list), w.level_turns))
    return merged, wall


def _finish_count(ctx: Any, workload: Workload, processes: int) -> Any:
    """Finish mode over several processes: one count of open counted sessions and of processes still within their
    budget (one each to start with, so a process that starts late is counted before it has sent anything), so each
    keeps its users busy with fillers until the last counted session anywhere has ended; each stopping at its own
    drained the level. None outside finish mode."""
    return ctx.Value("i", processes) if workload.sessions and workload.finish_sessions else None


def _apportion(total: int, weights: List[int]) -> List[int]:
    """`total` split in proportion to `weights` into whole numbers that add up to it exactly: each its floor, then
    the remainder one apiece to the largest fractions (the earliest on a tie)."""
    w = sum(weights)
    if w <= 0 or total <= 0:
        return [0] * len(weights)
    exact = [total * x / w for x in weights]
    out = [int(e) for e in exact]
    for i in sorted(range(len(weights)), key=lambda i: (-(exact[i] - out[i]), i))[:total - sum(out)]:
        out[i] += 1
    return out


def _level_parts(workload: Workload, clients: int, concurrency: int) -> List[Tuple[Workload, int]]:
    """A level dealt to its load-generator processes, as (that process's workload, its users): _split_level's
    prompts or whole sessions, each prompt with its own answer cap, and for sessions the level's turns and pool
    apportioned to the users."""
    units = workload.session_list if workload.sessions else workload.prompts  # a session is never split
    parts = _split_level(units, clients, concurrency, sessions=bool(workload.sessions))
    weights = [u for _, u in parts]
    # A session level's turns and pool, dealt in proportion to the users and adding up exactly.
    turns = _apportion(workload.turn_budget(concurrency), weights) if workload.sessions else [0] * len(parts)
    pools = (_apportion(workload.session_pool, weights) if workload.sessions and workload.session_pool
             else [0] * len(parts))
    sharded = [_shard(workload, s, concurrency=concurrency, turns=turns[i], pool=pools[i])
               for i, (s, _) in enumerate(parts)]
    return [(w, u) for w, (_, u) in zip(sharded, parts)]


def _split_level(units: list, clients: int, concurrency: int, sessions: bool = False) -> List[Tuple[list, int]]:
    """A level's units (prompts or whole sessions) and users dealt to its load-generator processes, as
    (units, users) per process: never more processes than users, the users adding up to the level (8 over 6 is
    2, 2, 1, 1, 1, 1), and the units dealt one per user slot in turn, so a process with two users gets twice the work
    of one with one and every process runs about as many rounds. An even share of the units with uneven users left
    the one-user processes running alone at the end, below the level. A process left without units is dropped, its
    users with it (a level larger than its units cannot reach its users anyway). With `sessions`, a process has no
    more users than sessions: a session never has two steps in flight, so a user beyond them would only lengthen
    its share of the turns without adding load."""
    n = max(1, min(clients, concurrency))
    users = [concurrency // n + (1 if i < concurrency % n else 0) for i in range(n)]
    # User slots in rounds: every process's first user, then every second user, and so on.
    slots = [i for r in range(max(users)) for i in range(n) if users[i] > r]
    dealt: List[list] = [[] for _ in range(n)]
    for j, unit in enumerate(units):
        dealt[slots[j % len(slots)]].append(unit)
    return [(dealt[i], min(users[i], len(dealt[i])) if sessions else users[i]) for i in range(n) if dealt[i]]


def _shard(workload: Workload, units: list, shards: int = 1, concurrency: int = 1,
           turns: Optional[int] = None, pool: Optional[int] = None) -> Workload:
    """One load-generator process's part of a level: some of its prompts, or some of its whole sessions with its
    share of the pool and of the level's turn budget (`turns` and `pool` as _drive_clients apportions them; else
    1/shards of each, rounded up). The share is of the level's total, floor included: each process applying the
    floor of 8 to its own share would inflate a small level several times over."""
    if not workload.sessions:
        return replace(workload, prompts=units, n_prompts=len(units), fitted=True)
    if pool is None:
        pool = -(-workload.session_pool // shards) if workload.session_pool else 0
    if turns is None:
        turns = -(-workload.turn_budget(concurrency) // shards)
    return replace(workload, session_list=units, prompts=[s.first_turn for s in units], n_prompts=len(units),
                   fitted=True, session_pool=pool, level_turns=max(1, turns))


@dataclass
class _Level:
    """One level as measured: its metrics, its telemetry (its runs' windows together), the idle tail if it closed the
    trial, and every request it sent (its close call's too)."""

    m: TrialMetrics
    summary: TelemetrySummary
    idle: Optional[IdleSummary]
    outcomes: List[RequestOutcome]
    observations: Optional[Dict[str, Any]] = None


def _prefill_samples(outcomes: List[RequestOutcome]) -> List[Tuple[Optional[int], Optional[int], Optional[float],
                                                                       int, bool]]:
    """Each measured request of a level as the long-prefill check reads it (TrialTiming.prefill_samples): primers and
    skipped steps are not measured, and a failed request has no first-token time."""
    return [(o.prompt_tokens, o.cached_tokens, round(1000 * o.ttft_s, 3) if o.ok else None, o.tokens, o.ok)
            for o in outcomes if not o.primer and o.skipped is None]


def _request_window(outcomes: List[RequestOutcome]) -> Optional[Tuple[float, float]]:
    """When a run's requests were under way, from the first sent to the last answered, whichever process sent them
    (perf_counter is one clock for a machine's processes). None when no request says."""
    sent = [(o.started_s, o.started_s + o.duration_s) for o in outcomes if o.started_s is not None]
    return (min(s for s, _ in sent), max(e for _, e in sent)) if sent else None


def _measure_level(base_url: str, hooks: LlmtraceHooks, workload: Workload, k: int, c: int, counter: TokenCounter,
                   clients: int, request_timeout: float, answers: bool,
                   close_call: Optional[Callable[[TrialMetrics], bool]], tail: Callable[[TrialMetrics], bool],
                   idle_tail_s: float, sleep: Callable[[float], None], pid: Optional[int],
                   prompt_tokens: int, engines: Sequence[str] = (), timing: Optional[TrialTiming] = None) -> _Level:
    """Measure concurrency level `c` on prompt set k (its close call on k + the workload's number of levels)."""
    level = _level_workload(workload, k, counter)
    n = level.level_requests(c)
    if n < len(level.prompts):
        level = level.head(n)
    host_start: List[Optional[doctor.HostCounters]] = [None]

    def started() -> None:  # as a run's requests go out: the host's counters (the first run's), a telemetry window
        if host_start[0] is None:
            host_start[0] = doctor.read_host()
        tel = Telemetry(hooks, pid=pid)
        windows.append(tel)
        # A sampler may already be running before start() stores its handle.
        with client_cleanup():
            tel.__enter__()

    load = doctor.ClientLoad()  # what the level's load generators measured of themselves

    def drive(lw: Workload) -> Tuple[List[RequestOutcome], float]:
        texts = {"keep_text": True} if answers else {}  # the call is unchanged unless answers are kept
        if clients > 1:
            return _drive_clients(base_url, hooks, lw, c, request_timeout, clients, **texts, on_go=started,
                                  load=load)
        started()
        t0 = time.perf_counter()
        stamps = {"timing": timing} if timing is not None else {}
        got, late, busy = asyncio.run(_watched(
            _drive(base_url, hooks, lw, c, request_timeout, counter, **texts, **stamps)))
        load.lags_ms.extend(late)
        load.busy_shares.append(busy)
        return got, time.perf_counter() - t0

    resampled = False
    tailed = False
    counters = _prefix_counters(base_url, hooks) if _reads_prefix_counters(workload) else None  # outside the window
    windows: List[Any] = []  # one telemetry window per run of requests, each opened as its requests go out
    closed: List[Any] = []
    watch: Union[CacheWatch, LayoutWatch, None] = None
    timed_polling = timing is not None and timing.poll_cache and not engines
    if engines:
        watch = LayoutWatch(engines, hooks.metrics_path, hooks.headers)
    elif workload.overload or timed_polling:
        watch = CacheWatch(base_url, hooks.metrics_path, hooks.headers)
    polling = False
    try:
        if watch is not None:
            with client_cleanup():
                try:
                    polling = watch.start()
                except Exception as exc:
                    if not timed_polling:
                        raise  # only timing treats the sampler as optional
                    # A sampler can fail after opening its client. Keep the measured work
                    # and let deadlines and interrupts propagate through normal cleanup.
                    logger.debug("cache polling unavailable (%s)", type(exc).__name__)
                    with suppress(Exception):
                        watch.stop()
                    watch = None
        outcomes, wall = drive(level)
        own = outcomes  # the level's own prompts, the same for every configuration
        ran = [_request_window(own)]
        if close_call is not None and close_call(_metrics_from(outcomes, wall, c, hooks.tier_report)):
            # Too close to the ceiling to call from these requests: as many again, on prompts of their own.
            with client_cleanup():
                _close(windows, closed)  # exclude preparation of the next window
            extra = _level_workload(workload, k + len(workload.concurrencies), counter)
            if n < len(extra.prompts):
                extra = extra.head(n)
            more, more_wall = drive(extra)
            ran.append(_request_window(more))
            outcomes, wall, resampled = outcomes + more, wall + more_wall, True
        host_after = doctor.read_host()  # the level's requests, not the idle tail after them
        if windows and tail(_metrics_from(outcomes, wall, c, hooks.tier_report)):
            tel = windows[-1]
            tel.mark()
            if watch is not None:
                with client_cleanup():
                    watch.stop()  # exclude readings on the idle card
            if idle_tail_s > IDLE_WINDOW_S:  # the final second, read on its own, is the idle power
                sleep(idle_tail_s - IDLE_WINDOW_S)
                tel.mark_idle()
                sleep(IDLE_WINDOW_S)
            else:
                sleep(idle_tail_s)
            tailed = True
    finally:
        with client_cleanup():
            try:
                _close(windows, closed)
            finally:
                if watch is not None:
                    watch.stop()
    m = _metrics_from(outcomes, wall, c, hooks.tier_report)
    observations = None
    if timing is not None:
        # Keep close calls separate. The gap while preparing the second block is not load.
        blocks = [own, more] if resampled else [own]
        observations = {
            "windows": [evidence(c, block, *(w or (None, None))) for block, w in zip(blocks, ran)],
            "pressure": watch.paired([w for w in ran if w is not None])
            if isinstance(watch, CacheWatch) and all(ran) else {},
        }
        if timed_polling:
            observations["cache_polling"] = bool(polling)
    if watch is not None and (engines or workload.overload):
        m.cache_pressure = watch.summary([w for w in ran if w is not None]) if all(ran) else {}
    if answers:
        m.answers = answer_stats(own)
    if counters is not None:
        after = _prefix_counters(base_url, hooks)
        _engine_reuse(m, counters, after)
        if hooks.tier_report:
            _engine_sources(m, counters, after)
    m.resampled = resampled
    s = _merged([w.summary for w in windows])
    m.telemetry_source = s.source
    m.prompt_tokens = prompt_tokens
    m.peak_mem_mb = s.peak_mem_mb
    m.gpu_util_pct = s.gpu_util_pct
    m.power_w = s.power_w
    m.sm_clock_mhz = s.sm_clock_mhz
    m.counter_energy_j = s.counter_energy_j
    m.hw_slowdown_share, m.sw_thermal_share = s.hw_slowdown_share, s.sw_thermal_share
    host, why = doctor.host_pressure(host_start[0] or host_after, host_after)
    m.client_lag_p99_ms, m.client_lag_max_ms = doctor.lag_stats(load.lags_ms)
    m.client_busy_share = doctor.busiest(load)
    m.client_bound = doctor.client_bound(m.client_busy_share)
    m.host = HostPressure(**host) if host else None
    m.suspect = [f"at {c} users, {x}" for x in ([s.slowdown] if s.slowdown else []) + why]
    if s.energy_j is not None and m.output_tokens:
        m.joules_per_token = s.energy_j / m.output_tokens
    return _Level(m=m, summary=s, idle=windows[-1].idle if tailed else None, outcomes=outcomes,
                  observations=observations)


def _close(windows: List[Any], closed: List[Any]) -> None:
    """Close every telemetry window still open (each once)."""
    for w in windows:
        if not any(w is x for x in closed):
            closed.append(w)  # first: a window whose stop raised is not stopped again over its error
            w.__exit__(None, None, None)


def _merged(summaries: List[TelemetrySummary]) -> TelemetrySummary:
    """A level's telemetry over its runs' windows (a close call adds a second): energy summed, peak memory the
    highest, the rest averaged over their samples. One window is itself; none, nothing read."""
    if not summaries:
        return TelemetrySummary()
    if len(summaries) == 1:
        return summaries[0]

    def mean(name: str) -> Optional[float]:  # over the samples that read it, as each window's own mean is
        read = [(getattr(x, name), x.read.get(name, x.samples)) for x in summaries if getattr(x, name) is not None]
        weight = sum(n for _, n in read)
        if not read:
            return None
        return sum(v * n for v, n in read) / weight if weight else statistics.fmean(v for v, _ in read)

    def total(name: str) -> Optional[float]:
        values = [getattr(x, name) for x in summaries]
        return None if any(v is None for v in values) else sum(values)  # type: ignore[arg-type]

    mems = [x.peak_mem_mb for x in summaries if x.peak_mem_mb is not None]
    return TelemetrySummary(
        source=next((x.source for x in summaries if x.source != "none"), "none"),
        peak_mem_mb=max(mems) if mems else None, gpu_util_pct=mean("gpu_util_pct"), power_w=mean("power_w"),
        sm_clock_mhz=mean("sm_clock_mhz"), energy_j=total("energy_j"), samples=sum(x.samples for x in summaries),
        counter_energy_j=total("counter_energy_j"), hw_slowdown_share=mean("hw_slowdown_share"),
        sw_thermal_share=mean("sw_thermal_share"), slowdown=next((x.slowdown for x in summaries if x.slowdown), None))


def _healthier(first: _Level, again: _Level) -> _Level:
    """The level measured again kept unless it failed where the first did not, or is in more doubt than the first;
    either way it records both. A kept second run carries the first run's answer stats: they are judged on the
    level's own prompts, the same for every configuration (compare --verdict), and a slowdown changes no greedy
    answer."""
    def worse(a: _Level, b: _Level) -> bool:  # a is the worse of the two to keep
        return (not a.m.ok, len(a.m.suspect)) > (not b.m.ok, len(b.m.suspect))

    kept, dropped = (first, again) if worse(again, first) else (again, first)
    if kept is again:
        kept.m.answers = first.m.answers
    kept.m.remeasured = Remeasured(because=first.m.suspect, kept="first" if kept is first else "again",
                                   other_tok_s=dropped.m.tok_s, other_suspect=dropped.m.suspect)
    return kept


def _fresh_room(workload: Workload, sets: int) -> bool:
    """Whether the workload can give `sets` prompt sets per level of fresh prompts: a level measured again takes
    its own (and its close call's) past the 2 per level every workload is sized for. Synthetic prompts always can;
    a dataset or a session file only where its pool holds that many without wrapping round to prompts an engine
    has already served."""
    from rigtune.calibrate import datasets

    if workload.source == "synthetic" and not workload.sessions:
        return True
    try:
        if workload.sessions:
            available = len(datasets.session_pool(workload.source[len(datasets.FILE_PREFIX):],
                                                  workload.force_sessions))
        else:
            available = len(datasets.pool(workload.source))
    except Exception:
        return False
    return available >= sets * workload.n_prompts


def run_trial(
    base_url: str,
    hooks: LlmtraceHooks,
    workload: Workload,
    pid: Optional[int] = None,
    request_timeout: float = 120.0,
    warmup: bool = True,
    counter: Optional[TokenCounter] = None,
    clients: int = 1,
    enough: Optional[Callable[[TrialMetrics], bool]] = None,
    close_call: Optional[Callable[[TrialMetrics], bool]] = None,
    idle_tail_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    arrival_rate: Optional[float] = None,
    seed: int = 0,
    answers: bool = False,
    on_level: Optional[Callable[[int, List[RequestOutcome]], None]] = None,
    redo: Optional[doctor.Redos] = None,
    watch: Sequence[str] = (),
    timing: Optional[TrialTiming] = None,
    first_start: bool = False,
) -> TrialMetrics:
    """Run the workload at each concurrency level and fold into one TrialMetrics.

    Every level gets fresh prompts (see _level_workload). `clients` > 1 drives each level from that
    many processes, for layouts whose combined throughput a single Python client cannot keep up with.

    `answers` records each closed-loop level's AnswerStats (lengths, finish reasons, repetition), keeping each
    answer's text only until the level is summarised. They cover the level's own prompts only, not a close
    call's re-measure, so every configuration's stats at a level come from the same prompts. `on_level` is
    given each closed-loop level's number of users and every request it sent, as measured.

    `enough` (see objectives.enough_level) measures the levels highest first and stops at the first one
    it accepts: when the objective scores a trial by its throughput, a lower level cannot beat a level
    that already meets the constraints. Re-scored this way, 115 recorded trials in six calibrations on
    an A40 kept every score and every pick. A level keeps its own prompts whatever the order.

    `close_call` (see objectives.close_call_level) flags a level whose tail is too close to its ceiling to call
    from its requests; that level is measured again with as many requests on fresh prompts, in a telemetry window of
    its own (opened as those requests go out), and judged on both runs together.

    `redo` (doctor.Redos, shared by a calibration's trials) lets a level the doctor puts in doubt (TrialMetrics.suspect)
    be measured once more on the same engine, on prompts of its own, once the GPU's slowdown has passed
    (doctor.settle); the healthier run is kept and the level records both (TrialMetrics.remeasured). Before `enough`
    or the summary reads the level, so both judge the run kept. None: never measured again.

    `watch` names the engines whose KV cache use each closed-loop level records (TrialMetrics.cache_pressure): for a
    multi-GPU layout, every engine itself, not the balancer at `base_url`. None named: `base_url`, under --overload.

    `idle_tail_s` > 0 keeps the last measured level's telemetry window open that long after its last request,
    and records the card's idle power and the wind-down to it (IdleSummary) on the trial. The level's own
    numbers come from the part of the window before the tail, so they are what they would be without it.

    `arrival_rate` replaces the levels with one open-loop run: up to 24 of the first level's prompts sent at
    Poisson arrival times (arrival_schedule, seeded), measured over the whole window, gaps and the final gap
    included, so its energy over its requests is the J/request a server at that rate pays.

    Summary rule: tok/s and TTFT/TPOT come from the concurrency level with the highest
    throughput (that is the load the server would actually be run at); energy per token
    is total joules / total tokens across all levels; peak memory is the max.
    """
    if workload.overload:  # a request waits for a cache holding 1/overload of the plan's, so it may take as much longer
        request_timeout *= workload.overload
    if counter is None:
        pin = {"revision": hooks.tokenizer_revision} if hooks.tokenizer_revision else {}
        counter = TokenCounter.for_model(hooks.tokenizer_id, trust_remote_code=hooks.trust_remote_code, **pin)
    workload.ensure_prompts()
    if not workload.fitted:
        workload.fit_prompts(counter)
    if _labelled_sessions(workload) and workload.label_template_kwargs is None:
        workload.label_template_kwargs = _thinking_off(hooks) or {}  # read once: {} where there is no switch
    prompt_tokens = workload.measured_prompt_tokens(counter) or 0
    cold: Dict[str, Any] = {}
    if warmup:
        # One short request per slot at the busiest level. Kernels that compile on first use (Triton attention,
        # the sampler, speculative decoding) otherwise compile during the first batched level measured: on an
        # A40 a draft model's first batched level had a p95 time to first token of 1.3-1.6 s and the level
        # after it 0.12-0.18 s, and vLLM 0.29 logged "Triton kernel JIT compilation during inference". Once
        # the busiest level ran first, that spike landed on the level that is scored.
        top = max(workload.concurrencies)
        small = Workload(
            n_prompts=max(2, top), prefill_tokens=workload.longest_sent,
            decode_tokens=min(16, workload.decode_tokens), concurrencies=(top,), seed=workload.seed + 1,
            # Same shared prefix as the real prompts, so the warmup leaves it cached as production would.
            shared_prefix_tokens=workload.shared_prefix_tokens, prefix_text=workload.prefix_text, prefix_fixed=True,
        )
        if workload.sessions:
            small = _session_warmup(workload, small)
        elif workload.shared_system:  # a file's shared system prompt, primed as a synthetic shared prefix is
            small = _system_warmup(workload, small, counter)
        if timing is not None:
            timing.warmup_start_s = timing.elapsed()
        try:
            started = time.perf_counter()
            sent = asyncio.run(_drive(base_url, hooks, small, top, request_timeout, counter))
            # Only an engine this trial launched, on its first warm-up, starts with its cache cold: an engine
            # measured again (a sweep's later points) or one rigtune did not start (compare --endpoint) is warm.
            if first_start and _cold_prefix(workload):
                cold = _cold_pass(sent, time.perf_counter() - started, top)
        except Exception as exc:
            logger.debug("warmup failed: %s", exc)
        if timing is not None:
            timing.warmup_end_s = timing.elapsed()

    if arrival_rate is not None:
        return _open_loop(base_url, hooks, workload, arrival_rate, seed, pid, request_timeout, counter, prompt_tokens)

    per_level: Dict[str, TrialMetrics] = {}
    total_energy = 0.0
    energy_known = True
    peak_mem: Optional[float] = None
    utils: List[float] = []
    powers: List[float] = []
    clocks: List[float] = []
    source = "none"

    idle: Optional[IdleSummary] = None
    idle_after: Optional[int] = None
    levels = list(enumerate(workload.concurrencies))
    if enough is not None:
        levels.sort(key=lambda kc: -kc[1])
    def measure(k: int, c: int, tail: Callable[[TrialMetrics], bool]) -> _Level:
        return _measure_level(base_url, hooks, workload, k, c, counter, clients, request_timeout, answers, close_call,
                              tail, idle_tail_s, sleep, pid, prompt_tokens, watch,
                              **({"timing": timing} if timing is not None else {}))

    rounds = len(workload.concurrencies)  # a level's prompts: k, its close call's k + rounds; again: + 2 rounds
    for i, (k, c) in enumerate(levels):
        last = i == len(levels) - 1

        def tail(m: TrialMetrics) -> bool:  # the trial's last level: stay in the window while the card idles
            return idle_tail_s > 0 and (last or _stops(enough, m))

        lv = measure(k, c, tail)
        if lv.m.suspect and redo is not None and _fresh_room(workload, 4 * rounds) and redo.take():
            doctor.settle(hooks.gpu_ids, lv.summary.slowdown is not None, sleep)
            lv = _healthier(lv, measure(k + 2 * rounds, c, tail))
        if timing is not None and lv.observations is not None:
            if timing.levels is None:
                timing.levels = {}
            timing.levels[str(c)] = lv.observations
        if timing is not None:
            timing.prefill_samples[str(c)] = _prefill_samples(lv.outcomes)
        m, s = lv.m, lv.summary
        if m.sessions_cut:
            workload.stopped_sessions()
        if on_level is not None:  # every request of the level as kept, the close call's too, for the record
            on_level(c, lv.outcomes)
        if lv.idle is not None:
            idle, idle_after = lv.idle, c
        source = s.source if s.source != "none" else source
        if s.sm_clock_mhz is not None:
            clocks.append(s.sm_clock_mhz)
        if s.energy_j is not None and m.output_tokens:
            total_energy += s.energy_j
        else:
            energy_known = False
        if s.peak_mem_mb is not None:
            peak_mem = max(peak_mem or 0.0, s.peak_mem_mb)
        if s.gpu_util_pct is not None:
            utils.append(s.gpu_util_pct)
        if s.power_w is not None:
            powers.append(s.power_w)
        per_level[str(c)] = m
        if enough is not None and m.ok and enough(m):
            break

    best = max(per_level.values(), key=lambda x: x.tok_s)
    total_tokens = sum(x.output_tokens for x in per_level.values())
    counted = [x.counter_energy_j for x in per_level.values()]
    summary = TrialMetrics(
        tok_s=best.tok_s,
        ttft_ms=best.ttft_ms,
        ttft_p95_ms=best.ttft_p95_ms,
        tpot_ms=best.tpot_ms,
        peak_mem_mb=peak_mem,
        gpu_util_pct=statistics.fmean(utils) if utils else None,
        power_w=statistics.fmean(powers) if powers else None,
        sm_clock_mhz=statistics.fmean(clocks) if clocks else None,
        joules_per_token=(total_energy / total_tokens) if (energy_known and total_tokens) else None,
        counter_energy_j=sum(counted) if all(e is not None for e in counted) else None,  # type: ignore[misc]
        duration_s=sum(x.duration_s for x in per_level.values()),
        requests=sum(x.requests for x in per_level.values()),
        failed=sum(x.failed for x in per_level.values()),
        output_tokens=total_tokens,
        concurrency=best.concurrency,
        telemetry_source=source,
        token_count_source=worst_source(x.token_count_source for x in per_level.values()),
        prompt_tokens=prompt_tokens,
        by_concurrency=per_level,
        cold_pass=cold,
        # The doctor's doubts about any level, the level the summary reports first; the worst share of any level.
        suspect=doctor.merge_suspects([best.suspect] + [x.suspect for x in per_level.values()]),
        host=_worst_host(x.host for x in per_level.values()),
        task_p50_s=best.task_p50_s, task_p95_s=best.task_p95_s, tasks_done=best.tasks_done,
        tasks_unfinished=best.tasks_unfinished,  # the agent task times of the level the trial reports
        # The generators of the level the trial reports, whose tok/s is the trial's: a floor when they were bound.
        client_lag_p99_ms=best.client_lag_p99_ms, client_lag_max_ms=best.client_lag_max_ms,
        client_busy_share=best.client_busy_share, client_bound=best.client_bound,
        hw_slowdown_share=_worst(x.hw_slowdown_share for x in per_level.values()),
        sw_thermal_share=_worst(x.sw_thermal_share for x in per_level.values()),
    )
    if workload.sessions or best.reuse_source != "none":  # the reuse of the level the summary reports, like its speed
        summary = summary.model_copy(update={f: getattr(best, f) for f in _REUSE_FIELDS})
    if hooks.tier_report:
        summary = summary.model_copy(update={f: getattr(best, f) for f in _TIER_FIELDS})
    if idle is not None:
        summary.idle_power_w = idle.idle_power_w
        summary.idle_power_sampled_w = idle.idle_power_sampled_w
        summary.hold_below_idle = idle.below_idle
        summary.hold_joules = idle.hold_joules
        summary.hold_s = idle.hold_s
        summary.hold_truncated = idle.truncated
        summary.hold_after_concurrency = idle_after
        summary.energy_source = idle.energy_source
        summary.idle_tail_s = idle.tail_s
    return summary


def _worst_host(levels: Iterable[Optional[HostPressure]]) -> Optional[HostPressure]:
    """Each field's worst over the levels that read it: a trial's host as its suspects describe it."""
    read = [h for h in levels if h is not None]
    if not read:
        return None
    fields = {k: max(v) for k in HostPressure.model_fields
              if (v := [getattr(h, k) for h in read if getattr(h, k) is not None])}
    return HostPressure(**fields)


def _worst(values: Iterable[Optional[float]]) -> Optional[float]:
    read = [v for v in values if v is not None]
    return max(read) if read else None


def _open_loop(base_url: str, hooks: LlmtraceHooks, workload: Workload, rate: float, seed: int, pid: Optional[int],
               timeout: float, counter: TokenCounter, prompt_tokens: int) -> TrialMetrics:
    """One open-loop run at `rate` requests per second (see run_trial)."""
    times, window = arrival_schedule(rate, OPEN_LOOP_REQUESTS, seed, OPEN_LOOP_MAX_S, OPEN_LOOP_MIN_S)
    lw = replace(workload, prompts=_open_loop_prompts(workload, len(times), counter), n_prompts=len(times))
    host_before = doctor.read_host()
    with Telemetry(hooks, pid=pid) as tel:
        (outcomes, wall, peak), lags, busy = asyncio.run(_watched(_drive_open(base_url, hooks, lw, times, window,
                                                                               timeout, counter)))
        host, why = doctor.host_pressure(host_before, doctor.read_host())
    m = _metrics_from(outcomes, wall, max(1, peak))
    s = tel.summary
    energy = s.counter_energy_j if s.counter_energy_j is not None else s.energy_j
    served = m.requests - m.failed
    m.open_loop, m.arrival_rate_rps = True, rate
    m.telemetry_source, m.prompt_tokens = s.source, prompt_tokens
    m.peak_mem_mb, m.gpu_util_pct, m.power_w, m.sm_clock_mhz = s.peak_mem_mb, s.gpu_util_pct, s.power_w, s.sm_clock_mhz
    m.counter_energy_j = s.counter_energy_j
    m.hw_slowdown_share, m.sw_thermal_share = s.hw_slowdown_share, s.sw_thermal_share
    m.host = HostPressure(**host) if host else None
    m.suspect = [f"at {rate:g} requests a second, {x}" for x in ([s.slowdown] if s.slowdown else []) + why]
    m.client_lag_p99_ms, m.client_lag_max_ms = doctor.lag_stats(lags)
    m.client_busy_share = round(busy, 3)
    m.client_bound = doctor.client_bound(m.client_busy_share)
    if energy is not None and served > 0:
        m.joules_per_request = energy / served
        m.joules_per_token = energy / m.output_tokens if m.output_tokens else None
        m.energy_source = "nvml_counter" if s.counter_energy_j is not None else "trapezoid"
    return m


def _open_loop_prompts(workload: Workload, n: int, counter: TokenCounter) -> List[str]:
    """n prompts, each sent once where the workload has that many: further levels' prompts are drawn in turn
    (_level_workload), since a repeated prompt would be served partly from the prefix cache."""
    out: List[str] = []
    for k in range(16):
        level = workload if k == 0 else _level_workload(workload, k, counter)
        out += [p for p in level.prompts if p not in out]
        if len(out) >= n:
            return out[:n]
    if not out:
        return []
    logger.warning("the workload has %d distinct prompts for %d open-loop arrivals; some are sent twice", len(out), n)
    return [out[i % len(out)] for i in range(n)]


def _stops(enough: Optional[Callable[[TrialMetrics], bool]], m: TrialMetrics) -> bool:
    """Whether the early-stop rule ends the trial at this level (see run_trial's `enough`)."""
    return enough is not None and m.ok and enough(m)
