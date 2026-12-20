"""--overload: plan for a KV cache smaller than the load, and record how full it got.

vLLM and SGLang size one KV pool at start-up and make a request wait when it is full (and restart one already running
when they must), so a load the pool cannot hold at once is served, only slower. The planner asks for room for a quarter
of every slot's context (PAGED_KV_FRACTION) and drops what has less, which is right for a server that should not queue
and wrong for a bulk job that overloads its cache on purpose. `--overload N` plans for 1/N of that room, never less than
one request of the full context: with less, vLLM does not start (v1/core/kv_cache_planning.py) and the longest request
could never run. With a drafter it is never less than two: both engines give the drafter's layers a cache of their own
beside the model's, which the plan does not count, and at the usual room for four requests it never showed.

Planning for less admits more configurations; it does not change the load. Every configuration is measured at the same
users, so one whose cache copes better wins on the same work.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import httpx

from rigtune.speculative import LOOKUP

logger = logging.getLogger(__name__)

# Engines that take requests beyond what their pool holds. llama.cpp gives each slot its context up front, and vLLM on
# a CPU is launched with a pool of the planned size (backends/vllm_cpu.py), so neither has room to plan away.
PAGED = ("vllm", "sglang")
POLL_S = 0.5  # between two readings while a level runs
GRACE_S = 2.0  # what a layout's level waits at most for its engines' first readings, and then for their last


def allow_overload(reg: Dict[str, Any], overload: Optional[float]) -> None:
    """Have the engines in `reg` that can be overloaded plan for 1/`overload` of the cache they otherwise need.

    Set on the backend, because every stage asks it for its memory model: the grid, the variants, the layouts."""
    if not overload or overload <= 1:
        return
    for name in PAGED:
        if name in reg:
            _plan_for_less(reg[name], overload)


def _plan_for_less(backend: Any, overload: float) -> None:
    full = backend.memory_model

    def memory_model(hw):
        mm = full(hw)
        tokens = mm.kv_tokens_fn

        def kv_tokens(cfg) -> int:
            need = tokens(cfg)
            drafts = cfg.spec_decode and cfg.spec_decode.partition(":")[0] not in LOOKUP
            return max(min(need, cfg.ctx * (2 if drafts else 1)), int(need / overload))

        mm.kv_tokens_fn = kv_tokens
        return mm

    backend.memory_model = memory_model


# One reading: each figure the engine reported, under its name in TrialMetrics.cache_pressure, for each engine or
# data-parallel rank of the server by its label. A figure not reported in full is absent, so a failed reading is empty.
Figures = Dict[str, Dict[str, float]]
_VLLM = {"vllm:kv_cache_usage_perc": "cache_peak", "vllm:gpu_cache_usage_perc": "cache_peak",  # the older name
         "vllm:num_requests_waiting": "waiting_peak", "vllm:num_preemptions_total": "preempted"}
_SAMPLE = re.compile(r"(vllm:\w+)(\{.*\})?\s+(\S+)")
_SGLANG = {"token_usage": "cache_peak", "num_waiting_reqs": "waiting_peak"}


class Reading(NamedTuple):
    sent: float  # time.perf_counter, the clock the load generators time their requests by
    answered: float
    figures: Figures


Window = Tuple[float, float]  # from a run's first request sent to its last answered, on the same clock


def _figures(samples: Iterable[Tuple[str, str, Any]]) -> Figures:
    """(figure, label, value) samples as a reading, without a figure any of whose values is not a number."""
    out: Figures = {}
    broken = set()
    for figure, label, value in samples:
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        if math.isfinite(number):
            out.setdefault(figure, {})[label] = number
        else:
            broken.add(figure)
    return {k: v for k, v in out.items() if k not in broken}


def _in_every(figure: str, readings: Sequence[Figures]) -> List[Dict[str, float]]:
    """The figure as each reading has it; nothing when one lacks it, for any of the ranks another has it for."""
    got = [r.get(figure, {}) for r in readings]
    return got if all(g and g.keys() == got[0].keys() for g in got) else []


class CacheWatch:
    """Reads the engine's own account of its KV cache while a level runs: how full it got, how many requests waited at
    once, and how many running ones it pushed out (vLLM only: SGLang counts them where a launch flag is needed).

    vLLM is read at /metrics, SGLang at /v1/loads, which needs no launch flag. SGLang's figure is its KV pool alone: the
    recurrent state of a model like Qwen3.5 has a pool of its own, which can be full while this one is not. Both are samples every POLL_S, so a
    shorter peak can be missed. Any other engine, one too old to have the endpoint, and rigtune's balancer (which would
    pass on one replica's answer as the whole; LayoutWatch reads the engines behind it) give nothing."""

    def __init__(self, base_url: str, metrics_path: Optional[str], headers: Optional[Dict[str, str]] = None):
        self.base = base_url.rstrip("/")
        self.metrics_path = metrics_path
        self.headers = dict(headers or {})
        self._readings: List[Reading] = []  # before the level, every POLL_S while it runs, and after it
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._client: Optional[httpx.Client] = None

    def start(self) -> bool:
        """Return whether the periodic sampler actually started."""
        # Loading the certificates takes longer (over a second on a busy machine) than all of a level's readings.
        self._client = httpx.Client(timeout=5.0, headers=self.headers, verify=self.base.startswith("https:"))
        if not self._balancer():
            self._take()
        if any(r.figures for r in self._readings):
            self._thread = threading.Thread(target=self._poll, name="rigtune-cache-watch", daemon=True)
            self._thread.start()
            return True
        return False

    def stop(self) -> None:
        """End the level's readings (once: a second call does nothing)."""
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join()  # at most one request's timeout
            self._take()  # the count of requests pushed out, up to the level's last
        if self._client is not None:
            self._client.close()

    def summary(self, windows: Sequence[Window]) -> Dict[str, float]:
        """`cache_peak` (0-1), `waiting_peak` and `preempted` over the level's runs of requests.

        The peaks come from the readings taken while requests ran; the engine idles while the load generators start
        and once the last answer is in, and those readings only give the count of preemptions its start and end. Each
        figure is there only when every one of its readings had it: a peak may be in the one that did not, and a count
        that was not there at the start did not start at 0. Nothing when a run went by without a reading, or one
        failed during it."""
        inside = [[r.figures for r in self._readings if start <= r.sent and r.answered <= end]
                  for start, end in windows]
        failed = any(not r.figures and r.sent < end and r.answered > start
                     for r in self._readings for start, end in windows)
        if not inside or not all(inside) or failed:
            return {}
        during = [figures for run in inside for figures in run]
        before = [r.figures for r in self._readings if r.answered <= windows[0][0]][-1:]
        after = [r.figures for r in self._readings if r.sent >= windows[-1][1]][:1]
        out: Dict[str, float] = {}
        if cache := _in_every("cache_peak", during):
            out["cache_peak"] = round(max(max(x.values()) for x in cache), 4)
        if waiting := _in_every("waiting_peak", during):
            out["waiting_peak"] = max(0, *(int(sum(x.values())) for x in waiting))
        counts = _in_every("preempted", before + during + after) if before and after else []
        if counts and all(a[k] <= b[k] for a, b in zip(counts, counts[1:]) for k in a):  # else it restarted
            out["preempted"] = int(sum(counts[-1].values()) - sum(counts[0].values()))
        return out

    def paired(self, windows: Sequence[Window]) -> Dict[str, float]:
        """Count complete single-engine polls with both high KV occupancy and queued work.

        The two peaks in summary() can come from different times. Use its completeness and
        counter-reset checks, then compare unrounded values from the same poll. A missing series,
        an ambiguous rank or a broken counter makes the evidence unknown rather than zero.
        """
        summary = self.summary(windows)
        if "cache_peak" not in summary or "waiting_peak" not in summary:
            return {}
        if "preempted" not in summary and any("preempted" in r.figures for r in self._readings):
            return {}

        samples = high = 0
        peaks = {}
        for r in self._readings:
            if not any(start <= r.sent and r.answered <= end for start, end in windows):
                continue
            # vLLM keys include the metric name before {model_name,engine}. SGLang keys are rank indices.
            series = r.figures
            if any(len(values) != 1 for values in series.values()):
                return {}
            labels = {key.partition("{")[2] if key.startswith("vllm:") else key
                      for values in series.values() for key in values}
            if len(labels) != 1:
                return {}
            cache = next(iter(series["cache_peak"].values()))
            waiting = next(iter(series["waiting_peak"].values()))
            if not 0 <= cache <= 1 or waiting < 0 or int(waiting) != waiting:
                return {}
            # Keep the other gauge at each peak, using the earliest poll on ties.
            if not samples or cache > peaks["peak_cache"]:
                peaks.update(peak_cache=cache, waiting_at_peak_cache=int(waiting))
            if not samples or waiting > peaks["peak_waiting"]:
                peaks.update(peak_waiting=int(waiting), cache_at_peak_waiting=cache)
            samples += 1
            if cache >= 0.9 and waiting > 0:
                high += 1

        result = {"samples": samples, "high_and_waiting": high, **peaks}
        if "preempted" in summary:
            result["preempted"] = int(summary["preempted"])
        return result

    def _balancer(self) -> bool:
        try:
            return self._client.get(self.base + "/rigtune/cluster").status_code == 200
        except httpx.HTTPError:
            return False

    def _poll(self) -> None:
        while not self._stop.wait(POLL_S):
            self._take()

    def _take(self) -> None:
        sent = time.perf_counter()
        figures = self._read()
        self._readings.append(Reading(sent, time.perf_counter(), figures))

    def _read(self) -> Figures:
        """One reading, empty when the engine gave none."""
        try:
            return self._read_vllm() if self.metrics_path else self._read_sglang()
        except Exception as exc:  # whatever an engine answers costs a figure, never a trial
            logger.debug("no cache reading from %s: %s", self.base, exc)
            return {}

    def _read_vllm(self) -> Figures:
        resp = self._client.get(self.base + self.metrics_path)
        if resp.status_code != 200:
            return {}
        lines = (_SAMPLE.match(x) for x in resp.text.splitlines() if x.startswith(tuple(_VLLM)))
        samples = [(m[1], m[2] or "", m[3]) for m in lines if m is not None and m[1] in _VLLM]
        # Some releases expose the old gauge too. Resolve aliases before validating values,
        # and only for identical labels so a second engine can never disappear.
        current = {label for name, label, _ in samples if name == "vllm:kv_cache_usage_perc"}
        return _figures((_VLLM[name], name + label, value) for name, label, value in samples
                        if name != "vllm:gpu_cache_usage_perc" or label not in current)

    def _read_sglang(self) -> Figures:
        resp = self._client.get(self.base + "/v1/loads", params={"include": "core"})
        loads = resp.json()["loads"] if resp.status_code == 200 else []
        return _figures((figure, str(i), x.get(name))
                        for i, x in enumerate(loads) for name, figure in _SGLANG.items())


class LayoutWatch:
    """CacheWatch over every engine of a multi-GPU layout trial, each read itself and not through the balancer: the
    fullest cache of any of them, and their waiting and preempted requests summed (the sum of each engine's own longest
    queue, which need not have been at one moment).

    A figure any engine is missing (CacheWatch.summary) is left out: half the engines, or an idle moment of a busy one,
    would look like room to spare. Read for every layout trial, so it may not cost one anything: each engine has a
    thread of its own, and one that fails or hangs holds a level up for GRACE_S at most, outside its measured time."""

    def __init__(self, urls: Sequence[str], metrics_path: Optional[str], headers: Optional[Dict[str, str]] = None):
        self._watches = [CacheWatch(url, metrics_path, headers) for url in urls]
        self._ready = [threading.Event() for _ in self._watches]
        self._done = [threading.Event() for _ in self._watches]
        self._over = threading.Event()
        self._in_time = False

    def start(self) -> None:
        for i in range(len(self._watches)):
            threading.Thread(target=self._follow, args=(i,), name="rigtune-layout-watch", daemon=True).start()
        self._in_time = _all_set(self._ready)
        if not self._in_time:
            self._over.set()  # too late to count from before the level: it stays unknown, so stop asking

    def stop(self) -> None:
        self._over.set()
        if self._in_time:
            _all_set(self._done)

    def summary(self, windows: Sequence[Window]) -> Dict[str, float]:
        """As CacheWatch.summary, for the engines together."""
        if not self._in_time or not all(d.is_set() for d in self._done):
            return {}
        read = [w.summary(windows) for w in self._watches]
        return {key: (max if key == "cache_peak" else sum)(r[key] for r in read)
                for key in ("cache_peak", "waiting_peak", "preempted") if all(key in r for r in read)}

    def _follow(self, i: int) -> None:
        watch = self._watches[i]
        try:
            watch.start()
            self._ready[i].set()
            self._over.wait()
            watch.stop()
        except Exception as exc:
            logger.debug("no cache readings from %s: %s", watch.base, exc)
        finally:
            self._ready[i].set()
            self._done[i].set()


def _all_set(events: Sequence[threading.Event]) -> bool:
    """Whether every event is set within GRACE_S, counted once for all of them."""
    until = time.monotonic() + GRACE_S
    return all([e.wait(max(0.0, until - time.monotonic())) for e in events])


NOTE = "overload: "  # how a profile's note on its cache starts


def polling_note(levels: Iterable[Dict[str, Any]]) -> Optional[str]:
    """Only describe observed starts. Older ledgers and untimed levels carry no marker."""
    states = {level["cache_polling"] for level in levels if "cache_polling" in level}
    if not states:
        return None
    if True not in states:
        return "doctor: cache polling was unavailable during timed levels"
    if False in states:
        return "doctor: cache polling was on for some timed levels and unavailable for others"
    return "doctor: cache polling was on during timed levels"


def pressure_note(metrics: Any) -> Optional[str]:
    """What the served pick's levels did to its KV cache, in words; None when no level was read."""
    parts = []
    for users, m in sorted(metrics.by_concurrency.items(), key=lambda kv: int(kv[0])):
        p = m.cache_pressure
        if not p:
            continue
        said = [f"the KV cache reached {p['cache_peak']:.0%}"] if "cache_peak" in p else []
        if "waiting_peak" in p:
            said.append(f"up to {int(p['waiting_peak'])} requests waited")
        if "preempted" in p:
            of = "" if "waiting_peak" in p else " requests"
            said.append(f"{int(p['preempted'])}{of} were pushed out and restarted")
        parts.append(f"at {users} users " + ", ".join(said))
    return NOTE + "; ".join(parts) if parts else None
