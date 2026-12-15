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
import threading
from typing import Any, Dict, Optional

import httpx

from rigtune.speculative import LOOKUP

logger = logging.getLogger(__name__)

# Engines that take requests beyond what their pool holds. llama.cpp gives each slot its context up front, and vLLM on
# a CPU is launched with a pool of the planned size (backends/vllm_cpu.py), so neither has room to plan away.
PAGED = ("vllm", "sglang")
POLL_S = 0.5  # between two readings while a level runs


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


class CacheWatch:
    """Reads the engine's own account of its KV cache while a level runs: how full it got, how many requests waited at
    once, and how many running ones it pushed out (vLLM only: SGLang counts them where a launch flag is needed).

    vLLM is read at /metrics, SGLang at /v1/loads, which needs no launch flag. SGLang's figure is its KV pool alone: the
    recurrent state of a model like Qwen3.5 has a pool of its own, which can be full while this one is not. Both are samples every POLL_S, so a
    shorter peak can be missed. Any other engine, one too old to have the endpoint, and rigtune's balancer (which would
    pass on one replica's answer as the whole) give nothing."""

    def __init__(self, base_url: str, metrics_path: Optional[str], headers: Optional[Dict[str, str]] = None):
        self.base = base_url.rstrip("/")
        self.metrics_path = metrics_path
        self.headers = dict(headers or {})
        self.cache: Optional[float] = None
        self.waiting: Optional[int] = None
        self._preempted: list = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._client: Optional[httpx.Client] = None

    def start(self) -> None:
        self._client = httpx.Client(timeout=5.0, headers=self.headers)
        if not self._balancer() and self._read():
            self._thread = threading.Thread(target=self._poll, name="rigtune-cache-watch", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """End the level's readings (once: a second call does nothing)."""
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join()  # at most one request's timeout
            self._read()  # the count of requests pushed out, up to the level's last
        if self._client is not None:
            self._client.close()

    def summary(self) -> Dict[str, float]:
        """`cache_peak` (0-1), `waiting_peak` and `preempted`, each only when the engine reported it."""
        out: Dict[str, float] = {}
        if self.cache is not None:
            out["cache_peak"] = round(self.cache, 4)
        if self.waiting is not None:
            out["waiting_peak"] = self.waiting
        if len(self._preempted) > 1 and self._preempted[-1] >= self._preempted[0]:
            out["preempted"] = int(self._preempted[-1] - self._preempted[0])
        return out

    def _balancer(self) -> bool:
        try:
            return self._client.get(self.base + "/rigtune/cluster").status_code == 200
        except httpx.HTTPError:
            return False

    def _poll(self) -> None:
        while not self._stop.wait(POLL_S):
            self._read()

    def _read(self) -> bool:
        """One reading; False when the engine gave none."""
        try:
            got = self._read_vllm() if self.metrics_path else self._read_sglang()
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
            logger.debug("no cache reading from %s: %s", self.base, exc)
            return False
        return got

    def _seen(self, cache: Optional[float], waiting: int) -> None:
        if cache is not None:
            self.cache = max(self.cache or 0.0, cache)
        self.waiting = max(self.waiting or 0, waiting)

    def _read_vllm(self) -> bool:
        from rigtune.serve.affinity import read_engine_metrics

        resp = self._client.get(self.base + self.metrics_path)
        reading = read_engine_metrics(resp.text) if resp.status_code == 200 else None
        if reading is None:
            return False
        self._seen(reading.kv_usage, reading.waiting)
        counts = [float(line.rpartition(" ")[2]) for line in resp.text.splitlines()
                  if line.startswith(("vllm:num_preemptions_total{", "vllm:num_preemptions_total "))]
        if counts:
            self._preempted.append(sum(counts))
        return True

    def _read_sglang(self) -> bool:
        resp = self._client.get(self.base + "/v1/loads", params={"include": "core"})
        loads = resp.json()["loads"] if resp.status_code == 200 else []
        if not loads:
            return False
        self._seen(max(float(x["token_usage"]) for x in loads), sum(int(x["num_waiting_reqs"]) for x in loads))
        return True


NOTE = "overload: "  # how a profile's note on its cache starts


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
            said.append(f"{int(p['preempted'])} were pushed out and restarted")
        parts.append(f"at {users} users " + ", ".join(said))
    return NOTE + "; ".join(parts) if parts else None
