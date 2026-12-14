"""Switch four GPUs between two layouts of one model under load, by sleeping one layout and waking the other, and
time every step: a benchmark of what a layout switcher would do, not the switcher.

  python benchmarks/switch_check.py --model Qwen/Qwen3-8B --gpus 0,1,2,3 --cycles 5 --out switch.json

The heavy layout is two engines of tensor-parallel 2 (the first and second half of --gpus), the light one engine
of tensor-parallel 4 over all of them. Every engine runs `vllm serve` with --enable-sleep-mode, and with
--enable-prompt-tokens-details so that a woken engine's cached prompt tokens can be read.
  1. The heavy layout starts and answers a canary prompt once per engine (its reference answer), then sleeps.
  2. The light layout starts beside the sleepers' leftover at the --gpu-memory-utilization the memory they left
     allows, and vLLM sizes its KV cache from its own profile of the model (weights, CUDA graphs, activations), so
     the sizing holds for any model; --size-by kv-bytes gives the KV cache in bytes instead, less an estimate of
     the engine's other needs (--light-overhead-gb), which held for a 0.6B model and ran a 9B out of memory. Then
     it answers the canary.
  3. Light load for --load-seconds, then the switch, each step timed:
       stop   the load stops sending;
       drain  the engines say they are idle: vllm:num_requests_running + vllm:num_requests_waiting from /metrics
              are 0 on two polls --drain-poll-s apart (the engine's count, not the client's);
       reset  POST /reset_prefix_cache on each engine going to sleep, which must succeed;
       sleep  POST /sleep?level=1 on each of them;
       wake   POST /wake_up on each engine of the other layout;
       canary the canary prompt, twice to each woken engine at temperature 0: the first answer must have no cached
              prompt tokens (prompt_tokens_details.cached_tokens 0 or absent) and both must match the reference.
     The gap is the sum of the steps to the first canary answer; memory reads are outside the steps' times.
  4. Heavy load, then the switch back the same way; 5. --cycles times in all.
Records each step's time and the gap, every GPU's memory after each step (CUDA_DEVICE_ORDER=PCI_BUS_ID, so CUDA's
numbering is nvidia-smi's), the engines' peak pinned host memory (VmPin, else their resident memory), the first
tokens' delay just after each switch against the phase's steady state, and whether the sleepers' leftover grows
from cycle to cycle. Verdict "switch ok" when every switch passed its canary within --max-gap seconds, else
"switch failed" and the reason. Exit code 0 for "switch ok", 1 otherwise, 2 for bad arguments.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import re
import shlex
import signal
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


def _sibling(name: str):
    """benchmarks/<name>.py, loaded by path: benchmarks is not a package, and this runs as a script."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


swc = _sibling("sleep_wake_check")
Failed = swc.Failed
MIB = swc.MIB
CANARY = swc.CANARY  # a few hundred tokens: a stale prefix cache would span several KV blocks of it
TOPICS = ("tides", "bridges", "bees", "glaciers", "printing presses", "lighthouses", "volcanoes", "railways",
          "coral reefs", "windmills", "comets", "libraries")

# (engine URLs, stop event, begun event) -> one record per request: {"engine", "start_s", "ok", "ttft_s", "error"}.
# It sets `begun` once it is sending, and stops sending once `stop` is set.
Load = Callable[[Sequence[str], threading.Event, threading.Event], List[Dict[str, Any]]]
# process ids -> {"source": "vmpin" | "rss", "bytes": int}
HostReader = Callable[[Sequence[int]], Dict[str, Any]]


def engine_counts(metrics: str) -> Optional[Tuple[float, float]]:
    """(running, waiting) requests from an engine's Prometheus text, every series summed; None when it reports either
    count not at all."""
    totals: Dict[str, Optional[float]] = {"vllm:num_requests_running": None, "vllm:num_requests_waiting": None}
    for line in metrics.splitlines():
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[{\s]", line, maxsplit=1)[0]
        if name in totals:
            try:
                totals[name] = (totals[name] or 0.0) + float(line.rsplit(None, 1)[-1])
            except ValueError:
                continue
    running, waiting = totals["vllm:num_requests_running"], totals["vllm:num_requests_waiting"]
    if running is None or waiting is None:
        return None
    return running, waiting


def engine_queue(metrics: str) -> Optional[int]:
    """Requests an engine holds, running or waiting; None when it reports either count not at all."""
    counts = engine_counts(metrics)
    return None if counts is None else int(sum(counts))


def host_memory(pids: Sequence[int]) -> Dict[str, Any]:
    """The engines' process trees' pinned host memory (VmPin), else their resident memory: where a sleeping engine
    keeps its weights. CUDA's pinned allocations do not always show in VmPin; then resident memory stands in."""
    import psutil

    procs = []
    for pid in pids:
        try:
            root = psutil.Process(pid)
            procs += [root] + root.children(recursive=True)
        except psutil.Error:
            continue
    pinned = rss = 0
    for p in procs:
        try:
            rss += p.memory_info().rss
        except psutil.Error:
            continue
        try:
            with open(f"/proc/{p.pid}/status", encoding="ascii", errors="replace") as fh:
                pinned += sum(int(line.split()[1]) * 1024 for line in fh if line.startswith("VmPin:"))
        except (OSError, ValueError, IndexError):
            pass
    return {"source": "vmpin", "bytes": pinned} if pinned > 0 else {"source": "rss", "bytes": rss}


# What counts as a generated token in a streamed choice, for the time to first token: rigtune's own rule
# (calibrate/measure.py OUTPUT_FIELDS), restated so this script needs only vLLM's Python, not rigtune.
OUTPUT_FIELDS = ("content", "reasoning", "reasoning_content", "tool_calls")


def generated(payload: str) -> bool:
    """Whether one SSE data payload carries generated output."""
    if payload.strip() == "[DONE]":
        return False
    try:
        obj = json.loads(payload)
    except ValueError:
        return False
    for choice in (obj.get("choices") or []) if isinstance(obj, dict) else []:
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if choice.get("text") or (isinstance(delta, dict) and any(delta.get(k) for k in OUTPUT_FIELDS)):
            return True
    return False


async def stream_once(client, url: str, body: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    """One streamed request, read to its end: whether it answered, and its time to first generated token."""
    t0 = time.perf_counter()
    first = None
    try:
        async with client.stream("POST", url, json=body, timeout=timeout_s) as resp:
            if resp.status_code != 200:
                text = (await resp.aread()).decode(errors="replace")[:200]
                return {"ok": False, "ttft_s": None, "error": f"HTTP {resp.status_code}: {text}"}
            async for line in resp.aiter_lines():
                if first is None and line.startswith("data:") and generated(line[5:]):
                    first = time.perf_counter()
    except Exception as exc:  # reset, timed out: a failed request, not a failed check
        return {"ok": False, "ttft_s": None, "error": f"{type(exc).__name__}: {exc}"[:200]}
    if first is None:
        return {"ok": False, "ttft_s": None, "error": "no token streamed"}
    return {"ok": True, "ttft_s": round(first - t0, 4), "error": None}


def http_load(model: str, users: int, max_tokens: int, timeout_s: float = 120.0) -> Load:
    """Closed-loop users, dealt to the engines in turn, each sending one short streamed chat request after another
    until the stop event is set; the request in flight then finishes. Needs only httpx, which vLLM's Python has."""
    # Imported here, in the caller's thread: imported in the load's own, it took a phase's first seconds.
    import httpx

    def run(urls: Sequence[str], stop: threading.Event, begun: threading.Event) -> List[Dict[str, Any]]:
        async def main() -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            # The engines are local and plain HTTP: no certificates to load, no proxy to look up (each took seconds).
            limits = httpx.Limits(max_connections=users, max_keepalive_connections=users)
            async with httpx.AsyncClient(limits=limits, verify=False, trust_env=False) as client:
                t0 = time.monotonic()
                begun.set()
                async def user(k: int) -> None:
                    url = urls[k % len(urls)].rstrip("/") + "/v1/chat/completions"
                    n = 0
                    while not stop.is_set():
                        topic = TOPICS[(k + n) % len(TOPICS)]
                        body = {"model": model, "max_tokens": max_tokens, "temperature": 0.7, "stream": True,
                                "stream_options": {"include_usage": True},
                                "messages": [{"role": "user", "content": f"Write a short paragraph about {topic}. "
                                                                         f"(user {k}, request {n})"}]}
                        start = time.monotonic() - t0
                        o = await stream_once(client, url, body, timeout_s)
                        out.append({"engine": k % len(urls), "start_s": round(start, 3), **o})
                        n += 1

                await asyncio.gather(*(user(k) for k in range(users)))
            return out

        return asyncio.run(main())

    return run


class Engine:
    def __init__(self, name: str, layout: str, gpus: Sequence[int], port: int):
        self.name, self.layout, self.gpus, self.port = name, layout, list(gpus), port
        self.proc: Optional[Any] = None
        self.reference: Optional[str] = None  # its answer to the canary before it first slept

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def tp(self) -> int:
        return len(self.gpus)


class LoadRun:
    """A load phase in a thread of its own, so the switch can stop it and time the engines' drain itself."""

    def __init__(self, load: Load, urls: Sequence[str]):
        self.stop, self.begun = threading.Event(), threading.Event()
        self.records: List[Dict[str, Any]] = []
        self.error: Optional[str] = None

        def go() -> None:
            try:
                self.records = load(urls, self.stop, self.begun)
            except Exception as exc:  # reported with the phase; the switch goes on
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                self.begun.set()

        self.thread = threading.Thread(target=go, daemon=True)
        self.thread.start()


def phase_summary(records: List[Dict[str, Any]], users: int, window_s: float) -> Dict[str, Any]:
    """The first request of each user against the rest: the delay a switch puts on the first tokens."""
    ok = sorted((r for r in records if r["ok"]), key=lambda r: r["start_s"])
    first = [r["ttft_s"] for r in ok[:users]]
    steady = [r["ttft_s"] for r in ok if r["start_s"] >= window_s]

    def p50(v):
        return round(statistics.median(v), 4) if v else None

    return {"requests": len(records), "failed": len(records) - len(ok),
            "first_ttft_max_s": max(first) if first else None, "first_ttft_p50_s": p50(first),
            "steady_ttft_p50_s": p50(steady), "steady_requests": len(steady),
            "errors": list(dict.fromkeys(r["error"] for r in records if r.get("error")))[:3]}


class SwitchCheck:
    def __init__(self, model: str, gpus: Sequence[int], out_dir: Path, port: int = 8400, cycles: int = 5,
                 load_seconds: float = 60.0, light_users: int = 8, heavy_users: int = 64, max_tokens: int = 128,
                 margin_mib: float = 2048.0, light_overhead_mib: float = 8192.0, max_util: float = 0.90,
                 heavy_util: float = 0.85,
                 min_util: float = 0.75, size_by: str = "util", max_gap_s: float = 15.0,
                 start_timeout_s: float = 900.0, request_timeout_s: float = 120.0, drain_timeout_s: float = 120.0,
                 drain_poll_s: float = 1.0, settle_s: float = 2.0, poll_s: float = 1.0, spike_window_s: float = 10.0,
                 creep_tolerance_mib: float = 256.0, extra_args: Sequence[str] = (),
                 launcher: Callable = swc.launch, http: Callable = swc.http_json, memory: Optional[Callable] = None,
                 host: HostReader = host_memory, load: Optional[Callable[[int], Load]] = None,
                 sleep: Callable[[float], None] = time.sleep, base_env: Optional[Dict[str, str]] = None):
        self.model, self.gpus, self.out_dir, self.cycles = model, list(gpus), out_dir, cycles
        self.load_seconds, self.max_tokens = load_seconds, max_tokens
        self.users = {"light": light_users, "heavy": heavy_users}
        self.margin_mib, self.light_overhead_mib, self.heavy_util = margin_mib, light_overhead_mib, heavy_util
        self.max_util, self.min_util, self.size_by, self.max_gap_s = max_util, min_util, size_by, max_gap_s
        self.start_timeout_s, self.request_timeout_s = start_timeout_s, request_timeout_s
        self.drain_timeout_s, self.drain_poll_s = drain_timeout_s, drain_poll_s
        self.settle_s, self.poll_s, self.spike_window_s = settle_s, poll_s, spike_window_s
        self.creep_tolerance_mib, self.extra_args = creep_tolerance_mib, list(extra_args)
        self.launcher, self.http, self.host, self.sleep = launcher, http, host, sleep
        self.memory = memory or swc.default_memory_reader()
        self.load_for = load or (lambda users: http_load(model, users, max_tokens, request_timeout_s))
        self.base_env = base_env
        half = len(self.gpus) // 2
        self.layouts = {
            "heavy": [Engine("heavy-a", "heavy", self.gpus[:half], port), Engine("heavy-b", "heavy", self.gpus[half:],
                                                                                 port + 1)],
            "light": [Engine("light", "light", self.gpus, port + 2)]}
        self.host_peak: Dict[str, Any] = {"source": None, "bytes": 0}
        self.res: Dict[str, Any] = {"switches": [], "phases": [], "verdict": "switch failed", "reason": "not started"}

    # -- readings -------------------------------------------------------------------------------------------------

    def read(self) -> Dict[str, float]:
        return {str(g): round(used, 1) for g, (used, _) in self.memory(self.gpus).items()}

    def note_host(self) -> None:
        pids = [e.proc.pid for es in self.layouts.values() for e in es if e.proc is not None]
        try:
            got = self.host(pids)
        except Exception:  # a reading lost is not a switch lost
            return
        if got.get("bytes", 0) >= self.host_peak["bytes"]:
            self.host_peak = {"source": got.get("source"), "bytes": int(got.get("bytes", 0))}

    # -- engine calls ---------------------------------------------------------------------------------------------

    def cmd(self, e: Engine, util: Optional[float] = None, kv_bytes: Optional[int] = None) -> List[str]:
        cmd = ["vllm", "serve", self.model, "--tensor-parallel-size", str(e.tp), "--enable-sleep-mode",
               "--enable-prompt-tokens-details", "--host", "127.0.0.1", "--port", str(e.port)]
        if util is not None:  # what vLLM checks is free at start-up, whatever sizes the KV cache
            cmd += ["--gpu-memory-utilization", f"{util:.2f}"]
        if kv_bytes is not None:
            cmd += ["--kv-cache-memory-bytes", str(kv_bytes)]
        return cmd + self.extra_args

    def start(self, engines: Sequence[Engine], util: Optional[float] = None,
              kv_bytes: Optional[int] = None) -> Dict[str, float]:
        """Launch them all, then wait for each to be ready: the heavy layout's two start side by side."""
        t0 = time.monotonic()
        for e in engines:
            e.proc = self.launcher(self.cmd(e, util, kv_bytes), swc.engine_env(e.gpus, self.base_env),
                                   self.out_dir / f"switch-{e.name}.log")
        ready: Dict[str, float] = {}
        while len(ready) < len(engines):
            for e in engines:
                if e.name in ready:
                    continue
                code = e.proc.poll()
                if code is not None:
                    raise Failed(swc.exited(e.name, code, self.out_dir / f"switch-{e.name}.log"))
                if self.http("GET", e.url + "/health", None, 5.0)[0] == 200:
                    ready[e.name] = round(time.monotonic() - t0, 2)
            if len(ready) < len(engines):
                if time.monotonic() - t0 > self.start_timeout_s:
                    raise Failed(f"not ready after {self.start_timeout_s:g} s: "
                                 f"{[e.name for e in engines if e.name not in ready]}")
                self.sleep(self.poll_s)
        return ready

    def canary(self, e: Engine) -> Dict[str, Any]:
        body = {"model": self.model, "messages": [{"role": "user", "content": CANARY}], "max_tokens": 48,
                "temperature": 0.0, "seed": 0}
        status, data = self.http("POST", e.url + "/v1/chat/completions", body, self.request_timeout_s)
        if status != 200 or not isinstance(data, dict):
            raise Failed(f"{e.name} did not answer the canary: HTTP {status} {str(data)[:200]}")
        details = (data.get("usage") or {}).get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        return {"text": swc.answer_text(data), "cached_tokens": cached if isinstance(cached, int) else None}

    def post_all(self, engines: Sequence[Engine], path: str, what: str) -> Dict[str, Any]:
        """The same call to every engine at once; each one's time and the wall time. Any but a 2xx fails."""
        def one(e: Engine) -> Tuple[int, Any, float]:
            t0 = time.monotonic()
            status, data = self.http("POST", e.url + path, None, self.request_timeout_s)
            return status, data, round(time.monotonic() - t0, 3)

        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=len(engines)) as pool:
            got = dict(zip([e.name for e in engines], pool.map(one, engines)))
        wall = round(time.monotonic() - t0, 3)
        bad = {n: f"HTTP {s} {str(d)[:120]}" for n, (s, d, _) in got.items() if not 200 <= s < 300}
        if bad:
            raise Failed(f"{what} failed: {bad}")
        return {"wall_s": wall, "each_s": {n: t for n, (_, _, t) in got.items()}}

    def sleeping(self, e: Engine) -> Optional[bool]:
        status, data = self.http("GET", e.url + "/is_sleeping", None, 30.0)
        ok = status == 200 and isinstance(data, dict) and isinstance(data.get("is_sleeping"), bool)
        return data["is_sleeping"] if ok else None

    def wake(self, engines: Sequence[Engine]) -> Dict[str, Any]:
        try:
            got = self.post_all(engines, "/wake_up", "POST /wake_up")
            got["form"] = "plain"
        except Failed:  # weights first, so the KV cache is not placed in their way
            w = self.post_all(engines, "/wake_up?tags=weights", "POST /wake_up?tags=weights")
            k = self.post_all(engines, "/wake_up?tags=kv_cache", "POST /wake_up?tags=kv_cache")
            got = {"wall_s": round(w["wall_s"] + k["wall_s"], 3), "each_s": w["each_s"], "form": "tags"}
        awake = [e.name for e in engines if self.sleeping(e) is not False]
        if awake:
            raise Failed(f"woken, but /is_sleeping does not say false for {awake}")
        return got

    def put_to_sleep(self, engines: Sequence[Engine]) -> Dict[str, Any]:
        got = self.post_all(engines, "/sleep?level=1", "POST /sleep?level=1")
        bad = [e.name for e in engines if self.sleeping(e) is not True]
        if bad:
            raise Failed(f"slept, but /is_sleeping does not say true for {bad}")
        return got

    def drain(self, engines: Sequence[Engine]) -> Dict[str, Any]:
        """Until every engine says it holds no request, on two polls in a row. Every poll's raw counts are kept:
        {"polls": n, "seen": [{"t_s": ..., engine: [running, waiting]}, ...]}."""
        t0 = time.monotonic()
        quiet = polls = 0
        seen: List[Dict[str, Any]] = []
        while True:
            counts: Dict[str, Optional[int]] = {}
            raw: Dict[str, Any] = {"t_s": round(time.monotonic() - t0, 3)}
            for e in engines:
                status, text = self.http("GET", e.url + "/metrics", None, 10.0)
                pair = engine_counts(text) if status == 200 and isinstance(text, str) else None
                raw[e.name] = list(pair) if pair is not None else None
                counts[e.name] = None if pair is None else int(sum(pair))
            seen.append(raw)
            polls += 1
            if any(v is None for v in counts.values()):
                raise Failed(f"cannot judge the drain: no request counts in /metrics from "
                             f"{[n for n, v in counts.items() if v is None]}")
            quiet = quiet + 1 if not any(counts.values()) else 0
            if quiet >= 2:
                return {"polls": polls, "seen": seen}
            if time.monotonic() - t0 > self.drain_timeout_s:
                raise Failed(f"the engines did not drain within {self.drain_timeout_s:g} s: {counts}")
            self.sleep(self.drain_poll_s)

    # -- the run --------------------------------------------------------------------------------------------------

    def setup(self, res: Dict[str, Any]) -> None:
        heavy, light = self.layouts["heavy"], self.layouts["light"]
        mem = res["memory_mib"]
        mem["total"] = {str(g): t for g, (_, t) in self.memory(self.gpus).items()}
        mem["baseline"] = self.read()
        # Below vLLM's 0.90: the heavy engines wake beside the light layout's leftover on every switch, and at 0.90
        # their awake peak was about 73.5 GiB of an A100's 80.
        res["start_s"] = self.start(heavy, self.heavy_util)
        mem["heavy_awake"] = self.read()
        for e in heavy:
            e.reference = self.canary(e)["text"]
        self.post_all(heavy, "/reset_prefix_cache", "POST /reset_prefix_cache")
        self.put_to_sleep(heavy)
        if self.settle_s:
            self.sleep(self.settle_s)
        mem["heavy_asleep"] = self.read()
        self.note_host()

        total, asleep = mem["total"], mem["heavy_asleep"]
        room = min((total[g] - asleep[g] - self.margin_mib) / total[g] for g in total)
        util = min(self.max_util, math.floor(room * 100) / 100)
        kv_mib = min(total.values()) * util - self.light_overhead_mib
        sizing = res["light_sizing"] = {"util": util, "size_by": self.size_by, "overhead_mib": self.light_overhead_mib}
        if util < self.min_util or (self.size_by == "kv-bytes" and kv_mib <= 0):
            raise Failed(f"the sleeping heavy layout left too little room: the light one could have "
                         f"--gpu-memory-utilization {util:.2f} ({max(kv_mib, 0):.0f} MiB of KV cache), below "
                         f"{self.min_util:.2f}")
        kv_bytes = int(kv_mib * MIB) if self.size_by == "kv-bytes" else None
        sizing["kv_cache_memory_bytes"] = kv_bytes
        try:
            res["start_s"].update(self.start(light, util, kv_bytes))
        except Failed as exc:  # vLLM may refuse the two flags together: the reason names them, and what vLLM said
            flags = f"--gpu-memory-utilization {util:.2f}" + (
                f" --kv-cache-memory-bytes {kv_bytes}" if kv_bytes is not None else "")
            raise Failed(f"the light layout did not start with {flags}: {exc}") from None
        mem["light_awake"] = self.read()
        light[0].reference = self.canary(light[0])["text"]
        res["canary"] = {"prompt": CANARY, "reference": {e.name: e.reference for es in self.layouts.values()
                                                         for e in es}}
        self.note_host()

    def switch(self, res: Dict[str, Any], cycle: int, src: str, dst: str, load: LoadRun) -> Dict[str, Any]:
        rec: Dict[str, Any] = {"cycle": cycle, "from": src, "to": dst, "steps_s": {}, "memory_mib": {}, "ok": False,
                               "reason": "", "failed_step": None}
        res["switches"].append(rec)
        steps, mem = rec["steps_s"], rec["memory_mib"]
        olds, news = self.layouts[src], self.layouts[dst]

        def timed(name: str, fn: Callable[[], Any]) -> Any:
            rec["failed_step"] = name
            t0 = time.monotonic()
            out = fn()
            steps[name] = round(time.monotonic() - t0, 3)
            mem[name] = self.read()
            self.note_host()
            return out

        timed("stop", load.stop.set)
        rec["drain"] = timed("drain", lambda: self.drain(olds))
        self.end_phase(res, load, cycle, src)
        rec["reset"] = timed("reset", lambda: self.post_all(olds, "/reset_prefix_cache", "POST /reset_prefix_cache"))
        rec["sleep"] = timed("sleep", lambda: self.put_to_sleep(olds))
        rec["wake"] = timed("wake", lambda: self.wake(news))

        def canaries() -> Dict[str, Any]:
            with ThreadPoolExecutor(max_workers=len(news)) as pool:
                return dict(zip([e.name for e in news], pool.map(self.canary, news)))

        got_first = timed("canary", canaries)
        rec["gap_s"] = round(sum(steps.values()), 3)
        got_second = canaries()  # checked as well, but a switcher would be serving by now: not in the gap
        rec["canary"] = {}
        for e in news:
            a, b = got_first[e.name], got_second[e.name]
            rec["canary"][e.name] = {"first_cached_tokens": a["cached_tokens"],
                                     "second_cached_tokens": b["cached_tokens"],
                                     "first_matches": a["text"] == e.reference, "second_matches": b["text"] == e.reference}
        rec["failed_step"] = "canary"
        for e in news:
            c = rec["canary"][e.name]
            if c["first_cached_tokens"] is None:  # unknown is not clean: the check could not see a stale cache
                raise Failed(f"{e.name} reported no cached-token count (usage.prompt_tokens_details): whether its "
                             "prefix cache outlived the sleep cannot be told")
            if c["first_cached_tokens"] != 0:
                raise Failed(f"{e.name}'s first answer after waking reused {c['first_cached_tokens']} cached prompt "
                             "tokens: its prefix cache outlived the sleep")
            if not c["first_matches"]:
                raise Failed(f"{e.name}'s first canary answer after waking differs from the one before it first slept")
            if not c["second_cached_tokens"]:  # the self-test: without caching, a stale cache could never show
                raise Failed(f"{e.name} served the repeated canary with {c['second_cached_tokens']} cached tokens: its "
                             "prefix cache is not working, so the check cannot see a stale one")
            # The second answer is not compared: served from the cache, it may differ by a token from the first.
        rec["failed_step"] = None
        if rec["gap_s"] > self.max_gap_s:
            rec["reason"] = f"the gap was {rec['gap_s']:.1f} s, over {self.max_gap_s:g} s"
        else:
            rec["ok"], rec["reason"] = True, "switched"
        return rec

    def run_load(self, layout: str) -> LoadRun:
        """A layout's load, its --load-seconds counted from when it is sending."""
        load = LoadRun(self.load_for(self.users[layout]), [e.url for e in self.layouts[layout]])
        load.begun.wait(timeout=60.0)
        self.sleep(self.load_seconds)
        return load

    def end_phase(self, res: Dict[str, Any], load: LoadRun, cycle: int, layout: str) -> None:
        """A load phase's requests, once its engines have drained. Every phase but the first follows a switch, and
        its first requests are the first the woken layout served."""
        load.thread.join(timeout=self.request_timeout_s)
        res["phases"].append(dict(phase_summary(load.records, self.users[layout], self.spike_window_s),
                                  cycle=cycle, layout=layout, after="setup" if not res["phases"] else "switch",
                                  error=load.error))

    def run(self, progress: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """Every cycle; `progress` is given the result so far after each switch. self.res is what a caller writes
        if this is cut off: until the end it says "switch failed", interrupted."""
        res: Dict[str, Any] = {
            "model": self.model, "gpus": self.gpus, "cycles": self.cycles, "vllm": swc._vllm_version(),
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "layouts": {k: [{"engine": e.name, "gpus": e.gpus, "tp": e.tp, "port": e.port} for e in v]
                        for k, v in self.layouts.items()},
            "settings": {"load_seconds": self.load_seconds, "users": self.users, "max_tokens": self.max_tokens,
                         "margin_mib": self.margin_mib, "heavy_util": self.heavy_util, "max_gap_s": self.max_gap_s,
                         "drain_poll_s": self.drain_poll_s, "extra_args": self.extra_args},
            "memory_mib": {}, "light_sizing": {}, "switches": [], "phases": [], "verdict": "switch failed",
            "reason": "interrupted before every cycle was run", "failed_at": None}
        self.res = res
        load: Optional[LoadRun] = None
        try:
            res["failed_at"] = "setup"
            self.setup(res)
            for cycle in range(1, self.cycles + 1):
                for src, dst in (("light", "heavy"), ("heavy", "light")):
                    res["failed_at"] = f"cycle {cycle}, {src} load"
                    load = self.run_load(src)
                    res["failed_at"] = f"cycle {cycle}, {src}->{dst}"
                    self.switch(res, cycle, src, dst, load)
                    load = None
                    if progress is not None:
                        self.finish(res)
                        progress(res)
            # One more phase on the layout the last switch woke, for the first tokens after it.
            res["failed_at"] = "the last load"
            load = self.run_load("light")
            load.stop.set()
            self.drain(self.layouts["light"])
            self.end_phase(res, load, self.cycles, "light")
            load = None
            res["failed_at"] = None
            slow = [s for s in res["switches"] if not s["ok"]]
            if slow:
                res["reason"] = f"cycle {slow[0]['cycle']}, {slow[0]['from']}->{slow[0]['to']}: {slow[0]['reason']}"
            else:
                res["verdict"], res["reason"] = "switch ok", (f"{len(res['switches'])} switches, every canary "
                                                              f"passed, every gap within {self.max_gap_s:g} s")
        except Exception as exc:  # a step that failed, or a reader that broke: still a verdict, still stopped below
            why = str(exc) if isinstance(exc, Failed) else f"{type(exc).__name__}: {exc}"
            switching = "->" in str(res["failed_at"]) and res["switches"]
            if switching:
                res["switches"][-1]["reason"] = why
            step = res["switches"][-1]["failed_step"] if switching else None
            res["reason"] = f"{res['failed_at']}{', ' + step if step else ''}: {why}"
        finally:
            if load is not None:
                load.stop.set()
                load.thread.join(timeout=self.request_timeout_s)
            res["stopped"] = []
            for e in [e for es in self.layouts.values() for e in es if e.proc is not None]:
                t0 = time.monotonic()
                code = e.proc.stop()
                res["stopped"].append({"engine": e.name, "pid": e.proc.pid, "exit_code": code,
                                       "stop_s": round(time.monotonic() - t0, 2)})
            res["orphans"] = [s["pid"] for s in res["stopped"] if s["exit_code"] is None]
            if res["orphans"] and res["verdict"] == "switch ok":
                res["verdict"], res["reason"] = "switch failed", f"engines did not exit when stopped: {res['orphans']}"
            try:
                if self.settle_s:
                    self.sleep(self.settle_s)
                res["memory_mib"]["after_stop"] = self.read()
            except Exception:
                pass
        self.finish(res)
        return res

    def finish(self, res: Dict[str, Any]) -> None:
        base = res["memory_mib"].get("baseline") or {}
        leftover = [{g: round(s["memory_mib"]["sleep"][g] - base.get(g, 0.0), 1) for g in s["memory_mib"]["sleep"]}
                    for s in res["switches"] if "sleep" in s["memory_mib"]]
        res["leftover_mib"] = leftover  # both layouts asleep, after each switch's sleep step
        res["creep_mib"] = (max(leftover[-1][g] - leftover[0][g] for g in leftover[0]) if len(leftover) > 1 else None)
        res["creeps"] = res["creep_mib"] is not None and res["creep_mib"] > self.creep_tolerance_mib
        gaps = [s["gap_s"] for s in res["switches"] if "gap_s" in s]
        res["gap_s"] = {"max": max(gaps) if gaps else None, "median": statistics.median(gaps) if gaps else None}
        res["host_memory_peak"] = {"source": self.host_peak["source"],
                                   "gib": round(self.host_peak["bytes"] / 2**30, 2) if self.host_peak["source"] else None}


def summary_line(res: Dict[str, Any]) -> str:
    gaps = res.get("gap_s") or {}
    parts = [f"{len(res['switches'])} switches"]
    if gaps.get("max") is not None:
        parts.append(f"gap median {gaps['median']:.1f} s, max {gaps['max']:.1f} s")
    if res.get("creep_mib") is not None:
        parts.append(f"leftover {'creeps' if res['creeps'] else 'steady'} ({res['creep_mib']:+.0f} MiB)")
    host = res.get("host_memory_peak") or {}
    if host.get("gib") is not None:
        parts.append(f"host memory peak {host['gib']:.1f} GiB ({host['source']})")
    return f"switch check: {res['verdict']} ({res['reason']}); " + ", ".join(parts)


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--gpus", required=True, help="an even number of GPU indices (nvidia-smi's): the heavy layout's "
                                                 "two engines take a half each, the light one all")
    p.add_argument("--cycles", type=int, default=5, help="light -> heavy -> light, this many times")
    p.add_argument("--load-seconds", type=float, default=60.0, help="each layout's load before it is switched away")
    p.add_argument("--light-users", type=int, default=8)
    p.add_argument("--heavy-users", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=128, help="each load request's answer length")
    p.add_argument("--port", type=int, default=8400, help="the heavy engines take this and the next, the light the "
                                                          "one after")
    p.add_argument("--margin-gb", type=float, default=2.0, help="GiB per GPU kept free beside the light layout")
    p.add_argument("--heavy-util", type=float, default=0.85,
                   help="the heavy layout's --gpu-memory-utilization: room for the light layout's leftover when it wakes")
    p.add_argument("--light-overhead-gb", type=float, default=8.0,
                   help="GiB per GPU the light engine needs beside its KV cache (weights, CUDA graphs, activations)")
    p.add_argument("--size-by", choices=("util", "kv-bytes"), default="util",
                   help="size the light layout by --gpu-memory-utilization alone, vLLM sizing its own KV cache "
                        "(the default), or give its KV cache in bytes with --kv-cache-memory-bytes")
    p.add_argument("--min-util", type=float, default=0.75)
    p.add_argument("--max-gap", type=float, default=15.0, help="seconds a switch may take for the verdict to be ok")
    p.add_argument("--drain-poll-s", type=float, default=1.0)
    p.add_argument("--start-timeout", type=float, default=900.0)
    p.add_argument("--vllm-args", default="", help="more `vllm serve` arguments for every engine, as one string")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        a.gpu_list = [int(x) for x in a.gpus.split(",") if x.strip()]
    except ValueError:
        p.error("--gpus takes whole numbers, comma-separated")
    if len(a.gpu_list) < 2 or len(a.gpu_list) % 2:
        p.error("--gpus needs an even number of GPUs, two or more")
    if a.cycles < 1 or a.light_users < 1 or a.heavy_users < 1 or a.max_tokens < 1:
        p.error("--cycles, --light-users, --heavy-users and --max-tokens must be 1 or more")
    return a


def main(argv: Optional[List[str]] = None, **inject: Any) -> int:
    try:
        a = parse(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    def stopped(signum, frame):  # a harness that gives up on this still gets every engine stopped (the finally)
        raise SystemExit(128 + signum)

    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, stopped)
    settings = dict(port=a.port, cycles=a.cycles, load_seconds=a.load_seconds, light_users=a.light_users,
                    heavy_users=a.heavy_users, max_tokens=a.max_tokens, margin_mib=a.margin_gb * 1024,
                    heavy_util=a.heavy_util,
                    light_overhead_mib=a.light_overhead_gb * 1024, size_by=a.size_by, min_util=a.min_util,
                    max_gap_s=a.max_gap, drain_poll_s=a.drain_poll_s, start_timeout_s=a.start_timeout,
                    extra_args=shlex.split(a.vllm_args))
    settings.update(inject)
    check = SwitchCheck(a.model, a.gpu_list, a.out.parent, **settings)

    def write(res: Dict[str, Any]) -> None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    try:
        res = check.run(progress=write)
    finally:  # also when a SIGTERM cut it short (SystemExit): what was measured is kept, marked interrupted
        try:
            check.finish(check.res)
        except Exception:  # a result too partial to summarise is still written
            pass
        write(check.res)
    print(summary_line(res), flush=True)
    return 0 if res["verdict"] == "switch ok" else 1


if __name__ == "__main__":
    sys.exit(main())
