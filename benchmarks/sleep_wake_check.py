"""Can two vLLM engines share the same GPUs with one of them asleep? The first step of the paid multi-GPU run: it
decides whether a layout switcher can keep the layout it is not using resident and asleep, or must stop that
layout's engines and start them again when it switches.

  python benchmarks/sleep_wake_check.py --model Qwen/Qwen3-8B --gpus 0,1,2,3 --tp 2,4 --out sleep-wake.json

For each tensor-parallel size, on the first that many GPUs given:
  1. `vllm serve MODEL --tensor-parallel-size TP --enable-sleep-mode`, with VLLM_SERVER_DEV_MODE=1 (the sleep
     routes are dev routes) and CUDA_VISIBLE_DEVICES set to those GPUs; waits for /health.
  2. Reads each GPU's used memory, and 3. sends one short chat request.
  4. `POST /sleep?level=1` (weights offloaded to host memory, KV cache dropped), timed, then `GET /is_sleeping`
     and the memory again: what the sleep freed, and what it left on each GPU (CUDA graphs, NCCL buffers, the
     processes' CUDA contexts). That residue is what this measures; vLLM publishes no figure for it.
  5. A second engine on the same GPUs, its --gpu-memory-utilization sized to what is free less a margin: whether it
     starts, how long it takes, the memory with both, one request; then it is stopped and its memory let go.
  6. `POST /wake_up` (or `?tags=weights` then `?tags=kv_cache` when the plain form fails), timed, then
     `/is_sleeping` must be false and a request must be answered.
  7. Every engine stopped with its whole process group, and anything it started.

Writes every timing and memory reading to --out with a verdict: "sleep" when every step worked at every size and
the second engine fitted, else "restart" with the reason, and prints a one-line summary. Exit code 0 for "sleep",
1 for "restart", 2 for bad arguments.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

MIB = 1024 * 1024

# (method, url, JSON body or None, timeout s) -> (HTTP status, decoded JSON or text). Status 0: no answer at all.
Http = Callable[[str, str, Optional[dict], float], Tuple[int, Any]]
# GPU indices -> {index: (used MiB, total MiB)}
MemoryReader = Callable[[Sequence[int]], Dict[int, Tuple[float, float]]]


class Proc:
    """An engine started by the launcher. The default wraps a Popen in a session of its own, so stopping it reaches
    vLLM's API server, its engine core and every worker it spawned."""

    def __init__(self, popen: subprocess.Popen, log=None):
        self.popen = popen
        self.pid = popen.pid
        self._log = log

    def poll(self) -> Optional[int]:
        return self.popen.poll()

    def stop(self, grace_s: float = 30.0) -> Optional[int]:
        """SIGTERM to the process group, SIGKILL after `grace_s`, then any descendant still alive that left the
        group (psutil): returns the exit code, None if the process outlived all of it."""
        try:
            import psutil

            try:
                family = psutil.Process(self.pid).children(recursive=True)
            except psutil.Error:
                family = []
        except ImportError:  # a core dependency of rigtune; without it only the group is signalled
            psutil, family = None, []
        if self.popen.poll() is None:
            self._signal(signal.SIGTERM)
            try:
                self.popen.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                pass
        self._signal(getattr(signal, "SIGKILL", signal.SIGTERM))  # whatever of the group ignored SIGTERM
        for child in family:
            try:
                child.kill()
            except Exception:  # gone already
                pass
        if psutil is not None and family:
            psutil.wait_procs(family, timeout=10)
        try:
            self.popen.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        if self._log is not None:
            self._log.close()
        return self.popen.poll()

    def _signal(self, sig: int) -> None:
        try:
            if os.name == "posix":
                os.killpg(self.pid, sig)  # the group: start_new_session made the engine its leader
            elif self.popen.poll() is None:
                self.popen.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass


Launcher = Callable[[List[str], Dict[str, str], Path], Proc]


def launch(cmd: List[str], env: Dict[str, str], log_path: Path) -> Proc:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8")
    try:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    except Exception:
        log.close()
        raise
    return Proc(p, log)


_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the engines are local: never via a proxy


def http_json(method: str, url: str, body: Optional[dict] = None, timeout: float = 30.0) -> Tuple[int, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with _DIRECT.open(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except Exception as exc:  # refused, reset, timed out: the server is not answering
        return 0, f"{type(exc).__name__}: {exc}"
    text = raw.decode("utf-8", errors="replace")
    try:
        return status, json.loads(text) if text.strip() else None
    except ValueError:
        return status, text


def nvidia_smi_memory(gpus: Sequence[int]) -> Dict[int, Tuple[float, float]]:
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True, timeout=30)
    seen = {}
    for line in q.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            seen[int(parts[0])] = (float(parts[1]), float(parts[2]))
    missing = [g for g in gpus if g not in seen]
    if missing:
        raise RuntimeError(f"nvidia-smi lists no GPU {missing}")
    return {g: seen[g] for g in gpus}


def nvml_memory(gpus: Sequence[int]) -> Dict[int, Tuple[float, float]]:
    import pynvml

    pynvml.nvmlInit()
    try:
        out = {}
        for g in gpus:
            info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(g))
            out[g] = (info.used / MIB, info.total / MIB)
        return out
    finally:
        pynvml.nvmlShutdown()


def default_memory_reader() -> MemoryReader:
    try:
        import pynvml  # noqa: F401
    except ImportError:
        return nvidia_smi_memory
    return nvml_memory


def engine_cmd(model: str, tp: int, port: int, util: Optional[float] = None, extra: Sequence[str] = ()) -> List[str]:
    cmd = ["vllm", "serve", model, "--tensor-parallel-size", str(tp), "--enable-sleep-mode", "--host", "127.0.0.1",
           "--port", str(port)]
    if util is not None:
        cmd += ["--gpu-memory-utilization", f"{util:.2f}"]
    return cmd + list(extra)


def engine_env(gpus: Sequence[int], base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ if base is None else base)
    env["VLLM_SERVER_DEV_MODE"] = "1"  # /sleep, /wake_up and /is_sleeping exist only in dev mode
    # CUDA numbers GPUs fastest first unless told otherwise; nvidia-smi and NVML number them by PCI bus. The same
    # order for both, or the memory read would be another GPU's.
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    return env


_ERROR = re.compile(r"(Error|Exception|error:|unrecognized arguments|invalid choice|not allowed with)")


def failure_line(log_path: Path, tail_bytes: int = 64_000) -> Optional[str]:
    """The last line of an engine's log that says what went wrong (vLLM's own ValueError, or its argument parser
    refusing a flag), for a verdict's reason: an exit code alone does not say whether vLLM refused a flag."""
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - tail_bytes))
            lines = fh.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    # vLLM ends a failed start with "Engine core initialization failed. See root cause above.": the cause is the
    # line before it that says what went wrong.
    hits = [ln.strip() for ln in lines if _ERROR.search(ln) and "root cause above" not in ln
            and not ln.lstrip().startswith(("File ", "Traceback"))]
    return hits[-1][:300] if hits else None


def exited(name: str, code: int, log_path: Path) -> str:
    line = failure_line(log_path)
    return (f"{name} exited with code {code} before it was ready" + (f": {line}" if line else "")
            + f" (see {log_path.name})")


def _canary() -> str:
    """A prompt of a few hundred tokens: an engine woken with a stale prefix cache would serve several 16-token KV
    blocks of it from memory that no longer holds them, and answer it differently."""
    colours = ("red", "blue", "green", "grey")
    lines = [f"Shelf {k}: {(k * 7) % 13 + 2} {colours[k % 4]} boxes, {(k * 5) % 11 + 1} crates, label {k * 37 % 101}."
             for k in range(1, 25)]
    return ("Read these inventory notes, then answer the question after them.\n" + "\n".join(lines)
            + "\nQuestion: which shelf holds the most boxes, and how many crates does it hold? Answer in one sentence.")


CANARY = _canary()


def answer_text(data: Any) -> str:
    """A chat completion's answer: its text, or the reasoning field an engine fills in its place."""
    message = (((data or {}).get("choices") or [{}])[0].get("message") or {}) if isinstance(data, dict) else {}
    return (message.get("content") or "") + (message.get("reasoning_content") or message.get("reasoning") or "")


class Failed(Exception):
    """A step that did not work: its message is the verdict's reason."""


def _vllm_version() -> Optional[str]:
    try:
        from importlib.metadata import version

        return version("vllm")
    except Exception:
        return None


class SleepWakeCheck:
    def __init__(self, model: str, gpus: Sequence[int], out_dir: Path, port: int = 8300,
                 margin_mib: float = 2048.0, min_util: float = 0.75, max_util: float = 0.90,
                 start_timeout_s: float = 900.0, request_timeout_s: float = 120.0, settle_s: float = 3.0,
                 release_timeout_s: float = 120.0, poll_s: float = 1.0, extra_args: Sequence[str] = (),
                 launcher: Launcher = launch, http: Http = http_json, memory: Optional[MemoryReader] = None,
                 sleep: Callable[[float], None] = time.sleep, base_env: Optional[Dict[str, str]] = None):
        self.model, self.gpus, self.out_dir, self.port = model, list(gpus), out_dir, port
        self.margin_mib, self.min_util, self.max_util = margin_mib, min_util, max_util
        self.start_timeout_s, self.request_timeout_s = start_timeout_s, request_timeout_s
        self.settle_s, self.release_timeout_s, self.poll_s = settle_s, release_timeout_s, poll_s
        self.extra_args = list(extra_args)
        self.launcher, self.http, self.memory = launcher, http, memory or default_memory_reader()
        self.sleep, self.base_env = sleep, base_env
        self.launched: List[Tuple[int, str, Proc]] = []  # (tp, engine, process): every engine started, in order
        self.result: Dict[str, Any] = {"runs": {}, "verdict": "restart", "reason": "not started"}

    # -- readings -------------------------------------------------------------------------------------------------

    def read(self, gpus: Sequence[int]) -> Dict[str, float]:
        return {str(g): round(used, 1) for g, (used, _) in self.memory(gpus).items()}

    def totals(self, gpus: Sequence[int]) -> Dict[str, float]:
        return {str(g): round(total, 1) for g, (_, total) in self.memory(gpus).items()}

    def settled(self, gpus: Sequence[int]) -> Dict[str, float]:
        """Memory after a sleep or a stop, read once it has had `settle_s` to be let go."""
        if self.settle_s > 0:
            self.sleep(self.settle_s)
        return self.read(gpus)

    def wait_released(self, gpus: Sequence[int], below: Dict[str, float], tolerance_mib: float = 1024.0) -> float:
        """Seconds until every GPU's used memory is back within `tolerance_mib` of `below`: a stopped engine's
        memory is let go by the driver after its processes exit, and a wake or a start before then can fail."""
        t0 = time.monotonic()
        while True:
            now = self.read(gpus)
            if all(now[g] <= below[g] + tolerance_mib for g in below):
                return round(time.monotonic() - t0, 2)
            if time.monotonic() - t0 > self.release_timeout_s:
                held = {g: round(now[g] - below[g]) for g in below}
                raise Failed(f"GPU memory was not let go within {self.release_timeout_s:g} s (MiB still held: {held})")
            self.sleep(self.poll_s)

    # -- engine steps ---------------------------------------------------------------------------------------------

    def start(self, name: str, tp: int, gpus: Sequence[int], port: int, util: Optional[float]) -> Tuple[Proc, float]:
        cmd = engine_cmd(self.model, tp, port, util, self.extra_args)
        t0 = time.monotonic()
        log = self.out_dir / f"tp{tp}-{name}.log"
        proc = self.launcher(cmd, engine_env(gpus, self.base_env), log)
        self.launched.append((tp, name, proc))  # stopped by check_tp whether or not it ever became ready
        url = f"http://127.0.0.1:{port}/health"
        while True:
            code = proc.poll()
            if code is not None:
                raise Failed(exited(f"the {name} engine", code, log))
            status, _ = self.http("GET", url, None, 5.0)
            if status == 200:
                return proc, round(time.monotonic() - t0, 2)
            if time.monotonic() - t0 > self.start_timeout_s:
                raise Failed(f"the {name} engine was not ready after {self.start_timeout_s:g} s")
            self.sleep(self.poll_s)

    def ask(self, port: int, name: str) -> Tuple[float, str]:
        """The canary prompt at temperature 0: seconds it took, and the answer. Answered means a 200 with text, or
        tokens counted."""
        body = {"model": self.model, "messages": [{"role": "user", "content": CANARY}], "max_tokens": 32,
                "temperature": 0.0, "seed": 0}
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        t0 = time.monotonic()
        status, data = self.http("POST", url, body, self.request_timeout_s)
        if status == 0:  # no HTTP answer at all (a reset connection): once more, so a blip is not the verdict
            self.sleep(self.poll_s)
            status, data = self.http("POST", url, body, self.request_timeout_s)
        took = round(time.monotonic() - t0, 3)
        if status != 200 or not isinstance(data, dict):
            raise Failed(f"the {name} engine did not answer a request: HTTP {status} {str(data)[:200]}")
        text = answer_text(data)
        tokens = (data.get("usage") or {}).get("completion_tokens") or 0
        if not (text or tokens):
            raise Failed(f"the {name} engine answered with nothing: {str(data)[:200]}")
        return took, text

    def is_sleeping(self, port: int) -> Optional[bool]:
        status, data = self.http("GET", f"http://127.0.0.1:{port}/is_sleeping", None, 30.0)
        if status != 200 or not isinstance(data, dict) or not isinstance(data.get("is_sleeping"), bool):
            return None
        return data["is_sleeping"]

    def wake(self, port: int) -> Dict[str, Any]:
        """The plain form, then weights and KV cache in turn if it fails: vLLM wakes all of an engine by default,
        and either part alone given the tag (wake the weights first, so the KV cache is not placed in their way)."""
        base = f"http://127.0.0.1:{port}/wake_up"
        attempts = []
        t0 = time.monotonic()
        for form in ([""], ["?tags=weights", "?tags=kv_cache"]):
            ok = True
            for query in form:
                status, data = self.http("POST", base + query, None, self.request_timeout_s)
                attempts.append({"call": "/wake_up" + query, "status": status, "body": str(data)[:200]})
                ok = ok and 200 <= status < 300
                if not ok:
                    break
            if ok and self.is_sleeping(port) is False:
                return {"wake_s": round(time.monotonic() - t0, 2), "form": "tags" if len(form) > 1 else "plain",
                        "attempts": attempts}
        raise Failed(f"the engine did not wake up: {attempts}")

    # -- one tensor-parallel size ---------------------------------------------------------------------------------

    def check_tp(self, tp: int, port: int) -> Dict[str, Any]:
        gpus = self.gpus[:tp]
        rec: Dict[str, Any] = {"tp": tp, "gpus": gpus, "ports": [port, port + 1], "timings_s": {}, "memory_mib": {},
                               "verdict": "restart", "reason": "interrupted before this size was checked",
                               "failed_step": None}
        self.result["runs"][str(tp)] = rec  # in the result from the start: a run cut off keeps what it measured
        t, mem = rec["timings_s"], rec["memory_mib"]
        first = second = None
        mine = len(self.launched)  # the engines this size starts are self.launched[mine:]
        stopped: set = set()
        step = "baseline"
        try:
            mem["total"] = self.totals(gpus)
            mem["baseline"] = self.read(gpus)
            step = "first engine start"
            first, t["first_start"] = self.start("first", tp, gpus, port, None)
            step = "first engine request"
            t["first_request"], before = self.ask(port, "first")
            rec["answer_before_sleep"] = before
            mem["awake"] = self.read(gpus)

            step = "sleep"
            t0 = time.monotonic()
            status, data = self.http("POST", f"http://127.0.0.1:{port}/sleep?level=1", None, self.request_timeout_s)
            t["sleep"] = round(time.monotonic() - t0, 2)
            if not 200 <= status < 300:
                raise Failed(f"POST /sleep?level=1 answered HTTP {status} {str(data)[:200]}")
            if self.is_sleeping(port) is not True:
                raise Failed("POST /sleep?level=1 answered, but /is_sleeping does not say true")
            # Recorded, not judged: whether a sleeping engine still answers /health, which a supervisor polling it
            # (rigtune serve's) would otherwise take for a dead one.
            rec["health_while_asleep"] = self.http("GET", f"http://127.0.0.1:{port}/health", None, 10.0)[0]
            mem["asleep"] = self.settled(gpus)
            mem["freed"] = {g: round(mem["awake"][g] - mem["asleep"][g], 1) for g in mem["awake"]}
            mem["residue"] = {g: round(mem["asleep"][g] - mem["baseline"][g], 1) for g in mem["baseline"]}

            step = "second engine size"
            room = min((mem["total"][g] - mem["asleep"][g] - self.margin_mib) / mem["total"][g] for g in mem["total"])
            util = min(self.max_util, math.floor(room * 100) / 100)
            rec["second_util"] = util
            if util < self.min_util:
                tight = min(mem["total"], key=lambda g: mem["total"][g] - mem["asleep"][g])
                raise Failed(f"the sleep freed too little: GPU {tight} kept {mem['residue'][tight]:.0f} MiB of "
                             f"{mem['awake'][tight] - mem['baseline'][tight]:.0f} MiB, so a second engine could "
                             f"have --gpu-memory-utilization {util:.2f}, below the {self.min_util:.2f} asked for")
            step = "second engine start"
            second, t["second_start"] = self.start("second", tp, gpus, port + 1, util)
            if first.poll() is not None:
                raise Failed(f"the sleeping engine exited with code {first.poll()} while the second started")
            mem["both"] = self.read(gpus)
            step = "second engine request"
            t["second_request"], _ = self.ask(port + 1, "second")
            step = "second engine stop"
            t0 = time.monotonic()
            code = second.stop()
            t["second_stop"] = round(time.monotonic() - t0, 2)
            stopped.add(id(second))
            rec["stopped"] = [{"engine": "second", "pid": second.pid, "exit_code": code, "stop_s": t["second_stop"]}]
            if code is None:
                raise Failed("the second engine did not exit when stopped")
            t["second_release"] = self.wait_released(gpus, mem["asleep"])

            step = "wake"
            woke = self.wake(port)
            t["wake"], rec["wake_form"], rec["wake_attempts"] = woke["wake_s"], woke["form"], woke["attempts"]
            step = "request after wake"
            t["request_after_wake"], after = self.ask(port, "woken")
            rec["answer_after_wake"] = after
            if after != before:  # the same prompt at temperature 0, alone on the engine both times
                raise Failed(f"the answer after waking differs from the one before the sleep: {before[:80]!r} "
                             f"then {after[:80]!r}")
            mem["awake_again"] = self.read(gpus)
            rec["verdict"], rec["reason"] = "sleep", "every step worked"
        except Failed as exc:
            rec["failed_step"], rec["reason"] = step, str(exc)
        except Exception as exc:  # a reader or launcher that broke: still a verdict, and still stopped below
            rec["failed_step"], rec["reason"] = step, f"{type(exc).__name__}: {exc}"
        finally:
            rec.setdefault("stopped", [])
            for _, name, proc in reversed(self.launched[mine:]):  # the second first: it may hold the first's room
                if id(proc) not in stopped:
                    t0 = time.monotonic()
                    code = proc.stop()
                    rec["stopped"].append({"engine": name, "pid": proc.pid, "exit_code": code,
                                           "stop_s": round(time.monotonic() - t0, 2)})
            rec["orphans"] = [s["pid"] for s in rec["stopped"] if s["exit_code"] is None]
            if rec["orphans"] and rec["verdict"] == "sleep":
                rec["verdict"], rec["reason"] = "restart", f"engines did not exit when stopped: {rec['orphans']}"
            if len(self.launched) > mine and "baseline" in mem:
                try:
                    t["final_release"] = self.wait_released(gpus, mem["baseline"])
                except Exception as exc:  # the next size, or the next step of the run, would start on a busy GPU
                    rec["leftover"] = str(exc)
                    if rec["verdict"] == "sleep":
                        rec["verdict"], rec["reason"] = "restart", f"after stopping: {exc}"
        return rec

    def run(self, tps: Sequence[int], progress: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """Every size in turn; `progress` is given the result so far after each one. Until the last is done, the
        result says "restart", interrupted: self.result is what a caller writes if this is cut off."""
        result: Dict[str, Any] = {
            "model": self.model, "gpus": self.gpus, "tp": list(tps), "vllm": _vllm_version(), "level": 1,
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "settings": {"margin_mib": self.margin_mib, "min_util": self.min_util, "max_util": self.max_util,
                         "start_timeout_s": self.start_timeout_s, "extra_args": self.extra_args},
            "runs": {}, "verdict": "restart", "reason": "interrupted before every size was checked"}
        self.result = result
        for i, tp in enumerate(tps):
            result["runs"][str(tp)] = self.check_tp(tp, self.port + 2 * i)  # ports of its own: none in TIME_WAIT
            if progress is not None:
                progress(result)
        bad = [r for r in result["runs"].values() if r["verdict"] != "sleep"]
        result["verdict"] = "restart" if bad or not tps else "sleep"
        result["reason"] = (f"tp {bad[0]['tp']}, {bad[0]['failed_step'] or 'cleanup'}: {bad[0]['reason']}" if bad
                            else "every step worked at every size, and the second engine fitted" if tps
                            else "no size was checked")
        return result


def _gib(mib: Optional[float]) -> str:
    return "?" if mib is None else f"{mib / 1024:.1f}"


def summary_line(result: Dict[str, Any]) -> str:
    parts = []
    for tp, r in result["runs"].items():
        t, mem = r["timings_s"], r["memory_mib"]
        if r["verdict"] == "sleep":
            residue = max(mem["residue"].values()) if mem.get("residue") else None
            parts.append(f"tp{tp}: sleep {t['sleep']:.1f} s, wake {t['wake']:.1f} s ({r['wake_form']}), residue "
                         f"{_gib(residue)} GiB/GPU, second engine at {r['second_util']:.2f} ready in "
                         f"{t['second_start']:.0f} s")
        else:
            parts.append(f"tp{tp}: failed at {r['failed_step']}")
    return f"sleep-wake check: {result['verdict']} ({result['reason']}); " + "; ".join(parts)


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--gpus", required=True, help="GPU indices (nvidia-smi's numbering), comma-separated")
    p.add_argument("--tp", default="2,4", help="tensor-parallel sizes to check, comma-separated, each on the first "
                                               "that many of --gpus")
    p.add_argument("--port", type=int, default=8300, help="the first engine's port; the second takes the next one, "
                                                          "and each size two of its own")
    p.add_argument("--margin-gb", type=float, default=2.0,
                   help="GiB per GPU kept free beside the second engine (its own CUDA contexts, NCCL)")
    p.add_argument("--min-util", type=float, default=0.75,
                   help="the least --gpu-memory-utilization the second engine may get for the verdict to be sleep")
    p.add_argument("--max-util", type=float, default=0.90, help="the most it is given (vLLM's default)")
    p.add_argument("--start-timeout", type=float, default=900.0, help="seconds an engine may take to be ready")
    p.add_argument("--vllm-args", default="", help="more `vllm serve` arguments for both engines, as one string")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        a.gpu_list = [int(x) for x in a.gpus.split(",") if x.strip()]
        a.tp_list = [int(x) for x in a.tp.split(",") if x.strip()]
    except ValueError:
        p.error("--gpus and --tp take whole numbers, comma-separated")
    if not a.gpu_list or not a.tp_list or min(a.tp_list) < 1 or max(a.tp_list) > len(a.gpu_list):
        p.error(f"each --tp needs as many --gpus: {a.tp} over {a.gpus}")
    if not 0 < a.min_util <= a.max_util < 1:
        p.error("--min-util and --max-util must satisfy 0 < min <= max < 1")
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
    check = SleepWakeCheck(a.model, a.gpu_list, a.out.parent, port=a.port, margin_mib=a.margin_gb * 1024,
                           min_util=a.min_util, max_util=a.max_util, start_timeout_s=a.start_timeout,
                           extra_args=shlex.split(a.vllm_args), **inject)
    def write(result: Dict[str, Any]) -> None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    try:
        result = check.run(a.tp_list, progress=write)
    finally:  # also when a SIGTERM cut it short (SystemExit): what was measured is kept, marked interrupted
        write(check.result)
    print(summary_line(result), flush=True)
    return 0 if result["verdict"] == "sleep" else 1


if __name__ == "__main__":
    sys.exit(main())
