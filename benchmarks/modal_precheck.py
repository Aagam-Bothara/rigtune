"""A cheap pre-check, on Modal, of the vLLM behaviour the paid phase 4 run (benchmarks/modal_phase4.py) relies on: two
small GPUs (L4 by default), a small public model, the main run's own engine image, about 25 minutes, about $1.

  python benchmarks/modal_precheck.py --dry-run         # the plan, the commands and the cost; nothing is run
  modal run benchmarks/modal_precheck.py                # 2x L4, Qwen/Qwen3-0.6B

One Modal job, in order:
  1. benchmarks/sleep_wake_check.py at tensor-parallel 1 and 2 over GPUs 0-1: does /sleep put an engine to sleep, does
     /health answer while it sleeps, does the sleep free enough for a second engine, does that one start and serve,
     does /wake_up bring the first back with the same answer as before?
  2. benchmarks/switch_check.py with 2-GPU layouts, 2 cycles: heavy, two tensor-parallel-1 engines on GPU 0 and GPU 1;
     light, one tensor-parallel-2 engine on both. Does vLLM take --kv-cache-memory-bytes beside
     --gpu-memory-utilization, do the drain gauges reach 0, does /reset_prefix_cache succeed, does each woken engine
     pass the canary (first answer exact with 0 cached tokens, the repeat served from the cache)?
The image is the main run's engine image exactly (VLLM_IMAGE, IMAGE_PYTHON, FIND_ENGINE_PYTHON: a test holds them to
modal_phase4.py's), with the two scripts and nothing else: they need only vLLM's Python, so rigtune is not installed.
Both checks write their JSON to the volume as they go; at the end the local entrypoint copies them, their logs,
summary.json and summary.md to benchmarks/sessions/2026-12/precheck-<gpu>-<model>/. summary.md lists every vLLM
behaviour the main run assumes, each confirmed, refuted or not reached.

No Hugging Face token by default (the model is public); --hf-secret names a Modal secret for a gated one.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import shlex
import sys
import time
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Sequence

try:
    import modal
except ImportError:  # the plan, the dry run and the summary need no Modal: the tests and CI import this without it
    modal = None

REPO = pathlib.Path(__file__).resolve().parent.parent
SESSIONS = REPO / "benchmarks" / "sessions" / "2026-12"
BENCH = "/src/bench"
SLEEP_PORT, SWITCH_PORT = 9200, 9300
TIMEOUT_MINUTES = 40  # the Modal function's timeout: the most the job can cost
GPUS = 2
# USD per GPU-hour, GPU only (Modal bills CPU and memory on top): Modal's list prices, A100 80 GB as
# benchmarks/modal_overflow.py prices it. Any other type needs --usd-per-gpu-hour.
USD_PER_GPU_HOUR = {"L4": 0.80, "A10G": 1.10, "A100-80GB": 2.69}

# The engine image of benchmarks/modal_phase4.py, exactly: what this finds out holds for that run only if it ran on
# the same vLLM. Restated rather than imported, since in the container this file runs without its neighbours;
# tests/test_modal_precheck.py fails if the two differ.
VLLM_IMAGE = "vllm/vllm-openai:v0.33.0"
IMAGE_PYTHON = "3.12"
FIND_ENGINE_PYTHON = r'''
set -e
PY=""
for p in /usr/bin/python3 /usr/bin/python3.12 /usr/local/bin/python3 /usr/local/bin/python3.12 /opt/venv/bin/python3 "$(command -v python3 2>/dev/null || true)"; do
  if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import vllm" 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || { echo "no Python here imports vllm"; exit 1; }'''
# The scripts need vLLM's Python with httpx and psutil, which vLLM itself depends on; nothing is installed.
INSTALL = FIND_ENGINE_PYTHON + r'''
"$PY" -c "import httpx, psutil" || { echo "vLLM's Python lacks httpx or psutil"; exit 1; }
echo "$PY" > /usr/local/bin/engine-python
command -v vllm > /dev/null || { echo "no vllm command on PATH"; exit 1; }
'''
SCRIPTS = ("sleep_wake_check.py", "switch_check.py")


@dataclass(frozen=True)
class Params:
    gpu: str = "L4"
    model: str = "Qwen/Qwen3-0.6B"
    sleep_tp: str = "1,2"
    cycles: int = 2
    load_seconds: float = 20.0
    light_users: int = 4
    heavy_users: int = 8
    start_timeout: float = 300.0  # seconds an engine may take to be ready: a small model is up in one or two minutes


HELP = {
    "gpu": "Modal's GPU type, two of them (L4 is the cheapest)",
    "model": "a small public model",
    "sleep_tp": "tensor-parallel sizes the sleep/wake check tries, over GPUs 0-1",
    "cycles": "light -> heavy -> light switches the switch check makes",
    "load_seconds": "the load each layout serves before it is switched away",
    "start_timeout": "seconds an engine may take to be ready",
}


def run_name(p: Params) -> str:
    return f"precheck-{p.gpu.lower()}-{p.model.rstrip('/').split('/')[-1].lower()}"


@dataclass
class Check:
    label: str
    title: str
    cmd: List[str]
    minutes: float        # expected
    limit_minutes: float  # its timeout here; each check's own limits sit inside it
    out_file: str


def plan(p: Params, py: str = "python3", out: Optional[str] = None) -> List[Check]:
    out = out or f"/vol/runs/{run_name(p)}"
    gpus = ",".join(str(g) for g in range(GPUS))
    sizes = [x for x in p.sleep_tp.split(",") if x.strip()]
    if not sizes or any(int(x) < 1 or int(x) > GPUS for x in sizes):
        raise ValueError(f"--sleep-tp {p.sleep_tp}: sizes from 1 to {GPUS}")
    if p.cycles < 1 or not p.load_seconds > 0:
        raise ValueError("--cycles and --load-seconds must be above 0")
    start = f"{p.start_timeout:g}"
    # Expected: a small model's engine is ready in about 1.5 min; the heavy layout's two start side by side.
    sleep_min = len(sizes) * (2 * 1.5 + 0.5)
    switch_min = 2 * 1.5 + (2 * p.cycles + 1) * (p.load_seconds / 60 + 0.25) + 0.5
    return [
        Check("sleep-wake", f"sleep/wake check at tensor-parallel {p.sleep_tp} over GPUs {gpus}",
              [py, f"{BENCH}/sleep_wake_check.py", "--model", p.model, "--gpus", gpus, "--tp", p.sleep_tp, "--port",
               str(SLEEP_PORT), "--start-timeout", start, "--out", f"{out}/sleep-wake.json"],
              sleep_min, 14.0, f"{out}/sleep-wake.json"),
        Check("switch", f"switch check, {p.cycles} cycles: heavy = two TP=1 engines (GPU 0, GPU 1), light = one TP=2 "
                        f"engine (GPUs {gpus})",
              [py, f"{BENCH}/switch_check.py", "--model", p.model, "--gpus", gpus, "--cycles", str(p.cycles),
               "--load-seconds", f"{p.load_seconds:g}", "--light-users", str(p.light_users), "--heavy-users",
               str(p.heavy_users), "--max-tokens", "64", "--port", str(SWITCH_PORT), "--start-timeout", start,
               "--out", f"{out}/switch.json"],
              switch_min, 16.0, f"{out}/switch.json"),
    ]


def rate(gpu: str, usd_per_gpu_hour: Optional[float] = None) -> float:
    if usd_per_gpu_hour is not None:
        return usd_per_gpu_hour
    if gpu not in USD_PER_GPU_HOUR:
        raise ValueError(f"no price for {gpu}: give --usd-per-gpu-hour")
    return USD_PER_GPU_HOUR[gpu]


def cost(checks: Sequence[Check], usd_per_gpu_hour: float) -> Dict[str, float]:
    """Expected: the checks' estimates and a few minutes for the container and the model to come up. At worst: the
    Modal timeout."""
    minutes = sum(c.minutes for c in checks) + 4.0
    return {"minutes": round(minutes, 1), "usd": round(minutes / 60 * GPUS * usd_per_gpu_hour, 2),
            "worst_minutes": TIMEOUT_MINUTES, "worst_usd": round(TIMEOUT_MINUTES / 60 * GPUS * usd_per_gpu_hour, 2)}


def render_plan(p: Params, checks: Sequence[Check], usd_per_gpu_hour: float, hf_secret: str = "") -> str:
    c = cost(checks, usd_per_gpu_hour)
    lines = [f"Pre-check {run_name(p)!r}: {p.model} on {GPUS}x {p.gpu}, image {VLLM_IMAGE} (the main run's), "
             f"results in /vol/runs/{run_name(p)}/", ""]
    for check in checks:
        lines += [f"[{check.minutes:4.1f} min, at most {check.limit_minutes:g}] {check.label}: {check.title}",
                  "    " + shlex.join(check.cmd)]
    lines += ["",
              (f"Hugging Face token: from the Modal secret {hf_secret!r}; never printed." if hf_secret else
               "Hugging Face token: none (the model is public; --hf-secret for a gated one)."),
              f"Expected: about {c['minutes']:.0f} min on {GPUS}x {p.gpu}, about ${c['usd']:.2f} at "
              f"${usd_per_gpu_hour:g} per GPU-hour (GPU only; Modal bills CPU and memory on top).",
              f"At most: {c['worst_minutes']} min, the Modal timeout, ${c['worst_usd']:.2f}.",
              f"Results come back to benchmarks/sessions/2026-12/{run_name(p)}/."]
    return "\n".join(lines)


# -- the summary ------------------------------------------------------------------------------------------------------

CONFIRMED, REFUTED, NOT_REACHED = "confirmed", "refuted", "not reached"


def _runs(sleep: Optional[dict]) -> Dict[str, dict]:
    return (sleep or {}).get("runs") or {} if isinstance(sleep, dict) else {}


def _sleep_assumption(sleep: Optional[dict], passed: str, failed_at: Sequence[str], text: str,
                      evidence) -> Dict[str, str]:
    """An assumption the sleep/wake check settles at each size: refuted where it failed at one of `failed_at`,
    confirmed where it got past `passed` (a timing it records), not reached where it stopped before."""
    runs = _runs(sleep)
    refuted = {tp: r for tp, r in runs.items() if r.get("failed_step") in failed_at}
    confirmed = {tp: r for tp, r in runs.items() if passed in (r.get("timings_s") or {}) and tp not in refuted}
    if refuted:
        tp, r = next(iter(refuted.items()))
        return {"assumption": text, "status": REFUTED, "evidence": f"tp {tp}: {r.get('reason')}"}
    if confirmed:
        return {"assumption": text, "status": CONFIRMED,
                "evidence": "; ".join(f"tp {tp}: {evidence(r)}" for tp, r in confirmed.items())}
    return {"assumption": text, "status": NOT_REACHED, "evidence": "the check stopped before this step"}


def _switches(switch: Optional[dict]) -> List[dict]:
    return (switch or {}).get("switches") or [] if isinstance(switch, dict) else []


def _switch_step(switch: Optional[dict], step: str, text: str, evidence) -> Dict[str, str]:
    done = [s for s in _switches(switch) if step in (s.get("steps_s") or {})]
    failed = [s for s in _switches(switch) if s.get("failed_step") == step]
    if failed:
        return {"assumption": text, "status": REFUTED,
                "evidence": f"cycle {failed[0].get('cycle')}, {failed[0].get('from')}->{failed[0].get('to')}: "
                            f"{failed[0].get('reason')}"}
    if done:
        return {"assumption": text, "status": CONFIRMED, "evidence": evidence(done)}
    return {"assumption": text, "status": NOT_REACHED, "evidence": "no switch got this far"}


def _canaries(switch: Optional[dict], key: str, ok, text: str, show) -> Dict[str, str]:
    seen = [(s, name, c) for s in _switches(switch) for name, c in (s.get("canary") or {}).items()]
    if not seen:
        return {"assumption": text, "status": NOT_REACHED, "evidence": "no engine was woken and asked the canary"}
    bad = [(s, name, c) for s, name, c in seen if not ok(c.get(key))]
    if bad:
        s, name, c = bad[0]
        return {"assumption": text, "status": REFUTED,
                "evidence": f"cycle {s.get('cycle')}, {name}: {key} = {c.get(key)!r}"}
    return {"assumption": text, "status": CONFIRMED, "evidence": f"{len(seen)} wakes: {show(seen)}"}


def assumptions(sleep: Optional[dict], switch: Optional[dict]) -> List[Dict[str, str]]:
    """Every vLLM behaviour the main run relies on, and what this pre-check found."""
    out = [
        _sleep_assumption(sleep, "sleep", ("sleep",),
                          "POST /sleep?level=1 puts an engine to sleep (/is_sleeping says true)",
                          lambda r: f"asleep in {r['timings_s']['sleep']} s"),
    ]
    health = {tp: r.get("health_while_asleep") for tp, r in _runs(sleep).items() if "health_while_asleep" in r}
    text = "GET /health answers 200 while an engine is asleep (a supervisor polling it keeps it)"
    if not health:
        out.append({"assumption": text, "status": NOT_REACHED, "evidence": "no engine was put to sleep"})
    else:
        status = CONFIRMED if all(v == 200 for v in health.values()) else REFUTED
        out.append({"assumption": text, "status": status,
                    "evidence": "; ".join(f"tp {tp}: HTTP {v}" for tp, v in health.items())})
    out += [
        _sleep_assumption(sleep, "second_start", ("second engine size",),
                          "a level-1 sleep frees enough for a second engine at the --gpu-memory-utilization asked",
                          lambda r: f"leftover at most {max((r.get('memory_mib') or {}).get('residue', {0: 0}).values()):.0f}"
                                    f" MiB per GPU, second engine at {r.get('second_util')}"),
        _sleep_assumption(sleep, "second_request", ("second engine start", "second engine request"),
                          "a second engine starts and serves on the same GPUs beside a sleeping one",
                          lambda r: f"ready in {r['timings_s']['second_start']} s"),
        _sleep_assumption(sleep, "request_after_wake", ("wake", "request after wake"),
                          "POST /wake_up wakes the engine, and it answers a prompt as before the sleep (temperature 0)",
                          lambda r: f"woke in {r['timings_s'].get('wake')} s ({r.get('wake_form')} form)"),
    ]
    sizing = (switch or {}).get("light_sizing") or {} if isinstance(switch, dict) else {}
    by_bytes = bool(sizing.get("kv_cache_memory_bytes"))
    text = ("vLLM starts an engine given --kv-cache-memory-bytes and --gpu-memory-utilization together" if by_bytes
            else "the light layout starts beside the sleeping one at the --gpu-memory-utilization their leftover "
                 "allows, vLLM sizing its own KV cache")
    reason = str((switch or {}).get("reason") or "") if isinstance(switch, dict) else ""
    flags = f"--gpu-memory-utilization {sizing.get('util')}" + (
        f" --kv-cache-memory-bytes {sizing.get('kv_cache_memory_bytes')}" if by_bytes else "")
    if "the light layout did not start" in reason:
        out.append({"assumption": text, "status": REFUTED, "evidence": reason})
    elif "light" in ((switch or {}).get("start_s") or {}):
        out.append({"assumption": text, "status": CONFIRMED,
                    "evidence": f"{flags}: ready in {switch['start_s']['light']} s"})
    else:
        out.append({"assumption": text, "status": NOT_REACHED, "evidence": "the light layout was never started"})
    out += [
        _switch_step(switch, "drain", "vllm:num_requests_running and vllm:num_requests_waiting reach 0 once the load "
                                      "stops (the drain is judged at the engine)",
                     lambda done: f"{len(done)} drains, {max(s['steps_s']['drain'] for s in done):.2f} s at most"),
        _switch_step(switch, "reset", "POST /reset_prefix_cache succeeds on a drained engine",
                     lambda done: f"{len(done)} resets"),
        _canaries(switch, "first_cached_tokens", lambda v: isinstance(v, int) and v == 0,
                  "a woken engine's first answer reuses no cached tokens (prompt_tokens_details.cached_tokens is "
                  "reported, and is 0)", lambda seen: "0 cached tokens each"),
        _canaries(switch, "first_matches", lambda v: v is True,
                  "a woken engine's first answer equals its answer before it first slept (temperature 0)",
                  lambda seen: "every first answer the same"),
        _canaries(switch, "second_cached_tokens", lambda v: isinstance(v, int) and v > 0,
                  "a woken engine's prefix cache works again (the repeated canary is served with cached tokens > 0)",
                  lambda seen: ", ".join(str(c.get("second_cached_tokens")) for _, _, c in seen) + " cached tokens"),
    ]
    creep = (switch or {}).get("creep_mib") if isinstance(switch, dict) else None
    text = "sleeping engines leave the same leftover on the GPUs from cycle to cycle"
    if creep is None:
        out.append({"assumption": text, "status": NOT_REACHED, "evidence": "fewer than two switches were made"})
    else:
        out.append({"assumption": text, "status": REFUTED if switch.get("creeps") else CONFIRMED,
                    "evidence": f"{creep:+.0f} MiB from the first switch to the last"})
    return out


def summarize(p: Params, sleep: Optional[dict], switch: Optional[dict], codes: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": run_name(p), "params": asdict(p), "image": VLLM_IMAGE, "codes": codes,
            "vllm": (sleep or {}).get("vllm") if isinstance(sleep, dict) else None,
            "sleep_wake": {"verdict": (sleep or {}).get("verdict"), "reason": (sleep or {}).get("reason"),
                           "runs": _runs(sleep)} if isinstance(sleep, dict) else None,
            "switch": switch if isinstance(switch, dict) else None,
            "assumptions": assumptions(sleep, switch)}


def _mem_rows(readings: Dict[str, Dict[str, float]], label) -> List[str]:
    gpus = sorted({g for r in readings.values() if isinstance(r, dict) for g in r}, key=int)
    return [f"| {label(name)} | " + " | ".join(f"{r.get(g, 0):,.0f}" for g in gpus) + " |"
            for name, r in readings.items() if isinstance(r, dict) and r]


def summary_md(s: Dict[str, Any]) -> str:
    p = s["params"]
    out = [f"# Pre-check: {p['model']} on {GPUS}x {p['gpu']}, {s['image']}" + (f" (vLLM {s['vllm']})" if s["vllm"]
                                                                                else ""), ""]
    marks = {CONFIRMED: "confirmed", REFUTED: "**refuted**", NOT_REACHED: "not reached"}
    out += ["## What the main run assumes of vLLM", ""]
    out += [f"- [{marks[a['status']]}] {a['assumption']}: {a['evidence']}" for a in s["assumptions"]] + [""]

    sw = s.get("sleep_wake")
    out += [f"## Sleep/wake check: {(sw or {}).get('verdict') or 'no result'}", "", str((sw or {}).get("reason") or ""),
            ""]
    for tp, r in ((sw or {}).get("runs") or {}).items():
        t = r.get("timings_s") or {}
        out += [f"### tensor-parallel {tp}: {r.get('verdict')}" + (f", failed at {r['failed_step']}"
                                                                   if r.get("failed_step") else ""), "",
                "Timings (s): " + ", ".join(f"{k} {v}" for k, v in t.items()), ""]
        mem = {k: v for k, v in (r.get("memory_mib") or {}).items() if k not in ("total", "freed", "residue")}
        if mem:
            gpus = sorted({g for v in mem.values() for g in v}, key=int)
            out += ["| after | " + " | ".join(f"GPU {g} MiB" for g in gpus) + " |",
                    "|---|" + "---|" * len(gpus)] + _mem_rows(mem, str) + [""]

    st = s.get("switch")
    out += [f"## Switch check: {(st or {}).get('verdict') or 'no result'}", "", str((st or {}).get("reason") or ""), ""]
    if st:
        sizing = st.get("light_sizing") or {}
        if sizing:
            kv = sizing.get("kv_cache_memory_bytes")
            out += [f"Light layout: --gpu-memory-utilization {sizing.get('util')}"
                    + (f", --kv-cache-memory-bytes {kv}" if kv else ", KV cache sized by vLLM")
                    + f". Start (s): {st.get('start_s')}.", ""]
        rows = st.get("switches") or []
        if rows:
            out += ["| cycle | switch | stop | drain | reset | sleep | wake | canary | gap s | ok |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
            for r in rows:
                t = r.get("steps_s") or {}
                out.append(f"| {r.get('cycle')} | {r.get('from')} -> {r.get('to')} | " + " | ".join(
                    str(t.get(k, "—")) for k in ("stop", "drain", "reset", "sleep", "wake", "canary"))
                    + f" | {r.get('gap_s', '—')} | {'yes' if r.get('ok') else 'no'} |")
            gpus = sorted({g for r in rows for v in (r.get("memory_mib") or {}).values() for g in v}, key=int)
            out += ["", "Memory per GPU after each step (MiB):", "",
                    "| cycle | switch | step | " + " | ".join(f"GPU {g}" for g in gpus) + " |",
                    "|---|---|---|" + "---|" * len(gpus)]
            for r in rows:
                for step, mem in (r.get("memory_mib") or {}).items():
                    out.append(f"| {r.get('cycle')} | {r.get('from')} -> {r.get('to')} | {step} | "
                               + " | ".join(f"{mem.get(g, 0):,.0f}" for g in gpus) + " |")
            out.append("")
    bad = {k: v for k, v in s["codes"].items() if v not in (0, 1, None)}
    if bad:
        out += ["Checks that did not finish: " + ", ".join(f"{k} (code {v})" for k, v in bad.items()), ""]
    return "\n".join(out)


# -- the job, in the container ----------------------------------------------------------------------------------------

LEFTOVERS = ("vllm serve", "VLLM::", "EngineCore", "sleep_wake_check.py", "switch_check.py")


def leftovers(root: str = "/proc", spare: Sequence[int] = ()) -> List[int]:
    """This container's processes left by a check (engines, their workers, the check itself), never one in `spare`."""
    found = []
    for name in (os.listdir(root) if os.path.isdir(root) else []):
        if name.isdigit() and int(name) not in spare:
            try:
                with open(f"{root}/{name}/cmdline", "rb") as fh:
                    line = fh.read().replace(b"\0", b" ").decode("utf-8", errors="replace")
            except OSError:
                continue
            if any(mark in line for mark in LEFTOVERS):
                found.append(int(name))
    return sorted(found)


def _precheck_impl(params: dict, volume) -> Dict[str, Any]:
    import signal
    import subprocess
    import threading

    p = Params(**params)
    out = pathlib.Path("/vol/runs") / run_name(p)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HOME": "/vol/hf", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "COLUMNS": "200"}
    py = pathlib.Path("/usr/local/bin/engine-python").read_text().strip()
    checks = plan(p, py=py, out=str(out))
    print(render_plan(p, checks, rate(p.gpu) if p.gpu in USD_PER_GPU_HOUR else 0.0), flush=True)
    stop = threading.Event()

    def commit() -> None:
        try:
            volume.commit()
        except Exception as exc:
            print("commit failed:", exc, flush=True)

    def every_minute() -> None:  # the checks write their JSON as they go: keep it on the volume as it comes
        while not stop.wait(60):
            commit()

    def clean() -> None:
        me = os.getpid()
        for pid in leftovers(spare=(me, os.getppid(), 1)):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    threading.Thread(target=every_minute, daemon=True).start()
    codes: Dict[str, Any] = {}
    try:
        for c in checks:
            clean()
            print(f"=== {c.label}: {shlex.join(c.cmd)} ===", flush=True)
            with open(out / f"{c.label}.log", "w", encoding="utf-8") as log:
                proc = subprocess.Popen(c.cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                codes[c.label] = proc.wait(timeout=c.limit_minutes * 60)
            except subprocess.TimeoutExpired:  # SIGTERM first: each check stops its own engines and writes its JSON
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                codes[c.label] = 124
            print((out / f"{c.label}.log").read_text(encoding="utf-8", errors="replace")[-3000:], flush=True)
            clean()
            commit()
    finally:
        stop.set()
    summary = summarize(p, _load(out / "sleep-wake.json"), _load(out / "switch.json"), codes)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summary_md(summary), encoding="utf-8")
    commit()
    files = {}
    for f in sorted(out.iterdir()):
        if f.is_file() and f.suffix in (".json", ".md", ".log") and f.stat().st_size < 5_000_000:
            files[f.name] = f.read_text(encoding="utf-8", errors="replace")
    return {"summary": summary, "files": files}


def _load(path: pathlib.Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_local(result: Dict[str, Any], repo: pathlib.Path = REPO) -> pathlib.Path:
    """The job's files, as it returned them, in this month's sessions directory."""
    session = repo / "benchmarks" / "sessions" / SESSIONS.name / result["summary"]["name"]
    session.mkdir(parents=True, exist_ok=True)
    for name, text in result["files"].items():
        (session / pathlib.Path(name).name).write_text(text, encoding="utf-8")
    return session


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for f in fields(Params):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default,
                        help=HELP.get(f.name, ""))
    ap.add_argument("--hf-secret", default="", help="a Modal secret that sets HF_TOKEN, for a gated model")
    ap.add_argument("--usd-per-gpu-hour", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and its cost (all this command ever does)")
    return ap.parse_args(argv)


def cli(argv: Optional[List[str]] = None) -> int:
    """`python benchmarks/modal_precheck.py`: the dry run, without Modal. `modal run` starts the real one."""
    a = parse(argv)
    p = Params(**{f.name: getattr(a, f.name) for f in fields(Params)})
    try:
        checks, usd = plan(p), rate(p.gpu, a.usd_per_gpu_hour)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(render_plan(p, checks, usd, a.hf_secret))
    if not a.dry_run:
        print("\nNothing was run: python only prints the plan. `modal run benchmarks/modal_precheck.py` runs it.")
    return 0


if modal is not None:
    _D = Params()
    app = modal.App("rigtune-precheck")
    image = modal.Image.from_registry(VLLM_IMAGE, add_python=IMAGE_PYTHON).entrypoint([])
    for _script in SCRIPTS:
        image = image.add_local_file(REPO / "benchmarks" / _script, f"{BENCH}/{_script}", copy=True)
    image = image.run_commands(f"echo {base64.b64encode(INSTALL.encode()).decode()} | base64 -d > /tmp/install.sh "
                               "&& bash /tmp/install.sh")
    volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)

    @app.function(image=image, volumes={"/vol": volume}, gpu=f"L4:{GPUS}", memory=32768,
                  timeout=TIMEOUT_MINUTES * 60)
    def run(params: dict) -> dict:
        return _precheck_impl(params, volume)

    @app.local_entrypoint()
    def main(gpu: str = _D.gpu, model: str = _D.model, sleep_tp: str = _D.sleep_tp, cycles: int = _D.cycles,
             load_seconds: float = _D.load_seconds, light_users: int = _D.light_users,
             heavy_users: int = _D.heavy_users, start_timeout: float = _D.start_timeout, hf_secret: str = "",
             usd_per_gpu_hour: float = 0.0, dry_run: bool = False) -> None:
        values = dict(locals())
        p = Params(**{f.name: values[f.name] for f in fields(Params)})
        checks = plan(p)
        print(render_plan(p, checks, rate(p.gpu, usd_per_gpu_hour or None), hf_secret), flush=True)
        if dry_run:
            return
        opts: Dict[str, Any] = {"gpu": f"{p.gpu}:{GPUS}", "timeout": TIMEOUT_MINUTES * 60}
        if hf_secret:
            opts["secrets"] = [modal.Secret.from_name(hf_secret)]
        t0 = time.monotonic()
        res = run.with_options(**opts).remote(asdict(p))
        session = write_local(res)
        print(f"wrote {session} ({(time.monotonic() - t0) / 60:.0f} min)")
        print(summary_md(res["summary"]))


if __name__ == "__main__":
    sys.exit(cli())
