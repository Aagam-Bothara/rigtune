"""Local entry point and Modal supervisor for the paid 0.8 pilot (PLAN-0.8.md, "Paid pilot proposal").

Two separately approved runs on one RTX PRO 6000 Blackwell Server Edition: the base pilot (modal_pilot08.py, 125
minutes at most) and the MoE block (modal_moe08.py, 30 minutes at most). The pattern is benchmarks/gpu07.py's on
the 0.7 test branch: one budget, a single-use container that is never retried, an independent watchdog around the
worker, scanned and scrubbed incremental checkpoints on the results volume, and the Hugging Face token only from the
Modal secret. Dry runs import no Modal and use rigtune's own code against stand-in engines.

    python -m benchmarks.modal_pilot08 --dry-run                 # the whole flow, offline, about a second
    python -m benchmarks.modal_pilot08 --dry-run --fault timeout # rehearse one failure (see FAULTS)
    python -m benchmarks.modal_pilot08 --execute                 # paid: starts the GPU (needs approval)

A paid run first fetches the pinned weights, tokenizer and reports into the volume in a CPU-only function, so no GPU
minute is spent downloading, then starts the GPU function detached: it runs to its cap or its end even if this
machine sleeps or loses its connection, and its results are pulled from the volume afterwards (GPU-0.8.md).
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import importlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "rigtune-triton-cache"
SECRET = "rigtune-07-hub"
GRACE = 45  # leave time to reap processes, scan and commit before the Modal timeout
INTERVAL = 180
GPU_RATE = {"RTX-PRO-6000": .000942}  # https://modal.com/pricing, checked 17 December 2026
CPU, RAM = .0000131, .00000222  # one physical core and one GiB, per second
# Failures a dry run can rehearse, each injected into that run's stand-ins (modal_pilot08.py, modal_moe08.py).
FAULTS = {"pilot": ("telemetry", "timeout", "start", "overrun"), "moe": ("table", "timeout", "start")}
FILES = ("gpu08.py", "modal_pilot08.py", "modal_moe08.py", "pilot08_labels.py", "pilot08_system.txt")


@dataclass(frozen=True)
class Plan:
    gpu: str
    cpu: int
    gib: int
    hours: float

    def rate(self) -> float:
        return GPU_RATE[self.gpu] + CPU * self.cpu + RAM * self.gib

    def seconds(self, hours: float) -> int:
        return math.floor(3600 * hours)

    def cost(self, hours: float) -> float:
        return self.seconds(hours) * self.rate()

    def options(self, hours: float) -> dict:
        mib = self.gib * 1024
        return dict(gpu=self.gpu, cpu=(self.cpu, self.cpu), memory=(mib, mib), timeout=self.seconds(hours),
                    startup_timeout=600, retries=0, max_containers=1, single_use_containers=True)


# The base pilot: 10 min setup, two searches each with 4 min of rigtune's own overhead beyond its budget, 68 min of
# validation and the watchdog's grace, 7,905 of 8,100 s.
# The MoE block: setup, five 400 s trials, 10 min of tuning and the grace, 2,795 of 2,820 s.
PLANS = {"pilot": Plan("RTX-PRO-6000", 10, 128, 135 / 60), "moe": Plan("RTX-PRO-6000", 10, 128, 47 / 60)}
# The CPU-only fetch before each GPU run: 2 cores, 8 GiB, at most 30 minutes.
FETCH_CPU, FETCH_GIB, FETCH_S = 2, 8, 1800
STARTUP_S = 600  # Modal's container start-up allowance, outside the execution cap
LATE_S = 3600  # a GPU run that starts this long after it was submitted is refused: nobody is waiting for it


def fetch_cost() -> float:
    return FETCH_S * (CPU * FETCH_CPU + RAM * FETCH_GIB)


def worst_case(kind: str, hours: float) -> float:
    """What a run can cost at most in compute: the fetch at its cap, and the GPU run's start-up allowance on top of
    its execution cap (start-up is outside the cap, https://modal.com/docs/guide/timeouts)."""
    plan = PLANS[kind]
    return fetch_cost() + (plan.seconds(hours) + STARTUP_S) * plan.rate()


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    part.replace(path)


@dataclass
class Job:
    kind: str
    dry: bool
    out: Path
    deadline: float
    env: dict
    fault: Optional[str] = None

    def left(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def save(self, progress) -> None:
        _write(self.out / "progress.json", progress)


# Defense in depth for framework diagnostics; exact secret values are also removed by value.
_KEY = re.compile(
    r"""(?i)((?:--)?\b(?:hf[-_]?(?:token|account)|api[-_]?key|access[-_]?token|password|"""
    r"""authorization|x-amz-(?:credential|signature|security-token))\b["']?\s*(?:[:=,]|\s)\s*"""
    r"""["']?(?:bearer\s+|basic\s+)?)([^"'\s,;&}\]]+)""")
_TOKEN = re.compile(r"(?i)(?:hf_[a-z0-9]{12,}|sk-[a-z0-9_-]{12,}|gh[pousr]_[a-z0-9_]{12,}|"
                    r"bearer[ \t]+[a-z0-9._~+/=-]+|https?://[^\s/@]+:[^\s/@]+@)")


def scrub(text: str, private) -> str:
    for item in private:
        if item:
            text = re.sub(re.escape(item), "[redacted]", text, flags=re.IGNORECASE)

    def redact(match):
        return match[0] if match[2] in ("null", "true", "false") else match[1] + "[redacted]"

    return _TOKEN.sub("[redacted]", _KEY.sub(redact, text))


def snapshot(raw: Path, safe: Path, private, final: bool) -> None:
    """Copy results to the volume, scrubbed on the way: never copy first and scrub in place, since a volume may
    commit between writes. Weights, caches (rigtune's kernel-cache among them) and anything but text results are left
    behind. A file that cannot be read whole (cut short, unreadable, renamed away) is skipped, and on the final copy
    named in snapshot-skipped.json, so one bad file never turns a finished run into a failure."""
    safe.mkdir(parents=True, exist_ok=True)
    skipped = []
    for src in raw.rglob("*"):
        rel = src.relative_to(raw)
        if (src.suffix.lower() not in {".json", ".jsonl", ".md", ".txt", ".log", ".csv"}
                or not src.is_file() or src.is_symlink() or scrub(str(rel), private) != str(rel)):
            continue
        if any(part in rel.parts for part in ("kernel-cache", "kernels", ".cache", "__pycache__", "triton",
                                              "torchinductor", "hf", "prompts")):
            continue
        dest = safe / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        try:
            if src.suffix == ".json":
                data = src.read_text(encoding="utf8")
                json.loads(data)  # only complete objects, never half a private reference
                clean = scrub(data, private)
                json.loads(clean)
                tmp.write_text(clean, encoding="utf8")
            else:
                with src.open(encoding="utf8", errors="replace") as lines, tmp.open("w", encoding="utf8") as out:
                    for line in lines:
                        if final or line.endswith("\n"):
                            out.write(scrub(line, private))
            tmp.replace(dest)
        except (ValueError, OSError):  # cut short, unreadable, or renamed while read
            tmp.unlink(missing_ok=True)
            if final:
                skipped.append(scrub(str(rel), private))
    if final and skipped:
        _write(safe / "snapshot-skipped.json", {"skipped": sorted(skipped),
                                                "why": "could not be read whole when the run ended"})


def worker_cmd(kind: str) -> list:
    python = Path("/usr/local/bin/rigtune-python").read_text().strip()
    return [python, "-u", "-m", "benchmarks.gpu08", "_worker", kind]


def _module(kind: str):
    return importlib.import_module(f"benchmarks.modal_{kind}08")


def _worker(kind: str) -> None:
    out = Path(os.environ["RIGTUNE_JOB_OUT"])
    job = Job(kind, False, out, float(os.environ["RIGTUNE_JOB_DEADLINE"]), dict(os.environ))
    result = _module(kind).run(job)
    _write(out / "result.json", result)


def _stop(p: subprocess.Popen) -> None:
    if os.name != "posix":
        if p.poll() is None:
            p.kill()
        p.wait(timeout=5)
        return
    with contextlib.suppress(ProcessLookupError):  # its own session: never a global pkill
        os.killpg(p.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(timeout=5)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid, signal.SIGKILL)
    p.wait(timeout=5)


def _failure(reason: str, status: str = "INCONCLUSIVE") -> dict:
    return dict(status=status, summary=reason)


def supervise(kind: str, out: Path, seconds: float, commit) -> dict:
    """An independent watchdog around the worker, so a hung engine call still ends in a saved, scrubbed result."""
    deadline = time.monotonic() + seconds - GRACE

    def finish(result):
        _write(out / "summary.json", result)
        commit()
        return result

    if deadline <= time.monotonic():
        return finish(_failure("deadline exhausted before launch"))
    private = tuple(v for v in (os.environ.get("HF_TOKEN"), os.environ.get("HF_ACCOUNT")) if v)
    _write(out / "summary.json", _failure("interrupted or still running, see progress.json"))
    commit()
    with tempfile.TemporaryDirectory() as root:
        raw = Path(root) / "results"
        raw.mkdir()
        # Hub caches and rigtune's home stay off the volume; weights are cached on it under hf/hub, which holds no
        # account name for this public model.
        env = dict(os.environ, RIGTUNE_JOB_OUT=str(raw), RIGTUNE_JOB_DEADLINE=str(deadline),
                   HF_HOME=str(Path(root) / "hf"), RIGTUNE_HOME=str(raw / "home"), COLUMNS="180",
                   HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUNBUFFERED="1", HF_HUB_CACHE="/vol/hf/hub")
        with (raw / "worker.log").open("wb") as log:
            proc = subprocess.Popen(worker_cmd(kind), env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=os.name == "posix")
            try:
                while (left := deadline - time.monotonic()) > 0:
                    try:
                        proc.wait(timeout=min(INTERVAL, left))
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() < deadline:
                            snapshot(raw, out, private, final=False)
                            try:
                                commit()
                            except Exception:  # an open file can delay a commit; the first and last are mandatory
                                _write(out / "checkpoint-warning.json", {"retry": "at next checkpoint"})
                expired = time.monotonic() >= deadline
            finally:
                _stop(proc)
        snapshot(raw, out, private, final=True)
        if expired:
            return finish(_failure("hard stop, see saved progress and logs"))
        if proc.returncode or not (out / "result.json").exists():
            return finish(_failure(f"worker exited {proc.returncode}, see scanned logs", "FAIL"))
        report = json.loads((out / "result.json").read_text(encoding="utf8"))
        if (not isinstance(report, dict) or report.get("status") not in {"PASS", "FAIL", "INCONCLUSIVE"}
                or not isinstance(report.get("summary"), str)):
            return finish(_failure("malformed result"))
        return finish(report)


def _fetch_image(modal):
    """No engine and no GPU: rigtune (for its list of the files vLLM loads) and the Hub client."""
    image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", "pyarrow")
    for file in ("pyproject.toml", "README.md"):
        image = image.add_local_file(ROOT / file, f"/src/rigtune/{file}", copy=True)
    image = image.add_local_dir(ROOT / "rigtune", "/src/rigtune/rigtune", copy=True,
                                ignore=["**/__pycache__", "*.pyc", ".env"])
    for file in FILES:
        image = image.add_local_file(ROOT / "benchmarks" / file, "/root/benchmarks/" + file, copy=True)
    return image.run_commands("pip install --no-cache-dir /src/rigtune && touch /root/benchmarks/__init__.py")


def _image(modal):
    image = modal.Image.from_registry("vllm/vllm-openai:v0.33.0", add_python="3.12").entrypoint([])
    for file in ("pyproject.toml", "README.md"):
        image = image.add_local_file(ROOT / file, f"/src/rigtune/{file}", copy=True)
    image = image.add_local_dir(ROOT / "rigtune", "/src/rigtune/rigtune", copy=True,
                                ignore=["**/__pycache__", "*.pyc", ".env"])
    for file in FILES:
        image = image.add_local_file(ROOT / "benchmarks" / file, "/root/benchmarks/" + file, copy=True)
    install = r'''
set -eu
touch /root/benchmarks/__init__.py
PY=""
for p in /usr/bin/python3 /usr/bin/python3.12 /usr/local/bin/python3 /usr/local/bin/python3.12 /opt/venv/bin/python3 \
  "$(command -v python3 || true)"; do
  if [ -x "$p" ] && "$p" -c "import vllm" 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || { echo "engine Python unavailable"; exit 1; }
"$PY" -m pip install --no-cache-dir /src/rigtune pyarrow \
  || "$PY" -m pip install --no-cache-dir --break-system-packages /src/rigtune pyarrow \
  || uv pip install --system --python "$PY" /src/rigtune pyarrow
echo "$PY" > /usr/local/bin/rigtune-python
cat > /usr/local/bin/rigtune <<EOF
#!/bin/sh
exec "$PY" -c "import sys; sys.argv[0]='rigtune'; from rigtune.cli import main; main()" "\$@"
EOF
chmod +x /usr/local/bin/rigtune
rigtune --help >/dev/null
cd /root
"$PY" -c "from importlib.metadata import version; assert version('vllm') == '0.33.0'; import benchmarks.modal_pilot08, benchmarks.modal_moe08"
'''
    payload = base64.b64encode(install.encode()).decode()
    return image.run_commands(f"echo {payload} | base64 -d > /tmp/install.sh && bash /tmp/install.sh")


def fetch(kind: str, folder: str) -> dict:
    """Runs in the CPU image before the GPU starts: the pinned weights, tokenizer and reports into the volume's Hub
    cache. READY or a safe failure; the GPU function is started only on READY."""
    import modal

    os.chdir("/root")
    volume = modal.Volume.from_name(VOLUME)
    out = Path("/vol/runs") / folder
    out.mkdir(parents=True, exist_ok=True)
    private = tuple(v for v in (os.environ.get("HF_TOKEN"), os.environ.get("HF_ACCOUNT")) if v)
    try:
        result = _module(kind).prefetch("/vol/hf/hub", token=os.environ.get("HF_TOKEN") or None)
    except Exception as exc:  # the text can carry a URL or a header: only the kind of failure is kept
        result = _failure(f"fetch failed ({type(exc).__name__})", "FAIL")
    result = json.loads(scrub(json.dumps(result), private))
    _write(out / "fetch.json", result)
    volume.commit()
    return result


def execute(kind: str, folder: str, seconds: float, submitted: Optional[float] = None) -> dict:
    """Runs in the image. Modal imports this module there; client bytecode is never unpickled. The run's clock starts
    here, on the container's own clock, when the function starts, as Modal's execution timeout does: queueing and
    container start-up, which the timeout does not count, never come out of the run's time."""
    started = time.monotonic()
    import modal

    os.chdir("/root")
    volume = modal.Volume.from_name(VOLUME)
    out = Path("/vol/runs") / folder
    if (out / "summary.json").exists():
        return _failure("run interrupted or duplicate, see prior snapshot")
    out.mkdir(parents=True, exist_ok=True)
    if submitted is not None and time.time() - submitted > LATE_S:
        late = _failure(f"not run: the GPU started {(time.time() - submitted) / 60:.0f} min after it was submitted, "
                        f"over the {LATE_S // 60} min limit")
        _write(out / "summary.json", late)
        volume.commit()
        return late
    try:
        return supervise(kind, out, seconds - (time.monotonic() - started), volume.commit)
    except Exception:  # an exception can carry a command or header: never echo it
        result = _failure("supervisor, scan or checkpoint failure, inspect last saved snapshot", "FAIL")
        _write(out / "summary.json", result)
        volume.commit()
        return result


def launch(kind: str, hours: float, folder: str) -> dict:
    """Fetch on a CPU, then start the single-use GPU function detached. Only when a paid run was asked for."""
    import modal

    app = modal.App(f"rigtune-08-{kind}")
    volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
    secrets = [modal.Secret.from_name(SECRET, required_keys=["HF_TOKEN"])]
    fetcher = app.function(image=_fetch_image(modal), volumes={"/vol": volume}, include_source=False,
                           cpu=(FETCH_CPU, FETCH_CPU), memory=(FETCH_GIB * 1024,) * 2, timeout=FETCH_S,
                           retries=0, max_containers=1, single_use_containers=True, secrets=secrets)(fetch)
    opts = PLANS[kind].options(hours)
    opts["secrets"] = secrets
    remote = app.function(image=_image(modal), volumes={"/vol": volume}, include_source=False, **opts)(execute)
    with app.run(detach=True):
        ready = fetcher.remote(kind, folder)  # no GPU is held while this runs
        if ready.get("status") != "READY":
            return _failure(f"not started: {ready.get('summary', 'the fetch failed')}", ready.get("status", "FAIL"))
        # The run's clock starts in the container (execute). Modal may start a preempted input again whatever
        # `retries` says; what stops that second start from running the pilot again is execute's guard on the
        # run's summary.json, which supervise writes and commits within seconds of starting. A restart that is
        # refused still pays its container start-up, up to STARTUP_S (about $0.81). Detached: the run goes on if
        # this machine sleeps or disconnects.
        call = remote.spawn(kind, folder, opts["timeout"], time.time())
        return {"status": "SUBMITTED", "call": call.object_id,
                "summary": f"running detached as {call.object_id}; results in {VOLUME}/runs/{folder}"}


def _norm(key: str) -> str:
    return re.sub(r"[^a-z]", "", key.lower())


def running_apps(name: str) -> Optional[list]:
    """The ids of Modal apps called `name` that have not stopped, from `modal app list --json` (no cost); None when
    the list cannot be read, which refuses a launch as surely as a running app does."""
    try:
        # Through this Python, so a Modal installed here works even when its script is not on PATH.
        out = subprocess.run([sys.executable, "-m", "modal", "app", "list", "--json"], capture_output=True, text=True,
                             timeout=60)
        rows = json.loads(out.stdout) if out.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if not isinstance(rows, list):
        return None
    found, labelled = [], 0
    for row in rows:
        row = {_norm(k): v for k, v in row.items()} if isinstance(row, dict) else {}
        label = row.get("description") or row.get("name")
        labelled += label is not None
        state = str(row.get("state") or "").lower()
        if label == name and not state.startswith("stopp"):
            found.append(row.get("appid") or row.get("id") or "?")
    if rows and not labelled:  # rows, but no column it knows as an app's name: a renamed column fails closed
        return None
    return found


def _stop_hint(kind: str) -> str:
    return f"If a GPU run started, stop it: modal app list, then modal app stop <the id of rigtune-08-{kind}>"


def _dry(kind: str, run, seconds: float, fault: Optional[str]) -> dict:
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "results"
        out.mkdir()
        env = {"HF_HOME": str(Path(tmp) / "hf"), "RIGTUNE_HOME": str(out / "home"), "HF_HUB_OFFLINE": "1",
               "RIGTUNE_ENGINE_PROBE": "off"}
        with patch.dict(os.environ, env):
            report = run(Job(kind, True, out, time.monotonic() + seconds - GRACE, env, fault))
        _write(out / "result.json", report)
        snapshot(out, Path(tmp) / "checked", (), final=True)
        return json.loads((Path(tmp) / "checked/result.json").read_text(encoding="utf8"))


def main(kind: str, run, argv=None) -> int:
    plan = PLANS[kind]
    ap = argparse.ArgumentParser(allow_abbrev=False, description=f"0.8 pilot, {kind}: local stand-ins or the paid run")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="local stand-ins: no Modal, GPU, network or cost")
    mode.add_argument("--execute", action="store_true", help="start the paid run on Modal (needs approval)")
    ap.add_argument("--hours", type=float, default=plan.hours, help=f"execution cap, at most {plan.hours:g}")
    ap.add_argument("--fault", choices=FAULTS[kind], help="dry run only: rehearse this failure")
    args = ap.parse_args(argv)
    if not 0 < args.hours <= plan.hours or plan.seconds(args.hours) <= GRACE:
        ap.error(f"allow more than {GRACE}s and at most {plan.hours:g}h")
    if args.fault and not args.dry_run:
        ap.error("--fault only rehearses a failure in a dry run")
    folder = f"08-{kind}-{uuid.uuid4().hex[:12]}"
    label = "DRY RUN (simulated)" if args.dry_run else f"{VOLUME}/runs/{folder}"
    print(f"{label} 1x {plan.gpu} Server Edition, {plan.cpu} CPU, {plan.gib} GiB, {args.hours * 60:g} min cap, "
          f"compute estimate USD {plan.cost(args.hours):.2f} (at ${plan.rate():.8f}/s); worst case with the "
          f"CPU fetch and the {STARTUP_S} s start-up allowance USD {worst_case(kind, args.hours):.2f}")
    if args.dry_run:
        report = _dry(kind, run, plan.seconds(args.hours), args.fault)
    else:
        try:
            reason = _module(kind).precheck()  # on this machine, before anything paid
        except Exception as exc:
            reason = f"could not check the model's Hub revision ({type(exc).__name__})"
        if not reason:  # a second run of this command must never pay for a second run
            running = running_apps(f"rigtune-08-{kind}")
            if running is None:
                reason = "could not list the running Modal apps (is the modal CLI installed and logged in?)"
            elif running:
                reason = (f"rigtune-08-{kind} is already running ({', '.join(map(str, running))}): wait for it, or "
                          f"stop it with modal app stop <id>")
        if reason:
            print(f"NOT STARTED  {reason}", flush=True)
            return 1
        try:
            report = launch(kind, args.hours, folder)
        except Exception:
            report = _failure("Modal setup, execution or timeout failure, check the volume for progress. "
                              + _stop_hint(kind), "FAIL")
    print(f"{report['status']}  {report['summary']}", flush=True)
    if report["status"] == "SUBMITTED":
        print(f"Pull when it ends: modal volume get {VOLUME} runs/{folder} .  To stop it early: modal app list, "
              f"then modal app stop <the id of rigtune-08-{kind}>")
        return 0
    return int(report["status"] != "PASS")


if __name__ == "__main__" and sys.argv[1:2] == ["_worker"]:
    _worker(*sys.argv[2:])
