"""Multi-GPU head-to-head on Modal: rigtune's layout against stock vLLM's own multi-GPU modes, on the same GPUs,
the same agent traffic and the same load generator.

  modal run benchmarks/modal_multigpu.py --name mgpu-qwen3-8b-a100x4 --gpu A100-80GB --gpus 4 \
      --model Qwen/Qwen3-8B --budget 30m

Runs, each step kept on the volume so a preempted run picks up where it stopped:
  0. Agent traces made in the container (benchmarks/make_agent_trace.py): seed 0 to calibrate on, seeds 1..R
     held out, one per repeat, so a repeat never meets the cache its predecessor left. Each holds enough sessions
     for every level (and its re-measure) to run its users: 2 x levels x the top level, and a quarter more.
  1. `rigtune recalibrate MODEL --backend vllm --layout auto --workload <preset> --workload-file seed0 --budget B`:
     the single-GPU search, then replicas, replicas of tensor-parallel engines (TP x DP) and tensor parallelism, at
     the preset's levels, which are the levels measured below.
  2. Each contender alone on all the GPUs, started, measured and stopped in turn:
       stock-tp  `vllm serve MODEL --tensor-parallel-size N`  (stock settings, one engine across every GPU)
       stock-dp  `vllm serve MODEL --data-parallel-size N`    (stock settings, vLLM's own data parallelism and
                                                               load balancing behind one server)
       rigtune   `rigtune serve MODEL --profile <the calibrated profile>`  (never calibrates again)
     The stock servers report cached prompt tokens (--enable-prompt-tokens-details, as rigtune's engines do), so
     prefix reuse is measured for all three. benchmarks/measure_endpoint.py measures each on the held-out traces
     with the same levels and client processes (two per GPU), every GPU's power sampled.
Saves logs, the profile, each contender's results and summary.json under /vol/runs/<name>/ and writes
modal_<name>.json locally.
"""

import base64
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parent.parent

app = modal.App("rigtune-multigpu")
INSTALL = r'''
set -e
PY=""
for p in /usr/bin/python3 /usr/bin/python3.12 /usr/local/bin/python3 /usr/local/bin/python3.12 /opt/venv/bin/python3 "$(command -v python3 2>/dev/null || true)"; do
  if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import vllm" 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || { echo "no Python here imports vllm"; exit 1; }
"$PY" -m pip install --no-cache-dir /src/rigtune \
  || "$PY" -m pip install --no-cache-dir --break-system-packages /src/rigtune \
  || uv pip install --system --python "$PY" /src/rigtune
cat > /usr/local/bin/rigtune <<EOF
#!/bin/sh
exec "$PY" -c "import sys; sys.argv[0] = 'rigtune'; from rigtune.cli import main; main()" "\$@"
EOF
chmod +x /usr/local/bin/rigtune
echo "$PY" > /usr/local/bin/rigtune-python
rigtune --help > /dev/null
command -v vllm > /dev/null || { echo "no vllm command on PATH"; exit 1; }
command -v nvidia-smi > /dev/null || echo "nvidia-smi not in the image; Modal mounts it at run time"
'''

image = (modal.Image.from_registry("vllm/vllm-openai:v0.33.0", add_python="3.12")
         .entrypoint([])
         .add_local_dir(REPO, "/src/rigtune", copy=True,
                        ignore=[".git", ".claude", "**/__pycache__", "benchmarks", "tests", "research_notes",
                                "reports", "*.egg-info", "build", "dist"])
         .add_local_file(REPO / "benchmarks" / "measure_endpoint.py", "/src/bench/measure_endpoint.py", copy=True)
         .add_local_file(REPO / "benchmarks" / "make_agent_trace.py", "/src/bench/make_agent_trace.py", copy=True)
         .run_commands(f"echo {base64.b64encode(INSTALL.encode()).decode()} | base64 -d > /tmp/install.sh "
                       "&& bash /tmp/install.sh"))
volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)

PORT = 9100
CONTENDERS = ("stock-tp", "stock-dp", "rigtune")
HOURS = 5.0  # the worst case of every limit below; a run is expected to take about 2.5 h


def _run_impl(name: str, model: str, n_gpus: int, workload: str, budget: str, repeats: int, contenders: str,
              ready_minutes: float, measure_minutes: float) -> dict:
    import json
    import os
    import signal
    import socket
    import statistics
    import subprocess
    import threading
    import time
    import urllib.request

    out = pathlib.Path("/vol/runs") / name
    out.mkdir(parents=True, exist_ok=True)
    params = {"model": model, "gpus": n_gpus, "workload": workload, "budget": budget, "repeats": repeats}
    recorded = out / "params.json"
    if recorded.exists() and json.loads(recorded.read_text(encoding="utf-8")) != params:
        raise RuntimeError(f"runs/{name} holds a run with other settings ({recorded.read_text()}); use another --name")
    recorded.write_text(json.dumps(params), encoding="utf-8")
    home = out / "rigtune-home"
    env = {**os.environ, "RIGTUNE_HOME": str(home), "HF_HOME": "/vol/hf", "COLUMNS": "200"}
    py = pathlib.Path("/usr/local/bin/rigtune-python").read_text().strip()
    gpus = ",".join(str(i) for i in range(n_gpus))

    levels = subprocess.run([py, "-c", f"from rigtune.calibrate.workload import get_workload; "
                                       f"print(','.join(map(str, get_workload({workload!r}).concurrencies)))"],
                            capture_output=True, text=True, check=True).stdout.strip()
    top, n_levels = max(int(x) for x in levels.split(",")), len(levels.split(","))
    sessions = int(2 * n_levels * top * 1.25)  # each level and its re-measure get sessions of their own

    stop = threading.Event()

    def every_five_minutes() -> None:  # a run cut off keeps what it had measured
        while not stop.wait(300):
            try:
                volume.commit()
            except Exception as exc:
                print("commit failed:", exc, flush=True)

    threading.Thread(target=every_five_minutes, daemon=True).start()

    def done_code(label: str):
        done = out / f"{label}.done"
        return int(done.read_text() or 0) if done.exists() else None

    def mark(label: str, code: int) -> None:
        (out / f"{label}.done").write_text(str(code))
        volume.commit()

    def step(label: str, cmd: list, timeout_s: float) -> int:
        code = done_code(label)
        if code is not None:
            print(f"=== {label}: already done before a restart ===", flush=True)
            return code
        print(f"=== {label}: {' '.join(cmd)} ===", flush=True)
        with open(out / f"{label}.log", "w", encoding="utf-8") as log:
            try:
                code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True,
                                      timeout=timeout_s).returncode
            except subprocess.TimeoutExpired:
                code = 124
        print((out / f"{label}.log").read_text(encoding="utf-8", errors="replace")[-3000:], flush=True)
        mark(label, code)
        return code

    # 0. The traces: seed 0 to calibrate on, the rest held out, one per repeat.
    traces = [out / f"agent-s{seed}.jsonl" for seed in range(repeats + 1)]
    for seed, path in enumerate(traces):
        if not path.exists():  # written whole or not at all: a half file is never reused after a restart
            part = path.with_suffix(".part")
            subprocess.run([py, "/src/bench/make_agent_trace.py", "-n", str(sessions), "--seed", str(seed),
                            "--out", str(part)], check=True)
            part.rename(path)
    volume.commit()

    def kill_gpu_processes() -> None:
        """Every engine and server left from a step: by the ids nvidia-smi lists, and by name, since in a container
        nvidia-smi often lists none (rigtune starts its engines in sessions of their own, so a killed calibration
        can leave one holding the GPUs)."""
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                           text=True)
        for pid in (int(x) for x in q.stdout.split() if x.strip().isdigit()):
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        for pattern in ("vllm serve", "vllm.entrypoints", "EngineCore", "rigtune serve", "rigtune recalibrate"):
            subprocess.run(["pkill", "-9", "-f", pattern], capture_output=True)

    def gpus_free(timeout_s: float = 180.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
            used = [int(x) for x in q.stdout.split() if x.strip().isdigit()]
            with socket.socket() as s:
                port_free = s.connect_ex(("127.0.0.1", PORT)) != 0
            if used and max(used) < 1024 and port_free:
                return True
            time.sleep(5)
        return False

    def ready(p: subprocess.Popen, deadline: float) -> str:
        while time.monotonic() < deadline:
            if p.poll() is not None:
                return f"exited with code {p.returncode}"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                    if r.status == 200:
                        return "ready"
            except Exception:
                pass
            time.sleep(5)
        return f"not ready after {ready_minutes:g} min"

    def contend(label: str, server: list) -> int:
        code = done_code(label)
        if code is not None:
            print(f"=== {label}: already measured before a restart ===", flush=True)
            return code
        kill_gpu_processes()  # nothing of an earlier contender may hold a GPU or the port
        if not gpus_free():  # not marked done: a restart tries it again
            print(f"=== {label}: GPUs or port {PORT} still busy after a cleanup; not measured ===", flush=True)
            return 5
        print(f"=== {label}: {' '.join(server)} ===", flush=True)
        log = open(out / f"{label}-server.log", "w", encoding="utf-8")
        p = None
        try:
            p = subprocess.Popen(server, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state = ready(p, time.monotonic() + ready_minutes * 60)
            if state != "ready":
                print(f"=== {label}: {state} ===", flush=True)
                code = 3
            else:
                measure = [py, "/src/bench/measure_endpoint.py", "--label", label, "--url",
                           f"http://127.0.0.1:{PORT}", "--model", model, "--workload", workload, "--levels", levels,
                           "--gpus", gpus, "--clients", str(2 * n_gpus), "--out", str(out / f"{label}.json")]
                for path in traces[1:]:
                    measure += ["--workload-file", str(path)]
                try:
                    code = subprocess.run(measure, env=env, timeout=measure_minutes * 60).returncode
                except subprocess.TimeoutExpired:
                    code = 124
        except Exception as exc:
            print(f"=== {label}: {type(exc).__name__}: {exc} ===", flush=True)
            code = 6
        finally:
            if p is not None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                    p.wait(timeout=90)
                except Exception:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except Exception:
                        pass
            kill_gpu_processes()  # engines a server started in process groups of their own
            log.close()
        print((out / f"{label}-server.log").read_text(encoding="utf-8", errors="replace")[-2000:], flush=True)
        mark(label, code)
        return code

    # 1. rigtune's calibration, at the preset's levels, on trace 0.
    common = ["--backend", "vllm", "--layout", "auto", "--workload", workload, "--workload-file", str(traces[0]),
              "--budget", budget]
    codes = {"calibrate": step("calibrate", ["rigtune", "recalibrate", model, *common], timeout_s=2.0 * 3600)}
    kill_gpu_processes()  # whatever a calibration cut off at its limit left running
    # The --layout auto profile (the single-GPU search's own may be cached beside it), the newest if several.
    profile_path, data = None, {}
    for f in sorted((home / "profiles").rglob("*.json") if (home / "profiles").exists() else [],
                    key=lambda f: f.stat().st_mtime):
        try:
            candidate = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(candidate, dict) and candidate.get("layout") == "auto":
            profile_path, data = f, candidate
    layout = {}
    if profile_path is not None:
        cfg = data.get("config") or {}
        layout = {"profile": str(profile_path), "layout": data.get("layout"), "replicas": data.get("replicas"),
                  "tp": cfg.get("tp"), "batch": cfg.get("batch"), "disagg": data.get("disagg") is not None,
                  "served_concurrency": data.get("served_concurrency"), "notes": data.get("notes", [])[-6:]}
    print("=== rigtune's pick:", json.dumps(layout, indent=1), flush=True)

    # 2. The contenders.
    stock = ["--port", str(PORT), "--enable-prompt-tokens-details"]
    servers = {
        "stock-tp": ["vllm", "serve", model, "--tensor-parallel-size", str(n_gpus), *stock],
        "stock-dp": ["vllm", "serve", model, "--data-parallel-size", str(n_gpus), *stock],
        "rigtune": ["rigtune", "serve", model, "--profile", str(profile_path), "--port", str(PORT)],
    }
    for label in [c.strip() for c in contenders.split(",") if c.strip()]:
        if label not in servers:
            raise ValueError(f"unknown contender {label!r}: {', '.join(CONTENDERS)}")
        if label == "rigtune" and (codes["calibrate"] != 0 or profile_path is None):
            print("=== rigtune: calibration failed or left no profile; not measured ===", flush=True)
            codes[label] = None
            continue
        codes[label] = contend(label, servers[label])

    def median(values):
        values = [v for v in values if v is not None]
        return statistics.median(values) if values else None

    table = {}
    for label in servers:
        f = out / f"{label}.json"
        if not f.exists():
            continue
        runs = json.loads(f.read_text(encoding="utf-8"))["runs"]
        per_level = {}
        for lvl in levels.split(","):
            got = [m for m in (r["metrics"]["by_concurrency"].get(lvl) for r in runs) if m]
            if got:
                per_level[lvl] = {
                    "tok_s": median(m["tok_s"] for m in got),
                    "ttft_ms": median(m["ttft_ms"] for m in got),
                    "ttft_p95_ms": median(m.get("ttft_p95_ms") for m in got),
                    "mean_in_flight": median(m.get("mean_in_flight") for m in got),
                    "prefix_reuse": median(m.get("prefix_reuse") for m in got),
                    "prefix_reuse_later": median(m.get("prefix_reuse_later") for m in got),
                    "reuse_source": sorted({m.get("reuse_source") for m in got}),
                    "joules_per_token": median(m.get("joules_per_token") for m in got),
                    "failed": sum(m["failed"] for m in got), "requests": sum(m["requests"] for m in got),
                }
        table[label] = per_level
    stop.set()
    summary = {"name": name, "model": model, "gpus": n_gpus, "workload": workload, "levels": levels,
               "sessions_per_trace": sessions, "budget": budget, "repeats": repeats, "codes": codes,
               "rigtune_pick": layout, "per_level_median": table}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    return summary


@app.function(image=image, volumes={"/vol": volume}, gpu="A100-80GB:4", memory=131072, timeout=int(HOURS * 3600))
def run(name: str, model: str, n_gpus: int, workload: str, budget: str, repeats: int, contenders: str,
        ready_minutes: float, measure_minutes: float) -> dict:
    return _run_impl(name, model, n_gpus, workload, budget, repeats, contenders, ready_minutes, measure_minutes)


@app.local_entrypoint()
def main(name: str = "mgpu-qwen3-8b", gpu: str = "A100-80GB", gpus: int = 4, model: str = "Qwen/Qwen3-8B",
         workload: str = "long-concurrent", budget: str = "30m", repeats: int = 3,
         contenders: str = ",".join(CONTENDERS), hours: float = HOURS, ready_minutes: float = 15.0,
         measure_minutes: float = 40.0, spawn: bool = False) -> None:
    import json

    fn = run.with_options(gpu=f"{gpu}:{gpus}", timeout=int(hours * 3600))
    args = (name, model, gpus, workload, budget, repeats, contenders, ready_minutes, measure_minutes)
    if spawn:  # with `modal run --detach`: a dropped local connection cannot cancel the run
        call = fn.spawn(*args)
        print(f"spawned {call.object_id}; results go to runs/{name}/ on the volume (summary.json when it is done)")
        return
    res = fn.remote(*args)
    out_file = REPO / f"modal_{name}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out_file}")
    print(json.dumps({"rigtune_pick": res["rigtune_pick"], "per_level_median": res["per_level_median"]}, indent=2))
