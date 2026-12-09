"""The prefix form end to end on a Modal GPU: `rigtune vllm serve ...` as a user types it, cold and then warm, with the
pick checked against the same command run bare, on held-out prompts. rigtune installed from this repo into vLLM
0.33's own Python, as benchmarks/modal_calibrate.py does.

  modal run benchmarks/modal_dropin.py --name dropin-qwen9b-a100 --gpu A100-80GB --hours 1.25 \
      --command "vllm serve Qwen/Qwen3.5-9B --max-model-len 32768"

Steps, each timed: (1) the drop-in, cold (an empty rigtune home: no profile, no kernel cache), from launch to its
first healthy answer, which includes its calibration under the default 20-minute budget; (2) a load test through it;
(3) `rigtune explain`; (4) the drop-in again, warm (the profile and kernels from step 1), launch to healthy, and the
load test again; (5) the command alone, launch to healthy, and the same load test. The load test is LOAD_USERS
concurrent users sending held-out Dolly prompts (dolly-heldout.jsonl, which calibration never sees) as completions of
LOAD_TOKENS tokens each with ignore_eos, so every run decodes the same amount; output tok/s is tokens over wall time.
Everything goes to runs/<name>/ in the Modal volume "rigtune-triton-cache" (run.log, each server's log, results.json,
rigtune's home without its kernel cache) and comes back in modal_<name>.json.
"""

import base64
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parent.parent
LOAD_USERS, LOAD_REQUESTS, LOAD_TOKENS = 8, 96, 256

app = modal.App("rigtune-dropin")
# The drop-in is rigtune.cli.main (the prefix form), not the typer app modal_calibrate.py's shim calls.
INSTALL = r'''
set -e
PY=""
for p in /usr/bin/python3 /usr/bin/python3.12 /usr/local/bin/python3 /opt/venv/bin/python3; do
  if [ -x "$p" ] && "$p" -c "import vllm" 2>/dev/null; then PY="$p"; break; fi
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
echo "$PY" > /etc/rigtune-python
rigtune --help > /dev/null
'''
image = (modal.Image.from_registry("vllm/vllm-openai:v0.33.0", add_python="3.12")
         .entrypoint([])
         .pip_install("httpx")  # for this function's own Python (Modal's), which drives the load test
         .add_local_dir(REPO, "/src/rigtune", copy=True,
                        ignore=[".git", "**/__pycache__", "benchmarks", "tests", "research_notes", "reports",
                                "*.egg-info", "build", "dist"])
         .run_commands(f"echo {base64.b64encode(INSTALL.encode()).decode()} | base64 -d > /tmp/install.sh "
                       "&& bash /tmp/install.sh"))
volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)


@app.function(image=image, volumes={"/vol": volume}, gpu="A100-80GB", timeout=3600)
def run(name: str, command: str, heldout: str) -> dict:
    import json
    import os
    import shlex
    import shutil
    import subprocess
    import threading
    import time

    import httpx

    out = pathlib.Path("/vol/runs") / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    prompts = [json.loads(line)["prompt"] if line.lstrip().startswith("{") else json.loads(line)
               for line in heldout.splitlines() if line.strip()]
    home = pathlib.Path("/root/rigtune-home")
    env = {**os.environ, "RIGTUNE_HOME": str(home), "HF_HOME": "/vol/hf", "COLUMNS": "200"}
    model = shlex.split(command)[2]
    results: dict = {"command": command, "model": model, "gpu": None, "steps": {}}
    log = open(out / "run.log", "w")

    def say(text: str) -> None:
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    def keep() -> None:
        if home.exists():
            shutil.copytree(home, out / "rigtune-home", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("kernel-cache"))
        (out / "results.json").write_text(json.dumps(results, indent=2))
        volume.commit()

    stop = threading.Event()

    def every_five_minutes() -> None:
        while not stop.wait(300):
            try:
                keep()
            except Exception as exc:  # a failed commit must not end the run
                say(f"commit failed: {exc}")

    threading.Thread(target=every_five_minutes, daemon=True).start()
    results["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                     "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    say(f"gpu: {results['gpu']}")

    def start(argv, tag: str, port: int, timeout_s: float):
        """Launch, wait for a healthy answer on `port`; (process, seconds to healthy or None)."""
        say(f"$ {shlex.join(argv)}")
        fh = open(out / f"{tag}.log", "w")
        proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if proc.poll() is not None:
                say(f"{tag}: exited {proc.returncode} after {time.time() - t0:.0f} s")
                return proc, None
            try:
                if httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=5).status_code == 200:
                    return proc, round(time.time() - t0, 1)
            except httpx.HTTPError:
                pass
            time.sleep(5)
        say(f"{tag}: not healthy after {timeout_s:.0f} s")
        return proc, None

    def halt(proc) -> None:
        import signal

        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        time.sleep(10)  # the GPU's memory back before the next launch

    def load(port: int, tag: str) -> dict:
        """LOAD_USERS users, LOAD_REQUESTS held-out prompts, LOAD_TOKENS each with ignore_eos; after 8 warm-up ones."""
        import concurrent.futures as cf

        def one(prompt: str):
            t = time.time()
            r = httpx.post(f"http://127.0.0.1:{port}/v1/completions", timeout=600, json={
                "model": model, "prompt": prompt, "max_tokens": LOAD_TOKENS, "temperature": 0,
                "ignore_eos": True})
            r.raise_for_status()
            return r.json()["usage"]["completion_tokens"], time.time() - t

        with cf.ThreadPoolExecutor(LOAD_USERS) as pool:
            list(pool.map(one, prompts[:LOAD_USERS]))  # warm-up, not counted
            t0 = time.time()
            done = list(pool.map(one, prompts[LOAD_USERS:LOAD_USERS + LOAD_REQUESTS]))
            wall = time.time() - t0
        tokens = sum(n for n, _ in done)
        lat = sorted(s for _, s in done)
        row = {"users": LOAD_USERS, "requests": len(done), "tokens": tokens, "wall_s": round(wall, 1),
               "tok_s": round(tokens / wall, 1), "latency_p50_s": round(lat[len(lat) // 2], 2)}
        say(f"{tag} load: {row}")
        return row

    dropin = ["rigtune", *shlex.split(command)]
    port = 8000 if "--port" not in command else int(shlex.split(command)[shlex.split(command).index("--port") + 1])
    try:
        # (1)-(3) cold
        proc, ready = start(dropin, "dropin-cold", port, 45 * 60)
        results["steps"]["cold"] = {"ready_s": ready}
        keep()
        if ready is not None:
            results["steps"]["cold"]["load"] = load(port, "cold")
            explain = subprocess.run(["rigtune", "explain", model], capture_output=True, text=True, env=env)
            (out / "explain.txt").write_text(explain.stdout + explain.stderr)
            say(explain.stdout[-3000:])
        halt(proc)
        keep()
        # (4) warm
        proc, ready = start(dropin, "dropin-warm", port, 20 * 60)
        results["steps"]["warm"] = {"ready_s": ready}
        if ready is not None:
            results["steps"]["warm"]["load"] = load(port, "warm")
        halt(proc)
        keep()
        # (5) the command alone
        py = pathlib.Path("/etc/rigtune-python").read_text().strip()
        bare = [str(pathlib.Path(py).with_name("vllm")), *shlex.split(command)[1:]]
        if not pathlib.Path(bare[0]).exists():
            bare = ["vllm", *shlex.split(command)[1:]]
        proc, ready = start(bare, "bare", port, 20 * 60)
        results["steps"]["bare"] = {"ready_s": ready}
        if ready is not None:
            results["steps"]["bare"]["load"] = load(port, "bare")
        halt(proc)
    finally:
        stop.set()
        keep()
    return {"name": name, "results": results,
            "files": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()
                            and "rigtune-home" not in p.parts)}


@app.local_entrypoint()
def main(name: str, command: str, gpu: str = "A100-80GB", hours: float = 1.25) -> None:
    import json
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(REPO / "benchmarks" / "make_dolly_prompts.py"), "--offset", "300",
                        "--out", f"{tmp}/dolly-heldout.jsonl"], check=True)
        heldout = pathlib.Path(tmp, "dolly-heldout.jsonl").read_text(encoding="utf-8")
    result = run.with_options(gpu=gpu, timeout=int(hours * 3600)).remote(name, command, heldout)
    with open(f"modal_{name}.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result["results"], indent=2))
