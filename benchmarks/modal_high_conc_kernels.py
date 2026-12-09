"""High-concurrency + `--kernel auto` + `--speculative all` GPU validation on Modal, with optional head-to-head
comparison against an external OpenAI-compatible endpoint (e.g. Luminal).

  modal run benchmarks/modal_high_conc_kernels.py --name hc-qwen35-9b-a100 --gpu A100-80GB \
      --model Qwen/Qwen3.5-9B --levels 8,32,64 --budget 35m

  # Head-to-head against an external server:
  modal run benchmarks/modal_high_conc_kernels.py --name vs-luminal-qwen3-8b --gpu H100 \
      --model Qwen/Qwen3-8B --levels 8,32 --endpoint luminal=https://... --endpoint-key-env LUMINAL_API_KEY

Runs:
  1. `rigtune recalibrate MODEL --backend vllm --speculative all --kernel auto --workload chat
     --workload-file dolly.jsonl --budget <budget>` (captures prioritized spec ordering, `--kernel auto`
     CUDA-graph/attention/compile candidates, and cgmax-coupled speculation).
  2. `rigtune compare MODEL --backend vllm --workload chat --workload-file dolly.jsonl
     --eval-workload-file dolly-heldout.jsonl --levels <levels> --repeats 3 --bare-stock --expert --verdict
     [--check-answers gsm8k --check-items <N>] [--endpoint ...]`
  Saves results, verdicts, logs, and profile under `/vol/runs/<name>/` and writes `modal_<name>.json` locally.
"""

import base64
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parent.parent

app = modal.App("rigtune-high-conc-kernels")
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
rigtune --help > /dev/null
'''


def _build_image(tag: str) -> modal.Image:
    return (modal.Image.from_registry(f"vllm/vllm-openai:{tag}", add_python="3.12")
            .entrypoint([])
            .add_local_dir(REPO, "/src/rigtune", copy=True,
                           ignore=[".git", ".claude", "**/__pycache__", "benchmarks", "tests",
                                   "research_notes", "reports", "*.egg-info", "build", "dist"])
            .run_commands(f"echo {base64.b64encode(INSTALL.encode()).decode()} | base64 -d > /tmp/install.sh "
                          "&& bash /tmp/install.sh"))


image = _build_image("v0.33.0")
image_qwen4 = _build_image("qwen4")
volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)


def _run_impl(name: str, model: str, train_jsonl: str, heldout_jsonl: str, levels: str, budget: str,
              repeats: int, check_items: int, endpoint: str, endpoint_key: str, workload: str = "chat",
              trust_remote_code: bool = False) -> dict:
    import json
    import os
    import subprocess

    # Kept across a preemption: Modal restarts the function with the same input, and the run picks up from the
    # volume (rigtune's home with its compiled kernels and profiles, and each finished step) rather than over.
    out = pathlib.Path("/vol/runs") / name
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    heldout_path = out / "heldout.jsonl"
    train_path.write_text(train_jsonl, encoding="utf-8")
    heldout_path.write_text(heldout_jsonl, encoding="utf-8")

    home = out / "rigtune-home"
    env = {**os.environ, "RIGTUNE_HOME": str(home), "HF_HOME": "/vol/hf", "COLUMNS": "200"}
    if endpoint_key:
        env["EXTERNAL_ENDPOINT_KEY"] = endpoint_key

    import threading

    stop = threading.Event()

    def every_five_minutes() -> None:  # a run cut off at --hours keeps what it had measured
        while not stop.wait(300):
            try:
                volume.commit()
            except Exception as exc:
                print("commit failed:", exc, flush=True)

    threading.Thread(target=every_five_minutes, daemon=True).start()

    def step(label: str, cmd: list) -> int:
        done = out / f"{label}.done"
        if done.exists():  # finished before a preemption: its log and rigtune's cached profile are on the volume
            print(f"=== {label}: already done before a restart ===", flush=True)
            return int(done.read_text() or 0)
        print(f"=== {label}: {' '.join(cmd)} ===", flush=True)
        with open(out / f"{label}.log", "w", encoding="utf-8") as log:  # written as it runs, committed with the rest
            p = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        print((out / f"{label}.log").read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
        done.write_text(str(p.returncode))
        volume.commit()
        return p.returncode

    cal_cmd = [
        "rigtune", "recalibrate", model, "--backend", "vllm", "--workload", workload,
        "--workload-file", str(train_path), "--speculative", "all", "--kernel", "auto",
        "--budget", budget,
    ]
    if trust_remote_code:
        cal_cmd.append("--trust-remote-code")
    rc_cal = step("calibrate", cal_cmd)
    cmp_cmd = [
        "rigtune", "compare", model, "--backend", "vllm", "--workload", workload,
        "--workload-file", str(train_path), "--eval-workload-file", str(heldout_path),
        "--speculative", "all", "--kernel", "auto", "--budget", budget,
        "--levels", levels, "--repeats", str(repeats), "--bare-stock", "--expert", "--verdict",
        "--out", str(out / "compare"),
    ]
    if trust_remote_code:
        cmp_cmd.append("--trust-remote-code")
    if check_items > 0:
        cmp_cmd += ["--check-answers", "gsm8k", "--check-items", str(check_items)]
    if endpoint:
        cmp_cmd += ["--endpoint", endpoint]
        if endpoint_key:
            cmp_cmd += ["--endpoint-key-env", "EXTERNAL_ENDPOINT_KEY"]
    rc_cmp = step("compare", cmp_cmd)

    verdict_md = ""
    for p in sorted((out / "compare").glob("*.verdict.md")) if (out / "compare").exists() else []:
        verdict_md = p.read_text(encoding="utf-8")
    stop.set()
    summary = {"name": name, "model": model, "levels": levels, "budget": budget,
               "rc_calibrate": rc_cal, "rc_compare": rc_cmp, "verdict_md": verdict_md}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    return summary


@app.function(image=image, volumes={"/vol": volume}, gpu="A100-80GB", timeout=7200)
def run(name: str, model: str, train_jsonl: str, heldout_jsonl: str, levels: str, budget: str,
        repeats: int, check_items: int, endpoint: str, endpoint_key: str, workload: str = "chat",
        trust_remote_code: bool = False) -> dict:
    return _run_impl(name, model, train_jsonl, heldout_jsonl, levels, budget, repeats, check_items,
                     endpoint, endpoint_key, workload, trust_remote_code)


@app.function(image=image_qwen4, volumes={"/vol": volume}, gpu="H100", memory=65536, timeout=14400)
def run_qwen4(name: str, model: str, train_jsonl: str, heldout_jsonl: str, levels: str, budget: str,
              repeats: int, check_items: int, endpoint: str, endpoint_key: str, workload: str = "chat",
              trust_remote_code: bool = True) -> dict:
    return _run_impl(name, model, train_jsonl, heldout_jsonl, levels, budget, repeats, check_items,
                     endpoint, endpoint_key, workload, trust_remote_code)


@app.local_entrypoint()
def main(name: str = "hc-kernels-qwen35-9b", gpu: str = "A100-80GB", model: str = "Qwen/Qwen3.5-9B",
         levels: str = "8,32,64", budget: str = "35m", repeats: int = 3, check_items: int = 0,
         endpoint: str = "", endpoint_key_env: str = "", hours: float = 3.0, workload: str = "chat",
         image_tag: str = "", trust_remote_code: bool = False, spawn: bool = False) -> None:
    import json
    import os
    import subprocess
    import sys
    import tempfile

    # The November sessions' 300 + 300 Dolly prompts, made here as benchmarks/modal_calibrate.py makes them.
    with tempfile.TemporaryDirectory() as tmp:
        for file, offset in (("dolly.jsonl", 0), ("dolly-heldout.jsonl", 300)):
            subprocess.run([sys.executable, str(REPO / "benchmarks" / "make_dolly_prompts.py"), "--offset",
                            str(offset), "--out", f"{tmp}/{file}"], check=True)
        train = pathlib.Path(tmp, "dolly.jsonl").read_text(encoding="utf-8")
        heldout = pathlib.Path(tmp, "dolly-heldout.jsonl").read_text(encoding="utf-8")
    ep_key = os.environ.get(endpoint_key_env, "") if endpoint_key_env else ""
    use_qwen4 = image_tag == "qwen4" or (not image_tag and "qwen4" in model.lower())
    trc = trust_remote_code or use_qwen4
    target = run_qwen4 if use_qwen4 else run
    fn = target.with_options(gpu=gpu, timeout=int(hours * 3600))
    if spawn:  # with `modal run --detach`: submit and return, so a dropped local connection cannot cancel the run
        call = fn.spawn(name, model, train, heldout, levels, budget, repeats, check_items, endpoint, ep_key,
                        workload, trc)
        print(f"spawned {call.object_id}; results go to runs/{name}/ on the volume (summary.json when it is done)")
        return
    res = fn.remote(name, model, train, heldout, levels, budget, repeats, check_items, endpoint, ep_key, workload, trc)
    out_file = REPO / f"modal_{name}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out_file}")
    if res.get("verdict_md"):
        print(res["verdict_md"])
