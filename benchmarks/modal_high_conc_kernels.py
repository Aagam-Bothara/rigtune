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
rigtune --help > /dev/null
'''
image = (modal.Image.from_registry("vllm/vllm-openai:v0.33.0", add_python="3.12")
         .entrypoint([])
         .add_local_dir(REPO, "/src/rigtune", copy=True,
                        ignore=[".git", ".claude", "**/__pycache__", "benchmarks", "tests",
                                "research_notes", "reports", "*.egg-info", "build", "dist"])
         .run_commands(f"echo {base64.b64encode(INSTALL.encode()).decode()} | base64 -d > /tmp/install.sh "
                       "&& bash /tmp/install.sh"))
volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)


@app.function(image=image, volumes={"/vol": volume}, gpu="A100-80GB", timeout=7200)
def run(name: str, model: str, train_jsonl: str, heldout_jsonl: str, levels: str, budget: str,
        repeats: int, check_items: int, endpoint: str, endpoint_key: str) -> dict:
    import json
    import os
    import shutil
    import subprocess

    out = pathlib.Path("/vol/runs") / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    train_path = out / "train.jsonl"
    heldout_path = out / "heldout.jsonl"
    train_path.write_text(train_jsonl, encoding="utf-8")
    heldout_path.write_text(heldout_jsonl, encoding="utf-8")

    home = pathlib.Path("/root/rigtune-home")
    env = {**os.environ, "RIGTUNE_HOME": str(home), "HF_HOME": "/vol/hf", "COLUMNS": "200"}
    if endpoint_key:
        env["EXTERNAL_ENDPOINT_KEY"] = endpoint_key

    def step(label: str, cmd: list) -> int:
        print(f"=== {label}: {' '.join(cmd)} ===", flush=True)
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out / f"{label}.log").write_text(p.stdout, encoding="utf-8")
        print(p.stdout[-4000:], flush=True)
        volume.commit()
        return p.returncode

    rc_cal = step("calibrate", [
        "rigtune", "recalibrate", model, "--backend", "vllm", "--workload", "chat",
        "--workload-file", str(train_path), "--speculative", "all", "--kernel", "auto",
        "--budget", budget,
    ])
    cmp_cmd = [
        "rigtune", "compare", model, "--backend", "vllm", "--workload", "chat",
        "--workload-file", str(train_path), "--eval-workload-file", str(heldout_path),
        "--speculative", "all", "--kernel", "auto", "--budget", budget,
        "--levels", levels, "--repeats", str(repeats), "--bare-stock", "--expert", "--verdict",
        "--out", str(out / "compare"),
    ]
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
    summary = {"name": name, "model": model, "levels": levels, "budget": budget,
               "rc_calibrate": rc_cal, "rc_compare": rc_cmp, "verdict_md": verdict_md}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    return summary


@app.local_entrypoint()
def main(name: str = "hc-kernels-qwen35-9b", gpu: str = "A100-80GB", model: str = "Qwen/Qwen3.5-9B",
         levels: str = "8,32,64", budget: str = "35m", repeats: int = 3, check_items: int = 0,
         endpoint: str = "", endpoint_key_env: str = "") -> None:
    import json
    import os

    train = (REPO / "benchmarks" / "dolly.jsonl").read_text(encoding="utf-8")
    heldout = (REPO / "benchmarks" / "dolly-heldout.jsonl").read_text(encoding="utf-8")
    ep_key = os.environ.get(endpoint_key_env, "") if endpoint_key_env else ""
    fn = run.with_options(gpu=gpu)
    res = fn.remote(name, model, train, heldout, levels, budget, repeats, check_items, endpoint, ep_key)
    out_file = REPO / f"modal_{name}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out_file}")
    if res.get("verdict_md"):
        print(res["verdict_md"])
