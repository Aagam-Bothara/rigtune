"""Phase 4 on SGLang: the vLLM run's load ramp, run on SGLang 0.5.23 beside it, so rigtune is compared with stock
SGLang as it is with stock vLLM. One paid run on 4x A100 80 GB, about 110 minutes, at most 3 h.

  python benchmarks/modal_phase4_sglang.py --dry-run     # the plan, every command and its cost; nothing is run
  modal run --detach benchmarks/modal_phase4_sglang.py --spawn

The plan is benchmarks/modal_phase4.py's, built with engine sglang (Params.engine; _sglang_plan), and run by its
Runner and ContainerOps; this file holds only what differs, the image and the Modal app, so that launching the vLLM
run never builds this image, nor depends on it. In order, kept on the volume under runs/p4s-qwen3.5-9b-a100x4/:
  1. A smoke test: stock SGLang at --tp-size 4 starts and answers one chat request. If not, the run stops there and
     records why.
  2. The vLLM run's own agent traces, from the same generator, seeds and sizes: seed 0 (480 sessions) to calibrate
     on, seeds 4, 5 and 6 (32, 256 and 32) for the ramp's phases.
  3. `rigtune recalibrate MODEL --backend sglang --layout auto --workload long-concurrent --workload-file <trace 0>
     --budget 30m`, as the vLLM run calibrates, on SGLang.
  4. The 8 -> 64 -> 8 load ramp, one server per contender, as the vLLM run's step d: rigtune serve --profile P;
     stock SGLang with tensor parallelism (python -m sglang.launch_server --tp-size 4); and stock SGLang with data
     parallelism behind SGLang's router, sglang-router 0.3.2 (python -m sglang_router.launch_server --dp-size 4
     --router-policy cache_aware). The stock rows run with --enable-cache-report, which only adds the cached-token
     count to each response.

The image is benchmarks/modal_calibrate.py's sglang_image (CUDA 13.0, sglang==0.5.23 from PyPI, rigtune from this repo
in the same Python) with the router added. Why that router: SGLang 0.5.23 (released 30 Oct 2026) launches its router
in its own tests as `python -m sglang_router.launch_router ... --policy cache_aware`; the sglang_router module comes
from the sglang-router package, whose last release, 0.3.2, is what pip gets (its successor `smg` has another module
name, and the new `sgl-router` came after 0.5.23). Its flags were read from its PyPI sdist
(tests/fixtures/sglang_router-0.3.2-cli.json says how).
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import pathlib
import sys
from dataclasses import asdict, fields
from typing import Any, Dict, List, Optional

try:
    import modal
except ImportError:  # the plan, the dry run and the tables need no Modal: the tests and CI import this without it
    modal = None

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent


def _phase4():
    """benchmarks/modal_phase4.py, by path: beside this file here, and in the container (both are in /root)."""
    if "modal_phase4" in sys.modules:
        return sys.modules["modal_phase4"]
    spec = importlib.util.spec_from_file_location("modal_phase4", HERE / "modal_phase4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


phase4 = _phase4()
HOURS = 3.0  # the Modal timeout: about $32 at most; the expected run is about 110 minutes, about $20
# What this run sets differently from modal_phase4.Params; the rest (workload, budget, ramp, limits) is the same.
DEFAULTS = {"name": "p4s-qwen3.5-9b-a100x4", "model": "Qwen/Qwen3.5-9B", "engine": "sglang",
            "contenders": ",".join(phase4.SGLANG_CONTENDERS), "sleep_tp": "", "switch_cycles": 0, "layout_mixes": ""}

SGLANG_BASE = "nvidia/cuda:13.0.1-devel-ubuntu24.04"  # as benchmarks/modal_calibrate.py's sglang_image
SGLANG_PIP = ("sglang==0.5.23", "nvidia-ml-py", "sglang-router==0.3.2")
SGLANG_VERSION, ROUTER_VERSION = "0.5.23", "0.3.2"
# rigtune's flags this run uses: the image refuses to build from a tree whose rigtune lacks one (as modal_phase4's
# SERVE_FLAGS_CHECK does for the vLLM run's).
REQUIRED_FLAGS = {"serve": ("--profile", "--port"),
                  "recalibrate": ("--backend", "--layout", "--workload", "--workload-file", "--budget")}
FLAGS_CHECK = f"""
import sys
from typer.main import get_command
from rigtune.cli import app
commands = get_command(app).commands
missing = [f"rigtune {{name}} {{flag}}" for name, flags in {REQUIRED_FLAGS!r}.items()
           for flag in flags if flag not in {{opt for param in commands[name].params for opt in param.opts}}]
if missing:
    sys.exit("this rigtune has no " + ", ".join(missing) + ": build the image from a tree that has them")
print("rigtune has every flag the SGLang run needs")
"""
# The Python pip_install used (Modal's, which sglang and the router went into), found as modal_phase4's install finds
# the one with vLLM, and every failed import shown, so a build that finds none says why; rigtune goes into it too,
# with the same `rigtune` wrapper, so the cleanup recognises it. The router's January 2026 launcher is run once
# (--help) against SGLang 0.5.23: it imports SGLang's server arguments and server, which may have moved since.
INSTALL = r'''
set -e
PY=""
for p in /usr/local/bin/python /usr/local/bin/python3 /usr/local/bin/python3.12 /usr/bin/python3 "$(command -v python3 2>/dev/null || true)"; do
  if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import sglang, sglang_router"; then PY="$p"; break; fi
done
[ -n "$PY" ] || { echo "no Python here imports sglang and sglang_router"; exit 1; }
"$PY" -c "import sglang, sglang_router; v = (sglang.__version__, sglang_router.__version__); print('sglang', v[0], 'sglang_router', v[1]); assert v == ('SGLANG_VERSION', 'ROUTER_VERSION'), v"
"$PY" -m sglang_router.launch_server --help > /dev/null
"$PY" -m pip install --no-cache-dir /src/rigtune
cat > /usr/local/bin/rigtune <<EOF
#!/bin/sh
exec "$PY" -c "import sys; sys.argv[0] = 'rigtune'; from rigtune.cli import main; main()" "\$@"
EOF
chmod +x /usr/local/bin/rigtune
echo "$PY" > /usr/local/bin/rigtune-python
rigtune --help > /dev/null
"$PY" - <<'PYEOF'
FLAGS_CHECK
PYEOF
'''.replace("SGLANG_VERSION", SGLANG_VERSION).replace("ROUTER_VERSION", ROUTER_VERSION) \
    .replace("FLAGS_CHECK", FLAGS_CHECK.strip())
SCRIPTS = ("measure_endpoint.py", "make_agent_trace.py", "make_sharegpt_sessions.py", "phase4_facts.py")


def params(**over: Any):
    return phase4.Params(**{**DEFAULTS, **over})


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    d = params()
    for name in ("name", "model", "budget", "profile", "ramp", "contenders", "ready_minutes", "phase_minutes"):
        default = getattr(d, name)
        ap.add_argument("--" + name.replace("_", "-"), type=type(default), default=default,
                        help=phase4.HELP.get(name, ""))
    ap.add_argument("--gpu", default="A100-80GB", help="Modal's GPU type")
    ap.add_argument("--hf-secret", default=phase4.HF_SECRET, help="a Modal secret that sets HF_TOKEN; none by default")
    ap.add_argument("--usd-per-gpu-hour", type=float, default=phase4.USD_PER_GPU_HOUR)
    ap.add_argument("--hours", type=float, default=HOURS, help="the Modal function's timeout: the run's cost at worst")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and its cost (all this command ever does)")
    return ap.parse_args(argv)


def cli(argv: Optional[List[str]] = None) -> int:
    """`python benchmarks/modal_phase4_sglang.py`: the dry run, without Modal. `modal run` starts the real one."""
    a = parse(argv)
    phase4._this_repo_first()  # this repo's presets, as the launch path reads them
    try:
        p = params(**{k: getattr(a, k) for k in ("name", "model", "budget", "profile", "ramp", "contenders",
                                                 "ready_minutes", "phase_minutes")})
        steps = phase4.build_plan(p)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(phase4.render_plan(p, steps, a.usd_per_gpu_hour, a.hf_secret, a.gpu, hours=a.hours))
    print(f"This tree: {phase4.source_version()} (recorded in params.json by a real run).")
    if not a.dry_run:
        print("\nNothing was run: python only prints the plan. `modal run benchmarks/modal_phase4_sglang.py` runs it.")
    return 0


if modal is not None:
    app = modal.App("rigtune-phase4-sglang")
    image = (modal.Image.from_registry(SGLANG_BASE, add_python=phase4.IMAGE_PYTHON).entrypoint([])
             .apt_install("libnuma1")
             .pip_install(*SGLANG_PIP)
             .add_local_dir(REPO, "/src/rigtune", copy=True,
                            ignore=[".git", ".claude", "**/__pycache__", "benchmarks", "tests", "research_notes",
                                    "reports", "*.egg-info", "build", "dist"]))
    for _script in SCRIPTS:
        image = image.add_local_file(REPO / "benchmarks" / _script, f"{phase4.BENCH}/{_script}", copy=True)
    image = (image.run_commands(f"echo {base64.b64encode(INSTALL.encode()).decode()} | base64 -d > /tmp/install.sh "
                                "&& bash /tmp/install.sh")
             .add_local_file(HERE / "modal_phase4.py", "/root/modal_phase4.py"))  # the plan and Runner, beside this
    volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)

    @app.function(image=image, volumes={"/vol": volume}, gpu="A100-80GB:4", memory=131072, timeout=int(HOURS * 3600))
    def run(params: dict, source: str = "", retry_failed: bool = False) -> dict:
        return phase4._run_impl(params, volume, source, retry_failed)

    _D = params()

    @app.local_entrypoint()
    def main(name: str = _D.name, model: str = _D.model, budget: str = _D.budget, profile: str = _D.profile,
             ramp: str = _D.ramp, contenders: str = _D.contenders, ready_minutes: float = _D.ready_minutes,
             phase_minutes: float = _D.phase_minutes, gpu: str = "A100-80GB", hf_secret: str = phase4.HF_SECRET,
             usd_per_gpu_hour: float = phase4.USD_PER_GPU_HOUR, hours: float = HOURS, retry_failed: bool = False,
             dry_run: bool = False, spawn: bool = False) -> None:
        phase4._this_repo_first()
        p = params(name=name, model=model, budget=budget, profile=profile, ramp=ramp, contenders=contenders,
                   ready_minutes=ready_minutes, phase_minutes=phase_minutes)
        steps = phase4.build_plan(p)
        print(phase4.render_plan(p, steps, usd_per_gpu_hour, hf_secret, gpu, hours=hours), flush=True)
        if dry_run:
            return
        opts: Dict[str, Any] = {"gpu": f"{gpu}:{p.gpus}", "timeout": int(min(24.0, hours) * 3600)}
        if hf_secret:
            opts["secrets"] = [modal.Secret.from_name(hf_secret)]
        fn = run.with_options(**opts)
        if spawn:  # with `modal run --detach`: a dropped local connection cannot cancel the run
            call = fn.spawn(asdict(p), phase4.source_version(), retry_failed)
            print(f"spawned {call.object_id}; results go to runs/{p.name}/ on the volume (summary.json when done)")
            return
        res = fn.remote(asdict(p), phase4.source_version(), retry_failed)
        for f in phase4.write_local(res):
            print(f"wrote {f}")
        print(phase4.tables(res))


if __name__ == "__main__":
    sys.exit(cli())

assert {f.name for f in fields(phase4.Params)} >= set(DEFAULTS)  # every setting this run changes is one there
