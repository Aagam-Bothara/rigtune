"""Phase 4 on Modal: one paid run on 4x A100 80 GB. It checks whether a vLLM engine can sleep beside another on the
same GPUs, measures rigtune's priority scheduler against FIFO under a background flood, and ramps the load
8 -> 64 -> 8 on rigtune and on stock vLLM's two multi-GPU modes.

  python benchmarks/modal_phase4.py --dry-run          # the plan, every command and its cost; nothing is run
  modal run --detach benchmarks/modal_phase4.py --name p4-qwen3-8b-a100x4 --spawn
  modal run benchmarks/modal_phase4.py --profile /vol/runs/mgpu-qwen3-8b-a100x4   # serve 13 Dec's calibration

A new file beside benchmarks/modal_multigpu.py, which stays as it ran on 13 Dec. As there, each server runs alone on
the same GPUs and is measured by benchmarks/measure_endpoint.py on agent traces (benchmarks/make_agent_trace.py)
that calibration never saw. Every finished step is kept on the volume, so a preempted run picks up where it stopped.
In order:
  a. benchmarks/sleep_wake_check.py at tensor-parallel 2 and 4: can an engine sleep while a second one runs on the
     same GPUs, and wake again? Its verdict, "sleep" or "restart", is recorded, and gates step g.
  g. Only when step a said "sleep": benchmarks/switch_check.py switches the GPUs between the heavy layout (two
     TP=2 engines) and the light one (one TP=4 engine) under load, --switch-cycles times, by sleeping one layout
     and waking the other: every step's time, the gap, memory, the canary after each wake, and its own verdict.
     It runs right after step a, since neither needs a calibration.
  b. `rigtune recalibrate MODEL --backend vllm --layout auto` on trace 0, as modal_multigpu.py runs it, unless
     --profile names a profile on the volume (or a run directory holding one) to serve instead.
  c. The scheduler arm: `rigtune serve MODEL --profile P --max-in-flight N --queue-timeout 600 --queue-order fifo`,
     then `--queue-order priority`, then priority with `--background-share 1.0` (the order alone, without the cap on
     background slots). Each run starts benchmarks/background_flood.py (long prompts marked background) and,
     once it has filled the queue, measures the agents with measure_endpoint.py --finish-sessions at one level, one
     repeat per held-out trace, the same traces for both orders. When the agents are done, the harness creates the
     flood's --stop-file: the flood stops sending, finishes its requests in flight and writes its result, so its
     figures cover the agents' measurement and little else. Its --duration only caps a flood the stop file never
     reached. GET /rigtune/scheduler is saved at the end.
  d. A load ramp, 8 -> 64 -> 8 users, against one server per contender (rigtune, stock vLLM TP=4, stock vLLM DP=4)
     with no restart between phases: measure_endpoint.py once per phase, back to back, each with a label and a
     trace of its own. One call with --levels 8,64,8 would not do: it keys its results by level, so the second 8
     would overwrite the first.
  f. The layout arm: the calibrated profile served twice, `rigtune serve MODEL --profile P --traffic-mix 8=1` (the
     light-load winner, expected one TP=4 engine) and `--traffic-mix 64=1` (the heavy-load winner, expected two TP=2
     engines), each measured at 8, 32 and 64 users with --finish-sessions on held-out traces, one repeat per
     trace. GET /rigtune/profile is saved at the end of each, for the layout it served. `rigtune explain
     --traffic-mix` is asked first (no GPU): a mix that serves a layout already measured is measured once.
Saves every log and result, summary.json and summary.md under /vol/runs/<name>/; the local entrypoint writes
modal_<name>.json and benchmarks/sessions/2026-12/<name>/summary.{json,md}. The rest comes down with
`modal volume get rigtune-triton-cache runs/<name> benchmarks/sessions/2026-12/<name>`; leave out the
agent-*.jsonl traces (about 4.5 GB, regenerated the same from their seeds).

No Hugging Face token by default: Qwen3-8B is public, and the 13 Dec run went without one. For a gated model,
--hf-secret names a Modal secret that sets HF_TOKEN; the token stays on Modal and is never printed.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import re
import shlex
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import modal
except ImportError:  # the plan, the dry run and the tables need no Modal: the tests and CI import this without it
    modal = None

REPO = pathlib.Path(__file__).resolve().parent.parent
SESSIONS = REPO / "benchmarks" / "sessions" / "2026-12"
BENCH = "/src/bench"  # where the image puts the benchmark scripts
PORT = 9100           # every server measured
SLEEP_PORT = 9200     # the sleep/wake check's engines, two per size
SWITCH_PORT = 9300    # the switch check's engines: the heavy layout's two, then the light one
# The scheduler arm's runs: (name, --queue-order, --background-share or None for its default of 0.5). Priority order
# differs from FIFO in two ways at once, the order it serves the queue in and the cap on background slots; the third
# run lifts the cap, so that each difference can be told apart (SCHED_READING says how).
SCHED_RUNS = (("fifo", "fifo", None), ("priority", "priority", None), ("priority-share1", "priority", 1.0))
SCHED_READING = ("fifo against priority-share1: the queue order alone (neither caps background work). "
                 "priority-share1 against priority: the background cap alone (the default share, 0.5, of the slots). "
                 "fifo against priority: both together, as rigtune serves by default.")
CONTENDERS = ("rigtune", "stock-tp", "stock-dp")
# --engine sglang: the same model, traces and ramp on SGLang 0.5.23 (benchmarks/modal_phase4_sglang.py has its image).
ENGINES = ("vllm", "sglang")
DATASETS = ("agent", "sharegpt")  # whose sessions the traces hold: the agent generator's, or ShareGPT's
# vLLM images other than VLLM_IMAGE, by --vllm-image: each is a Modal function of its own (run_<tag>). `modal run`
# builds every function's image, from cached layers where nothing changed: build minutes, never GPU time. qwen4: the
# build Qwen4 needs (vllm 0.1.dev26393+gf247de72b on 9 Dec 2026).
VLLM_IMAGES = {"qwen4": "vllm/vllm-openai:qwen4"}
SGLANG_CONTENDERS = ("rigtune", "stock-sglang-tp", "stock-sglang-dp", "expert-sglang-dp")
# What each SGLang contender is, for the plan and the tables. The router's cache_aware policy sends a request to the
# worker holding its longest cached prefix, and spreads the load only once the busiest worker's queue exceeds the
# idlest's by --router-balance-abs-threshold (64 by default; sglang-router 0.3.2 src/policies/cache_aware.rs). Agent
# sessions share a ~1,000-token preamble, so at the default all traffic can stay on one worker up to 64 users;
# threshold 4 spreads it about as soon as rigtune's own balancer does.
SGLANG_NOTES = {
    "rigtune": "rigtune serve --profile, its calibrated layout",
    "stock-sglang-tp": "tensor parallel 4, SGLang's defaults",
    "stock-sglang-dp": "data parallel 4, router defaults (cache_aware, balance threshold 64)",
    "expert-sglang-dp": "data parallel 4, cache-aware router, balance threshold 4 (tuned)",
}
ROUTER_BALANCE_TUNED = 4
# stock-sglang-dp: data parallel behind SGLang's router, sglang-router 0.3.2 (module sglang_router), the router that
# SGLang 0.5.23's own tests launch (python -m sglang_router.launch_router --policy cache_aware). Its combined launcher
# starts the workers and the router in one command; cache_aware is its default policy, given here to be seen.
ROUTER_POLICY = "cache_aware"
HOURS = 6.0  # the Modal function's timeout: the most the run can cost, whatever its steps' limits add up to
USD_PER_GPU_HOUR = 2.69  # Modal's A100 80 GB list price, GPU only, as benchmarks/modal_overflow.py prices it
HF_SECRET = ""  # no Modal secret: the default model is public
FLOOD_LEAD_S = 30.0   # the flood runs alone this long first, so the agents arrive at a full queue
FLOOD_EXIT_S = 300.0  # after its stop file, the flood's requests in flight finish within this, or it is killed
PROFILE = "{profile}"  # in a server's command: the profile step b calibrated, or --profile; filled in the container
# rigtune serve's flag that picks, from a --layout auto profile, the layout that wins on a mix of loads given as
# LEVEL=WEIGHT,... It is being built on the main branch; its name and form are taken from that plan.
TRAFFIC_MIX = "--traffic-mix"
# rigtune serve's flags this run needs, which main gained in December. The image refuses to build from a tree whose
# rigtune lacks one (SERVE_FLAGS_CHECK), and tests/test_modal_phase4_cli.py parses every planned command with them.
REQUIRED_SERVE_FLAGS = ("--max-in-flight", "--queue-order", "--background-share", "--queue-timeout", TRAFFIC_MIX)
# Run by the image's rigtune Python: the options of the real `rigtune serve` command, not its --help text, which rich
# wraps at a build's 80 columns.
SERVE_FLAGS_CHECK = f"""
import sys
from typer.main import get_command
from rigtune.cli import app
serve = get_command(app).commands["serve"]
have = {{opt for param in serve.params for opt in param.opts}}
missing = [f for f in {REQUIRED_SERVE_FLAGS!r} if f not in have]
if missing:
    sys.exit("rigtune serve here has no " + ", ".join(missing) + ": build the image from a tree that has them "
             "(main, or a branch merged onto it)")
print("rigtune serve has every flag the run needs")
"""

# The dry run's cost, in minutes of the whole machine, from the 13 Dec run on these GPUs: a vLLM engine ready in
# 67-96 s (rigtune's two, started in turn, about 3 min), a level of agent traffic measured in about a minute, and a
# 30 min calibration budget taking about an hour in all.
EST = {"trace_per_1000_sessions": 0.5, "engine_start": 2.5, "rigtune_start": 4.0, "phase": 1.5, "stop": 1.0,
       "calibrate_per_budget": 2.0, "sleep_per_size": 6.0, "switch": 0.25, "sched_repeat": 2.0}


@dataclass(frozen=True)
class Params:
    name: str = "p4-qwen3-8b-a100x4"
    model: str = "Qwen/Qwen3-8B"
    gpus: int = 4
    workload: str = "long-concurrent"
    budget: str = "30m"
    profile: str = ""
    sleep_tp: str = "2,4"
    # The scheduler arm's load, set so that the queue order matters: 64 agent users kept about 51 requests in flight
    # on 13 Dec, and with 32 flood users about 83 are offered against a cap of 48. rigtune serve runs with
    # --queue-timeout 600 so agents queue rather than fail; refusals are counted from /rigtune/scheduler.
    max_in_flight: int = 48
    sched_level: int = 64
    sched_traces: int = 3
    flood_users: int = 32
    flood_prompt_words: int = 3000
    flood_max_tokens: int = 256
    sched_measure_minutes: float = 20.0
    # Long enough that no agent request is refused for waiting: a refused agent's session drops out of the task
    # times (measure._task_stats), which would flatter whichever order refuses more. Refusals and timeouts are still
    # counted per class, from /rigtune/scheduler.
    sched_queue_timeout: float = 600.0
    ramp: str = "8,64,8"
    contenders: str = ",".join(CONTENDERS)
    ready_minutes: float = 15.0
    phase_minutes: float = 8.0
    layout_mixes: str = "8=1;64=1"
    layout_levels: str = "8,32,64"
    layout_repeats: int = 3
    layout_measure_minutes: float = 20.0
    switch_cycles: int = 5
    switch_load_seconds: float = 60.0
    engine: str = "vllm"  # last: a params.json written before it existed reads as vllm (Runner.run)
    # After engine, for the same reason: a params.json without them reads as these defaults.
    dataset: str = "agent"
    smoke: bool = False
    trust_remote_code: bool = False
    vllm_image: str = ""


HELP = {
    "name": "the run's directory on the volume, runs/<name>/; a rerun with the same name resumes it",
    "workload": "the preset calibration scores and measure_endpoint reads the traces with",
    "budget": "rigtune recalibrate --budget (90s, 10m, 1h)",
    "profile": "a profile on the volume, or a run directory holding one (the newest --layout auto profile in it), "
               "to serve instead of calibrating",
    "sleep_tp": "tensor-parallel sizes the sleep/wake check tries, comma-separated",
    "max_in_flight": "the scheduler arm's rigtune serve --max-in-flight, the same for FIFO and priority",
    "flood_users": "background_flood.py --users: background requests kept in flight beside the agents",
    "sched_level": "agent users in the scheduler arm",
    "sched_traces": "held-out traces the scheduler arm measures, one repeat each, the same for both queue orders",
    "sched_measure_minutes": "the most the agents' measurement may take in each scheduler run; the flood's "
                             "--duration is capped a little past it",
    "sched_queue_timeout": "rigtune serve --queue-timeout in the scheduler arm: seconds a request may wait for a slot",
    "ramp": "the load ramp's levels, in order, against one server",
    "contenders": "the ramp's servers, comma-separated: rigtune, stock-tp, stock-dp",
    "ready_minutes": "the most a server may take to answer /v1/models",
    "phase_minutes": "the most one ramp phase's measurement may take",
    "layout_mixes": "the layout arm's --traffic-mix values, separated by semicolons; empty skips the arm",
    "layout_levels": "the levels the layout arm measures each server at",
    "layout_repeats": "held-out traces the layout arm measures each server on, one repeat each",
    "layout_measure_minutes": "the most the layout arm's measurement of one server may take",
    "switch_cycles": "light -> heavy -> light switches the switch check makes; 0 skips it",
    "switch_load_seconds": "the load each layout serves before the switch check switches it away",
    "engine": "vllm (this file's image), or sglang: the smoke test, calibration and ramp only, on SGLang "
              "(benchmarks/modal_phase4_sglang.py launches it)",
    "dataset": "what the traces hold: agent (make_agent_trace.py's sessions) or sharegpt (ShareGPT's "
               "conversations, replayed turn by turn; make_sharegpt_sessions.py)",
    "smoke": "vLLM: first check that stock vLLM across every GPU starts and answers one chat request, and stop the "
             "run there if it does not (SGLang's run always does)",
    "trust_remote_code": "let the model's repository run its own code (Qwen4's tokenizer needs it): passed to rigtune, "
                         "the stock servers and measure_endpoint.py",
    "vllm_image": "a vLLM image other than the default (VLLM_IMAGE), by tag: " + ", ".join(VLLM_IMAGES)
                  + "; empty for the default. --gpu still sets the GPUs: give qwen4 --gpu H100",
}

_MIX = re.compile(r"^\d+=\d+(\.\d+)?(,\d+=\d+(\.\d+)?)*$")


def _ints(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]


def _names(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def budget_minutes(budget: str) -> float:
    """rigtune's --budget: 90s, 10m or 1h."""
    b = budget.strip().lower()
    try:
        for suffix, scale in (("h", 60.0), ("m", 1.0), ("s", 1 / 60)):
            if b.endswith(suffix):
                return float(b[:-1]) * scale
        return float(b) / 60  # a bare number is seconds
    except ValueError:
        raise ValueError(f"--budget takes 90s, 10m or 1h, not {budget!r}") from None


def validate(p: Params) -> None:
    if p.engine not in ENGINES:
        raise ValueError(f"unknown engine {p.engine!r}: choose from {', '.join(ENGINES)}")
    allowed = SGLANG_CONTENDERS if p.engine == "sglang" else CONTENDERS
    unknown = [c for c in _names(p.contenders) if c not in allowed]
    if unknown:
        raise ValueError(f"unknown contender {unknown[0]!r} for {p.engine}: choose from {', '.join(allowed)}")
    tps, ramp = _ints(p.sleep_tp), _ints(p.ramp)
    if tps and (min(tps) < 1 or max(tps) > p.gpus):
        raise ValueError(f"--sleep-tp {p.sleep_tp} needs sizes from 1 to --gpus {p.gpus}")
    if not ramp or min(ramp) < 1 or p.sched_level < 1 or p.max_in_flight < 1:
        raise ValueError("--ramp, --sched-level and --max-in-flight need levels of 1 or more")
    if p.sched_traces < 0:
        raise ValueError("--sched-traces must be 0 (no scheduler arm) or more")
    if p.dataset not in DATASETS:
        raise ValueError(f"unknown dataset {p.dataset!r}: choose from {', '.join(DATASETS)}")
    if p.vllm_image and (p.vllm_image not in VLLM_IMAGES or p.engine != "vllm"):
        raise ValueError(f"--vllm-image {p.vllm_image!r}: choose from {', '.join(VLLM_IMAGES)}, on engine vllm")
    if not p.sched_measure_minutes > 0 or p.flood_users < 1:
        raise ValueError("--sched-measure-minutes and --flood-users must be above 0")
    bad_mix = [m for m in _mixes(p.layout_mixes) if not _MIX.match(m)]
    if bad_mix:
        raise ValueError(f"--layout-mixes: {bad_mix[0]!r} is not LEVEL=WEIGHT,... (e.g. 8=1 or 8=3,64=1)")
    if _mixes(p.layout_mixes) and (not _ints(p.layout_levels) or min(_ints(p.layout_levels)) < 1
                                   or p.layout_repeats < 1):
        raise ValueError("the layout arm needs --layout-levels of 1 or more and --layout-repeats of 1 or more")
    if p.switch_cycles > 0 and (p.gpus < 2 or p.gpus % 2):
        raise ValueError(f"the switch check splits the GPUs in two halves: --gpus {p.gpus} is not even")
    budget_minutes(p.budget)


def switch_gate(out: pathlib.Path) -> Optional[str]:
    """Why step g must not run, or None: it runs only when the sleep/wake check said "sleep"."""
    verdict = (_load(out / "sleep-wake.json") or {}).get("verdict")
    if verdict == "sleep":
        return None
    return f"the sleep/wake check said {verdict!r}" if verdict else "the sleep/wake check left no verdict"


def _mixes(text: str) -> List[str]:
    return [m.strip().replace(" ", "") for m in str(text).split(";") if m.strip()]


def mix_label(mix: str) -> str:
    """layout-8-1 for 8=1, layout-8-3-64-1 for 8=3,64=1: a step's and its files' name."""
    return "layout-" + "-".join(re.findall(r"\d+(?:\.\d+)?", mix))


@dataclass
class Step:
    label: str
    kind: str                # trace | sleep | switch | calibrate | sched | ramp | explain | layout
    title: str
    minutes: float           # expected
    limit_minutes: float     # the most it may take, by its timeouts
    cmd: List[str] = field(default_factory=list)  # run to its end (trace, sleep, switch, calibrate)
    creates: str = ""        # a trace: written at creates + ".part", renamed when whole
    server: List[str] = field(default_factory=list)  # started for the step and stopped at its end
    flood: List[str] = field(default_factory=list)   # run beside the measurements (sched)
    # (label, levels, command), run in turn against the server; each writes <label>.json
    measures: List[Tuple[str, Tuple[int, ...], List[str]]] = field(default_factory=list)
    measure_timeout_s: float = 0.0
    flood_stop: str = ""     # the flood's --stop-file, created once the measurements are done
    fetch: str = ""          # a path fetched from the server at the end, saved as fetched(label, fetch)
    # Healthy workers the server must report at GET /readiness before it is measured: SGLang's router answers
    # /v1/models once one worker is registered, and would otherwise be measured on fewer GPUs. 0: not asked.
    workers: int = 0


def fetched(label: str, path: str) -> str:
    """The file a step's fetch is saved as: sched-fifo-scheduler.json for /rigtune/scheduler."""
    return f"{label}-{path.rstrip('/').rsplit('/', 1)[-1]}.json"


def _key(levels: Sequence[int], finish: bool) -> str:
    """phase4_facts.need_key, here too: Modal's Python cannot import that file's neighbours by name."""
    return ("finish:" if finish else "plain:") + ",".join(str(c) for c in levels)


def _trc(p: Params) -> List[str]:
    """--trust-remote-code, for every command that loads the model or its tokenizer, when the run asks for it."""
    return ["--trust-remote-code"] if p.trust_remote_code else []


def _calibrate_seed(p: Params, levels: Optional[Sequence[int]], needs: Dict[str, int]) -> Tuple[str, int, int, str]:
    """Calibration's trace: agent sessions sized as on 13 Dec, so its pick is made on the same traffic; ShareGPT's
    as benchmarks/phase4_facts.py sizes the preset's own levels (each conversation taken as one turn)."""
    lv = tuple(levels or ())
    n = needs[_key(lv, False)] if p.dataset == "sharegpt" else int(2 * len(lv) * max(lv) * 1.25)
    return ("calibrate", 0, n, "to calibrate on")


def measurement_groups(p: Params) -> List[Tuple[Tuple[int, ...], bool]]:
    """Each measurement's levels, and whether it runs in finish mode: what its trace is sized for."""
    ramp = [((c,), False) for c in dict.fromkeys(_ints(p.ramp))]
    if p.engine == "sglang":  # the ramp only
        return ramp
    groups = ([((p.sched_level,), True)] if p.sched_traces > 0 else []) + ramp
    if _mixes(p.layout_mixes):
        groups.append((tuple(_ints(p.layout_levels)), True))
    return groups


def _bench(name: str):
    """benchmarks/<name>.py, loaded by path: benchmarks is not a package."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, REPO / "benchmarks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def local_facts(p: Params) -> Dict[str, Any]:
    """What benchmarks/phase4_facts.py says, from this repo's rigtune: for the dry run and the local entrypoint. The
    container asks it with its own rigtune Python instead (ContainerOps.facts)."""
    _this_repo_first()
    return _bench("phase4_facts").facts(p.workload, measurement_groups(p), p.dataset)


def _trace_steps(seeds: Sequence[Tuple[str, int, int, str]], py: str, out: str,
                 trace: Dict[str, str], dataset: str = "agent") -> List[Step]:
    """A step per trace, (key, seed, sessions, why) each; `trace` gets each key's path."""
    steps = []
    for key, seed, n, why in seeds:
        if dataset == "sharegpt":
            # ShareGPT's 640 MB read and filtered for each file (about a minute; downloaded once, into HF_HOME on the
            # volume); a seed's conversations are a block no other seed's file shares.
            path = trace[key] = f"{out}/sharegpt-s{seed}-n{n}.jsonl"
            steps.append(Step(f"trace-s{seed}", "trace", f"ShareGPT sessions, seed {seed}, {n} conversations ({why})",
                              1.0, 15.0, cmd=[py, f"{BENCH}/make_sharegpt_sessions.py", "-n", str(n), "--seed",
                                              str(seed), "--out", path + ".part"], creates=path))
            continue
        path = trace[key] = f"{out}/agent-s{seed}-n{n}.jsonl"
        # About 30 s per 1000 sessions to write (900 took 27 s on a shared desktop CPU), and some 0.55 MB each on
        # the volume.
        steps.append(Step(f"trace-s{seed}", "trace", f"agent trace, seed {seed}, {n} sessions ({why})",
                          EST["trace_per_1000_sessions"] * n / 1000, 1.0 + 2.0 * n / 1000,
                          cmd=[py, f"{BENCH}/make_agent_trace.py", "-n", str(n), "--seed", str(seed), "--out",
                               path + ".part"], creates=path))
    return steps


def _ramp_steps(p: Params, py: str, out: str, servers: Dict[str, List[str]], trace: Dict[str, str], tag: str,
                est: Dict[str, float], notes: Optional[Dict[str, str]] = None) -> List[Step]:
    """The load ramp: one server per contender, measure_endpoint.py once per phase against it, back to back."""
    gpus = ",".join(str(i) for i in range(p.gpus))
    clients = str(2 * p.gpus)
    url = f"http://127.0.0.1:{PORT}"
    ramp = _ints(p.ramp)
    steps = []
    for c in _names(p.contenders):
        measures = []
        for i, level in enumerate(ramp):
            label = f"ramp-{c}-p{i + 1}-{level}"
            measures.append((label, (level,), [py, f"{BENCH}/measure_endpoint.py", "--label", label, "--url", url,
                                            "--model", p.model, "--workload", p.workload, "--levels", str(level),
                                            "--workload-file", trace[f"ramp-{i + 1}"], "--gpus", gpus, "--clients",
                                            clients, "--out", f"{out}/{label}.json", *_trc(p)]))
        start = est["rigtune_start"] if c == "rigtune" else est["engine_start"]
        note = f" ({notes[c]})" if notes and c in notes else ""
        steps.append(Step(f"ramp-{c}", "ramp", f"{tag}load ramp {' -> '.join(map(str, ramp))} users on {c}{note}, "
                                               "one server throughout",
                          start + len(ramp) * est["phase"] + est["stop"],
                          p.ready_minutes + len(ramp) * p.phase_minutes + 3.0,
                          server=servers[c], measures=measures, measure_timeout_s=p.phase_minutes * 60,
                          workers=p.gpus if "sglang_router.launch_server" in servers[c] else 0))
    return steps


# SGLang's start-up is slower than vLLM's (its CUDA graphs are captured for more batch sizes), and so are its
# calibration's trials: the same estimates otherwise.
SGLANG_EST = {**EST, "engine_start": 3.5, "rigtune_start": 5.0, "calibrate_per_budget": 2.5, "smoke_request": 1.0}


def sglang_servers(p: Params, py: str) -> Dict[str, List[str]]:
    """The SGLang ramp's servers. Stock SGLang runs with --enable-cache-report, which only adds the cached-token count
    to each response (as vLLM's --enable-prompt-tokens-details does), so prefix reuse is measured for every row."""
    stock = ["--host", "127.0.0.1", "--port", str(PORT), "--enable-cache-report", *_trc(p)]
    return {
        "rigtune": ["rigtune", "serve", p.model, "--profile", PROFILE, "--port", str(PORT), *_trc(p)],
        "stock-sglang-tp": [py, "-m", "sglang.launch_server", "--model-path", p.model, "--tp-size", str(p.gpus),
                            *stock],
        "stock-sglang-dp": [py, "-m", "sglang_router.launch_server", "--model-path", p.model, "--dp-size",
                            str(p.gpus), *stock, "--router-policy", ROUTER_POLICY],
        "expert-sglang-dp": [py, "-m", "sglang_router.launch_server", "--model-path", p.model, "--dp-size",
                             str(p.gpus), *stock, "--router-policy", ROUTER_POLICY, "--router-balance-abs-threshold",
                             str(ROUTER_BALANCE_TUNED)],
    }


def _sglang_plan(p: Params, py: str, out: str, levels: Optional[Sequence[int]],
                 needs: Dict[str, int]) -> List[Step]:
    """--engine sglang: a smoke test, the vLLM run's own traces (the same seeds and sizes), a calibration on SGLang
    and the load ramp, rigtune against stock SGLang with tensor and with data parallelism."""
    ramp = _ints(p.ramp)
    servers = sglang_servers(p, py)
    # 1. Stock SGLang across every GPU starts and answers one chat request, or the run stops: nothing after it is
    # worth paying for if SGLang cannot serve this model on this image.
    steps = [Step("smoke", "smoke", f"1. smoke test: stock SGLang at --tp-size {p.gpus} starts and answers one chat "
                                    "request; if it does not, the run stops here",
                  SGLANG_EST["engine_start"] + SGLANG_EST["smoke_request"], p.ready_minutes + 3.0,
                  server=servers["stock-sglang-tp"])]
    # 2. The traces, seeded as the vLLM run seeds them: 0 to calibrate on, and the ramp's after the scheduler
    # repeats' seeds (which this run does not use), so each ramp phase replays the same sessions on both engines.
    seeds: List[Tuple[str, int, int, str]] = []
    if not p.profile:
        seeds.append(_calibrate_seed(p, levels, needs))
    seeds += [(f"ramp-{i + 1}", 1 + p.sched_traces + i, needs[_key((c,), False)], f"ramp phase {i + 1}")
              for i, c in enumerate(ramp)]
    trace: Dict[str, str] = {}
    steps += _trace_steps(seeds, py, out, trace, p.dataset)
    if not p.profile:
        # The vLLM plan's limit: --budget bounds the single-GPU search, not the layouts after it (up to 9 multi-GPU
        # trials on 4 GPUs, each starting engines), and a calibration cut off serves no profile.
        steps.append(Step("calibrate", "calibrate", f"3. calibrate --layout auto on SGLang, trace 0, budget {p.budget}",
                          SGLANG_EST["calibrate_per_budget"] * budget_minutes(p.budget), 120.0,
                          cmd=["rigtune", "recalibrate", p.model, "--backend", "sglang", "--layout", "auto",
                               "--workload", p.workload, "--workload-file", trace["calibrate"], "--budget", p.budget,
                               *_trc(p)]))
    steps += _ramp_steps(p, py, out, servers, trace, "4. ", SGLANG_EST, SGLANG_NOTES)
    return steps


def build_plan(p: Params, py: str = "python3", out: Optional[str] = None, levels: Optional[Sequence[int]] = None,
               needs: Optional[Dict[str, int]] = None) -> List[Step]:
    """Every step of the run, in order, with the commands the container runs: the dry run prints this, and the
    container executes it. `levels` (the preset's) and `needs` (sessions per measurement's trace) come from
    benchmarks/phase4_facts.py; left out, they are worked out here, with this repo's rigtune."""
    validate(p)
    if needs is None or (levels is None and not p.profile):
        got = local_facts(p)
        levels, needs = levels or got["levels"], needs or got["needs"]
    out = out or f"/vol/runs/{p.name}"
    if p.engine == "sglang":
        return _sglang_plan(p, py, out, levels, needs)
    gpus = ",".join(str(i) for i in range(p.gpus))
    clients = str(2 * p.gpus)  # two load-generator processes per GPU, as on 13 Dec
    url = f"http://127.0.0.1:{PORT}"
    ramp = _ints(p.ramp)
    steps: List[Step] = []
    servers = {
        "rigtune": ["rigtune", "serve", p.model, "--profile", PROFILE, "--port", str(PORT), *_trc(p)],
        "stock-tp": ["vllm", "serve", p.model, "--tensor-parallel-size", str(p.gpus), "--port", str(PORT),
                     "--enable-prompt-tokens-details", *_trc(p)],
        "stock-dp": ["vllm", "serve", p.model, "--data-parallel-size", str(p.gpus), "--port", str(PORT),
                     "--enable-prompt-tokens-details", *_trc(p)],
    }
    if p.smoke:
        # Stock vLLM across every GPU starts and answers one chat request, or the run stops: nothing after it is
        # worth paying for if this image cannot serve this model on these GPUs (the SGLang run's step 1).
        steps.append(Step("smoke", "smoke", f"0. smoke test: stock vLLM at --tensor-parallel-size {p.gpus} starts and "
                                            "answers one chat request; if it does not, the run stops here",
                          EST["engine_start"] + 1.0, p.ready_minutes + 3.0, server=servers["stock-tp"]))

    # Traces: seed 0 to calibrate on (only when calibrating), then one per scheduler repeat, one per ramp phase and
    # one per layout-arm repeat, so no measurement meets the cache another left on its server, and none is the one
    # calibration saw. Each holds what its measurement asks for (Workload.level_requests, finish mode's filler
    # sessions included where it runs with --finish-sessions; phase4_facts.session_needs). Calibration's is sized as
    # on 13 Dec, so its pick is made on the same traffic.
    mixes, layout_levels = _mixes(p.layout_mixes), _ints(p.layout_levels)
    seeds: List[Tuple[str, int, int, str]] = []
    if not p.profile:
        seeds.append(_calibrate_seed(p, levels, needs))
    if p.sched_traces > 0:
        sched_n = needs[_key((p.sched_level,), True)]
        seeds += [(f"sched-{k + 1}", 1 + k, sched_n, f"scheduler repeat {k + 1}") for k in range(p.sched_traces)]
    seeds += [(f"ramp-{i + 1}", 1 + p.sched_traces + i, needs[_key((c,), False)], f"ramp phase {i + 1}")
              for i, c in enumerate(ramp)]
    if mixes:
        first, n = 1 + p.sched_traces + len(ramp), needs[_key(tuple(layout_levels), True)]
        seeds += [(f"layout-{k + 1}", first + k, n, f"layout repeat {k + 1}") for k in range(p.layout_repeats)]
    trace: Dict[str, str] = {}
    steps += _trace_steps(seeds, py, out, trace, p.dataset)

    tps = _ints(p.sleep_tp)
    if tps:
        steps.append(Step("sleep-wake", "sleep", f"a. sleep/wake check at tensor-parallel {p.sleep_tp}",
                          EST["sleep_per_size"] * len(tps), 25.0 * len(tps),
                          cmd=[py, f"{BENCH}/sleep_wake_check.py", "--model", p.model, "--gpus", gpus, "--tp",
                               p.sleep_tp, "--port", str(SLEEP_PORT), "--start-timeout", "600", "--out",
                               f"{out}/sleep-wake.json"]))
    if tps and p.switch_cycles > 0:
        load_min = p.switch_load_seconds / 60
        steps.append(Step("switch-check", "switch", f"g. switch heavy <-> light {p.switch_cycles} times under load, "
                                                    "if step a said sleep",
                          2 * EST["engine_start"] + (2 * p.switch_cycles + 1) * (load_min + EST["switch"])
                          + EST["stop"],
                          20.0 + (2 * p.switch_cycles + 1) * (load_min + 2.0) + 5.0,
                          cmd=[py, f"{BENCH}/switch_check.py", "--model", p.model, "--gpus", gpus, "--cycles",
                               str(p.switch_cycles), "--load-seconds", f"{p.switch_load_seconds:g}", "--port",
                               str(SWITCH_PORT), "--start-timeout", "600", "--out", f"{out}/switch.json"]))
    if not p.profile:
        steps.append(Step("calibrate", "calibrate", f"b. calibrate --layout auto on trace 0, budget {p.budget}",
                          EST["calibrate_per_budget"] * budget_minutes(p.budget), 120.0,
                          cmd=["rigtune", "recalibrate", p.model, "--backend", "vllm", "--layout", "auto",
                               "--workload", p.workload, "--workload-file", trace["calibrate"], "--budget", p.budget,
                               *_trc(p)]))

    if p.sched_traces > 0:  # 0 skips the arm
        # The flood's --duration: only a cap, past the agents' longest measurement; the stop file ends it.
        flood_cap_s = FLOOD_LEAD_S + p.sched_measure_minutes * 60 + FLOOD_EXIT_S
        for name, order, share in SCHED_RUNS:
            label = f"sched-{name}"
            measure = [py, f"{BENCH}/measure_endpoint.py", "--label", label, "--url", url, "--model", p.model,
                       "--workload", p.workload, "--levels", str(p.sched_level), "--finish-sessions", "--gpus", gpus,
                       "--clients", clients, "--out", f"{out}/{label}.json", *_trc(p),
                       # past the server's queue timeout, so a long wait is a long task, not a dropped session
                       "--timeout", f"{p.sched_queue_timeout + 300:g}"]
            for k in range(p.sched_traces):
                measure += ["--workload-file", trace[f"sched-{k + 1}"]]
            steps.append(Step(
                label, "sched", f"c. scheduler arm, {name}: {p.sched_level} agent users beside {p.flood_users} "
                                f"background users, --max-in-flight {p.max_in_flight}",
                EST["rigtune_start"] + FLOOD_LEAD_S / 60 + p.sched_traces * EST["sched_repeat"] + 2 * EST["stop"],
                p.ready_minutes + FLOOD_LEAD_S / 60 + p.sched_measure_minutes + FLOOD_EXIT_S / 60 + 3.0,
                server=["rigtune", "serve", p.model, "--profile", PROFILE, "--port", str(PORT), *_trc(p),
                        "--max-in-flight", str(p.max_in_flight), "--queue-order", order, "--queue-timeout",
                        f"{p.sched_queue_timeout:g}",
                        *(["--background-share", f"{share:g}"] if share is not None else [])],
                flood=[py, f"{BENCH}/background_flood.py", "--url", url, "--model", p.model, "--users",
                       str(p.flood_users), "--prompt-words", str(p.flood_prompt_words), "--max-tokens",
                       str(p.flood_max_tokens),
                       "--duration", f"{flood_cap_s:g}", "--stop-file", f"{out}/{label}-flood.stop", "--priority",
                       "background", "--out", f"{out}/{label}-flood.json"],
                flood_stop=f"{out}/{label}-flood.stop", measures=[(label, (p.sched_level,), measure)],
                measure_timeout_s=p.sched_measure_minutes * 60, fetch="/rigtune/scheduler"))

    steps += _ramp_steps(p, py, out, servers, trace, "d. ", EST)

    # Which layout each mix serves, asked first (no GPU): a mix that serves a layout already measured is measured once.
    for mix in mixes:
        steps.append(Step(f"explain-{mix_label(mix)}", "explain", f"f. which layout {TRAFFIC_MIX} {mix} serves "
                                                                  "(rigtune explain; no GPU)", 0.2, 3.0,
                          cmd=["rigtune", "explain", PROFILE, TRAFFIC_MIX, mix]))
    for mix in mixes:
        label = mix_label(mix)
        measure = [py, f"{BENCH}/measure_endpoint.py", "--label", label, "--url", url, "--model", p.model,
                   "--workload", p.workload, "--levels", ",".join(map(str, layout_levels)), "--finish-sessions",
                   "--gpus", gpus, "--clients", clients, "--out", f"{out}/{label}.json", *_trc(p)]
        for k in range(p.layout_repeats):
            measure += ["--workload-file", trace[f"layout-{k + 1}"]]
        steps.append(Step(label, "layout", f"f. layout arm: the profile served with {TRAFFIC_MIX} {mix}, measured "
                                           f"at {p.layout_levels} users, {p.layout_repeats} repeats",
                          EST["rigtune_start"] + p.layout_repeats * len(layout_levels) * EST["phase"] + EST["stop"],
                          p.ready_minutes + p.layout_measure_minutes + 3.0,
                          server=["rigtune", "serve", p.model, "--profile", PROFILE, "--port", str(PORT), *_trc(p),
                                  TRAFFIC_MIX, mix],
                          measures=[(label, tuple(layout_levels), measure)],
                          measure_timeout_s=p.layout_measure_minutes * 60, fetch="/rigtune/profile"))
    return steps


def cost(p: Params, steps: Sequence[Step], usd_per_gpu_hour: float = USD_PER_GPU_HOUR,
         hours: float = HOURS) -> Dict[str, float]:
    """Expected, and at worst: every step at its limit, or the Modal timeout (`hours`) if that comes first."""
    minutes = sum(s.minutes for s in steps)
    limit = sum(s.limit_minutes for s in steps)
    worst = min(limit / 60, hours)
    return {"minutes": round(minutes, 2), "gpu_hours": round(minutes / 60 * p.gpus, 2),
            "usd": round(minutes / 60 * p.gpus * usd_per_gpu_hour, 2), "limit_hours": round(limit / 60, 2),
            "worst_hours": round(worst, 2), "worst_usd": round(worst * p.gpus * usd_per_gpu_hour, 2)}


def _show(cmd: Sequence[str], profile_text: str) -> str:
    return " ".join(profile_text if x == PROFILE else shlex.quote(x) for x in cmd)


def warnings(p: Params) -> List[str]:
    """What makes part of the run say less than it seems to: printed at the top of the plan, the dry run and the
    summary. The run goes ahead regardless."""
    out = []
    if p.profile and _mixes(p.layout_mixes):
        out.append("WARNING: --profile reuses an existing profile, but the layout arm (f) needs a fresh calibration. "
                   "A profile made before per-layout tuning, such as 13 Dec's, holds an under-tuned tp=4, the very "
                   "layout the arm re-measures, so its light-load rows would not show what a calibration picks now. "
                   "Leave --profile out to calibrate, or pass --layout-mixes '' to skip the arm.")
    return out


def render_plan(p: Params, steps: Sequence[Step], usd_per_gpu_hour: float = USD_PER_GPU_HOUR,
                hf_secret: str = HF_SECRET, gpu: str = "A100-80GB", levels: Optional[Sequence[int]] = None,
                hours: float = HOURS, needs: Optional[Dict[str, int]] = None) -> str:
    profile_text = (shlex.quote(p.profile) if p.profile.endswith(".json") else
                    f"<the newest --layout auto profile under {p.profile}>" if p.profile else
                    "<the profile step 3 calibrates>" if p.engine == "sglang" else "<the profile step b calibrates>")
    lines = [f"Phase 4 plan {p.name!r}: {p.model} on {p.gpus}x {gpu}, results in /vol/runs/{p.name}/", ""]
    loud = warnings(p)
    for w in loud:
        lines += ["!" * 100, w, "!" * 100, ""]
    for s in steps:
        lines.append(f"[{s.minutes:5.1f} min] {s.label}: {s.title}")
        if s.cmd:
            lines.append("    " + _show(s.cmd, profile_text))
        if s.server:
            lines.append("    server   " + _show(s.server, profile_text))
        if s.flood:
            lines.append("    flood    " + _show(s.flood, profile_text))
            lines.append(f"    then, {FLOOD_LEAD_S:g} s later, to its end ({s.measure_timeout_s / 60:g} min at most):")
        for label, _, cmd in s.measures:
            lines.append("    measure  " + _show(cmd, profile_text))
        if s.flood_stop:
            lines.append(f"    then     create {s.flood_stop}: the flood finishes its requests in flight and writes "
                         f"its result (killed after {FLOOD_EXIT_S:g} s)")
        if s.fetch:
            lines.append(f"    fetch    GET http://127.0.0.1:{PORT}{s.fetch} -> {fetched(s.label, s.fetch)}")
    c = cost(p, steps, usd_per_gpu_hour, hours)
    lines += ["",
              (f"Hugging Face token: from the Modal secret {hf_secret!r}; never printed." if hf_secret else
               "Hugging Face token: none (--hf-secret names a Modal secret, for a gated model)."),
              f"Expected: about {c['minutes']:.0f} min on {p.gpus} GPUs = {c['gpu_hours']:.1f} GPU-hours, about "
              f"${c['usd']:.0f} at ${usd_per_gpu_hour:g} per GPU-hour (GPU only; Modal bills CPU and memory on top).",
              (f"At most: {c['worst_hours']:g} h, the Modal timeout (--hours), ${c['worst_usd']:.0f}. Every step at its "
               f"limit would take {c['limit_hours']:.1f} h: a run that slow stops before its last steps."
               if c["limit_hours"] > hours else
               f"At most: {c['limit_hours']:.1f} h if every step ran to its limit (${c['worst_usd']:.0f}), within the "
               f"{hours:g} h Modal timeout (--hours).")]
    if loud:  # the reused profile's run is the cheaper one, but not the one whose layout arm means something
        fresh = cost(p, build_plan(replace(p, profile=""), levels=levels, needs=needs), usd_per_gpu_hour)
        lines[-2] = lines[-2].replace("Expected:", "Expected, reusing the profile:", 1)
        lines.append(f"With calibration, the cost that applies to a meaningful layout arm: about "
                     f"{fresh['minutes']:.0f} min = {fresh['gpu_hours']:.1f} GPU-hours, about ${fresh['usd']:.0f}.")
    return "\n".join(lines)


# -- results ----------------------------------------------------------------------------------------------------------

def _load(path: pathlib.Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _median(values) -> Optional[float]:
    got = [v for v in values if v is not None]
    return round(statistics.median(got), 3) if got else None


def _sum(values) -> Optional[int]:
    got = [v for v in values if v is not None]
    return sum(got) if got else None


def sleep_summary(res: Optional[dict]) -> Dict[str, Any]:
    if not isinstance(res, dict):
        return {"verdict": None, "reason": "the check left no result", "per_tp": {}}
    per_tp = {}
    for tp, r in (res.get("runs") or {}).items():
        t, mem = r.get("timings_s") or {}, r.get("memory_mib") or {}
        per_tp[tp] = {"verdict": r.get("verdict"), "failed_step": r.get("failed_step"), "reason": r.get("reason"),
                      "first_start_s": t.get("first_start"), "sleep_s": t.get("sleep"), "wake_s": t.get("wake"),
                      "wake_form": r.get("wake_form"),
                      "residue_mib_max": max(mem["residue"].values()) if mem.get("residue") else None,
                      "freed_mib_min": min(mem["freed"].values()) if mem.get("freed") else None,
                      "second_util": r.get("second_util"), "second_start_s": t.get("second_start")}
    return {"verdict": res.get("verdict"), "reason": res.get("reason"), "vllm": res.get("vllm"), "per_tp": per_tp}


def level_rows(measure: Optional[dict], level: int) -> List[dict]:
    """Each repeat's metrics at `level` (measure_endpoint's runs[i].metrics.by_concurrency[str(level)])."""
    if not isinstance(measure, dict):
        return []
    rows = [((r.get("metrics") or {}).get("by_concurrency") or {}).get(str(level)) for r in measure.get("runs", [])]
    return [m for m in rows if m]


SCHED_CLASSES = ("followup", "interactive", "background")  # rigtune.serve.limits.CLASSES


def class_counts(snapshot: Optional[dict]) -> Dict[str, Dict[str, Any]]:
    """Per class, from GET /rigtune/scheduler as the run saved it ({"status", "body"}): what was admitted, and what
    was turned away (the queue full), gave up waiting (--queue-timeout) or was pushed out by a request ranked above
    it. A refused agent drops out of the task times, so these say what the task times cannot."""
    body = snapshot.get("body") if isinstance(snapshot, dict) else None
    classes = body.get("classes") if isinstance(body, dict) else None
    if not isinstance(classes, dict):
        return {}
    keys = ("admitted", "refused_full", "timed_out", "evicted", "queue_wait_p95_s")
    return {c: {k: (classes.get(c) or {}).get(k) for k in keys} for c in SCHED_CLASSES if c in classes}


def sched_summary(measure: Optional[dict], flood: Optional[dict], timing: Optional[dict], level: int,
                  snapshot: Optional[dict] = None) -> Dict:
    got = level_rows(measure, level)
    flood = flood if isinstance(flood, dict) else {}
    timing = timing if isinstance(timing, dict) else {}
    return {"repeats": len(got), "task_p50_s": _median(m.get("task_p50_s") for m in got),
            "task_p95_s": _median(m.get("task_p95_s") for m in got),
            "tasks_done": _sum(m.get("tasks_done") for m in got),
            "tasks_unfinished": _sum(m.get("tasks_unfinished") for m in got),
            "agent_tok_s": _median(m.get("tok_s") for m in got), "ttft_ms": _median(m.get("ttft_ms") for m in got),
            "failed": _sum(m.get("failed") for m in got), "requests": _sum(m.get("requests") for m in got),
            "flood_tok_s": flood.get("tok_s"), "flood_latency_p95_s": flood.get("latency_p95_s"),
            "flood_ok": flood.get("ok"), "flood_failed": flood.get("failed"),
            "flood_refused_429": flood.get("refused_429"), "flood_stopped_by_file": flood.get("stopped_by_file"),
            "flood_alone_s": timing.get("flood_alone_s"), "classes": class_counts(snapshot)}


def phase_summary(measure: Optional[dict], level: int) -> Dict[str, Any]:
    got = level_rows(measure, level)
    m = got[0] if got else {}
    return {"users": level, "measured": bool(got), "tok_s": m.get("tok_s"), "ttft_ms": m.get("ttft_ms"),
            "ttft_p95_ms": m.get("ttft_p95_ms"), "prefix_reuse": m.get("prefix_reuse"), "failed": m.get("failed"),
            "requests": m.get("requests"), "task_p50_s": m.get("task_p50_s"), "task_p95_s": m.get("task_p95_s")}


def served_layout(profile: Optional[dict]) -> Dict[str, Any]:
    """The layout a server said it serves, from GET /rigtune/profile as the run saved it ({"status", "body"})."""
    body = profile.get("body") if isinstance(profile, dict) else None
    if not isinstance(body, dict):
        return {}
    cfg = body.get("config") or {}
    return {"replicas": body.get("replicas"), "tp": cfg.get("tp"), "batch": cfg.get("batch")}


def layout_summary(measure: Optional[dict], profile: Optional[dict], levels: Sequence[int]) -> Dict[str, Any]:
    per_level = {}
    for level in levels:
        got = level_rows(measure, level)
        per_level[str(level)] = {
            "repeats": len(got), "tok_s": _median(m.get("tok_s") for m in got),
            "ttft_ms": _median(m.get("ttft_ms") for m in got), "ttft_p95_ms": _median(m.get("ttft_p95_ms") for m in got),
            "task_p50_s": _median(m.get("task_p50_s") for m in got),
            "task_p95_s": _median(m.get("task_p95_s") for m in got),
            "failed": _sum(m.get("failed") for m in got), "requests": _sum(m.get("requests") for m in got)}
    return {"served": served_layout(profile), "levels": per_level}


def switch_summary(res: Optional[dict]) -> Dict[str, Any]:
    if not isinstance(res, dict):
        return {"verdict": None, "reason": "the switch check left no result", "switches": []}
    phases = res.get("phases") or []
    rows = []
    for i, sw in enumerate(res.get("switches") or []):
        after = phases[i + 1] if i + 1 < len(phases) else {}  # the load the switch woke a layout for
        rows.append({"cycle": sw.get("cycle"), "switch": f"{sw.get('from')} -> {sw.get('to')}",
                     "gap_s": sw.get("gap_s"), **{k + "_s": (sw.get("steps_s") or {}).get(k)
                                                  for k in ("drain", "reset", "sleep", "wake", "canary")},
                     "ok": sw.get("ok"), "first_ttft_max_s": after.get("first_ttft_max_s"),
                     "steady_ttft_p50_s": after.get("steady_ttft_p50_s")})
    return {"verdict": res.get("verdict"), "reason": res.get("reason"), "gap_s": res.get("gap_s"),
            "creep_mib": res.get("creep_mib"), "creeps": res.get("creeps"),
            "host_memory_peak": res.get("host_memory_peak"), "light_sizing": res.get("light_sizing"),
            "switches": rows}


def summarize(out: pathlib.Path, p: Params, steps: Sequence[Step], codes: Dict[str, Any],
              profile: Optional[str] = None, pick: Optional[dict] = None,
              skipped: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Everything the run measured, read back from the files the plan's commands write."""
    summary: Dict[str, Any] = {"name": p.name, "model": p.model, "gpus": p.gpus, "params": asdict(p),
                               "warnings": warnings(p), "codes": codes, "skipped": skipped or {}, "profile": profile,
                               "rigtune_pick": pick or {},
                               "sleep_wake": sleep_summary(_load(out / "sleep-wake.json")),
                               "switch": (switch_summary(_load(out / "switch.json"))
                                          if any(s.kind == "switch" for s in steps) else None),
                               "scheduler": {}, "ramp": {}, "layout": {}}
    summary["not_ready"], summary["dp_spread"] = {}, {}
    for s in steps:
        timing = (_load(out / f"{s.label}-timing.json") or {}) if s.server else {}
        if timing.get("dp_spread"):
            summary["dp_spread"][s.label.split("-", 1)[1]] = timing["dp_spread"]
        if timing.get("server") not in (None, "ready"):
            summary["not_ready"][s.label] = timing["server"] + (f" ({timing['server_reason']})"
                                                                 if timing.get("server_reason") else "")
    if any(s.kind == "smoke" for s in steps):
        summary["smoke"] = {"code": codes.get("smoke"), **(_load(out / "smoke-timing.json") or {})}
    summary["cut_short"] = {}
    for s in steps:
        cut = (_load(out / f"{s.label}-timing.json") or {}).get("skipped") if s.measures else None
        if isinstance(cut, dict):
            summary["cut_short"][s.label] = (f"after {cut.get('after')}: {cut.get('reason')}; not run: "
                                             f"{', '.join(cut.get('not_run') or [])}")
        if s.kind == "sched":
            label, levels, _ = s.measures[0]
            summary["scheduler"][s.label.split("-", 1)[1]] = sched_summary(
                _load(out / f"{label}.json"), _load(out / f"{s.label}-flood.json"),
                _load(out / f"{s.label}-timing.json"), levels[0], _load(out / fetched(s.label, s.fetch)))
        elif s.kind == "ramp":
            summary["ramp"][s.label.split("-", 1)[1]] = [
                dict(phase_summary(_load(out / f"{label}.json"), levels[0]), phase=i + 1)
                for i, (label, levels, _) in enumerate(s.measures)]
        elif s.kind == "layout":
            label, levels, _ = s.measures[0]
            mix = s.server[-1]
            summary["layout"][mix] = layout_summary(_load(out / f"{label}.json"),
                                                    _load(out / fetched(s.label, s.fetch)), levels)
            timing = _load(out / f"{s.label}-timing.json") or {}
            summary["layout"][mix].update(explain=served_line(out / f"explain-{s.label}.log"),
                                          not_served=timing.get("server_reason") if timing.get("server") not in
                                          (None, "ready") else None)
    return summary


def _f(v: Any, digits: int = 0) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.{digits}f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def sglang_tables(summary: Dict[str, Any]) -> str:
    """--engine sglang's tables: the smoke test, the pick, and each ramp phase's figures with the three contenders
    side by side."""
    p = summary["params"]
    smoke = summary.get("smoke") or {}
    passed = smoke.get("code") == 0
    out = [f"# Phase 4 on SGLang: {summary['model']} on {summary['gpus']} GPUs", ""]
    out += [f"**{w}**\n" for w in summary.get("warnings") or []]
    out += [f"## 1. Smoke test: {'passed' if passed else 'failed' if smoke.get('code') is not None else 'not run'}",
            "", str(smoke.get("answer") or smoke.get("reason") or ""), ""]
    pick = summary.get("rigtune_pick") or {}
    if pick:
        out += [f"rigtune's pick: {pick.get('replicas') or 1} x tp{pick.get('tp')}, batch {pick.get('batch')}", ""]
    if summary["ramp"]:
        contenders = list(summary["ramp"])
        out += [f"## 4. Load ramp {p['ramp'].replace(',', ' -> ')} users, one server per contender", ""]
        out += [f"- **{c}**: {SGLANG_NOTES.get(c, c)}" for c in contenders] + [""]
        out += ["Stock SGLang ran with --enable-cache-report: it only adds the cached-token count to each response, so "
                "that prefix reuse can be read; it changes nothing SGLang does. The two data-parallel rows run the "
                "same sglang-router 0.3.2 launcher with --router-policy cache_aware and differ in one flag, "
                f"--router-balance-abs-threshold: 64 (its default) for stock-sglang-dp, {ROUTER_BALANCE_TUNED} for "
                "expert-sglang-dp.", "",
                "| phase | users | figure | " + " | ".join(contenders) + " |",
                "|---|---|---|" + "---|" * len(contenders)]
        figures = (("tok/s", "tok_s", 0), ("TTFT p50 ms", "ttft_ms", 0), ("TTFT p95 ms", "ttft_p95_ms", 0),
                   ("task p50 s", "task_p50_s", 1), ("task p95 s", "task_p95_s", 1), ("prefix reuse", "prefix_reuse", 2))
        for i, first in enumerate(summary["ramp"][contenders[0]]):
            for name, key, digits in figures:
                cells = [_f(summary["ramp"][c][i].get(key), digits) if i < len(summary["ramp"][c]) else "—"
                         for c in contenders]
                out.append(f"| {first['phase']} | {first['users']} | {name} | " + " | ".join(cells) + " |")
            cells = [f"{_f(r[i]['failed'])}/{_f(r[i]['requests'])}" if i < len(r) and r[i]["requests"] is not None
                     else "—" for r in (summary["ramp"][c] for c in contenders)]
            out.append(f"| {first['phase']} | {first['users']} | failed | " + " | ".join(cells) + " |")
        out.append("")
    for contender, spread in (summary.get("dp_spread") or {}).items():
        counts = spread.get("counts") or {}
        shown = ", ".join(f"{r} {_f(n)}" for r, n in counts.items()) or "no scheduler line"
        note = (" Only one rank appears in the log, so the workers cannot be told apart from it."
                if len(spread.get("ranks_seen") or []) == 1 else "")
        out += [f"Spread over {contender}'s workers, {spread.get('counted')}, the whole ramp: {shown}.{note}", ""]
    for label, why in (summary.get("not_ready") or {}).items():
        out += [f"{label} was not measured: {why}.", ""]
    for label, why in (summary.get("cut_short") or {}).items():
        out += [f"{label} stopped measuring {why}.", ""]
    if summary.get("skipped"):
        out += ["Not run: " + "; ".join(f"{k} ({v})" for k, v in summary["skipped"].items()), ""]
    bad = [f"{k} (code {v})" for k, v in summary["codes"].items() if v not in (0, None)]
    if bad:
        out += ["Steps that did not finish: " + ", ".join(bad), ""]
    return "\n".join(out)


def tables(summary: Dict[str, Any]) -> str:
    if summary["params"].get("engine") == "sglang":
        return sglang_tables(summary)
    p = summary["params"]
    sw = summary["sleep_wake"]
    out = [f"# Phase 4: {summary['model']} on {summary['gpus']} GPUs", ""]
    out += [f"**{w}**\n" for w in summary.get("warnings") or []]
    out += [f"## a. Sleep/wake check: {sw['verdict'] or 'not run'}", "", str(sw.get("reason") or ""), ""]
    if sw["per_tp"]:
        out += ["| TP | verdict | sleep s | wake s | residue GiB/GPU (max) | second engine util | second ready s |",
                "|---|---|---|---|---|---|---|"]
        for tp, r in sw["per_tp"].items():
            residue = None if r["residue_mib_max"] is None else r["residue_mib_max"] / 1024
            out.append(f"| {tp} | {r['verdict']} | {_f(r['sleep_s'], 1)} | {_f(r['wake_s'], 1)} | {_f(residue, 1)} | "
                       f"{_f(r['second_util'], 2)} | {_f(r['second_start_s'], 0)} |")
        out.append("")
    sc = summary.get("switch")
    if sc is not None:
        skipped = (summary.get("skipped") or {}).get("switch-check")
        out += [f"## g. Scripted switch: {sc['verdict'] or 'not run'}", "",
                f"Not run: {skipped}." if skipped else str(sc.get("reason") or ""), ""]
        if sc["switches"]:
            out += ["| cycle | switch | gap s | drain s | reset s | sleep s | wake s | canary s | ok | "
                    "first TTFT max s after | steady TTFT p50 s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in sc["switches"]:
                out.append(f"| {r['cycle']} | {r['switch']} | {_f(r['gap_s'], 2)} | {_f(r['drain_s'], 2)} | "
                           f"{_f(r['reset_s'], 2)} | {_f(r['sleep_s'], 2)} | {_f(r['wake_s'], 2)} | "
                           f"{_f(r['canary_s'], 2)} | {'yes' if r['ok'] else 'no'} | {_f(r['first_ttft_max_s'], 2)} | "
                           f"{_f(r['steady_ttft_p50_s'], 2)} |")
            host = sc.get("host_memory_peak") or {}
            sizing = sc.get("light_sizing") or {}
            kv = sizing.get("kv_cache_memory_bytes")
            out += ["", f"Leftover across cycles: {'grows' if sc.get('creeps') else 'steady'} "
                        f"({_f(sc.get('creep_mib'), 0)} MiB). Host memory peak: {_f(host.get('gib'), 1)} GiB "
                        f"({host.get('source') or '—'}). Light layout: --gpu-memory-utilization "
                        f"{_f(sizing.get('util'), 2)}, KV cache "
                        + (f"{_f(kv / 2**30, 1)} GiB." if kv else "sized by vLLM."), ""]
    if summary["scheduler"]:
        out += [f"## c. Scheduler arm: {p['sched_level']} agent users beside {p['flood_users']} background users, "
                f"--max-in-flight {p['max_in_flight']}", "",
                f"Runs: fifo; priority (background share 0.5, the default); priority-share1 (background share 1.0, "
                f"no cap). {SCHED_READING}", "",
                "| run | repeats | task p50 s | task p95 s | tasks done | not finished | agent failed | "
                "flood tok/s | flood latency p95 s | flood 429s | flood alone s |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for order, r in summary["scheduler"].items():
            failed = "—" if r["requests"] is None else f"{_f(r['failed'])}/{_f(r['requests'])}"
            out.append(f"| {order} | {r['repeats']} | {_f(r['task_p50_s'], 1)} | {_f(r['task_p95_s'], 1)} | "
                       f"{_f(r['tasks_done'])} | {_f(r['tasks_unfinished'])} | {failed} | {_f(r['flood_tok_s'])} | "
                       f"{_f(r['flood_latency_p95_s'], 1)} | {_f(r['flood_refused_429'])} | "
                       f"{_f(r['flood_alone_s'], 0)} |")
        if any(r.get("classes") for r in summary["scheduler"].values()):
            out += ["", f"Per class, from /rigtune/scheduler (--queue-timeout {_f(p.get('sched_queue_timeout'), 0)} s); "
                        "a refused agent's session is not in the task times above:", "",
                    "| run | class | admitted | refused (queue full) | timed out | evicted | queue wait p95 s |",
                    "|---|---|---|---|---|---|---|"]
            for order, r in summary["scheduler"].items():
                for cls, c in (r.get("classes") or {}).items():
                    out.append(f"| {order} | {cls} | {_f(c['admitted'])} | {_f(c['refused_full'])} | "
                               f"{_f(c['timed_out'])} | {_f(c['evicted'])} | {_f(c['queue_wait_p95_s'], 1)} |")
        capped = [o for o, r in summary["scheduler"].items() if r.get("flood_stopped_by_file") is False]
        if capped:
            out += ["", f"The flood beside {' and '.join(capped)} ended at its --duration cap, not at its stop file: "
                        "it did not cover the whole of the agents' measurement."]
        out.append("")
    if summary["ramp"]:
        out += [f"## d. Load ramp {p['ramp'].replace(',', ' -> ')}, one server per contender", "",
                "| contender | phase | users | tok/s | TTFT p50 ms | TTFT p95 ms | prefix reuse | failed |",
                "|---|---|---|---|---|---|---|---|"]
        for contender, phases in summary["ramp"].items():
            for r in phases:
                failed = "—" if r["requests"] is None else f"{_f(r['failed'])}/{_f(r['requests'])}"
                out.append(f"| {contender} | {r['phase']} | {r['users']} | {_f(r['tok_s'])} | {_f(r['ttft_ms'])} | "
                           f"{_f(r['ttft_p95_ms'])} | {_f(r['prefix_reuse'], 2)} | {failed} |")
        out.append("")
    if summary.get("layout"):
        out += ["## f. Layout arm: one profile, served for each traffic mix", ""]
        for mix, r in summary["layout"].items():
            if r.get("explain"):
                out.append(f"- {TRAFFIC_MIX} {mix}, explain: {r['explain']}")
            if r.get("not_served"):
                out.append(f"- {TRAFFIC_MIX} {mix} was not served: {r['not_served']}")
        if any(r.get("explain") or r.get("not_served") for r in summary["layout"].values()):
            out.append("")
        if (summary.get("params") or {}).get("profile"):
            out += ["**Served from a reused profile, not a fresh calibration: see the warning at the top.**", ""]
        out += ["| users | traffic mix | layout served | repeats | tok/s | TTFT p50 ms | TTFT p95 ms | task p50 s | "
                "task p95 s | failed |", "|---|---|---|---|---|---|---|---|---|---|"]
        levels = sorted({int(lv) for r in summary["layout"].values() for lv in r["levels"]})
        for level in levels:
            for mix, r in summary["layout"].items():
                m = r["levels"].get(str(level))
                if m is None:
                    continue
                served = r["served"]
                layout = (f"{served.get('replicas') or 1} x tp{served['tp']}" if served.get("tp") else "—")
                failed = "—" if m["requests"] is None else f"{_f(m['failed'])}/{_f(m['requests'])}"
                out.append(f"| {level} | {mix} | {layout} | {m['repeats']} | {_f(m['tok_s'])} | {_f(m['ttft_ms'])} | "
                           f"{_f(m['ttft_p95_ms'])} | {_f(m['task_p50_s'], 1)} | {_f(m['task_p95_s'], 1)} | "
                           f"{failed} |")
        out.append("")
    for label, why in (summary.get("cut_short") or {}).items():
        out += [f"{label} stopped measuring {why}.", ""]
    others = {k: v for k, v in (summary.get("skipped") or {}).items() if k != "switch-check"}  # g says its own
    if others:
        out += ["Not run: " + "; ".join(f"{k} ({v})" for k, v in others.items()), ""]
    bad = [f"{k} (code {v})" for k, v in summary["codes"].items() if v not in (0, None)]
    if bad:
        out += ["Steps that did not finish: " + ", ".join(bad), ""]
    return "\n".join(out)


# -- the run, in the container ----------------------------------------------------------------------------------------

def measurement_dead(result: Optional[dict], code: int) -> Optional[str]:
    """Why a measurement says the server is not serving at all (every request of a repeat failed, or none was sent,
    or it wrote nothing), or None. The step's later measurements are then skipped: each would only wait out its
    limit."""
    if not isinstance(result, dict) or not result.get("runs"):
        return f"it wrote no result (exit code {code})"
    for run in result["runs"]:
        m = run.get("metrics") or {}
        requests, failed = m.get("requests") or 0, m.get("failed") or 0
        if requests == 0:
            return f"repeat {run.get('repeat')} sent no request"
        if failed >= requests:
            return f"every request of repeat {run.get('repeat')} failed ({failed}/{requests})"
    return None


def run_beside_flood(s: Step, start_flood: Optional[Callable[[], Any]], measure: Callable[[str, List[str]], int],
                     read: Callable[[str], Optional[dict]], kill: Callable[[Any], None], timing: Dict[str, Any],
                     lead_s: float = FLOOD_LEAD_S, exit_s: float = FLOOD_EXIT_S,
                     sleep: Callable[[float], None] = time.sleep) -> int:
    """A step's measurements in turn, each to its end; with a flood, the flood first and, once they are done, its
    stop file: it stops sending, finishes its requests in flight and writes its result, or is killed after
    `exit_s`. `read` gives a measurement's result file. After one that found the server not serving at all
    (measurement_dead), the rest are skipped and timing["skipped"] says why. Returns the first code that is a failure
    of the step: 1 is not one, a measurement whose requests partly failed, or a flood that got no answer, both of
    which the results show."""
    import subprocess

    t0 = time.time()
    flood = None
    stop_file = pathlib.Path(s.flood_stop) if s.flood_stop else None
    if start_flood is not None:
        if stop_file is not None:
            stop_file.unlink(missing_ok=True)  # one left by a run cut off would stop this flood at once
        flood = start_flood()
        timing.update(flood_started=t0, lead_s=lead_s)
        sleep(lead_s)
    bad = 0
    try:
        for i, (label, levels, cmd) in enumerate(s.measures):
            start = time.time()
            code = measure(label, cmd)
            result = read(label)
            timing.setdefault("measures", {})[label] = {
                "levels": list(levels), "start_s": round(start - t0, 1), "end_s": round(time.time() - t0, 1),
                "code": code, "repeats": len(result.get("runs", [])) if isinstance(result, dict) else 0}
            bad = bad or (0 if code in (0, 1) else code)
            why = measurement_dead(result, code)
            if why and i + 1 < len(s.measures):
                timing["skipped"] = {"after": label, "reason": why, "not_run": [m[0] for m in s.measures[i + 1:]]}
                bad = bad or 7
                break
    except BaseException:  # a measurement that broke, or the run stopped: the flood must not outlive it
        if flood is not None and flood.poll() is None:
            kill(flood)
        raise
    if flood is not None:
        if stop_file is not None:
            stop_file.touch()
            timing["stop_file_s"] = round(time.time() - t0, 1)
        try:
            fc = flood.wait(timeout=exit_s)
        except subprocess.TimeoutExpired:
            kill(flood)
            fc = 124
        timing["flood_end_s"] = round(time.time() - t0, 1)
        timing["flood_code"] = fc
        last = max((m["end_s"] for m in timing.get("measures", {}).values()), default=lead_s)
        timing["flood_alone_s"] = round(lead_s + timing["flood_end_s"] - last, 1)
        bad = bad or (0 if fc in (0, 1) else fc)
    return bad


def ports_used(p: Params) -> List[int]:
    """Every port the run's servers and engines listen on, each of which must be free before a step: the servers', the
    sleep/wake check's two per size, and the switch check's three."""
    sizes = len(_ints(p.sleep_tp))
    return [PORT, *range(SLEEP_PORT, SLEEP_PORT + 2 * sizes), SWITCH_PORT, SWITCH_PORT + 1, SWITCH_PORT + 2]


SERVED = "served for this mix"  # rigtune explain --traffic-mix marks the layout serve would pick with this
_BOX = "+-|\u2502\u256d\u256e\u2570\u256f\u2500 "  # what rich draws a box with, plain or not


def served_line(log: pathlib.Path) -> Optional[str]:
    """The layout `rigtune explain --traffic-mix` says serve would pick: its line marked SERVED, or None."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    hits = [ln.strip(_BOX) for ln in lines if SERVED in ln]
    return hits[-1] if hits else None


def explained_layout(line: str) -> str:
    """The layout's own label in an explain line ("2 replicas of tp=2, batch 512: 100% (8: 100%)  <- served ..."),
    without its score over the mix, which differs from mix to mix even for the same layout."""
    found = re.match(r"\s*(.*?): \d+% \(", line)
    return found.group(1).strip() if found else line.strip()


def log_reason(log: pathlib.Path) -> Optional[str]:
    """Why a command stopped, from its log: the text of the last error box typer drew (a refused option, such as
    --traffic-mix for a mix calibration did not measure), else the last line that reads as an error."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace")[-64_000:].splitlines()
    except OSError:
        return None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip(_BOX) == "Error":
            body = []
            for ln in lines[i + 1:]:
                if ln.strip().startswith(("+-", "\u2570")):
                    break
                body.append(ln.strip(_BOX))
            if any(body):
                return " ".join(b for b in body if b)[:300]
    hits = [ln.strip() for ln in lines if re.search(r"Error|Exception|error:|refus", ln)
            and not ln.lstrip().startswith(("File ", "Traceback"))]
    return hits[-1][:300] if hits else None


_DP_PREFIX = re.compile(r"^\[[^\]]*\bDP(\d+)\b[^\]]*\]")
_RUNNING = re.compile(r"#running-req[:=]\s*(\d+)")
DP_SPREAD_COUNTS = "the scheduler's log lines (prefill and decode batches) with #running-req above 0, per DP rank"


def dp_spread(log: pathlib.Path) -> Dict[str, Any]:
    """How a router's workers shared the work, from their server log: per DP rank, the scheduler lines whose
    #running-req is above 0 (DP_SPREAD_COUNTS), over the whole step; and every rank that logged anything, so a rank
    that served nothing shows as 0, not as missing."""
    counts: Dict[str, int] = {}
    seen = set()
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {"counts": {}, "ranks_seen": [], "counted": DP_SPREAD_COUNTS}
    for line in lines:
        prefix = _DP_PREFIX.match(line)
        if not prefix:
            continue
        rank = f"DP{prefix.group(1)}"
        seen.add(rank)
        running = _RUNNING.search(line)
        if running and int(running.group(1)) > 0:
            counts[rank] = counts.get(rank, 0) + 1
    ranks = sorted(seen, key=lambda r: int(r[2:]))
    return {"counts": {r: counts.get(r, 0) for r in ranks}, "ranks_seen": ranks, "counted": DP_SPREAD_COUNTS}


def answered(data: Any) -> Tuple[bool, str]:
    """Whether a chat completion holds an answer (text, reasoning, or tokens counted), and what it said."""
    if not isinstance(data, dict):
        return False, f"not a chat completion: {str(data)[:200]}"
    message = ((data.get("choices") or [{}])[0].get("message") or {})
    text = (message.get("content") or "") + (message.get("reasoning_content") or message.get("reasoning") or "")
    tokens = (data.get("usage") or {}).get("completion_tokens") or 0
    if not (text or tokens):
        return False, f"an empty answer: {str(data)[:200]}"
    return True, text[:200] or f"{tokens} tokens"


def resolve_profile(path: pathlib.Path) -> Tuple[Optional[pathlib.Path], dict]:
    """A profile file, or the newest --layout auto profile under a directory (a run's, or a rigtune home's)."""
    if path.is_file():
        data = _load(path)
        return (path, data) if isinstance(data, dict) else (None, {})
    found: Tuple[Optional[pathlib.Path], dict] = (None, {})
    if path.is_dir():
        for f in sorted((f for f in path.rglob("*.json") if "profiles" in f.parts), key=lambda f: f.stat().st_mtime):
            data = _load(f)
            if isinstance(data, dict) and data.get("layout") == "auto":
                found = (f, data)
    return found


def pick_of(profile: Optional[pathlib.Path], data: dict) -> Dict[str, Any]:
    if profile is None:
        return {}
    cfg = data.get("config") or {}
    return {"profile": str(profile), "layout": data.get("layout"), "replicas": data.get("replicas"),
            "tp": cfg.get("tp"), "batch": cfg.get("batch"), "disagg": data.get("disagg") is not None,
            "served_concurrency": data.get("served_concurrency")}


# What a leftover of this run looks like on a process's command line. Not "rigtune serve": /usr/local/bin/rigtune
# runs `python -c "...from rigtune.cli import main; main()" serve ...`, so every rigtune command shows that text; and
# vLLM renames its engine core, workers and data-parallel coordinator (VLLM::EngineCore, VLLM::Worker_TP0,
# VLLM::DPCoordinator), so their command lines no longer say vllm serve.
LEFTOVERS = ("from rigtune.cli import main", "vllm serve", "vllm.entrypoints", "VLLM::", "EngineCore",
             "background_flood.py", "measure_endpoint.py", "sleep_wake_check.py", "switch_check.py",
             "make_agent_trace.py",
             # SGLang's: its server, its router's combined launcher, and the titles they give their processes
             # (sglang::server, sglang::scheduler_TP0, ...); the launcher puts each worker in a group of its own.
             "sglang.launch_server", "sglang_router", "sglang::")
# A pid nvidia-smi lists is killed only if this container's /proc has it and it looks like one of ours: in a
# container nvidia-smi can list the host's pid space.
GPU_PROCESS = ("vllm", "VLLM::", "python", "rigtune")


def read_proc(root: str = "/proc") -> Dict[int, str]:
    """Every process this container can see: pid -> its command line, NULs as spaces."""
    seen: Dict[int, str] = {}
    try:
        names = os.listdir(root)
    except OSError:
        return seen
    for name in names:
        if name.isdigit():
            try:
                with open(f"{root}/{name}/cmdline", "rb") as fh:
                    seen[int(name)] = fh.read().replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
            except OSError:  # gone since the listing
                continue
    return seen


def ancestors(pid: int, root: str = "/proc") -> List[int]:
    """This process and every one above it: the harness itself, which a cleanup must never kill."""
    chain = [pid]
    while pid > 1:
        try:
            with open(f"{root}/{pid}/stat", encoding="ascii", errors="replace") as fh:
                pid = int(fh.read().rsplit(")", 1)[1].split()[1])  # ppid, after the name in parentheses
        except (OSError, ValueError, IndexError):
            break
        chain.append(pid)
    return chain


def cleanup_targets(procs: Dict[int, str], gpu_pids: Sequence[int], spare: Sequence[int]) -> List[int]:
    """The pids to kill between steps: every process whose command line looks like a leftover of this run, and every
    pid nvidia-smi lists that this container has and that looks like vLLM, Python or rigtune; never one in `spare`."""
    found = {pid for pid, line in procs.items() if any(mark in line for mark in LEFTOVERS)}
    found |= {pid for pid in gpu_pids if pid in procs and any(mark in procs[pid] for mark in GPU_PROCESS)}
    return sorted(found - set(spare))


def kill_group(proc, grace_s: float = 30.0) -> None:
    """A process started in a session of its own, and everything in its group: SIGTERM, SIGKILL after `grace_s`.
    Where there are no process groups (the tests on Windows), its tree by psutil."""
    import signal
    import subprocess

    def group(sig) -> None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, sig)
                return
            import psutil

            for child in psutil.Process(proc.pid).children(recursive=True):
                child.kill()
            proc.kill()
        except Exception:  # gone already
            pass

    hard = getattr(signal, "SIGKILL", signal.SIGTERM)
    for sig, wait in ((signal.SIGTERM, grace_s), (hard, 10.0)):
        group(sig)
        try:
            proc.wait(timeout=wait)
            group(hard)  # the leader is gone: anything left of its group goes too
            return
        except subprocess.TimeoutExpired:
            continue


class ContainerOps:
    """What the run does to the machine it runs on: processes, GPUs, ports, HTTP and the volume. Runner drives the
    run through this, so the tests can drive it through a fake."""

    def __init__(self, volume, env: Dict[str, str], py: str, ready_minutes: float, port: int = PORT,
                 poll_s: float = 5.0):
        self.volume, self.env, self.py, self.ready_minutes = volume, env, py, ready_minutes
        self.port, self.poll_s = port, poll_s

    def commit(self) -> None:
        self.volume.commit()

    def facts(self, p: Params) -> Dict[str, Any]:
        """The preset's levels and the traces' sizes, asked of the Python that has rigtune: this one has not."""
        import subprocess

        cmd = [self.py, f"{BENCH}/phase4_facts.py", "--workload", p.workload, "--dataset", p.dataset]
        for levels, finish in measurement_groups(p):
            cmd += ["--need", _key(levels, finish)]
        q = subprocess.run(cmd, env=self.env, capture_output=True, text=True, check=True, timeout=600)
        return json.loads(q.stdout.strip().splitlines()[-1])

    def sleep(self, s: float) -> None:
        time.sleep(s)

    def run_trace(self, cmd: List[str]) -> None:
        import subprocess

        subprocess.run(cmd, env=self.env, check=True)

    def popen(self, cmd: List[str], log_path: pathlib.Path):
        import subprocess

        with open(log_path, "w", encoding="utf-8") as log:  # the child keeps its own handle
            return subprocess.Popen(cmd, env=self.env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def kill_group(self, proc, grace_s: float = 30.0) -> None:
        """The process and everything it started: each is started in a session of its own, so its group."""
        kill_group(proc, grace_s)

    def run_group(self, cmd: List[str], timeout_s: float, log_path: pathlib.Path, grace_s: float = 30.0) -> int:
        import subprocess

        proc = self.popen(cmd, log_path)
        try:
            return proc.wait(timeout=max(1.0, timeout_s))
        except subprocess.TimeoutExpired:
            self.kill_group(proc, grace_s)
            return 124

    def kill_gpu_processes(self) -> None:
        """Every engine, server and load generator left from a step (see cleanup_targets), killed."""
        import signal

        gpu_pids = [int(x) for x in self.quick(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
                    .split() if x.strip().isdigit()]
        for pid in cleanup_targets(read_proc(), gpu_pids, ancestors(os.getpid())):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    @staticmethod
    def quick(cmd: List[str], timeout_s: float = 60.0) -> str:
        """A command that should take a moment: its output, or "" if it fails or hangs (a GPU stuck in a bad state
        can hang nvidia-smi), so a cleanup or a check never hangs the run."""
        import subprocess

        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"=== {cmd[0]}: {type(exc).__name__} ===", flush=True)
            return ""

    def gpus_free(self, ports: Sequence[int], timeout_s: float = 180.0) -> bool:
        import socket

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            used = [int(x) for x in self.quick(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                    .split() if x.strip().isdigit()]
            ports_free = True
            for port in ports:
                with socket.socket() as sock:
                    ports_free = ports_free and sock.connect_ex(("127.0.0.1", port)) != 0
            if used and max(used) < 1024 and ports_free:
                return True
            time.sleep(5)
        return False

    def ready(self, proc, deadline: float, workers: int = 0) -> str:
        """"ready" once the server answers /v1/models and, with `workers`, once GET /readiness reports that many
        healthy workers (SGLang's router answers /v1/models with one); else why not, at the deadline."""
        import urllib.request

        healthy = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return f"exited with code {proc.returncode}"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=5) as r:
                    models = r.status == 200
                if models and not workers:
                    return "ready"
                if models:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/readiness", timeout=5) as r:
                        healthy = json.loads(r.read() or b"{}").get("healthy_workers")
                    if isinstance(healthy, int) and healthy >= workers:
                        return "ready"
            except Exception:  # not up yet; /readiness answers 503 until a worker is healthy
                pass
            time.sleep(self.poll_s)
        if workers and healthy is not None:
            return f"the router had {healthy} of {workers} workers healthy after {self.ready_minutes:g} min"
        return f"not ready after {self.ready_minutes:g} min"

    def chat(self, model: str) -> Tuple[bool, str]:
        """One short chat request to the server on PORT: whether it answered, and its answer or why not."""
        import urllib.error
        import urllib.request

        body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Reply with one word: ready."}],
                           "max_tokens": 32, "temperature": 0.0}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            return False, f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"[:300]
        return answered(data)

    def fetch(self, path: str, dest: pathlib.Path) -> None:
        import urllib.request

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=30) as r:
                dest.write_text(json.dumps({"status": r.status, "body": json.loads(r.read() or b"null")}, indent=1),
                                encoding="utf-8")
        except Exception as exc:
            dest.write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), encoding="utf-8")


class Runner:
    """The run in the container: every step of the plan in order, each finished one marked on the volume so that a
    run cut off and started again picks up where it stopped."""

    RETRYABLE = (3, 124)  # a server that never got ready, a step cut off at its limit: worth another try

    def __init__(self, p: Params, out: pathlib.Path, ops: Any, source: str = "", retry_failed: bool = False):
        self.p, self.out, self.ops, self.source, self.retry_failed = p, out, ops, source, retry_failed
        self.ports = ports_used(p)
        self.home = out / "rigtune-home"

    def tail(self, path: pathlib.Path, n: int = 3000) -> None:
        if path.exists():
            print(path.read_text(encoding="utf-8", errors="replace")[-n:], flush=True)

    def done_code(self, label: str) -> Optional[int]:
        """The code a step ended with before a restart, or None to run it (again, with --retry-failed, if it ended
        with a code in RETRYABLE)."""
        done = self.out / f"{label}.done"
        if not done.exists():
            return None
        code = int(done.read_text() or 0)
        if self.retry_failed and code in self.RETRYABLE:
            print(f"=== {label}: ended with code {code} before; retried (--retry-failed) ===", flush=True)
            return None
        return code

    def commit(self) -> None:
        """The volume committed, or why not: a failed commit loses at most what the next one saves, never the run."""
        try:
            self.ops.commit()
        except Exception as exc:
            print("commit failed:", exc, flush=True)

    def mark(self, label: str, code: int) -> None:
        (self.out / f"{label}.done").write_text(str(code))
        self.commit()

    def step(self, s: Step) -> int:
        code = self.done_code(s.label)
        if code is not None:
            print(f"=== {s.label}: already done before a restart ===", flush=True)
            return code
        self.ops.kill_gpu_processes()
        if not self.ops.gpus_free(self.ports):  # not marked done: a restart tries it again
            print(f"=== {s.label}: GPUs or ports still busy after a cleanup; not run ===", flush=True)
            return 5
        print(f"=== {s.label}: {shlex.join(s.cmd)} ===", flush=True)
        # The sleep/wake and switch checks stop their own engines on SIGTERM; two minutes lets them.
        code = self.ops.run_group(s.cmd, s.limit_minutes * 60, self.out / f"{s.label}.log", 120.0)
        self.tail(self.out / f"{s.label}.log")
        self.ops.kill_gpu_processes()  # whatever a step cut off at its limit left running
        self.mark(s.label, code)
        return code

    def measure_all(self, s: Step, timing: Dict[str, Any]) -> int:
        def start_flood():
            print(f"=== {s.label} flood: {shlex.join(s.flood)} ===", flush=True)
            return self.ops.popen(s.flood, self.out / f"{s.label}-flood.log")

        def measure(label: str, cmd: List[str]) -> int:
            print(f"=== {label}: {shlex.join(cmd)} ===", flush=True)
            code = self.ops.run_group(cmd, s.measure_timeout_s, self.out / f"{label}.log")
            self.tail(self.out / f"{label}.log", 1500)
            return code

        bad = run_beside_flood(s, start_flood if s.flood else None, measure, lambda label: _load(self.out / f"{label}.json"),
                               self.ops.kill_group, timing, sleep=self.ops.sleep)
        if s.flood:
            self.tail(self.out / f"{s.label}-flood.log", 600)
        return bad

    def smoke(self, s: Step) -> int:
        """The smoke test: the server started and asked one chat request. 0 if it answered; else 3 (never ready) or
        8 (no answer), with why in <label>-timing.json."""
        code = self.done_code(s.label)
        if code is not None:
            print(f"=== {s.label}: already done before a restart ===", flush=True)
            return code
        self.ops.kill_gpu_processes()
        if not self.ops.gpus_free(self.ports):
            print(f"=== {s.label}: GPUs or ports still busy after a cleanup; not run ===", flush=True)
            return 5
        print(f"=== {s.label}: {shlex.join(s.server)} ===", flush=True)
        proc, timing = None, {}
        log = self.out / f"{s.label}-server.log"
        try:
            proc = self.ops.popen(s.server, log)
            state = timing["server"] = self.ops.ready(proc, time.monotonic() + self.p.ready_minutes * 60)
            if state != "ready":
                timing["reason"] = f"the server {state}: {log_reason(log) or 'see ' + log.name}"
                code = 3
            else:
                ok, detail = self.ops.chat(self.p.model)
                timing["answer" if ok else "reason"] = detail if ok else f"no answer to a chat request: {detail}"
                code = 0 if ok else 8
        except Exception as exc:
            timing["reason"], code = f"{type(exc).__name__}: {exc}", 6
        finally:
            if proc is not None:
                self.ops.kill_group(proc, 90.0)
            self.ops.kill_gpu_processes()
            (self.out / f"{s.label}-timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
        print(f"=== {s.label}: {timing.get('answer') or timing.get('reason')} ===", flush=True)
        self.mark(s.label, code)
        return code

    def explain(self, s: Step, profile: pathlib.Path) -> int:
        """rigtune explain PROFILE --traffic-mix MIX: no GPU, so no cleanup around it."""
        code = self.done_code(s.label)
        if code is not None:
            return code
        cmd = [str(profile) if x == PROFILE else x for x in s.cmd]
        print(f"=== {s.label}: {shlex.join(cmd)} ===", flush=True)
        code = self.ops.run_group(cmd, s.limit_minutes * 60, self.out / f"{s.label}.log")
        print(f"=== {s.label}: {served_line(self.out / f'{s.label}.log') or log_reason(self.out / f'{s.label}.log')} "
              "===", flush=True)
        self.mark(s.label, code)
        return code

    def same_layout(self, s: Step, steps: Sequence[Step], codes: Dict[str, Any]) -> str:
        """Why a layout step need not run (a mix measured before it serves the same layout, as explain says), or
        "". Without a line from explain for both, each is measured."""
        line = served_line(self.out / f"explain-{s.label}.log")
        if line is None:
            return ""
        mine = explained_layout(line)
        for other in steps:
            if other is s:
                return ""
            theirs = served_line(self.out / f"explain-{other.label}.log") if other.kind == "layout" else None
            if theirs is not None and codes.get(other.label) == 0 and explained_layout(theirs) == mine:
                return f"{TRAFFIC_MIX} {other.server[-1]} serves the same layout ({mine}): measured once, there"
        return ""

    def serve(self, s: Step, server: List[str]) -> int:
        code = self.done_code(s.label)
        if code is not None:
            print(f"=== {s.label}: already measured before a restart ===", flush=True)
            return code
        self.ops.kill_gpu_processes()  # nothing of an earlier step may hold a GPU or the port
        if not self.ops.gpus_free(self.ports):
            print(f"=== {s.label}: GPUs or port {PORT} still busy after a cleanup; not measured ===", flush=True)
            return 5
        print(f"=== {s.label}: {shlex.join(server)} ===", flush=True)
        proc = None
        timing: Dict[str, Any] = {}
        try:
            proc = self.ops.popen(server, self.out / f"{s.label}-server.log")
            deadline = time.monotonic() + self.p.ready_minutes * 60
            state = self.ops.ready(proc, deadline, workers=s.workers) if s.workers else self.ops.ready(proc, deadline)
            timing["server"] = state
            if state != "ready":
                timing["server_reason"] = log_reason(self.out / f"{s.label}-server.log")
                print(f"=== {s.label}: {state}: {timing['server_reason']} ===", flush=True)
                code = 3
            else:
                code = self.measure_all(s, timing)
                if s.fetch:
                    self.ops.fetch(s.fetch, self.out / fetched(s.label, s.fetch))
        except Exception as exc:
            print(f"=== {s.label}: {type(exc).__name__}: {exc} ===", flush=True)
            code = 6
        finally:
            if proc is not None:
                self.ops.kill_group(proc, 90.0)
            self.ops.kill_gpu_processes()  # engines a server started in process groups of their own
            if "sglang_router.launch_server" in s.server:  # how the router spread the work over its workers
                timing["dp_spread"] = dp_spread(self.out / f"{s.label}-server.log")
            (self.out / f"{s.label}-timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
        self.tail(self.out / f"{s.label}-server.log", 2000)
        self.mark(s.label, code)
        return code

    def write_summary(self, steps: Sequence[Step], codes: Dict[str, Any], profile: Optional[pathlib.Path],
                      data: dict, skipped: Dict[str, str]) -> Dict[str, Any]:
        """summary.json and summary.md as they stand: rewritten after every step, so a run cut off has them too."""
        summary = summarize(self.out, self.p, steps, codes, str(profile) if profile else None, pick_of(profile, data),
                            skipped)
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (self.out / "summary.md").write_text(tables(summary), encoding="utf-8")
        self.commit()
        return summary

    def run(self) -> Dict[str, Any]:
        import threading

        p, out = self.p, self.out
        out.mkdir(parents=True, exist_ok=True)
        recorded = out / "params.json"
        before = json.loads(recorded.read_text(encoding="utf-8")) if recorded.exists() else None
        sources = list((before or {}).pop("sources", []))  # the code each start ran: not a setting
        if before is not None:  # a setting added since it was written (engine) reads as its default
            before = {**asdict(Params()), **before}
        if before is not None and before != asdict(p):
            raise RuntimeError(f"runs/{p.name} holds a run with other settings ({before}); use another --name")
        if self.source and self.source not in sources[-1:]:
            if sources:
                print(f"=== resumed from {self.source}, started from {sources[-1]} ===", flush=True)
            sources.append(self.source)
        recorded.write_text(json.dumps({**asdict(p), "sources": sources}), encoding="utf-8")
        facts = self.ops.facts(p)  # never from an import here: this Python has no rigtune
        levels, needs = facts["levels"], facts["needs"]
        steps = build_plan(p, py=self.ops.py, out=str(out), levels=levels, needs=needs)
        print(render_plan(p, steps, levels=levels, needs=needs), flush=True)

        stop = threading.Event()

        def every_five_minutes() -> None:  # a run cut off keeps what it had measured
            while not stop.wait(300):
                self.commit()

        threading.Thread(target=every_five_minutes, daemon=True).start()
        codes: Dict[str, Any] = {}
        skipped: Dict[str, str] = {}  # steps not run, and why
        profile, data = resolve_profile(pathlib.Path(p.profile)) if p.profile else (None, {})
        unserved = f"--profile {p.profile} holds no --layout auto profile" if p.profile and profile is None else ""
        if unserved:
            print(f"=== {unserved}; the rigtune steps will not run ===", flush=True)
        try:
            for i, s in enumerate(steps):
                if s.kind == "smoke":
                    codes[s.label] = self.smoke(s)
                    if codes[s.label] != 0:  # nothing after it is worth paying for
                        why = (_load(out / f"{s.label}-timing.json") or {}).get("reason") or f"code {codes[s.label]}"
                        for rest in steps[i + 1:]:
                            if rest.kind != "trace":
                                codes[rest.label], skipped[rest.label] = None, f"the smoke test failed: {why}"
                        print(f"=== the smoke test failed, so the run stops: {why} ===", flush=True)
                        break
                elif s.kind == "trace":
                    if not pathlib.Path(s.creates).exists():  # written whole or not at all, never half after a restart
                        self.ops.run_trace(s.cmd)
                        pathlib.Path(s.creates + ".part").rename(s.creates)
                        self.commit()
                elif s.kind == "switch" and switch_gate(out):
                    codes[s.label], skipped[s.label] = None, str(switch_gate(out))
                    print(f"=== {s.label}: not run, {skipped[s.label]} ===", flush=True)
                elif s.kind in ("sleep", "switch", "calibrate"):
                    codes[s.label] = self.step(s)
                    if s.kind == "calibrate" and codes[s.label] != 0:
                        # A calibration cut off or failed may still have left a profile (an earlier stage's, or
                        # the single-GPU search's): never served as if it were the pick, as modal_multigpu.py.
                        profile, data = None, {}
                        unserved = f"calibration failed (code {codes[s.label]})"
                    elif s.kind == "calibrate":
                        profile, data = resolve_profile(self.home / "profiles")
                        unserved = "" if profile is not None else "calibration left no --layout auto profile"
                elif PROFILE in (s.server or s.cmd) and profile is None:  # every step that serves or reads it
                    codes[s.label], skipped[s.label] = None, unserved or "no profile to serve"
                    print(f"=== {s.label}: not run, {skipped[s.label]} ===", flush=True)
                elif s.kind == "explain":
                    codes[s.label] = self.explain(s, profile)
                elif s.kind == "layout" and self.same_layout(s, steps, codes):
                    codes[s.label], skipped[s.label] = None, self.same_layout(s, steps, codes)
                    print(f"=== {s.label}: not run, {skipped[s.label]} ===", flush=True)
                else:
                    codes[s.label] = self.serve(s, [str(profile) if x == PROFILE else x for x in s.server])
                if s.kind != "trace":
                    self.write_summary(steps, codes, profile, data, skipped)
        finally:
            stop.set()
        return self.write_summary(steps, codes, profile, data, skipped)


def source_version(repo: pathlib.Path = REPO) -> str:
    """`git describe --always --dirty` of the tree the image is built from, for params.json."""
    import subprocess

    try:
        q = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=repo, capture_output=True, text=True,
                           timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unknown ({type(exc).__name__})"
    return q.stdout.strip() or f"unknown ({q.stderr.strip()[:100]})"


def _run_impl(params: dict, volume, source: str = "", retry_failed: bool = False) -> dict:
    p = Params(**params)
    out = pathlib.Path("/vol/runs") / p.name
    env = {**os.environ, "RIGTUNE_HOME": str(out / "rigtune-home"), "HF_HOME": "/vol/hf", "COLUMNS": "200",
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    py = pathlib.Path("/usr/local/bin/rigtune-python").read_text().strip()
    return Runner(p, out, ContainerOps(volume, env, py, p.ready_minutes), source, retry_failed).run()


def write_local(summary: Dict[str, Any], repo: pathlib.Path = REPO) -> List[pathlib.Path]:
    """modal_<name>.json at the top of the repo, as the other harnesses write, and the summary and tables in this
    month's sessions directory, beside where the volume's files go."""
    session = repo / "benchmarks" / "sessions" / SESSIONS.name / summary["name"]
    session.mkdir(parents=True, exist_ok=True)
    files = [repo / f"modal_{summary['name']}.json", session / "summary.json", session / "summary.md"]
    for f, text in zip(files, (json.dumps(summary, indent=2), json.dumps(summary, indent=2), tables(summary))):
        f.write_text(text, encoding="utf-8")
    return files


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for f in fields(Params):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):  # type=bool would read "--smoke False" as True
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default, help=HELP.get(f.name, ""))
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default, help=HELP.get(f.name, ""))
    ap.add_argument("--gpu", default="A100-80GB", help="Modal's GPU type")
    ap.add_argument("--hf-secret", default=HF_SECRET,
                    help="a Modal secret that sets HF_TOKEN, for a gated model (default: none)")
    ap.add_argument("--usd-per-gpu-hour", type=float, default=USD_PER_GPU_HOUR)
    ap.add_argument("--hours", type=float, default=HOURS, help="the Modal function's timeout: the run's cost at worst")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and its cost (all this command ever does)")
    return ap.parse_args(argv)


def _this_repo_first() -> None:
    """The plan reads workload presets from rigtune: this repo's, not another copy installed, nor none at all."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


def cli(argv: Optional[List[str]] = None) -> int:
    """`python benchmarks/modal_phase4.py`: the dry run, without Modal. `modal run` starts the real one."""
    a = parse(argv)
    _this_repo_first()
    p = Params(**{f.name: getattr(a, f.name) for f in fields(Params)})
    try:
        steps = build_plan(p)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(render_plan(p, steps, a.usd_per_gpu_hour, a.hf_secret, a.gpu, hours=a.hours))
    print(f"This tree: {source_version()} (recorded in params.json by a real run).")
    if not a.dry_run:
        print("\nNothing was run: python only prints the plan. `modal run benchmarks/modal_phase4.py` runs it.")
    return 0


# The engine image: vLLM's own, and the way the install finds the Python that has vLLM. benchmarks/modal_precheck.py
# builds its image the same way (a test holds it to these values), so what it finds out holds for this run.
VLLM_IMAGE = "vllm/vllm-openai:v0.33.0"
IMAGE_PYTHON = "3.12"
FIND_ENGINE_PYTHON = r'''
set -e
PY=""
for p in /usr/bin/python3 /usr/bin/python3.12 /usr/local/bin/python3 /usr/local/bin/python3.12 /opt/venv/bin/python3 "$(command -v python3 2>/dev/null || true)"; do
  if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import vllm" 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || { echo "no Python here imports vllm"; exit 1; }'''

if modal is not None:
    _D = Params()
    app = modal.App("rigtune-phase4")
    INSTALL = FIND_ENGINE_PYTHON + r'''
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
"$PY" - <<'PYEOF'
SERVE_FLAGS_CHECK
PYEOF
'''.replace("SERVE_FLAGS_CHECK", SERVE_FLAGS_CHECK.strip())
    def _image(ref: str) -> "modal.Image":
        img = modal.Image.from_registry(ref, add_python=IMAGE_PYTHON).entrypoint([]).add_local_dir(
            REPO, "/src/rigtune", copy=True, ignore=[".git", ".claude", "**/__pycache__", "benchmarks", "tests",
                                                     "research_notes", "reports", "*.egg-info", "build", "dist"])
        for script in ("measure_endpoint.py", "make_agent_trace.py", "make_sharegpt_sessions.py",
                       "sleep_wake_check.py", "switch_check.py", "background_flood.py",
                       "phase4_facts.py"):  # phase4_facts also runs in the container
            img = img.add_local_file(REPO / "benchmarks" / script, f"{BENCH}/{script}", copy=True)
        return img.run_commands(f"echo {base64.b64encode(INSTALL.encode()).decode()} | base64 -d > /tmp/install.sh "
                                "&& bash /tmp/install.sh")

    image = _image(VLLM_IMAGE)
    volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)

    @app.function(image=image, volumes={"/vol": volume}, gpu="A100-80GB:4", memory=131072, timeout=8 * 3600)
    def run(params: dict, source: str = "", retry_failed: bool = False) -> dict:
        return _run_impl(params, volume, source, retry_failed)

    # Qwen4 (--vllm-image qwen4): its own build of vLLM, and host memory for its CPU-offloaded Engram table, some
    # 20.5 GB per engine (9 Dec 2026), four at once under replicas or stock data parallelism.
    @app.function(image=_image(VLLM_IMAGES["qwen4"]), volumes={"/vol": volume}, gpu="H100:4", memory=196608,
                  timeout=8 * 3600)
    def run_qwen4(params: dict, source: str = "", retry_failed: bool = False) -> dict:
        return _run_impl(params, volume, source, retry_failed)

    @app.local_entrypoint()
    def main(name: str = _D.name, model: str = _D.model, gpus: int = _D.gpus, workload: str = _D.workload,
             budget: str = _D.budget, profile: str = _D.profile, sleep_tp: str = _D.sleep_tp,
             max_in_flight: int = _D.max_in_flight, sched_level: int = _D.sched_level,
             sched_traces: int = _D.sched_traces, flood_users: int = _D.flood_users,
             flood_prompt_words: int = _D.flood_prompt_words, flood_max_tokens: int = _D.flood_max_tokens,
             sched_measure_minutes: float = _D.sched_measure_minutes,
             sched_queue_timeout: float = _D.sched_queue_timeout, ramp: str = _D.ramp,
             contenders: str = _D.contenders,
             ready_minutes: float = _D.ready_minutes, phase_minutes: float = _D.phase_minutes,
             layout_mixes: str = _D.layout_mixes, layout_levels: str = _D.layout_levels,
             layout_repeats: int = _D.layout_repeats, layout_measure_minutes: float = _D.layout_measure_minutes,
             switch_cycles: int = _D.switch_cycles, switch_load_seconds: float = _D.switch_load_seconds,
             engine: str = _D.engine, dataset: str = _D.dataset, smoke: bool = _D.smoke,
             trust_remote_code: bool = _D.trust_remote_code, vllm_image: str = _D.vllm_image,
             gpu: str = "A100-80GB", hf_secret: str = HF_SECRET, usd_per_gpu_hour: float = USD_PER_GPU_HOUR,
             hours: float = HOURS, retry_failed: bool = False, dry_run: bool = False, spawn: bool = False) -> None:
        values = dict(locals())
        if engine != "vllm":  # this file's image has vLLM only
            raise SystemExit(f"--engine {engine}: run benchmarks/modal_phase4_sglang.py, whose image has SGLang")
        _this_repo_first()
        p = Params(**{f.name: values[f.name] for f in fields(Params)})
        steps = build_plan(p)
        print(render_plan(p, steps, usd_per_gpu_hour, hf_secret, gpu, hours=hours), flush=True)
        if dry_run:
            return
        opts: Dict[str, Any] = {"gpu": f"{gpu}:{p.gpus}",
                                "timeout": int(min(24.0, hours) * 3600)}  # Modal allows 24 h at most
        if hf_secret:
            opts["secrets"] = [modal.Secret.from_name(hf_secret)]
        fn = {"": run, "qwen4": run_qwen4}[p.vllm_image].with_options(**opts)  # validate() knows the tags
        if spawn:  # with `modal run --detach`: a dropped local connection cannot cancel the run
            call = fn.spawn(asdict(p), source_version(), retry_failed)
            print(f"spawned {call.object_id}; results go to runs/{p.name}/ on the volume (summary.json when done)")
            return
        res = fn.remote(asdict(p), source_version(), retry_failed)
        for f in write_local(res):
            print(f"wrote {f}")
        print(tables(res))


if __name__ == "__main__":
    sys.exit(cli())
