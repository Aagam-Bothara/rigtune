"""The SGLang arm of phase 4 (benchmarks/modal_phase4.py with engine sglang, launched by modal_phase4_sglang.py): its
plan and commands, every SGLang and router flag checked against what that version takes, the smoke test's gate, a
whole run through fake operations, and the dry run. Nothing here starts Modal, a GPU or SGLang."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_modal_phase4_run import FakeOps

ROOT = Path(__file__).resolve().parent.parent
LEVELS = (8, 32, 64)
NEEDS = {"plain:8": 32, "plain:64": 256}  # as phase4_facts works them out, and as the vLLM run used them
ROUTER = json.loads((ROOT / "tests" / "fixtures" / "sglang_router-0.3.2-cli.json").read_text(encoding="utf-8"))
SGLANG_FLAGS = set(json.loads((ROOT / "rigtune" / "data" / "conformance" / "sglang-0.5.23.json")
                              .read_text(encoding="utf-8"))[0]["probe"]["flags"])


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _plan(**over):
    launcher = _load("modal_phase4_sglang")
    return launcher, launcher.phase4.build_plan(launcher.params(**over), py="py", out="/o", levels=LEVELS,
                                                needs=NEEDS)


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_the_plan_is_a_smoke_test_the_traces_a_calibration_and_the_ramp():
    launcher, steps = _plan()
    by = {s.label: s for s in steps}
    assert [s.label for s in steps] == ["smoke", "trace-s0", "trace-s4", "trace-s5", "trace-s6", "calibrate",
                                        "ramp-rigtune", "ramp-stock-sglang-tp", "ramp-stock-sglang-dp",
                                        "ramp-expert-sglang-dp"]
    assert by["smoke"].server == ["py", "-m", "sglang.launch_server", "--model-path", "Qwen/Qwen3.5-9B", "--tp-size",
                                  "4", "--host", "127.0.0.1", "--port", "9100", "--enable-cache-report"]
    assert by["calibrate"].cmd == ["rigtune", "recalibrate", "Qwen/Qwen3.5-9B", "--backend", "sglang", "--layout",
                                   "auto", "--workload", "long-concurrent", "--workload-file",
                                   "/o/agent-s0-n480.jsonl", "--budget", "30m"]
    vllm_calibrate = next(s for s in launcher.phase4.build_plan(launcher.phase4.Params(), levels=LEVELS, needs={
        **NEEDS, "finish:64": 640, "finish:8,32,64": 1920}) if s.label == "calibrate")
    assert by["calibrate"].limit_minutes == vllm_calibrate.limit_minutes == 120  # the layouts ignore --budget
    assert by["ramp-rigtune"].server == ["rigtune", "serve", "Qwen/Qwen3.5-9B", "--profile",
                                         launcher.phase4.PROFILE, "--port", "9100"]
    assert by["ramp-stock-sglang-tp"].server == by["smoke"].server
    assert by["ramp-stock-sglang-dp"].server == [
        "py", "-m", "sglang_router.launch_server", "--model-path", "Qwen/Qwen3.5-9B", "--dp-size", "4", "--host",
        "127.0.0.1", "--port", "9100", "--enable-cache-report", "--router-policy", "cache_aware"]
    # The tuned row: the same launcher and policy, one flag more, so the two differ in that flag alone.
    assert by["ramp-expert-sglang-dp"].server == by["ramp-stock-sglang-dp"].server + [
        "--router-balance-abs-threshold", "4"]
    assert "(data parallel 4, router defaults (cache_aware, balance threshold 64))" in by["ramp-stock-sglang-dp"].title
    assert "(data parallel 4, cache-aware router, balance threshold 4 (tuned))" in by["ramp-expert-sglang-dp"].title
    for contender in ("rigtune", "stock-sglang-tp", "stock-sglang-dp", "expert-sglang-dp"):
        assert [lv for _, lv, _ in by[f"ramp-{contender}"].measures] == [(8,), (64,), (8,)]
    assert not [s for s in steps if s.kind in ("sleep", "switch", "sched", "explain", "layout")]


def test_the_traces_are_the_vllm_runs_own_seeds_and_sizes():
    """So each ramp phase replays the same sessions on both engines, and calibration sees the same traffic."""
    launcher, steps = _plan()
    phase4 = launcher.phase4
    vllm = phase4.build_plan(phase4.Params(model="Qwen/Qwen3.5-9B"), py="py", out="/o", levels=LEVELS,
                             needs={**NEEDS, "finish:64": 640, "finish:8,32,64": 1920})
    vllm_traces = {s.creates: s.cmd for s in vllm if s.kind == "trace"}
    mine = {s.creates: s.cmd for s in steps if s.kind == "trace"}
    assert set(mine) == {"/o/agent-s0-n480.jsonl", "/o/agent-s4-n32.jsonl", "/o/agent-s5-n256.jsonl",
                         "/o/agent-s6-n32.jsonl"}
    assert all(vllm_traces[path] == cmd for path, cmd in mine.items())  # the same generator call for each
    ramp = {s.label: [_flag(c, "--workload-file") for _, _, c in s.measures] for s in vllm if s.kind == "ramp"}
    assert [_flag(c, "--workload-file") for _, _, c in
            next(s for s in steps if s.label == "ramp-rigtune").measures] == ramp["ramp-rigtune"]
    assert phase4.measurement_groups(launcher.params()) == [((8,), False), ((64,), False)]


def test_every_sglang_flag_is_one_sglang_0_5_23_takes():
    _, steps = _plan()
    for s in steps:
        for cmd in [s.server] + [c for _, _, c in s.measures]:
            if cmd[1:3] == ["-m", "sglang.launch_server"]:
                unknown = [x for x in cmd if x.startswith("--") and x not in SGLANG_FLAGS]
                assert not unknown, f"SGLang 0.5.23 has no {unknown}"


def test_the_router_command_is_one_sglang_router_0_3_2_takes():
    """Its combined launcher takes SGLang's own server flags and the router's with a router- prefix (read from its
    PyPI sdist into tests/fixtures/sglang_router-0.3.2-cli.json)."""
    launcher, steps = _plan()
    for label in ("ramp-stock-sglang-dp", "ramp-expert-sglang-dp"):
        dp = next(s for s in steps if s.label == label).server
        takes = (SGLANG_FLAGS | set(ROUTER["launch_server_router_flags"])
                 | set(ROUTER["launch_server_unprefixed_flags"]) | set(ROUTER["launch_server_own_flags"]))
        assert not [x for x in dp if x.startswith("--") and x not in takes], label
    dp = next(s for s in steps if s.label == "ramp-stock-sglang-dp").server
    takes = (SGLANG_FLAGS | set(ROUTER["launch_server_router_flags"]) | set(ROUTER["launch_server_unprefixed_flags"])
             | set(ROUTER["launch_server_own_flags"]))
    assert not [x for x in dp if x.startswith("--") and x not in takes]
    assert _flag(dp, "--router-policy") in ROUTER["policy_choices"]
    assert _flag(dp, "--router-policy") == ROUTER["policy_default"] == "cache_aware"  # its default, made visible
    assert f"sglang-router=={ROUTER['version']}" in launcher.SGLANG_PIP and ROUTER["module"] == "sglang_router"
    assert "--router-dp-worker-base-port" in ROUTER["launch_server_own_flags"]
    # Registered as written, without the prefix (router_args.py: "--worker-urls"): never --router-worker-urls.
    assert ROUTER["launch_server_unprefixed_flags"] == ["--worker-urls"]
    assert "--router-worker-urls" not in ROUTER["launch_server_router_flags"]
    assert not {"--host", "--port", "--router-host", "--router-port"} & set(
        ROUTER["launch_server_router_flags"] + ROUTER["launch_server_unprefixed_flags"])  # SGLang's own are used
    assert {"--router-policy", "--router-cache-threshold", "--router-request-timeout-secs"} <= set(
        ROUTER["launch_server_router_flags"])


def test_the_rigtune_commands_parse_with_the_real_cli(tmp_path):
    from typer.main import get_command

    from rigtune.cli import app

    commands = get_command(app).commands
    launcher = _load("modal_phase4_sglang")
    missing = [f"{n} {f}" for n, flags in launcher.REQUIRED_FLAGS.items() for f in flags
               if f not in {o for p in commands[n].params for o in p.opts}]
    if missing:
        pytest.skip(f"this tree's rigtune lacks {missing}")
    profile = tmp_path / "p.json"
    profile.write_text("{}", encoding="utf-8")
    steps = launcher.phase4.build_plan(launcher.params(), py="py", out=str(tmp_path), levels=LEVELS, needs=NEEDS)
    for s in steps:
        if s.creates:
            Path(s.creates).write_text("", encoding="utf-8")
    seen = 0
    for s in steps:
        for cmd in (s.cmd, s.server):
            if cmd and cmd[0] == "rigtune":
                cmd = [str(profile) if x == launcher.phase4.PROFILE else x for x in cmd]
                commands[cmd[1]].make_context(cmd[1], cmd[2:])  # parses and checks every option, runs nothing
                seen += 1
    assert seen == 2  # recalibrate, serve


def test_the_image_check_passes_here_and_the_image_is_modal_calibrates():
    launcher = _load("modal_phase4_sglang")
    q = subprocess.run([sys.executable, "-c", launcher.FLAGS_CHECK], cwd=ROOT, capture_output=True, text=True,
                       timeout=120)
    assert q.returncode == 0 and "every flag the SGLang run needs" in q.stdout, q.stderr
    assert launcher.SGLANG_BASE == "nvidia/cuda:13.0.1-devel-ubuntu24.04"
    assert launcher.SGLANG_PIP[:2] == ("sglang==0.5.23", "nvidia-ml-py")  # modal_calibrate.py's sglang_image
    text = (ROOT / "benchmarks" / "modal_calibrate.py").read_text(encoding="utf-8")
    assert launcher.SGLANG_BASE in text and '"sglang==0.5.23", "nvidia-ml-py"' in text
    assert "assert v == ('0.5.23', '0.3.2')" in launcher.INSTALL and launcher.FLAGS_CHECK.strip() in launcher.INSTALL
    assert "rigtune-python" in launcher.INSTALL and "from rigtune.cli import main" in launcher.INSTALL
    probe = next(line for line in launcher.INSTALL.splitlines() if "import sglang, sglang_router\";" in line)
    assert "2>/dev/null" not in probe  # a build that finds no Python with SGLang shows each import's error
    lines = launcher.INSTALL.splitlines()
    help_line = lines.index('"$PY" -m sglang_router.launch_server --help > /dev/null')
    assert any("assert v ==" in x for x in lines[:help_line])  # the versions checked first, then the launcher
    assert help_line < next(i for i, x in enumerate(lines) if "pip install --no-cache-dir /src/rigtune" in x)


class SGLangOps(FakeOps):
    """FakeOps with the smoke test's chat request: `smoke` says how the stock server fares."""

    def __init__(self, out, smoke="answers", router="ready", **kw):
        super().__init__(out, **kw)
        self.smoke, self.router, self.asked_workers = smoke, router, []

    def ready(self, proc, deadline, workers=0):
        self.asked_workers.append((proc.cmd[2] if proc.cmd[1] == "-m" else proc.cmd[1], workers))
        if "sglang.launch_server" in proc.cmd and self.smoke == "never ready" and not self.calls_after_smoke():
            return "exited with code 1"
        if workers and self.router == "stuck":
            return f"the router had 1 of {workers} workers healthy after 15 min"
        return super().ready(proc, deadline)

    def popen(self, cmd, log_path):
        proc = super().popen(cmd, log_path)
        if "sglang_router.launch_server" in cmd:  # four workers start; one takes every batch
            with open(log_path, "a", encoding="utf-8") as log:
                log.write("".join(f"[2026-12-14 03:00:0{r} DP{r}] Load weight end.\n" for r in range(4)))
                log.write("[2026-12-14 03:05:00 DP0] Decode batch, #running-req: 8, #token: 9000, token usage: 0.1\n"
                          "[2026-12-14 03:05:01 DP0] Prefill batch, #new-seq: 1, #running-req: 7, #queue-req: 0\n")
        return proc

    def calls_after_smoke(self):
        return any(c[0] in ("calibrate", "measure") for c in self.calls)

    def chat(self, model):
        self.calls.append(("chat", model))
        if self.smoke == "no answer":
            return False, "HTTP 500: model architecture Qwen3_5ForCausalLM is not supported"
        return True, "ready"


def _run(tmp_path, smoke="answers", router="ready"):
    launcher = _load("modal_phase4_sglang")
    p = launcher.params()
    out = tmp_path / "runs" / p.name
    ops = SGLangOps(out, smoke=smoke, router=router)
    ops.facts = lambda params: {"levels": list(LEVELS), "needs": NEEDS}
    return launcher.phase4, launcher.phase4.Runner(p, out, ops).run(), ops, out


def test_a_whole_run_through_fake_operations(tmp_path):
    phase4, summary, ops, out = _run(tmp_path)
    kinds = [c[0] for c in ops.calls if c[0] not in ("cleanup", "facts")]
    assert kinds[:3] == ["server", "chat", "trace"]  # the smoke test before anything else
    assert summary["codes"] == {"smoke": 0, "calibrate": 0, "ramp-rigtune": 0, "ramp-stock-sglang-tp": 0,
                                "ramp-stock-sglang-dp": 0, "ramp-expert-sglang-dp": 0}
    assert summary["smoke"]["answer"] == "ready" and summary["rigtune_pick"]["replicas"] == 2
    assert [r["tok_s"] for r in summary["ramp"]["stock-sglang-dp"]] == [1000.0, 1000.0, 1000.0]
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert text.startswith("# Phase 4 on SGLang: Qwen/Qwen3.5-9B on 4 GPUs") and "## 1. Smoke test: passed" in text
    assert "| phase | users | figure | rigtune | stock-sglang-tp | stock-sglang-dp | expert-sglang-dp |" in text
    assert "| 2 | 64 | tok/s | 1,000 | 1,000 | 1,000 | 1,000 |" in text
    assert "| 2 | 64 | task p95 s | 40.0 | 40.0 | 40.0 | 40.0 |" in text
    assert "- **expert-sglang-dp**: data parallel 4, cache-aware router, balance threshold 4 (tuned)" in text
    assert "--router-balance-abs-threshold: 64 (its default) for stock-sglang-dp, 4 for expert-sglang-dp" in text
    # The fake router logged every batch on DP0: the spread says so, worker by worker.
    assert summary["dp_spread"]["stock-sglang-dp"]["counts"] == {"DP0": 2, "DP1": 0, "DP2": 0, "DP3": 0}
    assert ("Spread over stock-sglang-dp's workers, the scheduler's log lines (prefill and decode batches) with "
            "#running-req above 0, per DP rank, the whole ramp: DP0 2, DP1 0, DP2 0, DP3 0.") in text
    assert "--enable-cache-report: it only adds the cached-token count" in text
    assert "## a. Sleep/wake check" not in text


@pytest.mark.parametrize("smoke, reason", [
    ("no answer", "no answer to a chat request: HTTP 500: model architecture Qwen3_5ForCausalLM is not supported"),
    ("never ready", "the server exited with code 1"),
])
def test_a_failed_smoke_test_stops_the_run_and_says_why(tmp_path, smoke, reason):
    phase4, summary, ops, out = _run(tmp_path, smoke)
    assert summary["codes"]["smoke"] in (3, 8) and summary["smoke"]["reason"].startswith(reason)
    assert not [c for c in ops.calls if c[0] in ("trace", "calibrate", "measure")]  # nothing more spent
    assert ops.killed.count("-m") == 1  # the smoke test's server, stopped
    for label in ("calibrate", "ramp-rigtune", "ramp-stock-sglang-tp", "ramp-stock-sglang-dp", "ramp-expert-sglang-dp"):
        assert summary["codes"][label] is None and summary["skipped"][label].startswith("the smoke test failed: ")
    text = phase4.tables(summary)
    assert "## 1. Smoke test: failed" in text and reason in text


def test_the_router_step_waits_for_every_worker_and_the_others_do_not(tmp_path):
    _, steps = _plan()
    assert {s.label: s.workers for s in steps if s.server} == {
        "smoke": 0, "ramp-rigtune": 0, "ramp-stock-sglang-tp": 0, "ramp-stock-sglang-dp": 4,
        "ramp-expert-sglang-dp": 4}
    phase4, summary, ops, _ = _run(tmp_path, router="stuck")
    assert ("sglang_router.launch_server", 4) in ops.asked_workers and ("sglang.launch_server", 0) in ops.asked_workers
    assert summary["codes"]["ramp-stock-sglang-dp"] == 3 and summary["codes"]["ramp-stock-sglang-tp"] == 0
    assert not [c for c in ops.calls if c == ("measure", "ramp-stock-sglang-dp-p1-8")]  # never on fewer GPUs
    assert summary["not_ready"]["ramp-stock-sglang-dp"].startswith("the router had 1 of 4 workers healthy")
    assert "ramp-stock-sglang-dp was not measured: the router had 1 of 4 workers healthy" in phase4.tables(summary)


@pytest.mark.parametrize("counts, expected", [
    ([0, 1, 2, 3, 4], "ready"),
    ([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
     "the router had 1 of 4 workers healthy after 0.01 min"),
])
def test_ready_asks_the_router_how_many_workers_are_healthy(counts, expected):
    """ContainerOps.ready against a fake router: /v1/models answers once one worker is in; /readiness counts them."""
    import time

    from fastapi import FastAPI

    from tests.test_measure_and_proxy import _Server

    phase4 = _load("modal_phase4")
    app, seen = FastAPI(), list(counts)

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "m"}]}

    @app.get("/readiness")
    async def readiness():
        n = seen.pop(0) if len(seen) > 1 else seen[0]
        return {"healthy_workers": n, "total_workers": 4}

    class Running:
        returncode = None

        def poll(self):
            return None

    with _Server(app) as server:
        ops = phase4.ContainerOps(volume=None, env={}, py="py", ready_minutes=0.01, port=server.port, poll_s=0.02)
        state = ops.ready(Running(), time.monotonic() + (5.0 if expected == "ready" else 0.6), workers=4)
        assert state == expected
        assert ops.ready(Running(), time.monotonic() + 5.0) == "ready"  # without workers: /v1/models alone


def test_the_spread_counts_busy_scheduler_lines_per_worker(tmp_path):
    phase4 = _load("modal_phase4")
    log = tmp_path / "server.log"
    log.write_text("\n".join([
        "[2026-12-14 03:00:01 DP0] Load weight begin. avail mem=78.00 GB",
        "[2026-12-14 03:00:02 DP1] Load weight begin. avail mem=78.00 GB",
        "[2026-12-14 03:05:00 DP0] Prefill batch, #new-seq: 1, #new-token: 1024, #cached-token: 0, token usage: 0.01, "
        "#running-req: 0, #queue-req: 0,",  # nothing running: not counted
        "[2026-12-14 03:05:01 DP0] Decode batch, #running-req: 3, #token: 4096, token usage: 0.02,",
        "[2026-12-14 03:05:02 DP2 TP0] Decode batch, #running-req: 1, #token: 900,",
        "[2026-12-14 03:05:03 DP3] Cache flushed",
        "[2026-12-14 03:05:04] Decode batch, #running-req: 5, #token: 1",  # no rank: not anyone's
        "[2026-12-14 03:05:05 DP1] Scheduler state: #running-req=2 #queue-req=0",
        "INFO:     127.0.0.1:5000 - \"POST /generate HTTP/1.1\" 200 OK  DP0 #running-req: 9",  # not a scheduler line
    ]), encoding="utf-8")
    spread = phase4.dp_spread(log)
    assert spread["counts"] == {"DP0": 1, "DP1": 1, "DP2": 1, "DP3": 0}
    assert spread["ranks_seen"] == ["DP0", "DP1", "DP2", "DP3"] and "#running-req above 0" in spread["counted"]
    assert phase4.dp_spread(tmp_path / "missing.log")["counts"] == {}


def test_an_older_params_json_without_the_engine_resumes_as_vllm(tmp_path):
    """The vLLM run in flight wrote its params.json before the engine setting existed: a restart must not refuse it."""
    phase4 = _load("modal_phase4")
    from dataclasses import asdict

    p = phase4.Params(sched_traces=1, contenders="stock-tp", layout_mixes="", sleep_tp="", switch_cycles=0)
    out = tmp_path / "runs" / p.name
    out.mkdir(parents=True)
    old = {k: v for k, v in asdict(p).items() if k != "engine"}
    (out / "params.json").write_text(json.dumps({**old, "sources": ["9ed8a5c"]}), encoding="utf-8")
    ops = FakeOps(out)
    phase4.Runner(p, out, ops).run()  # not refused
    assert json.loads((out / "params.json").read_text(encoding="utf-8"))["engine"] == "vllm"


def test_the_dry_run_prints_the_plan_and_the_cost(monkeypatch, capsys):
    launcher = _load("modal_phase4_sglang")

    def refuse(cmd, *a, **k):  # reading the tree's version is all it may run
        if list(cmd[:2]) != ["git", "describe"]:
            raise AssertionError(f"the dry run ran {cmd}")
        return subprocess.CompletedProcess(cmd, 0, stdout="9ed8a5c\n", stderr="")

    monkeypatch.setattr("subprocess.run", refuse)
    monkeypatch.setattr("subprocess.Popen", refuse)
    assert launcher.cli(["--dry-run"]) == 0
    text = capsys.readouterr().out
    steps = launcher.phase4.build_plan(launcher.params())
    for s in steps:
        for cmd in [s.cmd, s.server] + [c for _, _, c in s.measures]:
            if cmd:
                assert launcher.phase4._show(cmd, "<the profile step 3 calibrates>") in text
    c = launcher.phase4.cost(launcher.params(), steps, 2.69, hours=3.0)
    assert 100 <= c["minutes"] <= 120 and f"about ${c['usd']:.0f} at $2.69 per GPU-hour" in text
    assert "At most: 3 h, the Modal timeout (--hours), $32." in text
    assert "results in /vol/runs/p4s-qwen3.5-9b-a100x4/" in text and "This tree: 9ed8a5c" in text


def test_the_dry_run_reads_this_repos_presets_before_it_plans(monkeypatch, capsys):
    launcher = _load("modal_phase4_sglang")
    order = []
    monkeypatch.setattr(launcher.phase4, "_this_repo_first", lambda: order.append("repo first"))
    monkeypatch.setattr(launcher.phase4, "build_plan", lambda p, **kw: order.append("plan") or [])
    monkeypatch.setattr(launcher.phase4, "source_version", lambda: "x")
    assert launcher.cli(["--dry-run"]) == 0
    assert order[:2] == ["repo first", "plan"]


def test_the_vllm_entrypoint_refuses_the_sglang_engine():
    pytest.importorskip("modal")
    phase4 = _load("modal_phase4")
    with pytest.raises(SystemExit, match="modal_phase4_sglang.py"):
        phase4.main.info.raw_f(engine="sglang", dry_run=True)


def test_it_imports_and_plans_without_modal(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    for name in ("modal_phase4", "modal_phase4_sglang"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    launcher = _load("modal_phase4_sglang")
    assert launcher.modal is None and not hasattr(launcher, "app") and not hasattr(launcher.phase4, "app")
    assert len(launcher.phase4.build_plan(launcher.params(), levels=LEVELS, needs=NEEDS)) == 10
