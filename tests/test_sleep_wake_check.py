"""benchmarks/sleep_wake_check.py against fake vLLM engines: real HTTP servers whose sleep, wake and start-up are
told what to do, on fake GPUs whose memory they hold and let go."""

from __future__ import annotations

import importlib.util
import json
import random
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from tests.test_measure_and_proxy import _Server

ROOT = Path(__file__).resolve().parent.parent
TOTAL = 80_000.0  # MiB on each fake GPU, an A100 80 GB's worth
BASE = 500.0      # what a fake GPU holds with no engine on it


def _script():
    spec = importlib.util.spec_from_file_location("sleep_wake_check", ROOT / "benchmarks" / "sleep_wake_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeGpus:
    def __init__(self, n: int = 4):
        self.used = {g: BASE for g in range(n)}
        self.lock = threading.Lock()
        self.reads = 0

    def read(self, gpus):
        with self.lock:
            self.reads += 1
            return {g: (self.used[g], TOTAL) for g in gpus}

    def add(self, devices, mib: float) -> None:
        with self.lock:
            for g in devices:
                self.used[g] += mib


def fake_engine(gpus: FakeGpus, devices, held: float, residue: float, wake: str) -> FastAPI:
    """An engine holding `held` MiB on each of its GPUs; asleep it keeps `residue`. `wake`: "plain" wakes on
    /wake_up, "tags" only on ?tags=weights then ?tags=kv_cache, "never" not at all, "drift" wakes but answers
    differently after."""
    app = FastAPI()
    app.state.holding, app.state.sleeping, app.state.woken = held, False, set()

    def hold(mib: float) -> None:
        gpus.add(devices, mib - app.state.holding)
        app.state.holding = mib

    @app.get("/health")
    async def health():
        if wake == "sick" and app.state.sleeping:  # an engine that says it is unhealthy while asleep
            return JSONResponse({"error": "asleep"}, status_code=503)
        return {}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()  # read whole: a reply sent before the body is read can reset the connection
        assert body["messages"][0]["role"] == "user" and body["max_tokens"] > 0
        if app.state.sleeping:
            return JSONResponse({"error": "asleep"}, status_code=503)
        drifted = wake == "drift" and app.state.woken
        content = "Shelf 21 holds the most boxes, and 7 crates." if drifted else "Shelf 21 holds the most boxes."
        return {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": {"completion_tokens": 9}}

    @app.post("/sleep")
    async def sleep(req: Request):
        assert req.query_params.get("level") == "1"
        app.state.sleeping, app.state.woken = True, set()
        hold(residue)
        return Response(status_code=200)

    @app.get("/is_sleeping")
    async def is_sleeping():
        return {"is_sleeping": app.state.sleeping}

    @app.post("/wake_up")
    async def wake_up(req: Request):
        tags = req.query_params.getlist("tags")
        if wake == "never" or (wake == "tags" and not tags):
            return JSONResponse({"error": "cannot wake"}, status_code=500)
        app.state.woken |= set(tags or ["weights", "kv_cache"])
        if app.state.woken >= {"weights", "kv_cache"}:
            app.state.sleeping = False
            hold(held)
        return Response(status_code=200)

    return app


class _ServerOn(_Server):
    def __init__(self, app: FastAPI, port: int):
        self.port = port
        self.config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)


class FakeProc:
    def __init__(self, pid: int, server=None, app=None, gpus=None, devices=(), code=None):
        self.pid, self.server, self.app, self.gpus, self.devices = pid, server, app, gpus, devices
        self.code, self.stops = code, 0

    def poll(self):
        return self.code

    def stop(self, grace_s: float = 30.0):
        self.stops += 1
        if self.server is not None:
            self.server.__exit__(None, None, None)
            self.gpus.add(self.devices, -self.app.state.holding)
            self.app.state.holding, self.server = 0.0, None
        if self.code is None:
            self.code = -15
        return self.code


class FakeLauncher:
    """Starts a fake engine on the port the command names, holding its --gpu-memory-utilization of each GPU in
    CUDA_VISIBLE_DEVICES; one that would not fit exits at once with code 1, as vLLM refuses to start then."""

    def __init__(self, gpus: FakeGpus, residue: float = 1500.0, wake: str = "plain", fail_second: bool = False,
                 refusal: str = ""):
        self.gpus, self.residue, self.wake, self.fail_second, self.refusal = gpus, residue, wake, fail_second, refusal
        self.cmds, self.envs, self.procs = [], [], []

    def __call__(self, cmd, env, log_path):
        self.cmds.append(cmd)
        self.envs.append(env)
        port = int(cmd[cmd.index("--port") + 1])
        util = float(cmd[cmd.index("--gpu-memory-utilization") + 1]) if "--gpu-memory-utilization" in cmd else 0.9
        devices = [int(x) for x in env["CUDA_VISIBLE_DEVICES"].split(",")]
        held = util * TOTAL
        second = "--gpu-memory-utilization" in cmd
        fits = all(TOTAL - self.gpus.used[g] >= held for g in devices)
        if (second and self.fail_second) or not fits:
            if self.refusal:  # what vLLM writes to its log as it gives up
                log_path.write_text(self.refusal, encoding="utf-8")
            proc = FakeProc(4000 + len(self.procs), code=1)
        else:
            app = fake_engine(self.gpus, devices, held, self.residue, self.wake)
            self.gpus.add(devices, held)
            proc = FakeProc(4000 + len(self.procs), _ServerOn(app, port).__enter__(), app, self.gpus, devices)
        self.procs.append(proc)
        return proc


def _free_base(n: int = 4) -> int:
    """A port with the n-1 after it free too: each size takes two, the second engine's the next one up. Drawn
    below every system's ephemeral range, so no client connection of the test takes one of them meanwhile."""
    rng = random.Random()
    for _ in range(200):
        base = rng.randrange(20000, 30000 - n)
        try:
            for k in range(n):
                with socket.socket() as s:
                    s.bind(("127.0.0.1", base + k))
            return base
        except OSError:
            continue
    raise RuntimeError("no free run of ports")


FAST = {"settle_s": 0.0, "poll_s": 0.02, "release_timeout_s": 2.0}


def _run(tmp_path, launcher, gpus, tp="2,4"):
    out = tmp_path / "sleep-wake.json"
    code = _script().main(["--model", "fake/model", "--gpus", "0,1,2,3", "--tp", tp, "--port", str(_free_base()),
                           "--out", str(out)], launcher=launcher, memory=gpus.read, **FAST)
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_an_engine_that_sleeps_and_wakes_and_makes_room_gives_the_sleep_verdict(tmp_path, capsys):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus, residue=1500.0)
    code, res = _run(tmp_path, launcher, gpus)

    assert code == 0 and res["verdict"] == "sleep" and res["model"] == "fake/model"
    for tp in ("2", "4"):
        r = res["runs"][tp]
        assert r["verdict"] == "sleep" and r["failed_step"] is None and r["wake_form"] == "plain"
        devices = [str(g) for g in range(int(tp))]
        assert set(r["memory_mib"]["residue"]) == set(devices)
        assert all(v == 1500.0 for v in r["memory_mib"]["residue"].values())  # what the sleeper kept
        assert all(v == 72000.0 - 1500.0 for v in r["memory_mib"]["freed"].values())
        assert r["second_util"] == 0.90  # (80000 - 2000 - 2048) / 80000 = 0.949, capped at vLLM's default
        assert all(v == BASE + 1500.0 + 72000.0 for v in r["memory_mib"]["both"].values())
        assert set(r["timings_s"]) >= {"first_start", "first_request", "sleep", "second_start", "second_request",
                                       "second_stop", "second_release", "wake", "request_after_wake"}
        assert r["orphans"] == [] and {s["engine"] for s in r["stopped"]} == {"first", "second"}
        assert r["health_while_asleep"] == 200
    assert gpus.used == {g: BASE for g in range(4)}  # every engine let go of its memory

    first, second = launcher.cmds[0], launcher.cmds[1]
    assert first[:3] == ["vllm", "serve", "fake/model"] and "--enable-sleep-mode" in first
    assert first[first.index("--tensor-parallel-size") + 1] == "2" and "--gpu-memory-utilization" not in first
    assert second[second.index("--gpu-memory-utilization") + 1] == "0.90"
    assert second[second.index("--port") + 1] == str(int(first[first.index("--port") + 1]) + 1)
    assert [e["CUDA_VISIBLE_DEVICES"] for e in launcher.envs] == ["0,1", "0,1", "0,1,2,3", "0,1,2,3"]
    assert all(e["VLLM_SERVER_DEV_MODE"] == "1" and e["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" for e in launcher.envs)
    assert all(p.stops == 1 and p.code is not None for p in launcher.procs)
    line = capsys.readouterr().out.strip()
    assert line.startswith("sleep-wake check: sleep") and "tp2:" in line and "tp4:" in line and "\n" not in line


def test_a_sleep_that_frees_too_little_gives_the_restart_verdict(tmp_path):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus, residue=40_000.0)  # half the card kept asleep: a second engine would get 0.46
    code, res = _run(tmp_path, launcher, gpus, tp="2")

    r = res["runs"]["2"]
    assert code == 1 and res["verdict"] == "restart" and r["failed_step"] == "second engine size"
    assert "freed too little" in r["reason"] and "0.46" in r["reason"] and r["second_util"] == 0.46
    assert len(launcher.procs) == 1 and launcher.procs[0].stops == 1  # no second engine tried; the first stopped
    assert res["reason"].startswith("tp 2, second engine size:")
    assert gpus.used == {g: BASE for g in range(4)}


def test_a_second_engine_that_fails_to_start_gives_the_restart_verdict(tmp_path):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus, fail_second=True)
    code, res = _run(tmp_path, launcher, gpus, tp="2")

    r = res["runs"]["2"]
    assert code == 1 and res["verdict"] == "restart" and r["failed_step"] == "second engine start"
    assert "exited with code 1" in r["reason"]
    assert [p.stops for p in launcher.procs] == [1, 1]  # the one that never became ready is stopped too
    assert gpus.used == {g: BASE for g in range(4)}


def test_a_refusal_by_vllm_is_quoted_in_the_reason(tmp_path):
    gpus = FakeGpus()
    refusal = ("INFO 12-13 05:27:17 [api_server.py:1] vLLM API server version 0.33.0\n"
               "Traceback (most recent call last):\n"
               '  File "/usr/lib/python3/dist-packages/vllm/worker/gpu_worker.py", line 180, in init_device\n'
               "ValueError: Free memory on device (5.2/79.3 GiB) on startup is less than desired GPU memory "
               "utilization (0.90, 71.4 GiB).\n")
    code, res = _run(tmp_path, FakeLauncher(gpus, fail_second=True, refusal=refusal), gpus, tp="2")

    r = res["runs"]["2"]
    assert code == 1 and r["failed_step"] == "second engine start"
    assert r["reason"] == ("the second engine exited with code 1 before it was ready: ValueError: Free memory on "
                           "device (5.2/79.3 GiB) on startup is less than desired GPU memory utilization (0.90, "
                           "71.4 GiB). (see tp2-second.log)")


def test_the_last_error_line_of_an_engine_log_is_found(tmp_path):
    mod = _script()
    log = tmp_path / "engine.log"
    log.write_text("INFO starting\nTraceback (most recent call last):\n  File \"x.py\", line 1, in f\n"
                   "RuntimeError: first\nINFO shutting down\nvllm serve: error: unrecognized arguments: --nope\n"
                   "INFO bye\n", encoding="utf-8")
    assert mod.failure_line(log) == "vllm serve: error: unrecognized arguments: --nope"
    assert mod.failure_line(tmp_path / "missing.log") is None
    log.write_text("(EngineCore_DP0 pid=4570) ValueError: To serve at least one request ... increase "
                   "`gpu_memory_utilization`\nRuntimeError: Engine core initialization failed. See root cause above. "
                   "Failed core proc(s): {}\n", encoding="utf-8")
    assert mod.failure_line(log).startswith("(EngineCore_DP0 pid=4570) ValueError: To serve at least one request")
    log.write_text("INFO all well\n", encoding="utf-8")
    assert mod.failure_line(log) is None


def test_an_answer_after_waking_that_differs_from_before_the_sleep_gives_the_restart_verdict(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus, wake="drift"), gpus, tp="2")
    r = res["runs"]["2"]
    assert code == 1 and r["failed_step"] == "request after wake"
    assert "the answer after waking differs from the one before the sleep" in r["reason"]
    assert r["answer_before_sleep"] == "Shelf 21 holds the most boxes." != r["answer_after_wake"]


def test_an_engine_unhealthy_while_asleep_is_recorded_not_judged(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus, wake="sick"), gpus, tp="2")
    assert code == 0 and res["runs"]["2"]["health_while_asleep"] == 503


def test_a_wake_that_fails_in_both_forms_gives_the_restart_verdict(tmp_path):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus, wake="never")
    code, res = _run(tmp_path, launcher, gpus, tp="2")

    r = res["runs"]["2"]
    assert code == 1 and res["verdict"] == "restart" and r["failed_step"] == "wake"
    assert "/wake_up?tags=weights" in r["reason"] and "second_release" in r["timings_s"]  # it got that far
    assert all(p.stops == 1 for p in launcher.procs) and gpus.used == {g: BASE for g in range(4)}


def test_the_tagged_wake_is_tried_when_the_plain_one_fails(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus, wake="tags"), gpus, tp="2")

    r = res["runs"]["2"]
    assert code == 0 and r["verdict"] == "sleep" and r["wake_form"] == "tags"
    assert [a["call"] for a in r["wake_attempts"]] == ["/wake_up", "/wake_up?tags=weights", "/wake_up?tags=kv_cache"]


def test_engines_are_stopped_when_a_step_breaks_and_the_next_size_still_runs(tmp_path):
    """A memory reader that fails once the first engine is asleep: that size gets a verdict, both its engines are
    stopped, and the next size is checked on GPUs that are free again."""
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus)
    calls = {"n": 0}

    def flaky(devices):
        calls["n"] += 1
        if calls["n"] == 4:  # total, baseline, awake: the fourth is the read after the sleep
            raise RuntimeError("NVML went away")
        return gpus.read(devices)

    out = tmp_path / "x.json"
    code = _script().main(["--model", "m", "--gpus", "0,1,2,3", "--tp", "2,4", "--port", str(_free_base(4)),
                           "--out", str(out)], launcher=launcher, memory=flaky, **FAST)
    res = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1 and res["runs"]["2"]["failed_step"] == "sleep"
    assert "RuntimeError: NVML went away" in res["runs"]["2"]["reason"]
    assert res["runs"]["4"]["verdict"] == "sleep"
    assert all(p.stops == 1 for p in launcher.procs) and gpus.used == {g: BASE for g in range(4)}


def test_a_check_cut_off_keeps_what_it_measured_and_stops_its_engines(tmp_path):
    """A SIGTERM arrives as SystemExit (main's handler): the size checked is kept, the one under way is marked
    interrupted, and every engine is stopped."""
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus)
    wide = {"n": 0}

    def reader(devices):
        if len(devices) == 4:
            wide["n"] += 1
            if wide["n"] == 3:  # total, baseline, then the read after its first engine started
                raise SystemExit(143)
        return gpus.read(devices)

    out = tmp_path / "sleep-wake.json"
    with pytest.raises(SystemExit):
        _script().main(["--model", "m", "--gpus", "0,1,2,3", "--tp", "2,4", "--port", str(_free_base()), "--out",
                        str(out)], launcher=launcher, memory=reader, **FAST)
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["runs"]["2"]["verdict"] == "sleep" and res["runs"]["4"]["reason"].startswith("interrupted")
    assert res["verdict"] == "restart" and res["reason"] == "interrupted before every size was checked"
    assert all(p.stops == 1 for p in launcher.procs) and gpus.used == {g: BASE for g in range(4)}


def test_stopping_an_engine_ends_every_process_it_started(tmp_path):
    """The default launcher and stop, on real processes: an "engine" that starts a worker of its own, as vLLM's API
    server starts its engine core and workers. Stopping it leaves neither running."""
    mod = _script()
    pid_file = tmp_path / "worker.pid"
    code = ("import subprocess, sys, time\n"
            "w = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(w.pid))\n"
            "time.sleep(120)\n")
    proc = mod.launch([sys.executable, "-c", code], dict(__import__("os").environ), tmp_path / "engine.log")
    deadline = time.monotonic() + 30
    while not (pid_file.exists() and pid_file.read_text().strip()) and time.monotonic() < deadline:
        time.sleep(0.05)
    worker = int(pid_file.read_text())
    assert proc.poll() is None and psutil.pid_exists(worker)

    assert proc.stop(grace_s=5.0) is not None

    def gone(pid: int) -> bool:
        try:
            return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE  # killed, not yet reaped by init
        except psutil.NoSuchProcess:
            return True

    deadline = time.monotonic() + 10
    while not gone(worker) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert gone(worker)


def test_arguments_are_checked():
    mod = _script()
    assert mod.main(["--model", "m", "--gpus", "0,1", "--tp", "4", "--out", "x.json"]) == 2  # more than given
    assert mod.main(["--model", "m", "--gpus", "0,1", "--tp", "2", "--min-util", "0.95", "--out", "x.json"]) == 2
    assert mod.engine_cmd("m", 4, 8300, 0.856) == [
        "vllm", "serve", "m", "--tensor-parallel-size", "4", "--enable-sleep-mode", "--host", "127.0.0.1",
        "--port", "8300", "--gpu-memory-utilization", "0.86"]


def test_the_default_http_client_reports_a_server_that_is_not_there():
    status, text = _script().http_json("GET", f"http://127.0.0.1:{_free_base(1)}/health", None, 2.0)
    assert status == 0 and "Error" in text


def test_nvidia_smi_output_is_read_per_gpu(monkeypatch):
    mod = _script()

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="0, 1200, 81920\n1, 900, 81920\n", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod.nvidia_smi_memory([1]) == {1: (900.0, 81920.0)}
