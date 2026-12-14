"""benchmarks/switch_check.py against fake vLLM engines: real HTTP servers that stream, count the requests they hold in
/metrics, keep a prefix cache, sleep and wake, on fake GPUs whose memory they hold and let go. Each can be told to
misbehave the way a real switch could."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import random
import socket
import threading
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from tests.test_measure_and_proxy import _Server

ROOT = Path(__file__).resolve().parent.parent
TOTAL, BASE, RESIDUE = 80_000.0, 500.0, 1500.0  # MiB per fake GPU: its size, with no engine, a sleeper's leftover


def _script():
    spec = importlib.util.spec_from_file_location("switch_check", ROOT / "benchmarks" / "switch_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeGpus:
    def __init__(self, n: int = 4):
        self.used = {g: BASE for g in range(n)}
        self.lock = threading.Lock()

    def read(self, gpus):
        with self.lock:
            return {g: (self.used[g], TOTAL) for g in gpus}

    def add(self, devices, mib: float) -> None:
        with self.lock:
            for g in devices:
                self.used[g] += mib


def fake_engine(name: str, gpus: FakeGpus, devices, held: float, modes: set) -> FastAPI:
    """Like vLLM: the prefix cache holds whole 16-token blocks (a repeated prompt recomputes its last token), and
    /metrics counts a finished request a moment after its stream ends. modes: "stale" keeps the prefix cache through
    a reset and a sleep, "wrong" answers differently once woken, "second_differs" answers a cached prompt a token
    differently once woken, "no_count" reports no cached tokens, "no_cache" never caches, "busy" always reports a
    running request, "reset_fails" refuses /reset_prefix_cache, "creep" leaves 300 MiB more behind at each sleep."""
    app = FastAPI()
    st = app.state
    st.holding, st.sleeping, st.woken, st.seen, st.running, st.calls, st.sleeps = held, False, 0, set(), 0, [], 0

    def hold(mib: float) -> None:
        gpus.add(devices, mib - st.holding)
        st.holding = mib

    @app.get("/health")
    async def health():
        return {}

    @app.get("/metrics")
    async def metrics():
        running = 1 if "busy" in modes else st.running
        return PlainTextResponse("# HELP vllm:num_requests_running Number of requests in model execution batches.\n"
                                 "# TYPE vllm:num_requests_running gauge\n"
                                 f'vllm:num_requests_running{{engine="0",model_name="m"}} {running}.0\n'
                                 f'vllm:num_requests_waiting{{engine="0",model_name="m"}} 0.0\n')

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        if st.sleeping:
            return JSONResponse({"error": "asleep"}, status_code=503)
        prompt = json.dumps(body["messages"])
        tokens = len(prompt) // 4
        cached = (tokens - 1) // 16 * 16 if prompt in st.seen and "no_cache" not in modes else 0
        st.seen.add(prompt)
        text = f"{name}: shelf 21 holds the most boxes, and 6 crates."
        if st.woken and ("wrong" in modes or ("second_differs" in modes and cached)):
            text = f"{name}: shelf 21 holds the most boxes, and 7 crates."
        usage = {"prompt_tokens": tokens, "completion_tokens": body["max_tokens"]}
        if "no_count" not in modes:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        if not body.get("stream"):
            return {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": usage}

        async def gen():
            st.running += 1
            try:
                for _ in range(body["max_tokens"]):
                    await asyncio.sleep(0.005)
                    yield f"data: {json.dumps({'choices': [{'delta': {'content': 'x '}}]})}\n\n"
                yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
                yield "data: [DONE]\n\n"
            finally:  # the engine's count drops a moment after the stream ends
                asyncio.get_running_loop().call_later(0.1, lambda: setattr(st, "running", st.running - 1))

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/reset_prefix_cache")
    async def reset():
        st.calls.append("reset")
        if "reset_fails" in modes:
            return JSONResponse({"error": "blocks still in use"}, status_code=400)
        if "stale" not in modes:  # stale: says it reset, and did not
            st.seen.clear()
        return Response(status_code=200)

    @app.post("/sleep")
    async def sleep(req: Request):
        assert req.query_params.get("level") == "1"
        st.calls.append("sleep")
        st.sleeping = True
        st.sleeps += 1
        if "stale" not in modes:
            st.seen.clear()  # level 1 drops the KV cache, and with it what the prefix cache pointed at
        hold(RESIDUE + (300.0 * st.sleeps if "creep" in modes else 0.0))
        return Response(status_code=200)

    @app.get("/is_sleeping")
    async def is_sleeping():
        return {"is_sleeping": st.sleeping}

    @app.post("/wake_up")
    async def wake_up():
        st.calls.append("wake")
        st.sleeping, st.woken = False, st.woken + 1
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
    def __init__(self, pid, server=None, app=None, gpus=None, devices=(), code=None):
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
    def __init__(self, gpus: FakeGpus, modes=None, refuse=None):
        self.gpus, self.modes = gpus, modes or {}  # engine name -> its modes
        self.refuse = refuse or {}  # engine name -> (exit code, what vLLM writes to its log as it refuses to start)
        self.cmds, self.envs, self.procs, self.apps = [], [], [], {}

    def __call__(self, cmd, env, log_path):
        self.cmds.append(cmd)
        self.envs.append(env)
        name = log_path.stem.replace("switch-", "")
        port = int(cmd[cmd.index("--port") + 1])
        util = float(cmd[cmd.index("--gpu-memory-utilization") + 1]) if "--gpu-memory-utilization" in cmd else 0.9
        devices = [int(x) for x in env["CUDA_VISIBLE_DEVICES"].split(",")]
        held = util * TOTAL
        if name in self.refuse:
            code, text = self.refuse[name]
            log_path.write_text(text, encoding="utf-8")
            proc = FakeProc(5000 + len(self.procs), code=code)
        elif not all(TOTAL - self.gpus.used[g] >= held for g in devices):
            proc = FakeProc(5000 + len(self.procs), code=1)
        else:
            app = self.apps[name] = fake_engine(name, self.gpus, devices, held, set(self.modes.get(name, ())))
            self.gpus.add(devices, held)
            proc = FakeProc(5000 + len(self.procs), _ServerOn(app, port).__enter__(), app, self.gpus, devices)
        self.procs.append(proc)
        return proc


def _free_base(n: int = 3) -> int:
    rng = random.Random()
    for _ in range(200):
        base = rng.randrange(30000, 32000 - n)  # below every system's ephemeral range
        try:
            for k in range(n):
                with socket.socket() as s:
                    s.bind(("127.0.0.1", base + k))
            return base
        except OSError:
            continue
    raise RuntimeError("no free run of ports")


FAST = {"settle_s": 0.0, "poll_s": 0.02, "drain_timeout_s": 2.0, "request_timeout_s": 10.0, "spike_window_s": 0.1,
        "host": lambda pids: {"source": "rss", "bytes": 2**30 * len(pids)}}


def _run(tmp_path, launcher, gpus, args=(), cycles=1, **inject):
    out = tmp_path / "switch.json"
    argv = ["--model", "m", "--gpus", "0,1,2,3", "--cycles", str(cycles), "--load-seconds", "0.3", "--light-users", "2",
            "--heavy-users", "4", "--max-tokens", "4", "--drain-poll-s", "0.05", "--port", str(_free_base()),
            "--out", str(out), *args]
    code = _script().main(argv, launcher=launcher, memory=gpus.read, **{**FAST, **inject})
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_two_layouts_switch_back_and_forth_under_load(tmp_path, capsys):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus)
    code, res = _run(tmp_path, launcher, gpus, cycles=2)

    assert code == 0 and res["verdict"] == "switch ok", res["reason"]
    assert [(s["cycle"], s["from"], s["to"]) for s in res["switches"]] == [
        (1, "light", "heavy"), (1, "heavy", "light"), (2, "light", "heavy"), (2, "heavy", "light")]
    for s in res["switches"]:
        assert list(s["steps_s"]) == ["stop", "drain", "reset", "sleep", "wake", "canary"]
        assert s["gap_s"] == round(sum(s["steps_s"].values()), 3) and s["ok"]
        assert list(s["memory_mib"]) == list(s["steps_s"])  # every GPU read after every step
        assert s["drain"]["polls"] >= 2  # two quiet polls in a row, at the engine
        last_two = s["drain"]["seen"][-2:]  # every poll's raw counts kept: running, waiting
        assert all(poll[e] == [0.0, 0.0] for poll in last_two for e in poll if e != "t_s")
        for c in s["canary"].values():
            assert c["first_cached_tokens"] == 0 and c["second_cached_tokens"] > 0
            assert c["first_matches"] and c["second_matches"]
    assert set(res["switches"][0]["canary"]) == {"heavy-a", "heavy-b"} and set(res["switches"][1]["canary"]) == {
        "light"}

    # The heavy layout: two TP=2 engines on a half each, at 0.85 to leave the light one's leftover room when they
    # wake; the light one on all four, at what the sleepers left: (80000 - 2000 - 2048) / 80000 -> 0.90, its KV
    # cache sized by vLLM itself (no --kv-cache-memory-bytes), which holds for any model.
    by_name = {e["CUDA_VISIBLE_DEVICES"]: c for c, e in zip(launcher.cmds, launcher.envs)}
    for devices in ("0,1", "2,3"):
        c = by_name[devices]
        assert c[c.index("--tensor-parallel-size") + 1] == "2" and c[c.index("--gpu-memory-utilization") + 1] == "0.85"
        assert "--kv-cache-memory-bytes" not in c
    light = by_name["0,1,2,3"]
    assert light[light.index("--tensor-parallel-size") + 1] == "4"
    assert light[light.index("--gpu-memory-utilization") + 1] == "0.90" and "--kv-cache-memory-bytes" not in light
    assert res["light_sizing"]["size_by"] == "util" and res["light_sizing"]["kv_cache_memory_bytes"] is None
    assert all("--enable-sleep-mode" in c and "--enable-prompt-tokens-details" in c for c in launcher.cmds)
    assert all(e["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and e["VLLM_SERVER_DEV_MODE"] == "1" for e in launcher.envs)
    for name, app in launcher.apps.items():
        calls = app.state.calls
        assert all(calls[i - 1] == "reset" for i, c in enumerate(calls) if c == "sleep"), (name, calls)

    phases = res["phases"]
    assert [(p["layout"], p["after"]) for p in phases] == [
        ("light", "setup"), ("heavy", "switch"), ("light", "switch"), ("heavy", "switch"), ("light", "switch")]
    assert all(p["requests"] > 0 and p["failed"] == 0 and p["first_ttft_max_s"] is not None for p in phases)
    assert len(res["leftover_mib"]) == 4 and all(v == 2 * RESIDUE for lv in res["leftover_mib"] for v in lv.values())
    assert res["creep_mib"] == 0 and not res["creeps"]
    assert res["host_memory_peak"] == {"source": "rss", "gib": 3.0}  # three engines' trees at most
    assert all(p.stops == 1 for p in launcher.procs) and gpus.used == {g: BASE for g in range(4)}
    line = capsys.readouterr().out.strip()
    assert line.startswith("switch check: switch ok") and "4 switches" in line and "leftover steady" in line


def test_a_prefix_cache_that_outlives_the_sleep_fails_the_canary(tmp_path):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus, {"heavy-a": {"stale"}})
    code, res = _run(tmp_path, launcher, gpus)

    assert code == 1 and res["verdict"] == "switch failed"
    assert res["reason"].startswith("cycle 1, light->heavy, canary: heavy-a's first answer after waking reused")
    assert res["switches"][-1]["reason"].startswith("heavy-a's first answer")
    assert all(p.stops == 1 for p in launcher.procs) and gpus.used == {g: BASE for g in range(4)}


def test_a_second_answer_served_from_the_cache_may_differ_by_a_token(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus, {"heavy-a": {"second_differs"}}), gpus)
    assert code == 0, res["reason"]
    c = res["switches"][0]["canary"]["heavy-a"]
    assert c["first_matches"] and not c["second_matches"] and c["first_cached_tokens"] == 0


def test_an_engine_that_reports_no_cached_tokens_cannot_pass_the_canary(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus, {"heavy-b": {"no_count"}}), gpus)
    assert code == 1 and "heavy-b reported no cached-token count" in res["reason"]


def test_an_engine_whose_prefix_cache_does_not_work_fails_the_self_test(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus, {"heavy-a": {"no_cache"}}), gpus)
    assert code == 1 and "its prefix cache is not working, so the check cannot see a stale one" in res["reason"]


def test_an_answer_that_changes_after_waking_fails_the_canary(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus, {"heavy-b": {"wrong"}}), gpus)
    assert code == 1 and "heavy-b's first canary answer after waking differs" in res["reason"]


def test_an_engine_that_never_drains_fails_the_switch(tmp_path):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus, {"light": {"busy"}})
    code, res = _run(tmp_path, launcher, gpus, drain_timeout_s=0.3)

    assert code == 1 and res["reason"].startswith("cycle 1, light->heavy, drain: the engines did not drain")
    assert "sleep" not in launcher.apps["light"].state.calls  # never put to sleep with requests in it
    assert all(p.stops == 1 for p in launcher.procs)


def test_a_prefix_cache_reset_that_fails_stops_the_switch_before_the_sleep(tmp_path):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus, {"light": {"reset_fails"}})
    code, res = _run(tmp_path, launcher, gpus)

    assert code == 1 and "cycle 1, light->heavy, reset: POST /reset_prefix_cache failed" in res["reason"]
    assert launcher.apps["light"].state.calls == ["reset"]


def test_a_switch_slower_than_the_limit_gives_the_failed_verdict(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus), gpus, args=["--max-gap", "0"])
    assert code == 1 and res["verdict"] == "switch failed" and "the gap was" in res["reason"]
    assert len(res["switches"]) == 2 and not any(s["ok"] for s in res["switches"])  # every switch still measured


def test_leftover_that_grows_from_cycle_to_cycle_is_reported(tmp_path):
    gpus = FakeGpus()
    code, res = _run(tmp_path, FakeLauncher(gpus, {"heavy-a": {"creep"}, "light": {"creep"}}), gpus)
    assert code == 0 and res["creeps"] and res["creep_mib"] == 300.0  # heavy-a's second sleep left 300 MiB more
    assert "leftover creeps" in _script().summary_line(res)


def test_too_little_room_for_the_light_layout_fails_before_it_starts(tmp_path):
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus)
    code, res = _run(tmp_path, launcher, gpus, args=["--size-by", "kv-bytes", "--light-overhead-gb", "80"])
    assert code == 1 and res["reason"].startswith("setup: the sleeping heavy layout left too little room")
    assert len(launcher.procs) == 2 and all(p.stops == 1 for p in launcher.procs)


def test_vllm_refusing_the_light_layouts_flags_gives_a_verdict_that_names_them(tmp_path):
    """vLLM may not take --kv-cache-memory-bytes beside --gpu-memory-utilization: the check finds out, and says so
    rather than crash."""
    gpus = FakeGpus()
    said = ("vllm serve: error: argument --kv-cache-memory-bytes: not allowed with argument "
            "--gpu-memory-utilization")
    launcher = FakeLauncher(gpus, refuse={"light": (2, f"usage: vllm serve [-h] ...\n{said}\n")})
    code, res = _run(tmp_path, launcher, gpus, args=["--size-by", "kv-bytes"])

    kv = int((0.9 * TOTAL - 8192) * 2**20)
    assert code == 1 and res["verdict"] == "switch failed" and res["switches"] == []
    assert res["reason"] == (f"setup: the light layout did not start with --gpu-memory-utilization 0.90 "
                             f"--kv-cache-memory-bytes {kv}: light exited with code 2 before it was ready: {said} "
                             "(see switch-light.log)")
    assert all(p.stops == 1 for p in launcher.procs) and gpus.used == {g: BASE for g in range(4)}


def test_a_check_cut_off_keeps_every_switch_it_made_and_stops_its_engines(tmp_path):
    """A SIGTERM arrives as SystemExit (main's handler) during the third switch: the first two are in the file."""
    gpus = FakeGpus()
    launcher = FakeLauncher(gpus)
    calls = {"n": 0}

    def host(pids):
        calls["n"] += 1
        if calls["n"] == 2 + 2 * 6 + 1:  # setup's two readings, two switches of six steps, then the third's first
            raise SystemExit(143)
        return {"source": "rss", "bytes": 1}

    out = tmp_path / "switch.json"
    with pytest.raises(SystemExit):
        _script().main(["--model", "m", "--gpus", "0,1,2,3", "--cycles", "2", "--load-seconds", "0.3",
                        "--light-users", "2", "--heavy-users", "2", "--max-tokens", "4", "--drain-poll-s", "0.05",
                        "--port", str(_free_base()), "--out", str(out)],
                       launcher=launcher, memory=gpus.read, **{**FAST, "host": host})
    res = json.loads(out.read_text(encoding="utf-8"))
    assert [s["ok"] for s in res["switches"][:2]] == [True, True] and len(res["switches"]) == 3
    assert res["verdict"] == "switch failed" and res["reason"] == "interrupted before every cycle was run"
    assert all(p.stops == 1 for p in launcher.procs) and gpus.used == {g: BASE for g in range(4)}


def test_the_load_needs_no_rigtune_and_times_the_first_generated_token(tmp_path, monkeypatch):
    """Run on vLLM's Python alone (the pre-check's image installs no rigtune): any import of rigtune fails here."""
    import sys
    import threading

    gpus = FakeGpus(2)
    app = fake_engine("e", gpus, [0], 1000.0, set())
    port = _free_base(1)
    mod = _script()
    for name in [n for n in sys.modules if n == "rigtune" or n.startswith("rigtune.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "rigtune", None)
    with _ServerOn(app, port):
        stop, begun = threading.Event(), threading.Event()
        load = mod.http_load("m", users=2, max_tokens=4)
        timer = threading.Timer(0.3, stop.set)
        timer.start()
        records = load([f"http://127.0.0.1:{port}"], stop, begun)
    assert begun.is_set() and records and all(r["ok"] and r["ttft_s"] > 0 for r in records)
    assert mod.generated('{"choices": [{"delta": {"reasoning_content": "hm"}}]}')
    assert not mod.generated('{"choices": [{"delta": {"role": "assistant"}}]}') and not mod.generated(" [DONE]")


def test_the_engines_request_counts_are_read_from_vllm_metrics():
    mod = _script()
    text = ("# HELP vllm:num_requests_running Number of requests in model execution batches.\n"
            "# TYPE vllm:num_requests_running gauge\n"
            'vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3-8B"} 3.0\n'
            'vllm:num_requests_running{engine="1",model_name="Qwen/Qwen3-8B"} 1.0\n'
            'vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen3-8B"} 2.0\n'
            'vllm:num_requests_waiting_by_reason{reason="capacity"} 9.0\n')
    assert mod.engine_queue(text) == 6 and mod.engine_counts(text) == (4.0, 2.0)
    assert mod.engine_queue('vllm:num_requests_running{engine="0"} 0.0\n') is None  # no waiting count: cannot judge


def test_arguments_are_checked(tmp_path):
    mod = _script()
    assert mod.main(["--model", "m", "--gpus", "0,1,2", "--out", str(tmp_path / "x.json")]) == 2
    assert mod.main(["--model", "m", "--gpus", "0,1", "--cycles", "0", "--out", str(tmp_path / "x.json")]) == 2
