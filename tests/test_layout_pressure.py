"""How full each engine's KV cache gets during multi-GPU layout trials (calibrate/pressure.py LayoutWatch)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request, Response

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure as M
from rigtune.calibrate import pressure as P
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import Workload, get_workload
from rigtune.models import Config, Profile, TrialMetrics, TrialResult
from tests.conftest import make_hw
from tests.test_measure_and_proxy import _Server
from tests.test_overload import KV, LOAD, PRE, _scrapes, _vllm

CFG = Config(backend="fake", quant="none", ctx=128, batch=1)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 0.02)


def _sglang(use, waiting):
    app = FastAPI()

    @app.get("/v1/loads")
    def loads(request: Request):
        if request.headers.get("authorization") != "Bearer k":
            return Response(status_code=401)
        return {"loads": [{"token_usage": use, "num_waiting_reqs": waiting}]}

    return app


def _hanging(release):
    """An engine whose every metrics request is accepted and never answered (until the test ends)."""
    app = FastAPI()

    @app.get("/{path:path}")
    async def hang(path: str):
        while not release.is_set():
            await asyncio.sleep(0.02)
        return {}

    return app


def _level(monkeypatch, apps, metrics_path, readings=4, seconds=0.0, release=None):
    """One level of a trial whose engines are `apps`, and how long the trial took beyond the level itself. The level
    lasts until each engine has been asked `readings` times during it and has said its script to the end (1 s at most
    for those that are not read again after the first time, 10 s for a script)."""
    asked, level_s = {}, []
    real = P.CacheWatch._read

    def read(self):
        asked[self.base] = asked.get(self.base, 0) + 1
        return real(self)

    async def drive(*a, **k):
        t0 = time.perf_counter()
        LOAD.set()
        asked.clear()
        await asyncio.sleep(seconds)
        while min(asked.get(u, 0) for u in urls) < readings and time.perf_counter() - t0 < 1.0:
            await asyncio.sleep(0.01)
        while readable and not all(x.done() for x in scripts) and time.perf_counter() - t0 < 10.0:
            await asyncio.sleep(0.01)
        level_s.append(time.perf_counter() - t0)
        return [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=level_s[0], tokens=4, token_source="usage",
                                 started_s=t0)]

    monkeypatch.setattr(M, "_drive", drive)
    monkeypatch.setattr(P.CacheWatch, "_read", read)
    hooks = LlmtraceHooks(metrics_path=metrics_path, headers={"Authorization": "Bearer k"})
    wl = replace(get_workload("chat"), concurrencies=(4,))
    scripts = [a.state.script for a in apps if hasattr(a, "state") and hasattr(a.state, "script")]
    readable = len(scripts) == len(apps)
    LOAD.clear()
    with ExitStack() as stack:
        urls = [a if isinstance(a, str) else stack.enter_context(_Server(a)).url for a in apps]
        t0 = time.perf_counter()
        m = M.run_trial("http://127.0.0.1:9", hooks, wl, warmup=False, counter=TokenCounter(), watch=urls)
        wall = time.perf_counter() - t0 - level_s[0]
        LOAD.clear()
        if release is not None:
            release.set()  # before the servers are asked to stop
    assert m.ok and m.cache_pressure == {}  # kept per level, like the rest of what a level did
    monkeypatch.setattr(P.CacheWatch, "_read", real)
    return m.by_concurrency["4"].cache_pressure, wall


# ---- what a level records

def test_replicas_record_the_fullest_cache_and_the_sum_of_queues_and_preemptions(monkeypatch):
    a = _vllm([(0.1, 0, 5), (0.6, 12, 6), (0.0, 0, 9)])
    b = _vllm([(0.1, 0, 100), (0.97, 3, 100), (0.2, 0, 101)])
    assert _level(monkeypatch, [a, b], "/metrics")[0] == {"cache_peak": 0.97, "waiting_peak": 15, "preempted": 5}


def test_one_tensor_parallel_engine_is_read_too(monkeypatch):
    assert _level(monkeypatch, [_vllm([(0.1, 0, 5), (0.8, 2, 5)])], "/metrics")[0] == {
        "cache_peak": 0.8, "waiting_peak": 2, "preempted": 0}


def test_sglang_replicas_give_no_preemptions(monkeypatch):
    assert _level(monkeypatch, [_sglang(0.4, 2), _sglang(0.7, 5)], None)[0] == {"cache_peak": 0.7, "waiting_peak": 7}


def test_a_figure_one_engine_lacks_is_unknown_for_all(monkeypatch):
    counter_restarted = _vllm([(0.3, 1, 50), (0.3, 1, 2)])
    assert _level(monkeypatch, [_vllm([(0.5, 1, 5)]), counter_restarted], "/metrics")[0] == {
        "cache_peak": 0.5, "waiting_peak": 2}


@pytest.mark.parametrize("other", [FastAPI(), "http://127.0.0.1:9", "not a url"])
def test_an_engine_that_cannot_be_read_leaves_everything_unknown(monkeypatch, other):
    good = _vllm([(0.9, 5, 5)])
    assert _level(monkeypatch, [good, other], "/metrics")[0] == {}
    assert _level(monkeypatch, [other], "/metrics")[0] == {}


def test_replicas_give_a_figure_only_when_every_reading_of_every_engine_had_it(monkeypatch):
    """The second engine never says what waits, and its count of preemptions appears only after the first reading."""
    b = _scrapes({KV: 0.2}, {KV: 0.9, PRE: 1})
    assert _level(monkeypatch, [_vllm([(0.5, 4, 5)]), b], "/metrics")[0] == {"cache_peak": 0.9}


def test_an_engine_that_misses_readings_under_load_is_unknown_not_idle(monkeypatch):
    """Read before and after the level, not during it: its cache would look as empty as it was then."""
    app, n = FastAPI(), []

    @app.get("/v1/loads")
    def loads():
        n.append(1)
        return {"loads": [{"token_usage": 0.0, "num_waiting_reqs": 0}]} if not LOAD.is_set() or len(n) % 2 else {}

    assert _level(monkeypatch, [_sglang(0.4, 2), app], None)[0] == {} and len(n) > 4


def test_a_level_too_short_to_be_read_while_it_runs_is_unknown_not_idle(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 60.0)
    assert _level(monkeypatch, [_sglang(0.0, 0)], None, readings=0, seconds=0.2)[0] == {}


# ---- a watch never costs the trial

def test_a_hung_engine_neither_fails_nor_holds_up_the_trial(monkeypatch):
    monkeypatch.setattr(P, "GRACE_S", 0.5)
    release = threading.Event()
    try:
        engines = [_sglang(0.4, 2)] + [_hanging(release) for _ in range(4)]
        got, wall = _level(monkeypatch, engines, None, release=release)
    finally:
        release.set()
    assert got == {} and wall < 0.5 + 1.0  # one wait for all of them, and none at the level's end


def test_an_engine_whose_first_reading_comes_too_late_stays_unknown_and_is_not_waited_for_again(monkeypatch):
    monkeypatch.setattr(P, "GRACE_S", 1.0)
    release, app = threading.Event(), FastAPI()

    @app.get("/v1/loads")
    async def loads():
        while not release.is_set():
            await asyncio.sleep(0.02)
        return {"loads": [{"token_usage": 0.5, "num_waiting_reqs": 1}]}

    with _Server(app) as s:
        answers, hangs = (P.LayoutWatch([s.url], None) for _ in range(2))
        hangs.start()
        t0 = time.perf_counter()
        hangs.stop()
        assert time.perf_counter() - t0 < 0.5
        answers.start()
        t0 = time.perf_counter()
        release.set()
        time.sleep(0.5)  # the level, in which it answers: its preemptions would be counted from within it
        level = [(t0, time.perf_counter())]
        answers.stop()
        assert answers._done[0].wait(5)
        assert answers.summary(level) == hangs.summary(level) == {}


def test_an_engine_that_hangs_during_the_level_does_not_hold_up_its_end(monkeypatch):
    monkeypatch.setattr(P, "GRACE_S", 0.5)
    release, n, app = threading.Event(), [], FastAPI()

    @app.get("/v1/loads")
    async def loads():
        n.append(1)
        while len(n) > 2 and not release.is_set():
            await asyncio.sleep(0.02)
        return {"loads": [{"token_usage": 0.5, "num_waiting_reqs": 1}]}

    try:
        got, wall = _level(monkeypatch, [app], None, release=release)
    finally:
        release.set()
    assert got == {} and len(n) >= 3 and wall < 0.5 + 1.0


@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_watch_that_breaks_neither_fails_nor_holds_up_the_trial(monkeypatch):
    def broken(self):
        raise RuntimeError("no more threads")

    monkeypatch.setattr(P, "GRACE_S", 10.0)
    with monkeypatch.context() as mp:
        mp.setattr(P.CacheWatch, "start", broken)
        got, wall = _level(mp, [_sglang(0.4, 2)], None)
        assert got == {} and wall < 5.0
    monkeypatch.setattr(P.CacheWatch, "_read_sglang", broken)
    got, wall = _level(monkeypatch, [_sglang(0.4, 2)], None)
    assert got == {} and wall < 5.0


def test_the_watch_ends_with_the_level_even_when_it_fails(monkeypatch):
    async def drive(*a, **k):
        raise RuntimeError("engine died")

    monkeypatch.setattr(M, "_drive", drive)
    before = set(threading.enumerate())
    with _Server(_sglang(0.4, 2)) as s:
        server = set(threading.enumerate()) - before
        with pytest.raises(RuntimeError, match="engine died"):
            M.run_trial("http://x", LlmtraceHooks(), replace(get_workload("chat"), concurrencies=(1,)), warmup=False,
                        counter=TokenCounter(), watch=[s.url])
        left = [t for t in set(threading.enumerate()) - before - server if t.name.startswith("rigtune-")]
        for t in left:
            t.join(timeout=5)
        assert not any(t.is_alive() for t in left)


def test_a_level_starts_after_every_engines_first_reading():
    """Its count of preemptions starts from that reading."""
    answered = []

    def slow():
        app = FastAPI()

        @app.get("/v1/loads")
        async def loads():
            await asyncio.sleep(0.3)
            answered.append(1)
            return {"loads": [{"token_usage": 0.5, "num_waiting_reqs": 1}]}

        return app

    with _Server(slow()) as a, _Server(slow()) as b:
        w = P.LayoutWatch([a.url, b.url], None)
        w.start()
        assert len(answered) >= 2
        w.stop()


def test_engines_are_read_no_faster_than_under_overload(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 0.2)
    app, n = FastAPI(), []

    @app.get("/v1/loads")
    def loads():
        n.append(1)
        return {"loads": [{"token_usage": 0.5, "num_waiting_reqs": 1}]}

    assert _level(monkeypatch, [app], None, readings=0, seconds=1.0)[0]
    assert 3 <= len(n) <= 1 + 5 + 1  # before the level, every 0.2 s, after it


# ---- which trials are watched

def _capture(monkeypatch, module):
    seen = []

    def run_trial(url, hooks, workload, **kw):
        seen.append((url, kw))
        return TrialMetrics(tok_s=10.0, requests=2, output_tokens=8, concurrency=1)

    monkeypatch.setattr(module, "run_trial", run_trial)
    return seen


def test_a_replicas_trial_watches_its_engines_not_the_balancer(monkeypatch):
    import rigtune.layout as L
    from tests.test_doctor import _Router
    from tests.test_supervisor import FakeBackend

    urls = ["http://a", "http://b"]
    monkeypatch.setattr(L, "launch_replicas", lambda *a, **k: (SimpleNamespace(urls=urls, stop=lambda: None), None))
    monkeypatch.setattr(L, "ProcessServer", _Router)
    seen = _capture(monkeypatch, L)
    L.LayoutTrialRunner(FakeBackend(), None, make_hw("cpu"), Workload()).run_replicas(CFG, [0, 1], "layout")
    assert seen[0][0] == "http://router" and seen[0][1]["watch"] == urls
    # compare's rows are all measured alike: its replicas are read only where its single engines are, under overload
    for overload in (None, 2.0):
        runner = L.LayoutTrialRunner(FakeBackend(), None, make_hw("cpu"), replace(Workload(), overload=overload))
        runner.run_replicas(CFG, [0, 1], "compare:rigtune")
        assert seen[-1][1].get("watch") == (urls if overload else None)


def test_a_tensor_parallel_layout_trial_watches_its_engine_and_other_trials_do_not(monkeypatch):
    import rigtune.calibrate.search as S
    from tests.test_failure_kind import CFG as VLLM, _LiveBackend

    seen = _capture(monkeypatch, S)
    runner = S.SubprocessTrialRunner(backends={"vllm": _LiveBackend("")}, models={"vllm": None}, hw=make_hw("cpu"),
                                     workload=Workload())
    runner.run(VLLM.model_copy(update={"tp": 2}), "layout")
    assert seen[0][1]["watch"] == [seen[0][0]]
    for stage in ("quant", "confirm", "compare:rigtune"):
        runner.run(VLLM, stage)
        assert "watch" not in seen[-1][1], stage
        runner.run(VLLM.model_copy(update={"tp": 2}), stage)  # a search on the fewest GPUs that hold the model
        assert ("watch" in seen[-1][1]) == (stage != "compare:rigtune"), stage


def test_a_trial_that_is_not_a_layouts_asks_the_engine_for_nothing_more(monkeypatch):
    def never(*a, **k):
        pytest.fail("watched")

    monkeypatch.setattr(M, "CacheWatch", never)
    monkeypatch.setattr(M, "LayoutWatch", never)

    async def drive(*a, **kw):
        return [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=4, token_source="usage")]

    monkeypatch.setattr(M, "_drive", drive)
    m = M.run_trial("http://x", LlmtraceHooks(metrics_path="/metrics"), get_workload("chat"), warmup=False,
                    counter=TokenCounter())
    assert "cache_pressure" not in m.model_dump_json()


def test_a_real_replicas_trial_reads_the_engines_behind_the_balancer(tmp_path, monkeypatch):
    """Two fake engine processes behind rigtune's own balancer, loaded by generators in processes of their own; only
    the engines' reply to the watch is made up, and fuller while the generators start than under their load."""
    from rigtune.layout import LayoutTrialRunner
    from tests.test_supervisor import FakeBackend

    bases, gone = set(), []

    class Tel(M.Telemetry):
        def __enter__(self):  # as the generators are told to go
            gone.append(1)
            return super().__enter__()

    def loads(self):
        bases.add(self.base)
        return {"cache_peak": {"0": 0.5 if gone else 0.9}, "waiting_peak": {"0": 3.0 if gone else 9.0}}

    monkeypatch.setattr(M, "Telemetry", Tel)

    monkeypatch.setattr(P, "POLL_S", 0.001)
    monkeypatch.setattr(P.CacheWatch, "_read_sglang", loads)
    wl = Workload(n_prompts=4, prefill_tokens=8, decode_tokens=4, concurrencies=(2,))
    res = LayoutTrialRunner(FakeBackend(), None, make_hw("cpu"), wl, log_dir=tmp_path, startup_timeout=15).run_replicas(
        CFG, [0, 1], "layout")
    assert res.ok, res.error
    assert len(bases) == 2
    assert res.metrics.by_concurrency["2"].cache_pressure == {"cache_peak": 0.5, "waiting_peak": 6}


# ---- the saved profile

def _pressed(res, pressure):
    levels = {k: m.model_copy(update={"cache_pressure": pressure}) for k, m in res.metrics.by_concurrency.items()}
    return res.model_copy(update={"metrics": res.metrics.model_copy(update={"by_concurrency": levels})})


def test_a_layout_profile_is_the_same_but_for_the_field_and_reads_back(no_network, spec, monkeypatch):
    from rigtune.layout import calibrate_layout
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner
    from tests.test_tpxdp import _gpus

    hw = _gpus(2)
    candidates, reg = select(hw, spec, force="vllm")
    base = calibrate(hw, spec, "throughput", prepare_and_plan(hw, spec, candidates, reg), reg, runner=FakeRunner())
    clock = SimpleNamespace(monotonic=lambda: 0.0, time=time.time, sleep=time.sleep)
    monkeypatch.setattr("rigtune.layout.time", clock)

    class Runner:
        def __init__(self, pressure):
            self.pressure = pressure

        def measure(self, cfg, stage, replicas, tok_s):
            level = TrialMetrics(tok_s=tok_s, ttft_ms=20.0, tpot_ms=5.0, requests=4, output_tokens=100, concurrency=8)
            m = level.model_copy(update={"by_concurrency": {"8": level}})
            res = TrialResult(config=cfg, stage=stage, metrics=m, replicas=replicas, started_at=0.0)
            return _pressed(res, self.pressure)

        def run_replicas(self, cfg, gpus, stage):
            return self.measure(cfg, stage, len(gpus), 900.0)

        def run(self, cfg, stage):
            return self.measure(cfg, stage, 1, 905.0)  # a near tie, where anything new in the ranking would show

    def saved(pressure):
        runner = Runner(pressure)
        return calibrate_layout(hw, "throughput", base, reg, "auto", replica_runner=runner, tp_runner=runner)

    plain, read = saved({}), saved({"cache_peak": 0.97, "waiting_peak": 40, "preempted": 3})
    for p in (read, plain):  # the plain one as a profile saved before has it
        assert Profile.model_validate_json(p.model_dump_json()).model_dump_json() == p.model_dump_json()
    data = json.loads(read.model_dump_json())
    for trial in data["calibration_table"]:
        found = [m.pop("cache_pressure", None) for m in trial["metrics"]["by_concurrency"].values()]
        assert all(found) if trial["stage"] == "layout" else not any(found)
    assert data == json.loads(plain.model_dump_json())
