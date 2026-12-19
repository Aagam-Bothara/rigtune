"""--overload: plan for a KV cache smaller than the load, record how full it got, and batch 8 for a job of few users."""

from __future__ import annotations

import threading
import time
from dataclasses import replace

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
from typer.testing import CliRunner

from rigtune.backends import registry
from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure as M
from rigtune.calibrate import pressure as P
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import get_workload, workload_from_file
from rigtune.memory import estimate
from rigtune.memory import plan as memory_plan
from rigtune.models import Config, TrialMetrics
from rigtune.pipeline import SearchOptions, _small_batches, prepare_and_plan, select
from tests.test_measure_and_proxy import _Server


def _cfg(ctx=32768, batch=256, backend="vllm"):
    return Config(backend=backend, quant="fp8", ctx=ctx, batch=batch, gpu_memory_utilization=0.95)


@pytest.mark.parametrize("name", ["vllm", "sglang"])
def test_the_plan_asks_for_a_share_of_the_cache_but_never_less_than_one_request(hw_a100, name):
    reg = registry()
    full = reg[name].memory_model(hw_a100).kv_tokens_fn(_cfg(backend=name))
    P.allow_overload(reg, 2)
    tokens = reg[name].memory_model(hw_a100).kv_tokens_fn
    assert full == 32768 * 64 and tokens(_cfg(backend=name)) == full // 2
    P.allow_overload(reg2 := registry(), 1000)
    assert reg2[name].memory_model(hw_a100).kv_tokens_fn(_cfg(backend=name)) == 32768  # one full-length request
    # A shape planned for less than one request already is not made to need more.
    assert reg2[name].memory_model(hw_a100).kv_tokens_fn(_cfg(batch=2, backend=name)) == 32768 // 2


def test_engines_that_reserve_every_slot_and_plans_without_the_option_are_unchanged(hw_a100):
    plain, overloaded = registry(), registry()
    P.allow_overload(overloaded, 4)
    for name in ("llamacpp-cuda", "llamacpp-cpu", "vllm-cpu"):
        if name in plain:
            cfg = _cfg(backend=name)
            assert (overloaded[name].memory_model(hw_a100).kv_tokens_fn(cfg)
                    == plain[name].memory_model(hw_a100).kv_tokens_fn(cfg))
    assert set(P.PAGED) < set(plain)
    for off in (None, 1, 1.0, 0):
        reg = registry()
        P.allow_overload(reg, off)
        assert "memory_model" not in vars(reg["vllm"])


@pytest.mark.usefixtures("no_network")
def test_overload_admits_configurations_the_plan_drops_and_only_adds(hw_a100, spec):
    long = replace(get_workload("chat"), prefill_tokens=100_000)
    kept = {}
    for overload in (None, 2, 4):
        wl = replace(long, overload=overload)
        candidates, reg = select(hw_a100, spec, force="vllm", workload=wl)
        kept[overload] = {c.key() for c in prepare_and_plan(hw_a100, spec, candidates, reg, workload=wl).all_feasible}
    assert kept[None] < kept[2] <= kept[4] and len(kept[4]) > len(kept[None])


def test_an_overloaded_profile_has_a_name_of_its_own_and_others_keep_theirs():
    wl = get_workload("chat")
    opts = SearchOptions()
    assert "overload" not in opts.key("throughput", None, wl) and "overload" not in wl.spec()
    over = replace(wl, overload=2.0)
    assert opts.key("throughput", None, over) == {**opts.key("throughput", None, wl), "overload": "2"}
    assert over.spec()["overload"] == 2.0 and over.name == wl.name and over.concurrencies == wl.concurrencies


# ---- batch 8

def _tight(hw, model, backend, cfg):
    """A card just large enough for `cfg`."""
    need = estimate(hw, model, cfg, backend.memory_model(hw)).total
    size = int(need / 0.95) + 2**29
    gpu = hw.gpus[0].model_copy(update={"vram_free_bytes": size, "vram_total_bytes": size})
    return hw.model_copy(update={"gpus": [gpu]})


def test_a_job_of_eight_users_is_planned_at_batch_8_where_16_does_not_fit(hw_a100, prepared_vllm):
    be = registry()["vllm"]
    grid = [c for c in be.candidate_configs(hw_a100, prepared_vllm, min_ctx=100_000) if c.quant == "bf16"]
    assert {c.batch for c in grid} == {16, 64, 256}
    hw = _tight(hw_a100, prepared_vllm, be, _cfg(ctx=131072, batch=8).model_copy(update={"quant": "bf16"}))
    mm = be.memory_model(hw)
    assert memory_plan(hw, prepared_vllm, grid, mm) == []
    chat, busy = get_workload("chat"), get_workload("high-concurrency")
    assert max(chat.concurrencies) == 8 < max(busy.concurrencies)
    small = _small_batches(hw, prepared_vllm, grid, mm, chat)
    assert {c.batch for c, _ in memory_plan(hw, prepared_vllm, small, mm)} == {8} and len(small) == len(grid)
    assert _small_batches(hw, prepared_vllm, grid, mm, busy) == grid  # more users than that need the slots
    assert _small_batches(hw, prepared_vllm, grid, mm, replace(chat, concurrencies=(1, 9))) == grid
    assert _small_batches(hw, prepared_vllm, grid, mm, None) == grid
    assert _small_batches(hw_a100, prepared_vllm, grid, be.memory_model(hw_a100), chat) == grid  # 16 fits: no extra


@pytest.mark.usefixtures("no_network")
def test_planning_a_long_job_of_few_users_reaches_batch_8(hw_a100, spec, prepared_vllm):
    wl = replace(get_workload("chat"), prefill_tokens=100_000)
    candidates, reg = select(hw_a100, spec, force="vllm", workload=wl)
    hw = _tight(hw_a100, prepared_vllm, reg["vllm"], _cfg(ctx=131072, batch=8))
    result = prepare_and_plan(hw, spec, candidates, reg, workload=wl)
    assert {(c.quant, c.batch) for c in result.all_feasible} == {("fp8", 8)}, result.errors


def test_one_precision_that_fits_does_not_stop_another_from_trying_batch_8(hw_a100, prepared_vllm):
    be = registry()["vllm"]
    grid = be.candidate_configs(hw_a100, prepared_vllm, min_ctx=100_000)
    hw = _tight(hw_a100, prepared_vllm, be, _cfg(ctx=131072, batch=16))
    mm = be.memory_model(hw)
    assert {c.quant for c, _ in memory_plan(hw, prepared_vllm, grid, mm)} == {"fp8"}
    small = _small_batches(hw, prepared_vllm, grid, mm, get_workload("chat"))
    assert {(c.quant, min(x.batch for x in small if x.quant == c.quant)) for c in small} == {("fp8", 16), ("bf16", 8)}


# ---- what the engine says of its cache

LOAD = threading.Event()  # set while a level's requests run


class _Script:
    """What an engine says, reading by reading: the first until the requests start, however often it is asked, then each
    of the others in turn, and the last from then on. Each is said twice: a reading under way as the requests start
    counts for neither side of it."""

    def __init__(self, readings):
        self.first, self.rest, self.said = readings[0], [r for r in readings[1:] or readings for _ in range(2)], 0

    def next(self):
        if not LOAD.is_set():
            return self.first
        self.said += 1
        return self.rest[min(self.said, len(self.rest)) - 1]

    def done(self):
        return self.said > len(self.rest)


def _vllm(readings):
    """A vLLM whose /metrics follows a script of (cache, waiting, preempted)."""
    app = FastAPI()
    app.state.script = script = _Script(readings)

    @app.get("/metrics")
    def metrics():
        cache, waiting, preempted = script.next()
        return PlainTextResponse("\n".join([
            "# HELP vllm:num_preemptions_total x",
            'vllm:num_requests_running{engine="0"} 4.0', f'vllm:num_requests_waiting{{engine="0"}} {waiting}',
            f'vllm:kv_cache_usage_perc{{engine="0"}} {cache}', f'vllm:num_preemptions_total{{engine="0"}} {preempted}',
            'vllm:num_preemptions_created{engine="0"} 1.7e+09']))

    return app


def _watch(app, path, seconds=0.3, after=lambda: None):
    """What a watch says of a level whose requests ran for `seconds`; `after` is called once they have ended."""
    with _Server(app) as s:
        w = P.CacheWatch(s.url, path)
        w.start()
        t0 = time.perf_counter()
        LOAD.set()
        time.sleep(seconds)
        while (script := getattr(app.state, "script", None)) and not script.done() and time.perf_counter() - t0 < 10:
            time.sleep(0.01)
        window = (t0, time.perf_counter())
        after()
        w.stop()
        w.stop()
        LOAD.clear()
    return w.summary([window])


def test_vllms_fullest_cache_longest_queue_and_preemptions_are_read(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 0.02)
    app = _vllm([(0.1, 0, 5), (0.97, 12, 6), (0.6, 30, 9), (0.0, 0, 11)])
    assert _watch(app, "/metrics") == {"cache_peak": 0.97, "waiting_peak": 30, "preempted": 6}


def test_sglang_is_read_without_a_launch_flag(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 0.02)
    app = FastAPI()
    app.state.script = script = _Script([(0.2, 1), (0.9, 7), (0.3, 0)])

    @app.get("/v1/loads")
    def loads(include: str = ""):
        assert include == "core"
        use, waiting = script.next()
        return {"loads": [{"dp_rank": 0, "token_usage": use, "num_waiting_reqs": waiting},
                          {"dp_rank": 1, "token_usage": 0.95, "num_waiting_reqs": 2}]}

    assert _watch(app, None) == {"cache_peak": 0.95, "waiting_peak": 9}  # the fullest rank, every rank's queue


def test_the_last_preemptions_are_counted_after_the_level(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 0.1)
    app, count = FastAPI(), {"now": 5}

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(f'vllm:num_preemptions_total{{engine="0"}} {count["now"]}')

    assert _watch(app, "/metrics", after=lambda: count.update(now=8)) == {"preempted": 3}


def test_one_replicas_answer_through_the_balancer_is_not_taken_for_the_whole():
    app = FastAPI()
    app.get("/rigtune/cluster")(lambda: {})
    app.get("/v1/loads")(lambda: {"loads": [{"token_usage": 0.9, "num_waiting_reqs": 7}]})
    assert _watch(app, None, 0.05) == {}


@pytest.mark.parametrize("path", [None, "/metrics"])
def test_an_engine_without_the_readings_gives_none(path):
    assert _watch(FastAPI(), path, 0.05) == {}
    gone = P.CacheWatch("http://127.0.0.1:9", path)
    gone.start()
    gone.stop()
    assert gone.summary([(0.0, time.perf_counter())]) == {}


def _scrapes(*readings, **always):
    """A vLLM whose /metrics follows a script of {series: value}, each with `always`."""
    app = FastAPI()
    app.state.script = script = _Script([{**always, **r} for r in readings])

    @app.get("/metrics")
    def metrics():
        named = {k if "{" in k else k + '{engine="0"}': v for k, v in script.next().items()}
        return PlainTextResponse("\n".join(f"vllm:{k} {v}" for k, v in named.items()))

    return app


RUN, WAIT, KV, PRE = "num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "num_preemptions_total"


@pytest.mark.parametrize("readings, known", [
    ([{RUN: 1, KV: 0.5, PRE: 1}], {"cache_peak": 0.5, "preempted": 0}),  # never says what waits
    ([{RUN: 1, WAIT: 2, KV: 0}, {RUN: 1, WAIT: 2}, {RUN: 1, WAIT: 2, KV: 0}], {"waiting_peak": 2}),  # not under load
    ([{WAIT: 2, KV: 0.5}, {WAIT: 2, KV: 0.5, PRE: 1}], {"cache_peak": 0.5, "waiting_peak": 2}),  # no count to start from
    ([{WAIT: 2, KV: 0.5, PRE: 1}, {WAIT: 2, KV: "NaN", PRE: 1}, {WAIT: 2, KV: 0.5, PRE: 1}],
     {"waiting_peak": 2, "preempted": 0}),
    ([{KV: 0.5}], {"cache_peak": 0.5}),  # one figure alone is still a figure
    ([{"gpu_cache_usage_perc": 0.5}], {"cache_peak": 0.5}),  # as older releases name it
    ([{"num_requests_waiting_by_reason": 7, KV: 0.5}], {"cache_peak": 0.5}),  # another series
    # a second engine of one server whose count only appears later was not at 0 before
    ([{PRE: 1, KV: 0.5}, {PRE: 1, 'num_preemptions_total{engine="1"}': 40, KV: 0.5}], {"cache_peak": 0.5}),
    ([{PRE: 5, KV: 0.5}, {PRE: 0, KV: 0.5}, {PRE: 9, KV: 0.5}], {"cache_peak": 0.5}),  # restarted, then past its start
])
def test_a_figure_missing_from_a_vllm_reading_is_unknown_not_zero(monkeypatch, readings, known):
    monkeypatch.setattr(P, "POLL_S", 0.02)
    assert _watch(_scrapes(*readings), "/metrics") == known


@pytest.mark.parametrize("ranks, known", [
    ([{"token_usage": 0.4}], {"cache_peak": 0.4}),
    ([{"token_usage": 0.4, "num_waiting_reqs": 1}, {"token_usage": 0.2}], {"cache_peak": 0.4}),  # one rank's is not all
    ([{"token_usage": None, "num_waiting_reqs": 1}], {"waiting_peak": 1}),
])
def test_a_figure_missing_from_an_sglang_reading_is_unknown_not_zero(monkeypatch, ranks, known):
    monkeypatch.setattr(P, "POLL_S", 0.02)
    app = FastAPI()
    app.get("/v1/loads")(lambda: {"loads": ranks})
    assert _watch(app, None) == known


def test_a_reading_that_breaks_off_leaves_the_peaks_unknown(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 0.02)
    app, n = FastAPI(), []

    @app.get("/v1/loads")
    def loads():
        n.append(1)
        return {"loads": [{"token_usage": 0.5, "num_waiting_reqs": 3}]} if len(n) == 1 else {"loads": [{}]}

    assert _watch(app, None) == {} and len(n) > 2


def _at(sent, answered, cache=None, waiting=0, preempted=0):
    """A reading asked for and answered at those times; without a cache figure, one that failed."""
    return P.Reading(sent, answered, {} if cache is None else {
        "cache_peak": {"0": cache}, "waiting_peak": {"0": waiting}, "preempted": {"0": preempted}})


@pytest.mark.parametrize("during, said", [
    ([_at(12, 13, 0.4, 2, 6)], (0.4, 2)),
    ([], None),  # the review's: every reading fell before the requests or after them
    ([_at(9, 11, 0.9, 9, 5)], None),  # under way as the first request was sent: it may say what was before
    ([_at(19, 21, 0.9, 9, 5)], None),  # and as the last was answered
    ([_at(9, 11, 0.9, 9, 5), _at(12, 13, 0.4, 2, 6), _at(19, 21, 0.95, 9, 7)], (0.4, 2)),
    ([_at(12, 13, 0.4, 2, 6), _at(14, 15)], None),  # one failed while requests ran
    ([_at(12, 13, 0.4, 2, 6), _at(19, 24)], None),  # or gave up only after the last answer
    ([_at(9, 11), _at(12, 13, 0.4, 2, 6)], None),
    ([_at(5, 6), _at(12, 13, 0.4, 2, 6), _at(21, 22)], (0.4, 2)),  # what failed outside them says nothing of them
])
def test_only_readings_taken_while_the_requests_ran_say_what_they_did(during, said):
    """The requests ran from 10 to 20; the readings round them, of a busier engine, are never the level's peak."""
    w = P.CacheWatch("http://x", None)
    w._readings = [_at(1, 2, 0.99, 50, 5), *sorted(during), _at(30, 31, 0.98, 40, 9)]
    if during and during[0].sent == 5:  # the count starts at the last reading before the requests, which failed here
        assert w.summary([(10, 20)]) == {"cache_peak": 0.4, "waiting_peak": 2}
    else:
        assert w.summary([(10, 20)]) == (dict(cache_peak=said[0], waiting_peak=said[1], preempted=4) if said else {})


def test_preemptions_are_counted_only_from_before_the_requests_to_after_them():
    w = P.CacheWatch("http://x", None)
    before = [_at(1, 2, 0, 0, 3), _at(5, 6, 0, 0, 5)]  # the last before them, and the first after, are the nearest
    during = [_at(12, 13, 0.4, 2, 6), _at(14, 15, 0.4, 2, 7)]
    after = [_at(30, 31, 0, 0, 9), _at(50, 51, 0, 0, 20)]
    peaks = {"cache_peak": 0.4, "waiting_peak": 2}
    for readings, known in ((before + during + after, {**peaks, "preempted": 4}), (during + after, peaks),
                            (before + during, peaks)):
        w._readings = readings
        assert w.summary([(10, 20)]) == known


def test_each_run_of_requests_in_a_level_needs_a_reading():
    """A close call's second run; the engine idles in between, while more generators start."""
    w = P.CacheWatch("http://x", None)
    first, second = _at(12, 13, 0.4, 2, 6), _at(42, 43, 0.6, 1, 8)
    around = [_at(1, 2, 0, 0, 5), _at(25, 26, 0.9, 9, 6), _at(60, 61, 0, 0, 9)]
    for runs, known in (([first, second], {"cache_peak": 0.6, "waiting_peak": 2, "preempted": 4}), ([first], {}),
                        ([second], {})):
        w._readings = sorted(around + runs)
        assert w.summary([(10, 20), (40, 50)]) == known
    assert w.summary([]) == {}


def test_a_trial_records_it_per_level_only_under_overload(monkeypatch):
    made = []

    class Watch:
        def __init__(self, *a):
            self.given = a
            made.append(self)
            self.stopped = 0

        def start(self):
            pass

        def stop(self):
            self.stopped += 1

        def summary(self, windows):
            self.windows = windows
            return {"cache_peak": 0.5}

    sent = [(3.0, 1.0), (1.0, 0.5), (2.0, 4.0), (None, 9.0)]  # (sent, took); the last was never sent

    async def drive(*a, **kw):
        return [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=took, tokens=4, token_source="usage", started_s=at)
                for at, took in sent]

    monkeypatch.setattr(M, "CacheWatch", Watch)
    monkeypatch.setattr(M, "_drive", drive)
    wl = get_workload("chat")
    plain = M.run_trial("http://x", LlmtraceHooks(), wl, warmup=False, counter=TokenCounter())
    assert not made and all(m.cache_pressure == {} for m in plain.by_concurrency.values())
    over = M.run_trial("http://x", LlmtraceHooks(headers={"Authorization": "Bearer k"}), replace(wl, overload=2), warmup=False, counter=TokenCounter())
    assert len(made) == 3 and made[0].given == ("http://x", None, {"Authorization": "Bearer k"})
    assert all(m.cache_pressure == {"cache_peak": 0.5} for m in over.by_concurrency.values())
    assert all(w.windows == [(1.0, 6.0)] for w in made)  # from the first request sent to the last answered
    M.run_trial("http://x", LlmtraceHooks(), replace(wl, overload=2, concurrencies=(1,)), warmup=False,
                counter=TokenCounter(), close_call=lambda m: True)
    assert made[-1].windows == [(1.0, 6.0)] * 2  # a close call's second run is a window of its own
    sent[:] = [(None, 0.0)]  # no request says when it was sent: nothing to place a reading by
    none = M.run_trial("http://x", LlmtraceHooks(), replace(wl, overload=2, concurrencies=(1,)), warmup=False,
                       counter=TokenCounter())
    assert none.by_concurrency["1"].cache_pressure == {}

    async def broken(*a, **kw):
        raise RuntimeError("engine died")

    monkeypatch.setattr(M, "_drive", broken)
    with pytest.raises(RuntimeError):
        M.run_trial("http://x", LlmtraceHooks(), replace(wl, overload=2), warmup=False, counter=TokenCounter())
    assert made[-1].stopped  # its thread does not outlive a level that failed


def test_the_note_says_what_each_level_did_to_the_cache():
    def level(**p):
        return TrialMetrics(cache_pressure=p)

    m = TrialMetrics(by_concurrency={"64": level(cache_peak=0.994, waiting_peak=40, preempted=12),
                                     "8": level(cache_peak=0.31, waiting_peak=0), "1": level()})
    assert P.pressure_note(m) == (
        "overload: at 8 users the KV cache reached 31%, up to 0 requests waited; at 64 users the KV cache reached 99%, "
        "up to 40 requests waited, 12 were pushed out and restarted")
    assert P.pressure_note(TrialMetrics(by_concurrency={"1": level()})) is None
    # what an engine did not report is not said, and what is left reads as a sentence
    alone = TrialMetrics(by_concurrency={"8": level(preempted=3), "16": level(waiting_peak=4),
                                         "32": level(cache_peak=0.5)})
    assert P.pressure_note(alone) == (
        "overload: at 8 users 3 requests were pushed out and restarted; at 16 users up to 4 requests waited; "
        "at 32 users the KV cache reached 50%")


@pytest.mark.usefixtures("no_network")
def test_the_profile_carries_the_note_and_the_option(hw_a100, spec, monkeypatch):
    from rigtune import pipeline
    from tests.test_objectives_and_search import FakeRunner

    noted = []
    monkeypatch.setattr(pipeline, "pressure_note", lambda m: noted.append(m.tok_s) or "overload: noted")
    wl = replace(get_workload("chat"), overload=2)
    candidates, reg = select(hw_a100, spec, force="vllm", workload=wl)
    planned = prepare_and_plan(hw_a100, spec, candidates, reg, workload=wl)
    p = pipeline.calibrate(hw_a100, spec, "throughput", planned, reg, runner=FakeRunner(), workload=wl)
    trials = [r.metrics.tok_s for r in p.calibration_table]
    assert noted == [max(trials)] and trials[0] != max(trials)  # the pick's, not the first trial's
    assert "overload: noted" in p.notes and p.options["overload"] == "2" and p.workload_spec["overload"] == 2
    # A model that no single GPU holds is searched on several, whose trials record their cache without the option too:
    # that is for the search to read, and no overload to tell of.
    plain = pipeline.calibrate(hw_a100, spec, "throughput", planned, reg, runner=FakeRunner(),
                               workload=get_workload("chat"))
    assert "overload: noted" not in plain.notes


def test_every_command_that_measures_or_plans_takes_the_option(tmp_path, monkeypatch, hw_a100):
    import rigtune.hardware as hwmod
    from rigtune import cli, pipeline

    class Stop(Exception):
        pass

    seen = []

    def stop(*a, workload=None, **kw):
        seen.append(workload.overload if workload is not None else None)
        raise Stop

    monkeypatch.setattr(hwmod, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "select", stop)
    for command in ("plan", "bench", "recalibrate", "compare", "serve"):
        seen.clear()
        r = CliRunner().invoke(cli.app, [command, "meta-llama/Llama-3.2-3B-Instruct", "--overload", "2"])
        assert seen[:1] == [2.0], (command, r.output, r.exception)
        assert CliRunner().invoke(cli.app, [command, "x/y", "--overload", "0.5"]).exit_code == 2
    seen.clear()
    CliRunner().invoke(cli.app, ["plan", "meta-llama/Llama-3.2-3B-Instruct", "--overload", "1"])
    assert seen == [None]


def test_compare_puts_the_option_on_the_prompts_it_measures_too(tmp_path, monkeypatch):
    from rigtune import cli

    p = tmp_path / "p.jsonl"
    p.write_text('"a prompt"\n' * 4, encoding="utf-8")
    given = []

    def overload(wl, n):
        given.append((wl.name, n))
        if len(given) == 2:
            raise RuntimeError("enough")
        return wl

    monkeypatch.setattr(cli, "_overload", overload)
    CliRunner().invoke(cli.app, ["compare", "x/y", "--eval-workload-file", str(p), "--overload", "2"])
    assert [n for _, n in given] == [2.0, 2.0] and given[1][0].startswith("file-")


def test_the_fingerprint_changes_only_with_the_option(tmp_path):
    from rigtune.ledger import workload_summary

    p = tmp_path / "p.jsonl"
    p.write_text('"a prompt"\n' * 4, encoding="utf-8")
    wl = workload_from_file(p)
    assert workload_summary(wl) == workload_summary(replace(wl, overload=None))
    assert workload_summary(wl)["fingerprint"] != workload_summary(replace(wl, overload=2))["fingerprint"]


def test_a_result_is_written_as_it_was_without_the_option():
    assert "cache_pressure" not in TrialMetrics().model_dump()
    read = TrialMetrics(cache_pressure={"cache_peak": 0.5})
    assert TrialMetrics.model_validate_json(read.model_dump_json()).cache_pressure == {"cache_peak": 0.5}


def test_the_engines_key_is_sent_with_the_readings(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 0.02)
    app = FastAPI()

    @app.get("/v1/loads")
    def loads(request: Request):
        if request.headers.get("authorization") != "Bearer k":
            return Response(status_code=401)
        return {"loads": [{"token_usage": 0.4, "num_waiting_reqs": 1}]}

    with _Server(app) as s:
        for headers, read in (({"Authorization": "Bearer k"}, True), (None, False)):
            w = P.CacheWatch(s.url, None, headers)
            w.start()
            t0 = time.perf_counter()
            time.sleep(0.3)
            t1 = time.perf_counter()
            w.stop()
            assert bool(w.summary([(t0, t1)])) is read


def test_a_counter_that_restarts_gives_no_count(monkeypatch):
    monkeypatch.setattr(P, "POLL_S", 0.02)
    assert _watch(_vllm([(0.1, 0, 5), (0.1, 0, 2)]), "/metrics") == {"cache_peak": 0.1, "waiting_peak": 0}


def test_a_drafter_keeps_room_for_its_own_cache(hw_a100):
    """vLLM refused to start a 1B draft beside a model planned for exactly one request: the draft's cache is extra."""
    reg = registry()
    P.allow_overload(reg, 100)
    tokens = reg["vllm"].memory_model(hw_a100).kv_tokens_fn
    cfg = _cfg(batch=16)
    for spec, requests in (("draft:a/b:4", 2), ("eagle3:a/b:3", 2), ("mtp:1", 2), ("ngram_gpu:4", 1), ("suffix:24", 1)):
        assert tokens(cfg.model_copy(update={"spec_decode": spec})) == requests * cfg.ctx, spec


def test_keeping_a_commands_context_still_reaches_batch_8(hw_a100, spec, prepared_vllm):
    from rigtune.pipeline import PlanResult, keeping_seed

    reg = registry()
    seed = _cfg(ctx=131072, batch=8)
    hw = _tight(hw_a100, prepared_vllm, reg["vllm"], seed)
    plan = PlanResult(hw=hw, spec=spec, candidates=["vllm"], prepared={"vllm": prepared_vllm}, feasible={"vllm": []})
    wl = replace(get_workload("chat"), prefill_tokens=100_000)
    for keep in (("context",), ("precision", "kv", "context")):
        held, _ = keeping_seed(hw, plan, reg, seed, keep, wl)
        assert {(c.quant, c.batch) for c in held.all_feasible} == {("fp8", 8)}, keep


def test_a_request_may_wait_as_much_longer_as_the_cache_is_smaller(monkeypatch):
    waits = []

    async def drive(base_url, hooks, workload, concurrency, timeout, *a, **kw):
        waits.append(timeout)
        return [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=4, token_source="usage")]

    monkeypatch.setattr(M, "_drive", drive)
    wl = replace(get_workload("chat"), concurrencies=(1,))
    for overload, wait in ((None, 180.0), (3, 540.0)):
        waits.clear()
        M.run_trial("http://127.0.0.1:9", LlmtraceHooks(), replace(wl, overload=overload), warmup=False,
                    counter=TokenCounter(), request_timeout=180.0)
        assert waits == [wait]


def test_the_last_reading_is_outside_the_levels_energy_window(monkeypatch):
    order = []

    class Tel(M.Telemetry):
        def __enter__(self):
            order.append("open")
            return super().__enter__()

        def mark(self):
            order.append("mark")
            return super().mark()

        def __exit__(self, *a):
            order.append("close")
            return super().__exit__(*a)

    class Watch(P.CacheWatch):
        def start(self):
            order.append("watch")

        def stop(self):
            order.append("stop")

    async def drive(*a, **kw):
        return [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=4, token_source="usage")]

    monkeypatch.setattr(M, "Telemetry", Tel)
    monkeypatch.setattr(M, "CacheWatch", Watch)
    monkeypatch.setattr(M, "_drive", drive)
    wl = replace(get_workload("chat"), concurrencies=(1,), overload=2)
    M.run_trial("http://x", LlmtraceHooks(), wl, warmup=False, counter=TokenCounter())
    assert order == ["watch", "open", "close", "stop"]
    order.clear()
    M.run_trial("http://x", LlmtraceHooks(), wl, warmup=False, counter=TokenCounter(), idle_tail_s=3.0,
                sleep=lambda s: order.append("sleep"))
    assert order[:5] == ["watch", "open", "mark", "stop", "sleep"]


def test_one_engines_cache_note_is_not_kept_for_another_arrangement(hw_a100, spec):
    from types import SimpleNamespace

    from rigtune.pipeline import _drop_pressure_note

    def served(tp=1, replicas=1, disagg=None):
        return SimpleNamespace(config=_cfg().model_copy(update={"tp": tp}), replicas=replicas, disagg=disagg,
                               notes=["overload: at 8 users the KV cache reached 99%", "other"])

    for profile, kept in ((served(), 2), (served(tp=2), 1), (served(replicas=2), 1), (served(disagg="x"), 1)):
        _drop_pressure_note(profile, served())
        assert len(profile.notes) == kept and "other" in profile.notes
