"""Agent task completion time: a session's first measured step sent to its last answer, over the sessions a level
finished; and the finish mode that lets started sessions run to their end, so the slowest are not cut off, while
uncounted fillers keep the concurrency up."""

from __future__ import annotations

import asyncio
import json

from fastapi import FastAPI, Request  # at module level: a Request annotation must resolve (future annotations)
from fastapi.responses import StreamingResponse

from rigtune.calibrate import measure as M
from rigtune.calibrate.workload import Workload
from tests.test_session_scheduler import _always, _sessions, simulate


def _step(session, turn, start, duration, ok=True, primer=False, skipped=None):
    return M.RequestOutcome(ok=ok, session=session, turn=turn, started_s=start, duration_s=duration, primer=primer,
                            skipped=skipped, tokens=10)


def test_a_task_runs_from_its_first_measured_step_to_its_last_answer():
    outcomes = [
        _step("a", 1, 10.0, 1.0, primer=True), _step("a", 2, 12.0, 1.0), _step("a", 3, 15.0, 2.0),  # 12 -> 17: 5 s
        _step("b", 1, 0.0, 1.0), _step("b", 2, 4.0, 5.0),  # 0 -> 9: 9 s
        _step("c", 1, 0.0, 1.0), _step("c", 2, 1.0, 1.0, ok=False),  # failed: not finished
        _step("d", 1, 0.0, 1.0), M.RequestOutcome(ok=False, session="d", turn=2, skipped="truncated"),
        _step("e", 1, 0.0, 1.0), M.RequestOutcome(ok=False, session="e", turn=2, skipped="cut"),
        M.RequestOutcome(ok=False, session="f", turn=1, skipped="truncated"),  # never begun: not a task
        M.RequestOutcome(ok=False, session="g", turn=1, skipped="cut"),  # its first prompt would not fit: neither
        M.RequestOutcome(ok=True, session="h", turn=1, started_s=0.0, duration_s=1.0, tokens=3, filler=True),
        M.RequestOutcome(ok=False, session="h", turn=2, skipped="truncated", filler=True),  # a filler stopped
        M.RequestOutcome(ok=True, tokens=5),  # a flat request: no session
    ]
    assert M._task_stats(outcomes) == {"tasks_done": 2, "tasks_unfinished": 3, "task_p50_s": 7.0, "task_p95_s": 9.0}
    assert M._session_stats(outcomes, 10.0)["sessions_truncated"] == 2  # d and f; not the filler


def test_a_session_that_is_only_a_primer_or_untimed_is_not_a_task():
    primer_only = [_step("a", 1, 0.0, 1.0, primer=True),
                   M.RequestOutcome(ok=False, session="a", turn=2, skipped="truncated")]
    assert M._task_stats(primer_only) == {"tasks_done": 0, "tasks_unfinished": 0}
    untimed = M.RequestOutcome(ok=True, session="b", turn=1, duration_s=1.0, tokens=3)
    assert M._task_stats([untimed]) == {"tasks_done": 0, "tasks_unfinished": 0}
    assert M._task_stats([M.RequestOutcome(ok=True, tokens=5)]) == {}


def test_a_levels_metrics_carry_its_task_times():
    m = M._metrics_from([_step("a", 1, 0.0, 2.0), _step("a", 2, 3.0, 1.0)], 4.0, 1)
    assert (m.task_p50_s, m.task_p95_s, m.tasks_done, m.tasks_unfinished) == (4.0, 4.0, 1, 0)
    flat = M._metrics_from([M.RequestOutcome(ok=True, tokens=5, duration_s=1.0)], 1.0, 1)
    assert flat.task_p50_s is None and "task_p50_s" not in json.loads(flat.model_dump_json())


def _first_steps(sent):
    first = {}
    for (session, _), (_, _, meta) in sent.items():
        first[session] = min(first.get(session, meta.seq), meta.seq)
    return first


def test_past_the_budget_started_sessions_finish_while_fillers_hold_the_concurrency():
    budget = 20
    plain = M._SessionScheduler(_sessions(40, turns=4), concurrency=8, pool=0, budget=budget, fits=_always)
    order, _, sent, skipped = simulate(plain, 8)
    assert len(order) == budget and any(s.skipped == "truncated" for s in skipped)  # as it always has
    assert not any(meta.filler for _, _, meta in sent.values())
    finish = M._SessionScheduler(_sessions(40, turns=4), concurrency=8, pool=0, budget=budget, fits=_always,
                                 finish=True)
    order, fills, sent, skipped = simulate(finish, 8)
    first = _first_steps(sent)
    counted = {s for s, seq in first.items() if seq < budget}
    assert counted == {f"s{i}" for i in range(8)}  # one per slot, all started at once; no other began in budget
    assert all(sum(1 for s, _ in order if s == c) == 4 for c in counted)  # each ran all four steps
    assert {s.session for s in skipped}.isdisjoint(counted)  # none truncated
    assert all(meta.filler == (meta.session not in counted) for _, _, meta in sent.values())
    last_counted = max(meta.seq for _, _, meta in sent.values() if meta.session in counted)
    assert len(first) > len(counted) and all(n == 8 for d, n in fills if d <= last_counted)  # no drain
    assert skipped and all(s.skipped == "truncated" and s.session not in counted for s in skipped)  # fillers stop
    assert len(order) - 1 - last_counted <= 7  # once the last counted step is out, only the slots it shares refill


def test_a_session_whose_first_step_is_the_first_past_the_budget_is_a_filler():
    sched = M._SessionScheduler(_sessions(40, turns=4), concurrency=8, pool=0, budget=32, fits=_always, finish=True)
    _, _, sent, _ = simulate(sched, 8)
    assert _first_steps(sent)["s8"] == 32  # the step the budget ends on
    assert all(meta.filler == (meta.session not in {f"s{i}" for i in range(8)}) for _, _, meta in sent.values())


def _engine(slow):
    """Streams a one-word answer to every chat request: after 0.3 s for a session whose number `slow` picks, at once
    for the rest (the last user turn starts with its session's id)."""
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        waits = slow(int(body["messages"][-1]["content"].split()[0][1:]))

        async def gen():
            await asyncio.sleep(0.3 if waits else 0.005)
            yield f"data: {json.dumps({'choices': [{'delta': {'content': 'ok '}}]})}\n\n"
            yield f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 9, 'completion_tokens': 1}})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def test_the_driver_keeps_fillers_out_of_the_task_count():
    """One slow session holds the level open past its budget; quick fillers run whole sessions meanwhile."""
    from dataclasses import replace

    from rigtune.backends.base import LlmtraceHooks
    from rigtune.calibrate.tokens import TokenCounter
    from tests.test_measure_and_proxy import _Server
    from tests.test_session_replay import _level

    wl = replace(_level(n=40, turns=3, c=2), finish_sessions=True, level_turns=4)
    with _Server(_engine(slow=lambda i: i == 1)) as srv:
        out = asyncio.run(M._drive_sessions(srv.url, LlmtraceHooks(model_name="m"), wl, 2, 30.0, TokenCounter()))
    assert all(o.ok for o in out if o.skipped is None)
    fillers = {o.session for o in out if o.filler}
    assert {"s0", "s1"}.isdisjoint(fillers) and len(fillers) >= 2
    done = {o.session for o in out if o.skipped is None and o.ok and o.session in fillers and o.turn == 3}
    assert done  # some fillers ran whole sessions, which are still not tasks
    assert M._task_stats(out) == {**M._task_stats([o for o in out if o.session in ("s0", "s1")]),
                                  "tasks_done": 2, "tasks_unfinished": 0}


def _ok(meta):
    return M.RequestOutcome(ok=True, tokens=3, text="x", prompt_tokens=10, seq=meta.seq)


def test_processes_share_the_open_count_so_none_stops_filling_while_another_runs_on():
    import multiprocessing

    shared = multiprocessing.Value("i", 2)  # two processes, each counted until its budget is spent
    quick = M._SessionScheduler(_sessions(10, turns=2), concurrency=1, pool=0, budget=2, fits=_always, finish=True,
                                shared_open=shared)
    slow = M._SessionScheduler(_sessions(10, turns=4), concurrency=1, pool=0, budget=2, fits=_always, finish=True,
                               shared_open=shared)
    for _ in range(2):  # the quick one's counted session runs to its end before the slow one has sent anything
        state, messages, meta = quick.next()
        quick.done(state, messages, _ok(meta))
    assert (quick.open_counted, slow.open_counted, shared.value) == (0, 0, 1)  # the slow one, not yet started
    state, messages, meta = quick.next()
    assert meta.filler  # still filling: the slow process has its whole budget to measure
    quick.done(state, messages, _ok(meta))
    first = slow.next()  # the slow process starts: its counted session is under way
    slow.done(first[0], first[1], _ok(first[2]))
    held = slow.next()  # its second step spends its budget
    assert (slow.open_counted, shared.value) == (1, 1)
    state, messages, meta = quick.next()
    assert meta.filler  # its users stay busy while the other process's counted session runs
    quick.done(state, messages, _ok(meta))
    item = held
    while item is not None:
        slow.done(item[0], item[1], _ok(item[2]))
        item = slow.next()
    assert shared.value == 0 and quick.next() is None  # the last counted session anywhere has ended


def test_every_process_is_counted_from_the_start():
    import multiprocessing
    from dataclasses import replace

    from tests.test_session_replay import _level

    ctx = multiprocessing.get_context("spawn")
    assert M._finish_count(ctx, replace(_level(), finish_sessions=True), 3).value == 3
    assert M._finish_count(ctx, _level(), 3) is None


def test_a_process_that_runs_out_of_sessions_before_its_budget_gives_back_its_place():
    import multiprocessing

    shared = multiprocessing.Value("i", 1)
    short = M._SessionScheduler(_sessions(1, turns=2), concurrency=1, pool=0, budget=10, fits=_always, finish=True,
                                shared_open=shared)
    simulate(short, 1)  # one session of two steps, then nothing left: close() runs
    assert shared.value == 0


def test_several_processes_hold_the_level_until_every_counted_session_has_ended():
    """Two load-generator processes, one user each: the even sessions' process is quick, the odd ones' slow. The
    quick process keeps sending fillers while the slow one's counted sessions run on."""
    from dataclasses import replace

    from rigtune.backends.base import LlmtraceHooks
    from tests.test_measure_and_proxy import _Server
    from tests.test_session_replay import _level

    wl = replace(_level(n=40, turns=3, c=2), finish_sessions=True, level_turns=4)
    with _Server(_engine(slow=lambda i: i % 2 == 1)) as srv:
        out, _ = M._drive_clients(srv.url, LlmtraceHooks(model_name="m"), wl, 2, 30.0, clients=2)
    assert all(o.ok for o in out if o.skipped is None)
    quick_fillers = {o.session for o in out if o.filler and o.skipped is None and int(o.session[1:]) % 2 == 0}
    assert len(quick_fillers) >= 2
    assert M._task_stats(out)["tasks_unfinished"] == 0


def test_the_level_draws_enough_sessions_for_uneven_fillers():
    from dataclasses import replace

    from rigtune.calibrate.datasets import Session, Step

    sessions = [Session(id=f"s{i}", system="Be terse.", steps=tuple(Step(user=f"s{i} q{t}") for t in range(7 + i % 6)))
                for i in range(600)]
    wl = Workload(sessions=True, source="file:unused", session_list=sessions, prompts=[s.first_turn for s in sessions],
                  n_prompts=len(sessions), concurrencies=(8,), prefill_tokens=4096, decode_tokens=64, fitted=True,
                  history="explicit", finish_sessions=True)
    plain = replace(wl, finish_sessions=False)
    assert wl.level_requests(8) > plain.level_requests(8)
    for c in (8, 64):
        n = wl.level_requests(c)
        sched = M._SessionScheduler(sessions[:n], concurrency=c, pool=wl.pool_at(c), budget=wl.turn_budget(c),
                                    fits=_always, finish=True)
        order, fills, sent, skipped = simulate(sched, c)
        last_counted = max(meta.seq for _, _, meta in sent.values() if not meta.filler)
        assert all(k == c for d, k in fills if d <= last_counted), c  # never short of fillers
        assert not any(s.skipped == "truncated" and not s.filler for s in skipped)


def test_with_a_pool_no_session_that_begins_past_the_budget_is_counted():
    budget = 40
    sched = M._SessionScheduler(_sessions(80, turns=4), concurrency=8, pool=24, budget=budget, fits=_always,
                                finish=True)
    order, _, sent, _ = simulate(sched, 8)
    first = _first_steps(sent)
    counted = {s for s, seq in first.items() if seq < budget}
    late = set(first) - counted
    assert late and all(meta.filler for _, _, meta in sent.values() if meta.session in late)
    assert all(sum(1 for s, _ in order if s == c) == 4 for c in counted)
    assert not any(meta.filler for _, _, meta in sent.values() if meta.session in counted)


def test_the_finish_mode_is_described_only_when_set():
    wl = Workload(sessions=True, source="file:x")
    assert "finish_sessions" not in wl.spec()
    from dataclasses import replace

    assert replace(wl, finish_sessions=True).spec()["finish_sessions"] is True


def test_the_benchmark_measures_task_times_with_sessions_finished(tmp_path):
    from tests.test_explicit_replay import recording_engine, write_agent_file
    from tests.test_measure_and_proxy import _Server
    from tests.test_measure_endpoint import _script

    trace = write_agent_file(tmp_path, n=12, steps=5)
    app = recording_engine(delay_s=0.02)
    out = tmp_path / "x.json"
    with _Server(app) as s:
        code = _script().main(["--label", "x", "--url", s.url, "--model", "m", "--tokenizer", "none", "--levels", "2",
                               "--workload-file", str(trace), "--finish-sessions", "--out", str(out)])
    trial = json.loads(out.read_text(encoding="utf-8"))["runs"][0]["metrics"]
    level = trial["by_concurrency"]["2"]
    assert code == 0 and level["tasks_done"] >= 1 and level["tasks_unfinished"] == 0
    assert 0 < level["task_p50_s"] <= level["task_p95_s"]
    assert all(trial[k] == level[k] for k in ("task_p50_s", "task_p95_s", "tasks_done", "tasks_unfinished"))


def test_a_session_file_deals_each_level_the_fillers_finish_mode_needs(tmp_path):
    from rigtune.calibrate.workload import filler_sessions, get_workload, sessions_for, workload_from_file
    from tests.test_explicit_replay import write_agent_file

    trace = write_agent_file(tmp_path, n=3000, steps=5)
    template = get_workload("long-concurrent")  # levels 8, 32, 64
    plain = workload_from_file(trace, template=template)
    finish = workload_from_file(trace, template=template, finish_sessions=True)
    assert finish.finish_sessions and not plain.finish_sessions
    assert finish.n_prompts > plain.n_prompts  # more sessions per level, for the fillers
    top = max(template.concurrencies)
    wanted = finish.level_requests(top)
    full = finish.ensure_prompts() if not finish.session_list else finish
    turns = sum(x.turns for x in full.session_list) / len(full.session_list)
    need = (sessions_for(full.turn_budget(top), turns, full.pool_at(top))
            + filler_sessions(top, full.pool_at(top), max(x.turns for x in full.session_list), turns))
    assert full.n_prompts >= need and full.level_requests(top) == need  # every filler it asks for is there
    assert wanted <= full.n_prompts
