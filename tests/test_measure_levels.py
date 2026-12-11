"""Trials must not measure a prefix cache they filled themselves, nor a load generator's ceiling."""

from __future__ import annotations

import rigtune.calibrate.measure as M
import pytest
# Module level: with postponed annotations FastAPI resolves `req: Request` from module globals.
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate.objectives import Constraints, enough_level
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import Workload
from rigtune.models import TrialMetrics


def _words(text: str) -> int:
    return len(text.split())


def test_each_concurrency_level_gets_fresh_prompts(monkeypatch):
    seen = []

    async def fake_drive(base_url, hooks, workload, concurrency, timeout, counter=None):
        seen.append((concurrency, list(workload.prompts)))
        return [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=4, token_source="usage")]

    monkeypatch.setattr(M, "_drive", fake_drive)
    wl = Workload(n_prompts=3, prefill_tokens=64, shared_prefix_tokens=32, decode_tokens=4, concurrencies=(1, 2, 4))
    M.run_trial("http://x", LlmtraceHooks(), wl, warmup=False, counter=TokenCounter(encode=_words, name="words"))
    assert [c for c, _ in seen] == [1, 2, 4]
    levels = [set(p) for _, p in seen]
    assert not (levels[0] & levels[1] or levels[1] & levels[2] or levels[0] & levels[2])
    assert all(p.startswith(wl.prefix_text) for s in levels for p in s)  # the shared prefix is kept
    assert all(abs(_words(p) - 64) <= 2 for s in levels for p in s)  # every level fitted to length


def _timed_drive(seen, ttft_s):
    """A fake load generator whose time to first token depends on the concurrency level."""
    async def fake_drive(base_url, hooks, workload, concurrency, timeout, counter=None):
        seen.append((concurrency, tuple(workload.prompts)))
        t = ttft_s[concurrency]
        return [M.RequestOutcome(ok=True, ttft_s=t, duration_s=t + 0.05, tokens=4, token_source="usage")] * 8
    return fake_drive


def test_levels_run_highest_first_and_stop_once_one_meets_the_objective(monkeypatch):
    seen = []
    monkeypatch.setattr(M, "_drive", _timed_drive(seen, {1: 0.1, 4: 0.3, 8: 0.9}))
    wl = Workload(n_prompts=3, prefill_tokens=16, decode_tokens=4, concurrencies=(1, 4, 8))
    enough = enough_level("balanced", Constraints(ttft_ceiling_ms=500))
    m = M.run_trial("http://x", LlmtraceHooks(), wl, warmup=False, counter=TokenCounter(), enough=enough)
    assert [c for c, _ in seen] == [8, 4]  # 8 users broke the 500 ms ceiling; 4 met it, so 1 cannot score higher
    assert sorted(m.by_concurrency, key=int) == ["4", "8"]


def test_a_level_keeps_its_prompts_whatever_the_order(monkeypatch):
    bottom_up, top_down = [], []
    wl = Workload(n_prompts=3, prefill_tokens=16, decode_tokens=4, concurrencies=(1, 4, 8))
    for seen, enough in ((bottom_up, None), (top_down, lambda m: False)):
        monkeypatch.setattr(M, "_drive", _timed_drive(seen, {1: 0.1, 4: 0.3, 8: 0.9}))
        M.run_trial("http://x", LlmtraceHooks(), wl, warmup=False, counter=TokenCounter(), enough=enough)
    assert [c for c, _ in bottom_up] == [1, 4, 8] and [c for c, _ in top_down] == [8, 4, 1]
    assert dict(bottom_up) == dict(top_down)


def test_the_warmup_fills_every_slot_of_the_busiest_level(monkeypatch):
    seen = []
    monkeypatch.setattr(M, "_drive", _timed_drive(seen, {1: 0.1, 4: 0.1, 8: 0.1}))
    wl = Workload(n_prompts=3, prefill_tokens=16, decode_tokens=64, concurrencies=(1, 4, 8))
    M.run_trial("http://x", LlmtraceHooks(), wl, warmup=True, counter=TokenCounter(),
                enough=enough_level("throughput"))
    (c, prompts), *measured = seen
    assert (c, len(prompts)) == (8, 8)  # compiles what the first measured level would otherwise pay for
    assert [c for c, _ in measured] == [8]


def test_objectives_that_can_prefer_a_lower_level_measure_every_one():
    assert enough_level("latency") is None and enough_level("efficiency") is None
    fast = TrialMetrics(tok_s=900, ttft_ms=100, ttft_p95_ms=700, tpot_ms=20, requests=8, output_tokens=64, concurrency=8)
    assert enough_level("throughput")(fast)
    assert not enough_level("balanced", Constraints(ttft_ceiling_ms=500))(fast)  # the tail breaks the ceiling
    assert enough_level("balanced", Constraints(ttft_ceiling_ms=500, ttft_percentile=50))(fast)
    assert not enough_level("throughput", Constraints(tpot_ceiling_ms=10))(fast)  # the decode ceiling applies too


def test_failed_requests_keep_their_errors():
    ok = M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=4, token_source="usage")
    outcomes = [M.RequestOutcome(ok=False, error="HTTP 500: boom"), M.RequestOutcome(ok=False, error="HTTP 500: boom"),
                M.RequestOutcome(ok=False, error="timeout"), ok]
    m = M._metrics_from(outcomes, 1.0, 4)
    assert m.errors == ["HTTP 500: boom", "timeout"]
    assert m.failure_summary() == "3/4 requests failed: HTTP 500: boom"
    assert M._metrics_from([ok], 1.0, 1).errors == []


def test_several_client_processes_share_one_level():
    from tests.test_measure_and_proxy import _Server
    from tests.test_strategies import _counting_engine

    app = _counting_engine("a")
    wl = Workload(n_prompts=6, prefill_tokens=16, decode_tokens=2, concurrencies=(4,))
    with _Server(app) as s:
        outcomes, wall = M._drive_clients(s.url, LlmtraceHooks(), wl, 4, 30.0, clients=3)
    assert len(outcomes) == 6 and all(o.ok for o in outcomes) and wall > 0
    assert app.state.count == 6  # every prompt sent once, across the three processes


@pytest.mark.parametrize("units,clients,level", [(16, 6, 8), (16, 3, 4), (40, 12, 32), (16, 6, 1), (64, 6, 64),
                                                 (5, 6, 8)])
def test_a_level_is_dealt_exactly_its_users_and_work_in_proportion(units, clients, level):
    parts = M._split_level(list(range(units)), clients, level)
    assert len(parts) <= min(clients, level)
    assert sorted(u for p, _ in parts for u in p) == list(range(units))  # every unit once
    if units >= level:
        assert sum(n for _, n in parts) == level  # exactly the level's users
        rounds = [-(-len(p) // n) for p, n in parts]  # rounds each process runs at its users
        assert max(rounds) - min(rounds) <= 1, (rounds, [(len(p), n) for p, n in parts])
    else:
        assert all(p for p, _ in parts)  # no process left without work


@pytest.mark.parametrize("total,weights", [(60, [2, 2, 1, 1, 1, 1]), (48, [2, 2, 1, 1, 1, 1]), (10, [2, 2, 1, 1, 1, 1]),
                                           (96, [3] * 8 + [2] * 4), (7, [1, 1, 1]), (0, [1, 2]), (5, [0, 0])])
def test_a_budget_is_apportioned_exactly_and_in_proportion(total, weights):
    got = M._apportion(total, weights)
    if sum(weights) and total:
        assert sum(got) == total  # exact: no overshoot from rounding each share up
        w = sum(weights)
        assert all(abs(g - total * x / w) < 1 for g, x in zip(got, weights))
    else:
        assert got == [0] * len(weights)


def test_a_process_never_has_more_users_than_sessions():
    from tests.test_session_replay import _level

    wl = _level(n=5, c=8, budget_per_slot=4)  # fewer sessions than users
    parts = M._split_level(wl.session_list, 6, 8, sessions=True)
    assert all(n <= len(p) for p, n in parts) and sum(len(p) for p, _ in parts) == 5
    prompts = M._split_level(list(range(5)), 6, 8)  # prompts keep their users: they are independent requests
    assert sum(n for _, n in prompts) > 5


def test_a_process_takes_the_session_turns_and_pool_it_is_given():
    from tests.test_session_replay import _level

    wl = _level(n=8, c=8, budget_per_slot=4)
    part = M._shard(wl, wl.session_list[:2], concurrency=8, turns=7, pool=3)
    assert part.level_turns == 7 and part.session_pool == 3
    even = M._shard(wl, wl.session_list[:2], 4, concurrency=8)  # no apportioned values: an even share, rounded up
    assert even.level_turns == -(-wl.turn_budget(8) // 4)


@pytest.mark.parametrize("level,clients", [(1, 6), (4, 3), (8, 6), (6, 2)])
def test_a_level_driven_by_several_processes_runs_exactly_its_users(level, clients):
    """No more users than the level (a level of 1 over six processes is one user, not six; 8 over 6 is 8, not 12),
    and the level is reached: the engine holds the first requests until `level` of them are in at once."""
    import asyncio as aio
    import json
    import time

    from tests.test_measure_and_proxy import _Server

    app = FastAPI()
    app.state.now = app.state.peak = 0
    app.state.reached = None

    async def completions(req: Request):
        body = await req.json()
        app.state.now += 1
        app.state.peak = max(app.state.peak, app.state.now)
        deadline = time.monotonic() + 20
        while app.state.reached is None and time.monotonic() < deadline:  # the first wave waits for the level
            if app.state.now >= level:
                app.state.reached = time.monotonic()
            await aio.sleep(0.02)
        if app.state.reached is None:
            app.state.reached = False
        elif app.state.reached:
            # Held 3 s more once the level is in, so a user beyond it would overlap the wave and be counted: the
            # processes' first requests arrive up to about 2 s apart on a loaded machine.
            await aio.sleep(max(0.0, app.state.reached + 3.0 - time.monotonic()))

        async def gen():
            try:
                yield "data: " + json.dumps({"choices": [{"text": "x"}]}) + "\n\n"
                yield "data: [DONE]\n\n"
            finally:
                app.state.now -= 1

        if body.get("stream"):
            return StreamingResponse(gen(), media_type="text/event-stream")
        app.state.now -= 1
        return {"choices": [{"text": "x"}], "usage": {"completion_tokens": 1}}

    app.add_api_route("/v1/completions", completions, methods=["POST"])
    wl = Workload(n_prompts=4 * level + 6, prefill_tokens=16, decode_tokens=2, concurrencies=(level,))
    with _Server(app) as s:
        outcomes, _ = M._drive_clients(s.url, LlmtraceHooks(), wl, level, 60.0, clients=clients)
    assert all(o.ok for o in outcomes), [o.error for o in outcomes if not o.ok][:3]
    assert app.state.reached not in (None, False)  # the level's users were all in flight at once
    assert app.state.peak <= level, (app.state.peak, level)  # and never more
