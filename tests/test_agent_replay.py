"""Run the real serving path in memory. Only the upstream engine is a stand-in."""

import asyncio
import json
import time

import httpx
import pytest

from rigtune.calibrate.datasets import Session, Step
from rigtune.serve.limits import ServingLimits


def _engine(monkeypatch, reply):
    async def answer(self, request):
        assert str(request.url) == "http://engine/v1/chat/completions"
        return await reply(json.loads(request.content))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)


def _ok():
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": "generated"}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 1},
    })


def _single(name):
    return Session(name, "", (Step(user=name),))


async def _run(tasks, users, limits=ServingLimits(), budget=10):
    from rigtune.agent_replay import replay

    return await replay("http://engine", "served", tasks, users, limits, deadline=time.monotonic() + budget,
                        max_tokens=17)


async def test_speed_cannot_change_judged_tasks_or_recorded_history(monkeypatch):
    sent = []
    release = asyncio.Event()

    async def reply(body):
        sent.append(body)
        name = body["messages"][-1]["content"]
        if name == "first":
            await release.wait()
        if name == "second":
            release.set()
        return _ok()

    _engine(monkeypatch, reply)
    first = Session("a", "rules", (Step(user="first", answer="recorded"), Step(user="again")))
    second = Session("b", "", (Step(messages=(("user", "second"),), max_tokens=3),))
    tasks = [first, second, _single("third"), _single("fourth")]
    for _ in range(2):
        times = await _run(tasks, 2)
        assert len(times) == 4 and all(t is not None for t in times)
        release.clear()
    assert [b["messages"][-1]["content"] for b in sent] == ["first", "second", "again", "third", "fourth"] * 2
    assert sent[2]["messages"] == [
        {"role": "system", "content": "rules"}, {"role": "user", "content": "first"},
        {"role": "assistant", "content": "recorded"}, {"role": "user", "content": "again"},
    ]
    assert all(b["model"] == "served" and b["temperature"] == 0 for b in sent)
    assert [b["max_tokens"] for b in sent] == [17, 3, 17, 17, 17] * 2
    salts = [b.pop("cache_salt") for b in sent]
    assert salts[0] and salts[0] != salts[5]
    assert salts == [salts[0]] * 5 + [salts[5]] * 5
    assert sent[:5] == sent[5:]


async def test_queue_time_counts_and_a_refusal_cannot_disappear(monkeypatch):
    seen = []

    async def reply(body):
        seen.append(body["messages"][0]["content"])
        await asyncio.sleep(0.03 if len(seen) == 1 else 0.01)
        return _ok()

    _engine(monkeypatch, reply)
    tasks = [_single(i) for i in ("one", "two", "three")]
    first, second, refused = await _run(tasks, 3, ServingLimits(max_in_flight=1, queue=1))
    assert seen[:2] == ["one", "two"] and "three" not in seen[:2]
    assert first > 0 and second > first and refused == "queue refused"


async def test_the_real_admission_order_controls_followups(monkeypatch):
    seen = []

    async def reply(body):
        if "-filler-" not in body["cache_salt"]:
            seen.append(body["messages"][-1]["content"])
        await asyncio.sleep(0)
        return _ok()

    _engine(monkeypatch, reply)
    tasks = [Session("a", "", (Step(user="a", answer="recorded"), Step(user="a2"))), _single("b"), _single("c")]
    for order in ("priority", "fifo"):
        times = await _run(tasks, 3, ServingLimits(max_in_flight=1, queue=3, order=order))
        assert all(t is not None for t in times)
    assert seen == ["a", "b", "a2", "c", "a", "b", "c", "a2"]


async def test_a_failed_step_counts_once_and_stops_its_task(monkeypatch):
    seen = []

    async def reply(body):
        name = body["messages"][-1]["content"]
        seen.append(name)
        if name == "error":
            return httpx.Response(200, json={"error": {"message": "failed"}})
        if name == "bad":
            return httpx.Response(200, text="malformed")
        if name == "down":
            raise httpx.ConnectError("unavailable")
        if name == "length":
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "partial"}, "finish_reason": "length"}],
            })
        if name == "empty":
            return httpx.Response(200, json={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]})
        return _ok()

    _engine(monkeypatch, reply)
    steps = tuple(Step(messages=(("user", text),)) for text in ("open", "error", "never sent"))
    tasks = [Session("agent", "", steps), _single("bad"), _single("down"), _single("empty"),
             _single("length"), _single("good")]
    times = await _run(tasks, 6)
    assert "never sent" not in seen
    assert times[:2] == ["invalid reply", "invalid reply"]
    assert times[2] in ("HTTP 502", "transport error")
    assert times[3:5] == ["empty", "token limit"] and isinstance(times[5], float)


async def test_timeout_keeps_finished_work_and_cancels_judged_and_filler_requests(monkeypatch):
    seen = []

    async def reply(body):
        name = body["messages"][-1]["content"]
        if "-filler-" in body["cache_salt"]:
            name = "filler"
        seen.append(name)
        if name in ("blocked", "filler"):
            try:
                await asyncio.Event().wait()
            finally:
                seen.append("cancelled")
        return _ok()

    _engine(monkeypatch, reply)
    tasks = [_single(i) for i in ("blocked", "done", "later", "last")]
    assert await _run(tasks, 2, budget=0) == []
    times = await asyncio.wait_for(_run(tasks, 2, budget=1.5), timeout=5)
    assert seen == ["blocked", "done", "later", "last", "filler", "cancelled", "cancelled"]
    assert len(times) == 4 and times[0] is None and all(t is not None for t in times[1:])


async def test_underfilled_file_cannot_pass_for_the_requested_load():
    with pytest.raises(ValueError, match="agent"):
        await _run([_single("one")], 2, budget=0)


async def test_keep_three_active_through_the_last_judged_task_and_replace_finished_fillers(monkeypatch):
    release = asyncio.Event()
    judged = []
    fillers = []
    active = 0
    salt = None

    async def reply(body):
        nonlocal active, salt
        active += 1
        salt = salt or body["cache_salt"]
        name = body["messages"][-1]["content"]
        try:
            if body["cache_salt"] == salt:
                judged.append(name)
                if name == "0":
                    await release.wait()
                    assert len(fillers) >= 3
            else:
                assert judged == list("01234")
                fillers.append(name)
                if len(fillers) == 2:
                    await release.wait()
                elif len(fillers) == 3:
                    assert active == 3
                    release.set()
            return _ok()
        finally:
            active -= 1

    _engine(monkeypatch, reply)
    times = await _run([_single(str(i)) for i in range(5)], 3, budget=3)
    assert release.is_set() and active == 0
    assert judged == list("01234") and fillers[:3] == list("012")
    assert len(times) == 5 and all(t is not None for t in times)


async def test_an_early_finisher_must_not_leave_a_two_agent_load_at_one(monkeypatch):
    ready = asyncio.Event()
    salts = []

    async def reply(body):
        salts.append(body["cache_salt"])
        if len(salts) == 1:
            await ready.wait()
        elif len(salts) == 3:
            ready.set()
        return _ok()

    _engine(monkeypatch, reply)
    times = await _run([_single("slow"), _single("fast")], 2, budget=2)
    assert ready.is_set() and salts[0] == salts[1] != salts[2]
    assert len(times) == 2 and all(t is not None for t in times)


async def test_failed_fillers_are_flagged_separately_from_the_fixed_scores(monkeypatch):
    release = asyncio.Event()
    keys = []

    async def reply(body):
        key = body["cache_salt"]
        keys.append(key)
        if len(keys) == 1:
            await release.wait()
            await asyncio.sleep(0)
        if key != keys[0]:
            release.set()
            return httpx.Response(400, text="PRIVATE")
        return _ok()

    _engine(monkeypatch, reply)
    times = await _run([_single("slow"), _single("fast")], 2)
    assert len(times) == 2 and all(isinstance(t, float) for t in times)
    assert times.filler_error == "HTTP 400"
