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


async def test_speed_cannot_change_a_wave_or_its_recorded_history(monkeypatch):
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
    assert seen == ["one", "two"]
    assert first > 0 and second > first and refused is None


async def test_the_real_admission_order_controls_followups(monkeypatch):
    seen = []

    async def reply(body):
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
    assert times[:5] == [None] * 5 and times[5] is not None


async def test_timeout_keeps_finished_work_cancels_the_rest_and_skips_later_waves(monkeypatch):
    seen = []

    async def reply(body):
        name = body["messages"][-1]["content"]
        seen.append(name)
        if name == "blocked":
            try:
                await asyncio.Event().wait()
            finally:
                seen.append("cancelled")
        return _ok()

    _engine(monkeypatch, reply)
    tasks = [_single(i) for i in ("blocked", "done", "later", "last")]
    assert await _run(tasks, 2, budget=0) == []
    times = await asyncio.wait_for(_run(tasks, 2, budget=1.5), timeout=5)
    assert seen == ["blocked", "done", "cancelled"]
    assert len(times) == 2 and times[0] is None and times[1] is not None


async def test_underfilled_waves_cannot_pass_for_the_requested_load():
    with pytest.raises(ValueError, match="wave"):
        await _run([_single("one")], 2, budget=0)
