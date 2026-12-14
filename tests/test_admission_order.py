"""The ordered admission queue (rigtune.serve.limits): follow-ups ahead of new conversations, background work last and
on at most its share of the slots, giving up its places in a full queue; a full queue gives way to a better-ranked
newcomer; a client that leaves while waiting leaves the queue; and a body is read before admission only when its
class decides where the request waits."""
import asyncio
import json

import anyio
import httpx
import pytest

from rigtune.serve import limits as L
from rigtune.serve.limits import ServingLimits, ServingMiddleware, body_class, header_class, request_class


def _chat(*roles, **extra):
    return json.dumps({"model": "m", "messages": [{"role": r, "content": "x"} for r in roles], **extra}).encode()


def _responses(*items, **extra):
    return json.dumps({"model": "m", "input": list(items), **extra}).encode()


# ---- classes


@pytest.mark.parametrize("body, cls", [
    (_chat("system", "user"), "interactive"),
    (_chat("system", "user", "assistant", "user"), "followup"),
    (_chat("user", "assistant", "tool"), "followup"),
    (_chat("user", "tool"), "followup"),  # each role on its own
    (_chat("user", "function"), "followup"),
    (_chat("system", "user", tools=[{"type": "function", "function": {"name": "f"}}]), "interactive"),
    (_responses({"role": "user", "content": "x"}), "interactive"),
    (_responses({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}]}),
     "interactive"),
    (_responses({"type": "input_text", "text": "x"}), "interactive"),
    (_responses({"type": "input_text", "text": "x"}, tools=[{"type": "function", "name": "f"}]), "interactive"),
    (_responses({"role": "user", "content": "x"}, tools=[{"type": "function", "name": "f"}]), "interactive"),
    (_responses({"role": "assistant", "content": "x"}), "followup"),
    (_responses({"type": "function_call_output", "call_id": "c", "output": "1"}), "followup"),
    (_responses({"type": "custom_tool_call_output", "call_id": "c", "output": "1"}), "followup"),
    (_responses({"type": "local_shell_call", "id": "l"}), "followup"),
    (_responses({"type": "mcp_approval_response", "approval_request_id": "m", "approve": True}), "followup"),
    (_responses({"type": "reasoning", "id": "r", "summary": []}), "followup"),
    (_responses({"type": "item_reference", "id": "i"}), "followup"),
    (json.dumps({"input": "x", "previous_response_id": "resp_1"}).encode(), "followup"),
    (json.dumps({"prompt": "the assistant said"}).encode(), "interactive"),
    (json.dumps(["assistant"]).encode(), "interactive"),
    (b"not json, though it says assistant", "interactive"),
])
def test_a_request_that_continues_a_conversation_is_a_followup(body, cls):
    assert body_class(body) == cls == request_class([], body)


def test_the_header_names_a_class_strictly_in_priority_order_and_is_ignored_otherwise():
    follow = _chat("user", "assistant", "user")
    assert request_class([(b"x-rigtune-priority", b" Background ")], follow) == "background"
    assert request_class([[b"x-rigtune-priority", b"interactive"]], follow) == "interactive"  # lists, as ASGI allows
    assert request_class([(b"x-rigtune-priority", b"followup")], b"{}") == "followup"
    assert header_class([]) is None
    with pytest.raises(ValueError, match="X-Rigtune-Priority"):
        header_class([(b"x-rigtune-priority", b"urgent")])
    assert header_class([(b"x-rigtune-priority", b"urgent")], strict=False) is None


# ---- the order, on the queue itself


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _queue(order="priority", cap=1, room=8, share=0.5):
    clock = _Clock()
    return L._Admission(ServingLimits(max_in_flight=cap, queue=room, order=order, background_share=share),
                        clock), clock


def _arrive(adm, clock, t, cls):
    assert t >= clock.t  # time only moves on
    clock.t = t
    return adm.arrive(cls, t)


def _served(adm, cls, waiters):
    """Release slots one at a time, as running requests finish: the waiters in the order admitted."""
    out = []
    for _ in waiters:
        before = {w for w in waiters if w.state == "admitted"}
        adm.release(cls if not out else out[-1].cls)
        (new,) = [w for w in waiters if w.state == "admitted" and w not in before]
        out.append(new)
    return out


async def test_follow_ups_go_first_background_last_and_each_within_its_bound():
    adm, clock = _queue()
    assert _arrive(adm, clock, 0.0, "interactive") == L._ADMITTED
    bg = _arrive(adm, clock, 0.5, "background")  # ranks as if at 10.5
    new = _arrive(adm, clock, 1.0, "interactive")  # 1.0
    follow = _arrive(adm, clock, 9.0, "followup")  # -1.0: ahead of the earlier new conversation
    late_new = _arrive(adm, clock, 11.0, "interactive")  # 11.0: after the background request
    stale_follow = _arrive(adm, clock, 21.5, "followup")  # 11.5: its bonus does not reach back past 11.5
    order = _served(adm, "interactive", [bg, new, follow, late_new, stale_follow])
    assert order == [follow, new, bg, late_new, stale_follow]
    assert adm.in_flight == 1 and adm.waiting() == 0


async def test_a_follow_up_up_to_20_s_newer_passes_a_background_request():
    adm, clock = _queue()
    _arrive(adm, clock, 0.0, "interactive")
    bg = _arrive(adm, clock, 0.0, "background")  # 10
    passes = _arrive(adm, clock, 19.0, "followup")  # 9
    behind = _arrive(adm, clock, 21.0, "followup")  # 11
    assert _served(adm, "interactive", [bg, passes, behind]) == [passes, bg, behind]


async def test_fifo_serves_in_arrival_order_whatever_the_class():
    adm, clock = _queue(order="fifo")
    _arrive(adm, clock, 0.0, "interactive")
    waiters = [_arrive(adm, clock, t, cls) for t, cls in
               [(1.0, "background"), (2.0, "interactive"), (3.0, "followup")]]
    assert _served(adm, "interactive", waiters) == waiters


async def test_background_holds_at_most_its_share_even_with_slots_idle():
    adm, clock = _queue(cap=4, share=0.5)
    assert [_arrive(adm, clock, 0.0, "background") for _ in range(2)] == [L._ADMITTED] * 2
    third = _arrive(adm, clock, 0.1, "background")
    assert isinstance(third, L._Waiter) and adm.in_flight == 2  # two slots free, but not for background
    assert _arrive(adm, clock, 0.2, "interactive") == L._ADMITTED  # a free slot is taken at once
    adm.release("interactive")
    assert third.state == "waiting"  # an interactive slot freed is still not background's
    adm.release("background")
    assert third.state == "admitted" and adm.running["background"] == 2


async def test_fifo_gives_background_every_slot():
    adm, clock = _queue(order="fifo", cap=2)
    assert [_arrive(adm, clock, 0.0, "background") for _ in range(2)] == [L._ADMITTED] * 2


async def test_a_full_queue_gives_way_to_a_better_ranked_newcomer():
    adm, clock = _queue(room=2)
    _arrive(adm, clock, 0.0, "interactive")
    first = _arrive(adm, clock, 1.0, "interactive")
    second = _arrive(adm, clock, 2.0, "interactive")
    follow = _arrive(adm, clock, 3.0, "followup")  # -7: takes the place of the worst, the newer one
    assert second.state == "evicted" and second.event.is_set() and isinstance(follow, L._Waiter)
    assert _arrive(adm, clock, 4.0, "interactive") == L._FULL  # ranks behind both waiters: refused itself
    assert adm.counts["interactive"].evicted == 1 and adm.counts["interactive"].refused_full == 1
    assert _served(adm, "interactive", [first, follow]) == [follow, first]


async def test_background_gives_up_its_place_in_a_full_queue_to_anything_else():
    adm, clock = _queue(room=2)
    _arrive(adm, clock, 0.0, "interactive")
    old_bg = _arrive(adm, clock, 0.0, "background")  # 10
    first = _arrive(adm, clock, 1.0, "interactive")
    late = _arrive(adm, clock, 25.0, "interactive")  # 25: ranks behind the background request, but takes its place
    assert old_bg.state == "evicted" and isinstance(late, L._Waiter)
    assert _arrive(adm, clock, 26.0, "background") == L._FULL  # a background newcomer never takes a place
    assert _served(adm, "interactive", [first, late]) == [first, late]
    mixed, clock = _queue(room=2)
    _arrive(mixed, clock, 0.0, "interactive")
    _arrive(mixed, clock, 1.0, "interactive")
    waiting_bg = _arrive(mixed, clock, 2.0, "background")
    assert _arrive(mixed, clock, 3.0, "background") == L._FULL and waiting_bg.state == "waiting"  # nor another's


async def test_in_arrival_order_a_full_queue_refuses_the_newcomer():
    adm, clock = _queue(order="fifo", room=1)
    _arrive(adm, clock, 0.0, "interactive")
    first = _arrive(adm, clock, 1.0, "background")
    assert _arrive(adm, clock, 2.0, "followup") == L._FULL and first.state == "waiting"


async def test_a_newcomer_is_hopeless_only_if_nothing_in_its_body_could_get_it_in():
    adm, clock = _queue(room=2)
    _arrive(adm, clock, 0.0, "interactive")
    assert not adm.hopeless(0.0)  # room left
    _arrive(adm, clock, 1.0, "interactive")
    _arrive(adm, clock, 2.0, "interactive")
    assert not adm.hopeless(5.0)  # as a follow-up (-5) it would take the place of the one at 2
    assert adm.hopeless(12.0)  # as a follow-up (2) it would rank behind both
    none, clock2 = _queue(room=0)
    _arrive(none, clock2, 0.0, "interactive")
    assert none.hopeless(0.0)
    bg, clock3 = _queue(room=1)
    _arrive(bg, clock3, 0.0, "interactive")
    _arrive(bg, clock3, 0.0, "background")
    assert not bg.hopeless(100.0)  # a background waiter gives up its place to anything


async def test_a_waiter_that_gives_up_is_skipped_and_gone_entries_are_dropped():
    adm, clock = _queue(room=1000)
    _arrive(adm, clock, 0.0, "interactive")
    gone = _arrive(adm, clock, 1.0, "followup")
    stays = _arrive(adm, clock, 2.0, "interactive")
    adm.give_up(gone, "left")
    adm.release("interactive")
    assert gone.state == "left" and stays.state == "admitted" and adm.counts["followup"].left == 1
    blocked, clock = _queue(cap=2, share=0.5, room=1000)
    _arrive(blocked, clock, 0.0, "background")
    _arrive(blocked, clock, 0.0, "interactive")
    for i in range(300):  # background waiting behind its share, each giving up: never popped from the heap
        blocked.give_up(_arrive(blocked, clock, float(i), "background"), "timed_out")
    assert len(blocked.heaps[True]) <= 64 + 1


def test_the_share_rounds_down_to_at_least_one_slot():
    assert ServingLimits(max_in_flight=1).background_slots == 1  # at a limit of 1, background can hold it
    assert ServingLimits(max_in_flight=7, background_share=0.5).background_slots == 3
    assert ServingLimits(max_in_flight=100, background_share=0.57).background_slots == 57
    assert ServingLimits(max_in_flight=7, order="fifo").background_slots == 7


@pytest.mark.parametrize("kwargs", [{"order": "lifo"}, {"background_share": 0}, {"background_share": 1.5},
                                    {"background_share": float("nan")}])
def test_invalid_orders_and_shares_are_refused(kwargs):
    with pytest.raises(ValueError):
        ServingLimits(max_in_flight=4, **kwargs)


# ---- through the middleware


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test")


def _gated(release: asyncio.Event, served: list):
    async def app(scope, receive, send):
        body = (await receive()).get("body", b"")
        served.append(body)
        if body == b"hold":
            await release.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    return app


async def _until(cond):
    while not cond():
        await asyncio.sleep(0.005)


def _raw(app, body_parts, headers=(), leave=None, log=None, stall=None):
    """Call the middleware as a server would: the body in parts, then (when `leave` is set) a disconnect; `log`
    records each receive. With `stall`, the body's last part says more is coming, and the rest (an empty part) comes
    only once `stall` is set. Returns the task and what it sent."""
    sent, parts = [], list(body_parts)

    async def receive():
        if log is not None:
            log.append(len(parts))
        if parts:
            part = parts.pop(0)
            return {"type": "http.request", "body": part, "more_body": bool(parts) or stall is not None}
        if stall is not None and not stall.is_set():
            waits = [stall.wait()] + ([leave.wait()] if leave is not None else [])
            done, pending = await asyncio.wait([asyncio.ensure_future(w) for w in waits],
                                               return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            if stall.is_set():
                return {"type": "http.request", "body": b"", "more_body": False}
        await (leave.wait() if leave is not None else anyio.sleep_forever())
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": list(headers)}
    return asyncio.create_task(app(scope, receive, send)), sent


async def _holding(app, served, c):
    holder = asyncio.create_task(c.post("/v1/chat/completions", content=b"hold"))
    await _until(lambda: b"hold" in served)
    return holder


async def test_a_follow_up_is_served_before_an_earlier_new_conversation():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))
    follow = _chat("user", "assistant", "user")
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        new = asyncio.create_task(c.post("/v1/chat/completions", content=_chat("user")))
        await _until(lambda: app.waiting == 1)
        nxt = asyncio.create_task(c.post("/v1/chat/completions", content=follow))
        await _until(lambda: app.waiting == 2)
        release.set()
        assert [r.status_code for r in await asyncio.gather(holder, new, nxt)] == [200, 200, 200]
    assert served == [b"hold", follow, _chat("user")]
    assert app.in_flight == 0 and app.waiting == 0
    counts = app.admission.counts
    assert (counts["followup"].admitted, counts["followup"].queued, counts["interactive"].admitted) == (1, 1, 2)


async def test_an_evicted_waiter_gets_429_and_a_bad_class_400():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1, queue=1))
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        bg = asyncio.create_task(c.post("/v1/chat/completions", content=_chat("user"),
                                        headers={"X-Rigtune-Priority": "background"}))
        await _until(lambda: app.waiting == 1)
        nxt = asyncio.create_task(c.post("/v1/chat/completions", content=_chat("user")))
        evicted = await asyncio.wait_for(bg, 5)
        assert evicted.status_code == 429 and "took this request's place" in evicted.json()["error"]["message"]
        bad = await c.post("/v1/chat/completions", content=b"{}", headers={"X-Rigtune-Priority": "urgent"})
        assert bad.status_code == 400
        release.set()
        assert (await holder).status_code == 200 and (await nxt).status_code == 200
    assert len(served) == 2


async def test_in_arrival_order_any_header_is_served_and_a_refused_body_is_never_read():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1, queue=0, order="fifo"))
    async with _client(app) as c:
        assert (await c.post("/v1/chat/completions", content=b"{}",
                             headers={"X-Rigtune-Priority": "urgent"})).status_code == 200
        holder = await _holding(app, served, c)
        log = []
        refused, sent = _raw(app, [b"a", b"b"], log=log)
        await asyncio.wait_for(refused, 5)
        assert sent[0]["status"] == 429 and log == []  # refused without reading a byte
        release.set()
        await holder


async def test_a_request_nothing_could_get_in_is_refused_before_its_body_is_read():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1, queue=0))
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        log = []
        refused, sent = _raw(app, [b"a", b"b"], log=log)
        await asyncio.wait_for(refused, 5)
        assert sent[0]["status"] == 429 and log == []
        app.admission.room = 1  # room now, but as many requests reading their body as the queue holds
        app.admission.reading = 1
        refused, sent = _raw(app, [_chat("user")], log=log)
        await asyncio.wait_for(refused, 5)
        assert sent[0]["status"] == 429 and log == []
        app.admission.reading = 0
        release.set()
        await holder


async def test_a_stalled_upload_cannot_hold_a_place_to_queue():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1, queue=2, queue_timeout=0.2))
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        stalled = [_raw(app, [b'{"messages": ['], stall=asyncio.Event()) for _ in range(2)]
        await _until(lambda: app.admission.reading == 2)
        report = (await c.get("/rigtune/scheduler")).json()
        assert report["reading"] == 2 and report["waiting"] == 0
        for task, sent in stalled:
            await asyncio.wait_for(task, 5)
            assert sent[0]["status"] == 429 and b"did not arrive" in sent[1]["body"]
        assert app.admission.reading == 0 and app.admission.counts["interactive"].timed_out == 2
        queued = asyncio.create_task(c.post("/v1/chat/completions", content=_chat("user")))
        await _until(lambda: app.waiting == 1)  # the queue is open again
        release.set()
        assert (await queued).status_code == 200 and (await holder).status_code == 200


async def test_a_slow_upload_queues_from_when_its_body_is_in():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))
    slow_body = json.dumps({"messages": [{"role": "user", "content": "slow"}]}).encode()
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        body_in = asyncio.Event()
        slow, _ = _raw(app, [slow_body], stall=body_in)  # arrives first, its body still coming
        await _until(lambda: app.admission.reading == 1)
        quick = asyncio.create_task(c.post("/v1/chat/completions", content=_chat("user"),
                                           headers={"X-Rigtune-Priority": "interactive"}))
        await _until(lambda: app.waiting == 1)
        await asyncio.sleep(0.02)
        body_in.set()
        await _until(lambda: app.waiting == 2)
        release.set()
        assert (await quick).status_code == 200
        await asyncio.wait_for(slow, 5)
        await holder
    assert served == [b"hold", _chat("user"), slow_body]  # the one that queued first goes first


@pytest.mark.parametrize("hold", [False, True])
async def test_a_client_gone_while_its_body_is_read_is_counted_as_left(hold):
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))
    async with _client(app) as c:
        holder = await _holding(app, served, c) if hold else None  # with it, the body is read before queueing
        leave = asyncio.Event()
        task, sent = _raw(app, [b'{"messages": ['], stall=asyncio.Event(), leave=leave)
        await _until(lambda: app.admission.reading == 1 if hold else app.in_flight == 1)
        leave.set()
        await asyncio.wait_for(task, 5)
        assert sent == [] and app.admission.counts["interactive"].left == 1 and app.admission.reading == 0
        release.set()
        if holder is not None:
            await holder
    assert app.in_flight == 0


def test_deeply_nested_json_is_interactive():
    assert body_class(b'{"tool": ' + b"[" * 200000 + b"]" * 200000 + b"}") == "interactive"


async def test_a_request_admitted_at_once_is_read_after_admission_and_counted_by_its_body():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))
    seen = []

    async def records(scope, receive, send):
        seen.append(dict(app.admission.running))  # a slot is held before the body arrives, then counted by it
        await _gated(release, served)(scope, receive, send)

    app.app = records
    release.set()
    async with _client(app) as c:
        assert (await c.post("/v1/chat/completions", content=_chat("user", "assistant", "user"))).status_code == 200
    assert seen == [{"followup": 1, "interactive": 0, "background": 0}]
    assert app.admission.counts["followup"].admitted == 1 and app.in_flight == 0


async def test_a_waiter_reads_its_body_while_it_waits_and_is_served_it_whole():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))

    async def parts():
        yield b"first "
        yield b"second"

    async with _client(app) as c:
        holder = await _holding(app, served, c)
        bg = asyncio.create_task(c.post("/v1/chat/completions", content=parts(),
                                        headers={"X-Rigtune-Priority": "background"}))
        await _until(lambda: app.waiting == 1)
        release.set()
        assert (await bg).status_code == 200 and (await holder).status_code == 200
    assert served == [b"hold", b"first second"]


@pytest.mark.parametrize("headers, parts", [((), [_chat("user")]),
                                            (((b"x-rigtune-priority", b"background"),), [b"un", b"read"])])
async def test_a_client_that_leaves_while_waiting_leaves_the_queue(headers, parts):
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))
    leave = anyio.Event()
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        waiter, sent = _raw(app, parts, headers=headers, leave=leave)
        await _until(lambda: app.waiting == 1)
        leave.set()
        await asyncio.wait_for(waiter, 5)
        cls = "background" if headers else "interactive"
        assert app.waiting == 0 and sent == [] and app.admission.counts[cls].left == 1
        release.set()
        await holder
    assert served == [b"hold"] and app.in_flight == 0


async def test_a_waiter_cancelled_with_the_server_leaves_the_queue():
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        waiter, _ = _raw(app, [_chat("user")])
        await _until(lambda: app.waiting == 1)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert app.waiting == 0 and app.admission.counts["interactive"].left == 1
        release.set()
        await holder
    assert app.in_flight == 0


async def test_a_client_gone_as_its_turn_came_gives_the_slot_back(monkeypatch):
    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))

    async def turn_came_as_it_left(waiter, body, receive):
        release.set()  # the running request ends and hands this waiter its slot ...
        await _until(lambda: waiter.state == "admitted")
        return True  # ... as the client goes away

    monkeypatch.setattr(app, "_wait", turn_came_as_it_left)
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        waiter, sent = _raw(app, [_chat("user")])
        await asyncio.wait_for(waiter, 5)
        await holder
        assert app.in_flight == 0 and served == [b"hold"] and sent == []
        assert (await c.post("/v1/chat/completions", content=b"again")).status_code == 200  # the slot came back


async def test_the_scheduler_report():
    from rigtune.serve.proxy import create_app

    release, served = asyncio.Event(), []
    app = ServingMiddleware(_gated(release, served), ServingLimits(max_in_flight=1))
    async with _client(app) as c:
        holder = await _holding(app, served, c)
        queued = asyncio.create_task(c.post("/v1/chat/completions", content=_chat("user", "assistant", "user")))
        await _until(lambda: app.waiting == 1)
        busy = (await c.get("/rigtune/scheduler")).json()
        assert busy["enabled"] and busy["order"] == "priority" and busy["in_flight"] == 1 and busy["waiting"] == 1
        assert busy["classes"]["followup"]["waiting"] == 1 and busy["background_slots"] == 1
        release.set()
        await holder
        await queued
        report = (await c.get("/rigtune/scheduler")).json()
    follow, inter = report["classes"]["followup"], report["classes"]["interactive"]
    assert (follow["admitted"], follow["queued"], inter["admitted"], inter["queued"]) == (1, 1, 1, 0)
    assert follow["queue_wait_p95_s"] > 0 and inter["queue_wait_p50_s"] == 0
    fifo = ServingMiddleware(_gated(release, []), ServingLimits(max_in_flight=1, order="fifo"))
    async with _client(fifo) as c:
        report = (await c.get("/rigtune/scheduler")).json()
    assert report["order"] == "fifo" and "background_slots" not in report
    off = ServingMiddleware(create_app("http://127.0.0.1:9"), ServingLimits(idle_timeout=5))
    async with _client(off) as c:
        assert (await c.get("/rigtune/scheduler")).json() == {"enabled": False}
