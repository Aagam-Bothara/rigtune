"""Disaggregated engines served through the proxy's front end (rigtune.serve.proxy.create_app with prefills and
decodes), the one that serves one engine and replicas."""

from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from rigtune import disagg as D
from tests.test_measure_and_proxy import _Server
from tests.test_phases import KV_BACK, _decode_engine, _prefill_engine


def _pd_app(*args, **kw):
    """The disaggregated front end without its /metrics poll, unless a test asks for it: these tests are about what
    requests find, which a poll could find first."""
    return D.create_pd_app(*args, **{"poll_s": None, **kw})


def _recording(kind: str) -> FastAPI:
    """An engine that records the headers of every request it gets."""
    app = FastAPI()
    app.state.headers = []

    async def handler(req: Request):
        app.state.headers.append(dict(req.headers))
        await req.json()
        if kind == "prefill":
            return {"choices": [{"text": "x"}], "kv_transfer_params": KV_BACK}
        return {"choices": [{"text": "y"}], "usage": {"completion_tokens": 1}}

    app.add_api_route("/v1/completions", handler, methods=["POST"])
    return app


def test_both_halves_of_a_request_carry_one_request_id_and_the_clients_credentials():
    pre, dec = _recording("prefill"), _recording("decode")
    with _Server(pre) as p, _Server(dec) as d, TestClient(_pd_app(p.url, d.url)) as client:
        assert client.post("/v1/completions", json={"prompt": "hi"},
                           headers={"authorization": "Bearer k", "x-other": "1"}).status_code == 200
        assert client.post("/v1/completions", json={"prompt": "hi"}, headers={"x-request-id": "mine"}).status_code == 200
    (p1, p2), (d1, d2) = pre.state.headers, dec.state.headers
    assert p1["x-request-id"] == d1["x-request-id"] and len(p1["x-request-id"]) == 32  # made once, sent to both
    assert p1["authorization"] == d1["authorization"] == "Bearer k"
    assert "x-other" not in p1 and "x-other" not in d1  # nothing else of the client's
    assert p2["x-request-id"] == d2["x-request-id"] == "mine"


def test_only_completions_and_models_are_served_in_front_of_disaggregated_engines():
    pre, dec = _prefill_engine(), _decode_engine()
    with _Server(pre) as p, _Server(dec) as d, TestClient(_pd_app(p.url, d.url)) as client:
        r = client.post("/v1/embeddings", json={"input": "hi"})
        assert r.status_code == 404 and "not served" in r.json()["error"]["message"]
        assert client.get("/v1/completions").status_code == 404
        assert client.get("/v1/models").json()["data"][0]["id"] == "decode-model"
    assert pre.state.seen == [] and dec.state.seen == []


@pytest.mark.parametrize("reply,said", [(b"not json", "a non-JSON response"), (b"[1, 2]", "JSON that is not an object")])
def test_a_prefill_reply_without_a_kv_handle_fails_the_request_and_frees_its_slots(reply, said):
    odd = FastAPI()
    odd.add_api_route("/v1/completions", lambda: Response(content=reply, media_type="application/json"),
                      methods=["POST"])
    dec = _decode_engine()
    with _Server(odd) as p, _Server(dec) as d, TestClient(_pd_app([p.url, p.url], [d.url])) as client:
        r = client.post("/v1/completions", json={"prompt": "p" * 3000})
        assert r.status_code == 502 and r.json()["error"]["message"] == f"prefill engine returned {said}"
        snap = client.get("/rigtune/cluster").json()
        assert all(x["in_flight"] == 0 for x in (*snap["prefill"], *snap["decode"]))
        assert sum(x["prefix_blocks_remembered"] for x in snap["prefill"]) == 0  # it never answered
    assert dec.state.seen == []


@pytest.mark.parametrize("dead", ["prefill", "decode"])
def test_an_unreachable_engine_is_named_in_the_error(dead):
    pre, dec = _prefill_engine(), _decode_engine()
    gone = "http://127.0.0.1:9"
    with _Server(pre) as p, _Server(dec) as d:
        app = _pd_app(gone if dead == "prefill" else p.url, gone if dead == "decode" else d.url)
        with TestClient(app) as client:
            r = client.post("/v1/completions", json={"prompt": "hi"})
    assert r.status_code == 502 and r.json()["error"]["message"].startswith(f"{dead} engine unavailable")
    assert len(pre.state.seen) == (1 if dead == "decode" else 0)


def test_a_disaggregated_front_end_needs_both_pools_and_no_replicas():
    from rigtune.serve.proxy import create_app

    with pytest.raises(ValueError, match="go together"):
        create_app("", prefills=["http://p"])
    with pytest.raises(ValueError, match="not both"):
        create_app("", replicas=["http://r"], prefills=["http://p"], decodes=["http://d"])
    for prefills, decodes in ((["http://p"], []), ([], "http://d")):
        with pytest.raises(ValueError, match="at least one prefill and one decode"):
            create_app("", prefills=prefills, decodes=decodes)
    create_app("", prefills=lambda: [], decodes=lambda: [])  # a supervisor's: its engines may come later


def test_a_streamed_reply_holds_its_decode_engine_until_it_ends():
    release = threading.Event()
    dec = FastAPI()

    async def handler(req: Request):
        await req.json()

        async def gen():
            yield 'data: {"choices": [{"text": "a"}]}\n\n'
            while not release.is_set():
                await asyncio.sleep(0.02)
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    dec.add_api_route("/v1/completions", handler, methods=["POST"])

    def decode_in_flight(c: httpx.Client):
        return sorted(x["in_flight"] for x in c.get("/rigtune/cluster").json()["decode"])

    # A real server in front: the test client would read the whole stream before returning any of it.
    with _Server(_prefill_engine()) as p, _Server(dec) as d1, _Server(dec) as d2, \
            _Server(_pd_app([p.url], [d1.url, d2.url])) as front, \
            httpx.Client(base_url=front.url, timeout=10) as c:
        with c.stream("POST", "/v1/completions", json={"prompt": "hi", "stream": True}) as s:
            lines = s.iter_lines()
            assert next(ln for ln in lines if ln.startswith("data:"))  # the first token is out
            assert decode_in_flight(c) == [0, 1]
            release.set()
            assert [ln for ln in lines if ln.startswith("data:")][-1] == "data: [DONE]"
        deadline = time.monotonic() + 5
        while decode_in_flight(c) != [0, 0] and time.monotonic() < deadline:
            time.sleep(0.02)
        assert decode_in_flight(c) == [0, 0]


# A refused engine in a pool


@pytest.mark.parametrize("dead", ["prefill", "decode"])
def test_a_refused_engine_in_a_pool_is_left_out_and_the_request_sent_to_another(dead):
    """Its connection refused, an engine never saw the request: another of its pool gets it, and a decode engine
    found gone after the prefill answered does not cost a second prefill."""
    pre, dec = _prefill_engine(), _decode_engine()
    gone = "http://127.0.0.1:9"
    with _Server(pre) as p, _Server(dec) as d:
        prefills = [gone, p.url] if dead == "prefill" else [p.url]
        decodes = [gone, d.url] if dead == "decode" else [d.url]
        with TestClient(_pd_app(prefills, decodes)) as client:
            codes = [client.post("/v1/completions", json={"prompt": f"q{k}", "max_tokens": 2}).status_code
                     for k in range(6)]
            assert client.get("/v1/models").status_code == 200
            pool = client.get("/rigtune/cluster").json()[dead]
    assert codes == [200] * 6
    assert len(pre.state.seen) == 6 and len(dec.state.seen) == 6  # each request prefilled once and decoded once
    assert pool[0]["could_not_connect"] >= 1 and pool[0]["unreachable"] and pool[1]["could_not_connect"] == 0
    assert all(x["in_flight"] == 0 for x in pool)


def test_a_pool_with_no_engine_running_fails_its_requests_by_name():
    pre = _prefill_engine()
    with _Server(pre) as p, TestClient(_pd_app(lambda: [p.url], lambda: [])) as client:
        r = client.post("/v1/completions", json={"prompt": "hi"})
        assert r.status_code == 502 and r.json()["error"]["message"] == "decode engine unavailable: no decode engine is running"
        assert client.get("/v1/models").status_code == 502
        assert client.get("/rigtune/cluster").json()["decode"] == []
    assert pre.state.seen == []  # nothing prefilled for a reply no engine could give


def test_no_prefill_is_spent_while_no_decode_engine_can_be_reached():
    pre = _prefill_engine()
    with _Server(pre) as p, TestClient(_pd_app([p.url], ["http://127.0.0.1:9"])) as client:
        first = client.post("/v1/completions", json={"prompt": "hi"})
        second = client.post("/v1/completions", json={"prompt": "hi"})
    assert first.status_code == second.status_code == 502
    assert second.json()["error"]["message"] == "decode engine unavailable: no decode engine can be reached"
    assert len(pre.state.seen) == 1  # the first found the decode engine gone; the second was not prefilled


# Overflow: the hybrid front end's spillover, in front of disaggregated engines


async def test_a_disaggregated_request_past_the_limit_spills():
    """The decode engine holds the one local slot: the next request goes to the remote API as the client sent it,
    and never reaches the prefill engine."""
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _hold_local, _make_fake_backend

    pre, dec, cloud = _prefill_engine(), _make_fake_backend("local"), _make_fake_backend("cloud")
    with _Server(pre) as p, _Server(dec) as d, _Server(cloud) as cl:
        app = _pd_app(p.url, d.url, spillover=parse_spillover(f"{cl.url}@cloud-70b"), max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, dec)
                r = await c.post("/v1/chat/completions", json={"model": "local-7b", "messages": [], "max_tokens": 7})
                dec.state.release.set()
                first = await held
                report = (await c.get("/rigtune/hybrid")).json()
    assert first.status_code == 200 and first.headers["x-rigtune-route"] == "local"
    assert "kv_transfer_params" in dec.state.requests[0]  # the local one was split
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "spillover" and r.json()["id"] == "chatcmpl-cloud"
    spilled = cloud.state.requests[-1]
    assert spilled["max_tokens"] == 7 and "kv_transfer_params" not in spilled and spilled["model"] == "cloud-70b"
    assert len(pre.state.seen) == 1
    assert report["local_requests"] == 1 and report["spilled_requests"] == 1 and report["local_in_flight"] == 0


@pytest.mark.parametrize("dead", ["prefill", "decode"])
async def test_a_request_no_disaggregated_engine_answers_spills(dead):
    """A refused connection to the prefill engine, or to the decode engine after the prefill answered, means no
    engine has started the reply: it spills, and no slot stays taken."""
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _make_fake_backend

    pre, dec, cloud = _prefill_engine(), _decode_engine(), _make_fake_backend("cloud")
    gone = "http://127.0.0.1:9"
    with _Server(pre) as p, _Server(dec) as d, _Server(cloud) as cl:
        app = _pd_app([gone if dead == "prefill" else p.url], [gone if dead == "decode" else d.url],
                      spillover=parse_spillover(f"{cl.url}@cloud-70b"), max_local_in_flight=4)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                r = await c.post("/v1/chat/completions",
                                 json={"model": "m", "messages": [{"role": "user", "content": "q"}]})
                snap = (await c.get("/rigtune/cluster")).json()
                report = (await c.get("/rigtune/hybrid")).json()
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "spillover"
    assert all(x["in_flight"] == 0 for x in (*snap["prefill"], *snap["decode"]))
    assert len(pre.state.seen) == (1 if dead == "decode" else 0) and dec.state.seen == []
    assert report["local_in_flight"] == 0 and report["spilled_requests"] == 1


async def test_with_overflow_on_a_streamed_replys_tokens_are_counted_from_the_decode_engine():
    """The hybrid report counts a streamed reply's tokens from its usage chunk, which only the engine that streams it
    can send: the decode engine is asked for it, the prefill engine (which answers whole) is not."""
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _make_fake_backend

    pre, dec, cloud = _prefill_engine(), _make_fake_backend("local"), _make_fake_backend("cloud")
    with _Server(pre) as p, _Server(dec) as d, _Server(cloud) as cl:
        app = _pd_app(p.url, d.url, spillover=parse_spillover(f"{cl.url}@cloud-70b"), max_local_in_flight=4)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                r = await c.post("/v1/chat/completions", json={"model": "m", "messages": [], "stream": True})
                report = (await c.get("/rigtune/hybrid")).json()
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "local"
    assert dec.state.requests[-1]["stream_options"] == {"include_usage": True}
    assert "stream_options" not in pre.state.seen[-1] and pre.state.seen[-1]["stream"] is False
    assert report["tokens"]["local_input"] == 100 and report["tokens"]["local_output"] == 50


@pytest.mark.parametrize("dead", ["prefill", "decode"])
async def test_the_local_limit_shrinks_to_the_pool_with_the_smaller_share_reached(dead):
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _make_fake_backend

    pre, dec, cloud = _prefill_engine(), _decode_engine(), _make_fake_backend("cloud")
    gone = "http://127.0.0.1:9"
    with _Server(pre) as p, _Server(dec) as d, _Server(cloud) as cl:
        prefills = [gone, p.url] if dead == "prefill" else [p.url]
        decodes = [gone, d.url] if dead == "decode" else [d.url]
        app = _pd_app(prefills, decodes, spillover=parse_spillover(f"{cl.url}@cloud-70b"),
                      max_local_in_flight=4)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                assert (await c.get("/rigtune/cluster")).json()["max_local_in_flight_now"] == 4
                for k in range(2):  # the first finds the engine gone and is sent to the other of its pool
                    r = await c.post("/v1/completions", json={"model": "m", "prompt": f"q{k}", "max_tokens": 2})
                    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "local"
                assert (await c.get("/rigtune/cluster")).json()["max_local_in_flight_now"] == 2


async def test_while_no_prefill_engine_can_be_reached_requests_spill_without_trying_it():
    """The limit follows the prefill pool too: once its one engine has refused, the next requests spill at once
    instead of each trying it first."""
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _make_fake_backend

    dec, cloud = _decode_engine(), _make_fake_backend("cloud")
    with _Server(dec) as d, _Server(cloud) as cl:
        app = _pd_app(["http://127.0.0.1:9"], [d.url], spillover=parse_spillover(f"{cl.url}@cloud-70b"),
                      max_local_in_flight=4)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                routes = [(await c.post("/v1/chat/completions", json={"model": "m", "messages": []}))
                          .headers["x-rigtune-route"] for _ in range(3)]
                cluster = (await c.get("/rigtune/cluster")).json()
    assert routes == ["spillover"] * 3 and dec.state.seen == []
    assert cluster["prefill"][0]["could_not_connect"] == 1 and cluster["max_local_in_flight_now"] == 0


async def test_a_request_past_the_shrunk_limit_spills():
    """With one of two decode engines gone, a limit of 2 is 1: one request held on the other, the next spills."""
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _hold_local, _make_fake_backend

    pre, dec, cloud = _prefill_engine(), _make_fake_backend("local"), _make_fake_backend("cloud")
    with _Server(pre) as p, _Server(dec) as d, _Server(cloud) as cl:
        app = _pd_app([p.url], ["http://127.0.0.1:9", d.url],
                      spillover=parse_spillover(f"{cl.url}@cloud-70b"), max_local_in_flight=2)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, dec)  # found the first decode engine gone; held on the other
                try:
                    r = await asyncio.wait_for(c.post("/v1/chat/completions", json={"model": "m", "messages": []}), 20)
                finally:
                    dec.state.release.set()
                first = await held
    assert first.headers["x-rigtune-route"] == "local"
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "spillover" and len(pre.state.seen) == 1


async def test_while_no_decode_engine_can_be_reached_requests_spill_unprefilled_until_one_is_back():
    from rigtune.serve.affinity import DOWN_S
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _make_fake_backend

    pre, dec, cloud = _prefill_engine(), _decode_engine(), _make_fake_backend("cloud")
    late = _Server(dec)  # its port is known before it is up
    body = {"model": "m", "messages": [{"role": "user", "content": "q"}]}
    with _Server(pre) as p, _Server(cloud) as cl:
        app = _pd_app([p.url], [late.url], spillover=parse_spillover(f"{cl.url}@cloud-70b"),
                      max_local_in_flight=4)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                routes = [(await c.post("/v1/chat/completions", json=body)).headers["x-rigtune-route"]
                          for _ in range(3)]
                assert routes == ["spillover"] * 3
                assert len(pre.state.seen) == 1  # only the first, which found the decode engine gone, was prefilled
                assert (await c.get("/rigtune/cluster")).json()["max_local_in_flight_now"] == 0
                with late:
                    await asyncio.sleep(DOWN_S + 0.2)  # left out that long, then tried again
                    r = await c.post("/v1/chat/completions", json=body)
                    assert r.headers["x-rigtune-route"] == "local" and len(dec.state.seen) == 1
                    assert (await c.get("/rigtune/cluster")).json()["max_local_in_flight_now"] == 4


@pytest.mark.parametrize("empty", ["prefill", "decode"])
async def test_a_pool_with_no_engine_running_spills_unprefilled(empty):
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _make_fake_backend

    pre, cloud = _prefill_engine(), _make_fake_backend("cloud")
    with _Server(pre) as p, _Server(cloud) as cl:
        prefills = (lambda: []) if empty == "prefill" else (lambda: [p.url])
        decodes = (lambda: []) if empty == "decode" else (lambda: ["http://127.0.0.1:9"])
        app = _pd_app(prefills, decodes, spillover=parse_spillover(f"{cl.url}@cloud-70b"),
                      max_local_in_flight=4)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                r = await c.post("/v1/chat/completions", json={"model": "m", "messages": []})
                assert (await c.get("/rigtune/cluster")).json()["max_local_in_flight_now"] == 0
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "spillover" and pre.state.seen == []


# The pools' /metrics, read as replicas' are


def _with_metrics(app: FastAPI, metrics: str) -> FastAPI:
    app.add_api_route("/metrics", lambda: Response(metrics, media_type="text/plain"), methods=["GET"])
    return app


def _until(check, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        time.sleep(0.02)
    return check()


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_the_poll_finds_an_engine_gone_and_back_before_any_request_does(phase):
    """A revived engine is seen back by the poll, not only once a request happens to reach it (prefix affinity can
    keep every request on the other prefill engine), so the hybrid limit comes back with it."""
    from rigtune.serve.hybrid import parse_spillover
    from tests.test_hybrid_spillover import _make_fake_backend

    pre, dec, cloud = _prefill_engine(), _decode_engine(), _make_fake_backend("cloud")
    late = _Server(_prefill_engine() if phase == "prefill" else _decode_engine())  # its port, not yet served
    with _Server(pre) as p, _Server(dec) as d, _Server(cloud) as cl:
        prefills = [p.url, late.url] if phase == "prefill" else [p.url]
        decodes = [d.url, late.url] if phase == "decode" else [d.url]
        app = D.create_pd_app(prefills, decodes, spillover=parse_spillover(f"{cl.url}@cloud-70b"),
                              max_local_in_flight=4, poll_s=0.05)
        with TestClient(app) as client:
            def engine():
                return client.get("/rigtune/cluster").json()[phase][1]

            def limit():
                return client.get("/rigtune/cluster").json()["max_local_in_flight_now"]

            assert _until(lambda: engine()["unreachable"])
            assert engine()["could_not_connect"] == 0 and limit() == 2  # the poll found it, no request
            with late:
                assert _until(lambda: not engine()["unreachable"])
                assert engine()["left_out_for_s"] == 0 and limit() == 4
    assert pre.state.seen == [] and dec.state.seen == []


def test_the_poll_steers_the_decode_choice_away_from_a_queue():
    queued = _with_metrics(_decode_engine(), "vllm:num_requests_running 8\nvllm:num_requests_waiting 6\n")
    idle = _with_metrics(_decode_engine(), "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n")
    with _Server(_prefill_engine()) as p, _Server(queued) as dq, _Server(idle) as di:
        with TestClient(D.create_pd_app([p.url], [dq.url, di.url], poll_s=0.05)) as client:
            assert _until(lambda: all(e["engine"] for e in client.get("/rigtune/cluster").json()["decode"]))
            for k in range(4):
                assert client.post("/v1/completions", json={"prompt": f"q{k}", "max_tokens": 2}).status_code == 200
    assert len(queued.state.seen) == 0 and len(idle.state.seen) == 4


def test_a_pool_whose_engines_changed_is_balanced_afresh():
    """After a supervisor's restart the pool's engines are new ones: what was known of the old (the prefixes they
    held, which were gone) does not carry over, even when the pool keeps its size."""
    old, new, dec = [_prefill_engine(), _prefill_engine()], [_prefill_engine(), _prefill_engine()], _decode_engine()
    servers = [_Server(a) for a in (*old, *new, dec)]
    for srv in servers:
        srv.__enter__()
    try:
        urls = {"p": [srv.url for srv in servers[:2]]}
        with TestClient(_pd_app(lambda: urls["p"], [servers[4].url])) as client:
            assert client.post("/v1/completions", json={"prompt": "x" * 3000, "max_tokens": 2}).status_code == 200
            assert sum(e["prefix_blocks_remembered"] for e in client.get("/rigtune/cluster").json()["prefill"]) > 0
            urls["p"] = [srv.url for srv in servers[2:4]]
            pool = client.get("/rigtune/cluster").json()["prefill"]
            assert [e["url"] for e in pool] == urls["p"]
            assert all(e["chosen"] == 0 and e["prefix_blocks_remembered"] == 0 for e in pool)
    finally:
        for srv in servers:
            srv.__exit__(None, None, None)


def test_a_hung_engine_delays_no_other_engines_reading():
    """One engine's /metrics never answering in time costs its own readings, not the others'."""
    done = threading.Event()
    hung = _decode_engine()

    async def never():
        while not done.is_set():
            await asyncio.sleep(0.05)
        return Response("", media_type="text/plain")

    hung.add_api_route("/metrics", never, methods=["GET"])
    pre = _with_metrics(_prefill_engine(), "vllm:num_requests_running 1\nvllm:num_requests_waiting 0\n")
    with _Server(pre) as p, _Server(hung) as h:
        try:
            with TestClient(D.create_pd_app([p.url], [h.url], poll_s=0.05)) as client:
                def prefill_reading():
                    return client.get("/rigtune/cluster").json()["prefill"][0]["engine"]

                assert _until(lambda: prefill_reading() is not None)
                ages = []
                for _ in range(30):  # 3 s: past the hung engine's 2 s read timeout
                    ages.append(prefill_reading()["age_s"])
                    time.sleep(0.1)
                assert max(ages) <= 1.0, ages
        finally:
            done.set()


def test_an_engine_whose_readings_keep_failing_is_logged_once(monkeypatch, caplog):
    """One engine's every reading failing, while another's succeed, is one log entry, not one each poll."""
    import logging

    import rigtune.serve.proxy as P

    real = P.read_engine_metrics

    def reading(text):
        if "boom" in text:
            raise ValueError("unreadable")
        return real(text)

    monkeypatch.setattr(P, "read_engine_metrics", reading)
    bad = _with_metrics(_decode_engine(), "boom\n")
    good = _with_metrics(_prefill_engine(), "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n")
    with _Server(good) as g, _Server(bad) as b, caplog.at_level(logging.ERROR, logger="rigtune.serve.proxy"):
        with TestClient(D.create_pd_app([g.url], [b.url], poll_s=0.02)) as client:
            assert _until(lambda: client.get("/rigtune/cluster").json()["prefill"][0]["engine"] is not None)
            time.sleep(0.5)  # many polls of both
    failures = [r for r in caplog.records if "reading a disaggregated engine's /metrics" in r.getMessage()]
    assert len(failures) == 1 and b.url in failures[0].getMessage()
