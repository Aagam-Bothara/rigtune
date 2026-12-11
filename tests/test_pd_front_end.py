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
    with _Server(pre) as p, _Server(dec) as d, TestClient(D.create_pd_app(p.url, d.url)) as client:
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
    with _Server(pre) as p, _Server(dec) as d, TestClient(D.create_pd_app(p.url, d.url)) as client:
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
    with _Server(odd) as p, _Server(dec) as d, TestClient(D.create_pd_app([p.url, p.url], [d.url])) as client:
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
        app = D.create_pd_app(gone if dead == "prefill" else p.url, gone if dead == "decode" else d.url)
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
            _Server(D.create_pd_app([p.url], [d1.url, d2.url])) as front, \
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
        with TestClient(D.create_pd_app(prefills, decodes)) as client:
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
    with _Server(pre) as p, TestClient(D.create_pd_app(lambda: [p.url], lambda: [])) as client:
        r = client.post("/v1/completions", json={"prompt": "hi"})
        assert r.status_code == 502 and r.json()["error"]["message"] == "decode engine unavailable: no decode engine is running"
        assert client.get("/v1/models").status_code == 502
        assert client.get("/rigtune/cluster").json()["decode"] == []
    assert pre.state.seen == []  # nothing prefilled for a reply no engine could give


def test_no_prefill_is_spent_while_no_decode_engine_can_be_reached():
    pre = _prefill_engine()
    with _Server(pre) as p, TestClient(D.create_pd_app([p.url], ["http://127.0.0.1:9"])) as client:
        first = client.post("/v1/completions", json={"prompt": "hi"})
        second = client.post("/v1/completions", json={"prompt": "hi"})
    assert first.status_code == second.status_code == 502
    assert second.json()["error"]["message"] == "decode engine unavailable: no decode engine can be reached"
    assert len(pre.state.seen) == 1  # the first found the decode engine gone; the second was not prefilled
