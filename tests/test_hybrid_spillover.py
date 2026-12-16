"""Tests for SLO-triggered hybrid spillover (`rigtune.serve.hybrid` and `rigtune.serve.proxy`)."""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from typing import Any, Dict, List

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from rigtune.drift import TrafficWatch
from rigtune.serve.hybrid import (
    HybridTracker,
    SpilloverTarget,
    extract_usage_tokens,
    parse_spillover,
    rewrite_model_in_body,
    scrub_secret,
)
from rigtune.serve.proxy import create_app


# ---------------------------------------------------------------------------
# Helpers: lightweight fake local & cloud OpenAI-compatible servers
# ---------------------------------------------------------------------------


class _Server:
    def __init__(self, app: FastAPI):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "_Server":
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started and time.time() < deadline:
            time.sleep(0.02)
        assert self.server.started
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _make_fake_backend(
    tag: str,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    prefix: str = "",
) -> FastAPI:
    app = FastAPI()
    app.state.requests: List[Dict[str, Any]] = []
    app.state.headers: List[Dict[str, str]] = []
    app.state.queries: List[str] = []
    app.state.entered = threading.Event()
    app.state.release = threading.Event()
    app.state.release.set()

    @app.get(f"{prefix}/v1/models")
    async def models() -> Dict[str, Any]:
        return {"object": "list", "data": [{"id": f"{tag}-model", "object": "model"}]}

    @app.post(f"{prefix}/v1/chat/completions")
    async def chat_completions(req: Request):
        body = await req.json()
        app.state.requests.append(body)
        app.state.headers.append({k.lower(): v for k, v in req.headers.items()})
        app.state.queries.append(str(req.url.query))
        app.state.entered.set()

        if body.get("stream"):
            async def gen():
                # Emit first chunk after gate opens so streaming holds the local slot while open.
                while not app.state.release.is_set():
                    await asyncio.sleep(0.01)
                yield f"data: {json.dumps({'choices': [{'delta': {'content': f'{tag}:hello '}}]})}\n\n"
                yield f"data: {json.dumps({'choices': [{'delta': {'content': 'world'}}]})}\n\n"
                if (body.get("stream_options") or {}).get("include_usage"):
                    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
                    yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        while not app.state.release.is_set():
            await asyncio.sleep(0.01)
        return JSONResponse(
            {
                "id": f"chatcmpl-{tag}",
                "model": body.get("model", f"{tag}-model"),
                "choices": [{"message": {"role": "assistant", "content": f"reply-from-{tag}"}}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            }
        )

    return app


# ---------------------------------------------------------------------------
# Unit tests: parse_spillover, SpilloverTarget, helpers
# ---------------------------------------------------------------------------


def test_parse_spillover_url_and_model_variants():
    t1 = parse_spillover("https://api.openai.com/")
    assert t1.base_url == "https://api.openai.com"
    assert t1.model_name is None
    assert t1.safe_url == "https://api.openai.com"

    t2 = parse_spillover("https://api.openai.com@gpt-4o-mini")
    assert t2.base_url == "https://api.openai.com"
    assert t2.model_name == "gpt-4o-mini"

    t3 = parse_spillover("https://api.openai.com/v1@gpt-4.1-mini")
    assert t3.base_url == "https://api.openai.com/v1"
    assert t3.model_name == "gpt-4.1-mini"
    assert t3.endpoint_path("chat/completions") == "/v1/chat/completions"

    # HuggingFace-style model ID with slashes.
    t4 = parse_spillover("https://api.together.xyz@meta-llama/Llama-3.1-8B-Instruct-Turbo")
    assert t4.base_url == "https://api.together.xyz"
    assert t4.model_name == "meta-llama/Llama-3.1-8B-Instruct-Turbo"
    assert t4.endpoint_path("chat/completions") == "/v1/chat/completions"

    t5 = parse_spillover("https://openrouter.ai/api/v1@Qwen/Qwen2.5-72B-Instruct")
    assert t5.base_url == "https://openrouter.ai/api/v1"
    assert t5.model_name == "Qwen/Qwen2.5-72B-Instruct"
    assert t5.endpoint_path("chat/completions") == "/api/v1/chat/completions"

    t6 = parse_spillover("http://127.0.0.1:9001@cloud-model")
    assert t6.base_url == "http://127.0.0.1:9001"
    assert t6.model_name == "cloud-model"

    t7 = parse_spillover("http://[::1]:8080@cloud-model")
    assert t7.base_url == "http://[::1]:8080"
    assert t7.model_name == "cloud-model"
    assert t7.safe_url == "http://[::1]:8080"


def test_parse_spillover_does_not_misread_userinfo_and_redacts_secrets():
    t1 = parse_spillover("http://user@host")
    assert t1.base_url == "http://user@host"
    assert t1.model_name is None
    assert t1.safe_url == "http://host"

    t2 = parse_spillover(
        "https://api.example.com:8443/v1?api_key=query-secret",
        key_env="CLOUD_KEY",
        price="0.50,1.50",
        environ={"CLOUD_KEY": "sk-top-secret-999"},
    )
    assert t2.model_name is None
    assert t2.api_key == "sk-top-secret-999"
    assert t2.input_price_per_1m == pytest.approx(0.50)
    assert t2.output_price_per_1m == pytest.approx(1.50)
    assert t2.safe_url == "https://api.example.com:8443/v1"

    # A password in the URL is the other way to give credentials (never with a key variable too).
    t2b = parse_spillover("https://alice:super-secret-pass@api.example.com:8443/v1")
    assert t2b.safe_url == "https://api.example.com:8443/v1"

    # Secrets must never appear in safe_url, repr, str, or tracker snapshots.
    for target in (t2, t2b):
        for text in (target.safe_url, repr(target), str(target), json.dumps(HybridTracker(2).snapshot(target))):
            assert "sk-top-secret-999" not in text
            assert "super-secret-pass" not in text
            assert "query-secret" not in text

    # Userinfo AND @MODEL together.
    t3 = parse_spillover("http://user:pass@api.example.com:8080/v1@gpt-4o")
    assert t3.safe_url == "http://api.example.com:8080/v1"
    assert t3.model_name == "gpt-4o"

    t4 = parse_spillover("http://user@host:8080@my-model")
    assert t4.safe_url == "http://host:8080"
    assert t4.model_name == "my-model"


@pytest.mark.parametrize(
    "raw,key_env,price,env",
    [
        ("", None, None, {}),
        ("ftp://api.example.com", None, None, {}),
        ("api.example.com", None, None, {}),
        ("https://", None, None, {}),
        ("https://api.openai.com@", None, None, {}),
        ("https://api.openai.com/v1@", None, None, {}),
        ("https://api.openai.com", "MISSING_KEY", None, {}),
        ("https://api.openai.com", "EMPTY_KEY", None, {"EMPTY_KEY": "   "}),
        ("https://api.openai.com", "", None, {}),
        ("https://api.openai.com", None, "0.50", {}),
        ("https://api.openai.com", None, "0.50,1.50,2.00", {}),
        ("https://api.openai.com", None, "-0.5,1.5", {}),
        ("https://api.openai.com", None, "nan,1.5", {}),
        ("https://api.openai.com", None, "0.5,inf", {}),
        ("https://api.openai.com", None, "abc,1.5", {}),
    ],
)
def test_parse_spillover_validation_errors(raw, key_env, price, env):
    with pytest.raises(ValueError):
        parse_spillover(raw, key_env=key_env, price=price, environ=env)


def test_rewrite_model_extract_usage_and_scrub_secret():
    body = json.dumps({"model": "local-llama", "messages": [{"role": "user", "content": "hi"}]}).encode()
    rewritten = json.loads(rewrite_model_in_body(body, "gpt-4o-mini"))
    assert rewritten["model"] == "gpt-4o-mini"
    assert rewritten["messages"][0]["content"] == "hi"
    assert rewrite_model_in_body(body, None) == body
    assert rewrite_model_in_body(b"not-json", "gpt-4o") == b"not-json"

    usage_json = json.dumps({"usage": {"prompt_tokens": 120, "completion_tokens": 45}}).encode()
    assert extract_usage_tokens(usage_json, "application/json") == (120, 45)
    assert extract_usage_tokens(b"plain text", "text/plain") == (0, 0)

    target = SpilloverTarget(base_url="https://u:pw123@api.example.com/v1?tok=q999")
    cleaned = scrub_secret("failed https://u:pw123@api.example.com/v1?tok=q999", target)
    assert "pw123" not in cleaned
    assert "q999" not in cleaned
    assert "https://api.example.com/v1" in cleaned
    keyed = SpilloverTarget(base_url="https://api.example.com/v1?tok=q999", api_key="sk-abc-secret")
    cleaned = scrub_secret("failed https://api.example.com/v1?tok=q999 with sk-abc-secret", keyed)
    assert "sk-abc-secret" not in cleaned and "q999" not in cleaned


# ---------------------------------------------------------------------------
# Unit tests: HybridTracker accounting & blended cost math
# ---------------------------------------------------------------------------


def test_hybrid_tracker_slots_and_blended_cost():
    now = [1000.0]
    tracker = HybridTracker(max_local_in_flight=2, gpu_hourly_usd=3.60, clock=lambda: now[0])
    target = parse_spillover(
        "https://api.example.com@cloud-model",
        key_env="K",
        price="1.00,2.00",
        environ={"K": "sk-secret-key"},
    )

    assert tracker.try_acquire_local() is True
    assert tracker.try_acquire_local() is True
    assert tracker.try_acquire_local() is False
    assert tracker.local_in_flight == 2

    tracker.release_local()
    assert tracker.local_in_flight == 1
    assert tracker.try_acquire_local() is True
    tracker.release_local()
    tracker.release_local()
    assert tracker.local_in_flight == 0

    # Advance 1 hour -> $3.60 local GPU cost.
    now[0] += 3600.0
    tracker.record("local", ok=True, input_tokens=500_000, output_tokens=1_000_000)
    tracker.record("spillover", ok=True, input_tokens=1_000_000, output_tokens=500_000)
    tracker.record("spillover", ok=False, input_tokens=0, output_tokens=0)

    snap = tracker.snapshot(target)
    assert snap["enabled"] is True
    assert snap["target_url"] == "https://api.example.com"
    assert snap["target_model"] == "cloud-model"
    assert snap["local_requests"] == 1
    assert snap["spilled_requests"] == 2
    assert snap["spill_rate_pct"] == pytest.approx(66.67)
    assert snap["local_errors"] == 0
    assert snap["spilled_errors"] == 1
    assert snap["tokens"] == {
        "local_input": 500_000,
        "local_output": 1_000_000,
        "spilled_input": 1_000_000,
        "spilled_output": 500_000,
    }
    # Spilled API cost: (1M * $1.00) + (0.5M * $2.00) = $2.00. Total: $3.60 + $2.00 = $5.60.
    # Total output tokens: 1.5M -> blended = $5.60 / 1.5 = $3.733333... per 1M output tokens.
    assert snap["cost_usd"]["local_gpu_usd"] == pytest.approx(3.60)
    assert snap["cost_usd"]["spilled_api_usd"] == pytest.approx(2.00)
    assert snap["cost_usd"]["total_usd"] == pytest.approx(5.60)
    assert snap["cost_usd"]["blended_per_1m_output_tokens"] == pytest.approx(5.60 / 1.5)
    assert "sk-secret-key" not in json.dumps(snap)


# ---------------------------------------------------------------------------
# End-to-end async HTTP tests
# ---------------------------------------------------------------------------


async def test_single_request_routes_to_local_and_disabled_mode_unchanged():
    local_app = _make_fake_backend("local", prompt_tokens=40, completion_tokens=20)
    cloud_app = _make_fake_backend("cloud", prompt_tokens=40, completion_tokens=20)
    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        # 1) Disabled mode (spillover=None): zero behavior change, /rigtune/hybrid -> {"enabled": False}.
        plain_app = create_app(local_srv.url)
        async with plain_app.router.lifespan_context(plain_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(plain_app), base_url="http://proxy") as c:
                h = await c.get("/rigtune/hybrid")
                assert h.status_code == 200 and h.json() == {"enabled": False}
                r = await c.post("/v1/chat/completions", json={"model": "local-7b", "messages": []})
                assert r.status_code == 200
                assert "x-rigtune-route" not in r.headers
                assert r.json()["id"] == "chatcmpl-local"

        # 2) Hybrid mode: single request stays local and never touches cloud.
        target = parse_spillover(
            f"{cloud_srv.url}@cloud-70b",
            key_env="SPILL_KEY",
            price="0.50,1.50",
            environ={"SPILL_KEY": "sk-never-leak-me"},
        )
        hybrid_app = create_app(
            local_srv.url,
            spillover=target,
            max_local_in_flight=1,
            gpu_hourly_usd=2.0,
        )
        async with hybrid_app.router.lifespan_context(hybrid_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(hybrid_app), base_url="http://proxy") as c:
                r = await c.post("/v1/chat/completions", json={"model": "local-7b", "messages": []})
                assert r.status_code == 200
                assert r.headers["x-rigtune-route"] == "local"
                assert r.json()["id"] == "chatcmpl-local"
                assert len(cloud_app.state.requests) == 0

                # Non-POST requests bypass spillover slots and route locally without X-Rigtune-Route.
                models = await c.get("/v1/models")
                assert models.status_code == 200
                assert models.json()["data"][0]["id"] == "local-model"
                assert "x-rigtune-route" not in models.headers

                snap = (await c.get("/rigtune/hybrid")).json()
                assert snap["enabled"] is True
                assert snap["local_requests"] == 1
                assert snap["spilled_requests"] == 0
                assert snap["local_in_flight"] == 0
                assert snap["tokens"]["local_input"] == 40
                assert snap["tokens"]["local_output"] == 20


async def test_concurrent_burst_spills_overflow_rewrites_model_auth_and_streams_sse():
    local_app = _make_fake_backend("local", prompt_tokens=100, completion_tokens=50)
    cloud_app = _make_fake_backend("cloud", prompt_tokens=200, completion_tokens=80)
    secret_key = "sk-cloud-secret-token-xyz"

    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        target = parse_spillover(
            f"{cloud_srv.url}@cloud-model-v2",
            key_env="CLOUD_API_KEY",
            price="1.00,3.00",
            environ={"CLOUD_API_KEY": secret_key},
        )
        watch = TrafficWatch({"name": "chat", "ttft_ceiling_ms": 500.0})
        proxy_app = create_app(
            local_srv.url,
            watch=watch,
            spillover=target,
            max_local_in_flight=1,
            gpu_hourly_usd=1.80,
        )

        # Hold the first local request open while sending a second streaming burst request.
        local_app.state.entered.clear()
        local_app.state.release.clear()

        async with proxy_app.router.lifespan_context(proxy_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy_app), base_url="http://proxy") as c:

                async def run_stream(payload: Dict[str, Any], extra_headers: Dict[str, str] | None = None):
                    chunks: List[str] = []
                    async with c.stream(
                        "POST",
                        "/v1/chat/completions",
                        json=payload,
                        headers=extra_headers or {},
                    ) as resp:
                        route = resp.headers.get("x-rigtune-route")
                        ctype = resp.headers.get("content-type", "")
                        async for line in resp.aiter_lines():
                            if line:
                                chunks.append(line)
                    return resp.status_code, route, ctype, chunks

                # Start request #1 (streaming) -> takes the single local slot and blocks on local_app.state.release.
                task1 = asyncio.create_task(
                    run_stream({"model": "local-8b", "messages": [{"role": "user", "content": "one"}], "stream": True})
                )
                deadline = time.time() + 5
                while not local_app.state.entered.is_set() and time.time() < deadline:
                    await asyncio.sleep(0.01)
                assert local_app.state.entered.is_set()

                # Verify mid-flight snapshot shows 1 local slot occupied.
                mid_snap = (await c.get("/rigtune/hybrid")).json()
                assert mid_snap["local_in_flight"] == 1

                # Request #2 arrives while local slot is full -> MUST spill to cloud API!
                # Also send a client Authorization header to ensure it is replaced (not leaked).
                status2, route2, ctype2, lines2 = await run_stream(
                    {"model": "local-8b", "messages": [{"role": "user", "content": "two"}], "stream": True},
                    extra_headers={"Authorization": "Bearer client-local-token"},
                )
                assert status2 == 200
                assert route2 == "spillover"
                assert "text/event-stream" in ctype2
                assert any("cloud:hello " in ln for ln in lines2)
                assert lines2[-1] == "data: [DONE]"

                # Cloud upstream received rewritten model name, cloud Bearer key, and include_usage.
                assert len(cloud_app.state.requests) == 1
                assert cloud_app.state.requests[0]["model"] == "cloud-model-v2"
                assert cloud_app.state.requests[0]["stream_options"]["include_usage"] is True
                assert cloud_app.state.headers[0]["authorization"] == f"Bearer {secret_key}"

                # Release local request #1 and await its completion.
                local_app.state.release.set()
                status1, route1, ctype1, lines1 = await task1
                assert status1 == 200
                assert route1 == "local"
                assert "text/event-stream" in ctype1
                assert any("local:hello " in ln for ln in lines1)
                assert lines1[-1] == "data: [DONE]"
                assert local_app.state.requests[0]["model"] == "local-8b"

                # Slot is now released -> request #3 routes back to local!
                r3 = await c.post(
                    "/v1/chat/completions",
                    json={"model": "local-8b", "messages": [{"role": "user", "content": "three"}]},
                )
                assert r3.status_code == 200
                assert r3.headers["x-rigtune-route"] == "local"

                # Check final /rigtune/hybrid snapshot.
                hybrid_resp = await c.get("/rigtune/hybrid")
                assert hybrid_resp.status_code == 200
                assert secret_key not in hybrid_resp.text
                snap = hybrid_resp.json()
                assert snap["enabled"] is True
                assert snap["target_url"] == cloud_srv.url
                assert snap["target_model"] == "cloud-model-v2"
                assert snap["max_local_in_flight"] == 1
                assert snap["local_in_flight"] == 0
                assert snap["local_requests"] == 2
                assert snap["spilled_requests"] == 1
                assert snap["spill_rate_pct"] == pytest.approx(33.33)
                assert snap["local_errors"] == 0
                assert snap["spilled_errors"] == 0
                assert snap["tokens"] == {
                    "local_input": 200,      # 100 (stream) + 100 (non-stream)
                    "local_output": 100,     # 50 (stream) + 50 (non-stream)
                    "spilled_input": 200,
                    "spilled_output": 80,
                }
                # Spilled API cost: (200 * 1.00 + 80 * 3.00) / 1e6 = 0.00044 USD.
                expected_api_usd = (200 * 1.00 + 80 * 3.00) / 1_000_000.0
                assert snap["cost_usd"]["spilled_api_usd"] == pytest.approx(expected_api_usd)
                assert snap["cost_usd"]["local_gpu_usd"] >= 0.0
                assert snap["cost_usd"]["total_usd"] == pytest.approx(
                    snap["cost_usd"]["local_gpu_usd"] + expected_api_usd
                )
                assert snap["cost_usd"]["blended_per_1m_output_tokens"] == pytest.approx(
                    snap["cost_usd"]["total_usd"] * 1_000_000.0 / 180.0
                )


async def test_a_spillover_the_remote_cannot_take_is_served_locally():
    local_app = _make_fake_backend("local")
    with _Server(local_app) as local_srv:
        # Unreachable spillover port, with credentials and a query in its URL.
        target = parse_spillover("http://user:pw-hidden@127.0.0.1:9/v1?secret=q-hidden@cloud-m")
        proxy_app = create_app(local_srv.url, spillover=target, max_local_in_flight=1)
        async with proxy_app.router.lifespan_context(proxy_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy_app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                refused = asyncio.create_task(c.post("/v1/chat/completions", json={"model": "local", "messages": []}))
                await asyncio.sleep(0.3)
                # Path traversal check still returns 400 (%2e%2e bypasses httpx client-side normalization).
                assert (await c.post("/v1/%2e%2e/health", json={})).status_code == 400
                local_app.state.release.set()
                ok_resp, served = await held, await refused
                snap = (await c.get("/rigtune/hybrid")).json()
    assert ok_resp.status_code == 200 and ok_resp.headers["x-rigtune-route"] == "local"
    # The remote could not be reached: the request waited for the local engine instead of failing.
    assert served.status_code == 200 and served.headers["x-rigtune-route"] == "local"
    assert served.json()["id"] == "chatcmpl-local"
    assert snap["spilled_requests"] == 0 and snap["spillover_refusals"] == 1  # never counted as spilled too
    assert snap["local_requests"] == 2 and snap["served_locally_instead_of_spilling"] == 1
    assert snap["spill_rate_pct"] == 0.0 and snap["local_in_flight"] == 0


# ---------------------------------------------------------------------------
# Local-only requests, the headers a spilled request carries, and the CLI's refusals
# ---------------------------------------------------------------------------


async def _hold_local(c: httpx.AsyncClient, local_app: FastAPI) -> "asyncio.Task[httpx.Response]":
    """Send one request the local engine holds (its release gate closed) and wait until it is there."""
    local_app.state.release.clear()
    local_app.state.entered.clear()
    held = asyncio.create_task(c.post("/v1/chat/completions", json={"model": "local-7b", "messages": []}))
    deadline = time.monotonic() + 30  # generous: on a loaded machine the request can take seconds to arrive
    while not local_app.state.entered.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert local_app.state.entered.is_set(), "the held request never reached the local engine"
    return held


async def test_a_local_only_request_never_spills_and_counts_in_the_local_load():
    local_app = _make_fake_backend("local")
    cloud_app = _make_fake_backend("cloud")
    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        app = create_app(local_srv.url, spillover=parse_spillover(f"{cloud_srv.url}@cloud-70b"), max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                pinned = asyncio.create_task(c.post("/v1/chat/completions", json={"model": "local-7b", "messages": []},
                                                    headers={"X-Rigtune-Policy": "Local-Only"}))
                await asyncio.sleep(0.3)
                assert (await c.get("/rigtune/hybrid")).json()["local_in_flight"] == 2  # over the limit, and seen
                spilled = await c.post("/v1/chat/completions", json={"model": "local-7b", "messages": []})
                assert spilled.headers["x-rigtune-route"] == "spillover"
                local_app.state.release.set()
                assert (await held).headers["x-rigtune-route"] == "local"
                assert (await pinned).headers["x-rigtune-route"] == "local"
                snap = (await c.get("/rigtune/hybrid")).json()
    assert len(cloud_app.state.requests) == 1  # only the request that was not pinned
    assert snap["local_only_requests"] == 1 and snap["local_in_flight"] == 0
    # The header is rigtune's own: neither engine sees it.
    assert all("x-rigtune-policy" not in h for h in local_app.state.headers + cloud_app.state.headers)


async def test_a_spilled_request_carries_only_its_content_headers_and_the_remote_key():
    local_app = _make_fake_backend("local")
    cloud_app = _make_fake_backend("cloud")
    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        target = parse_spillover(f"{cloud_srv.url}@cloud-70b", key_env="K", environ={"K": "sk-remote"})
        app = create_app(local_srv.url, spillover=target, max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                r = await c.post("/v1/chat/completions", json={"model": "local-7b", "messages": []},
                                 headers={"Authorization": "Bearer client-secret", "Cookie": "session=abc",
                                          "X-Api-Key": "client-key", "X-Custom": "mine", "Accept": "application/json"})
                local_app.state.release.set()
                await held
    assert r.headers["x-rigtune-route"] == "spillover"
    sent = cloud_app.state.headers[-1]
    assert sent["authorization"] == "Bearer sk-remote"
    assert sent["accept"] == "application/json" and sent["content-type"].startswith("application/json")
    for leaked in ("cookie", "x-api-key", "x-custom"):
        assert leaked not in sent, leaked
    assert "client-secret" not in json.dumps(sent)
    assert cloud_app.state.requests[-1]["model"] == "cloud-70b"


async def test_spilled_requests_are_edited_for_the_remote_and_local_ones_are_not():
    local_app = _make_fake_backend("local")
    cloud_app = _make_fake_backend("cloud")
    body = {"model": "local-7b", "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "top_p": 0.9,
            "chat_template_kwargs": {"enable_thinking": False}}
    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        target = parse_spillover(f"{cloud_srv.url}@cloud-70b", omit="temperature, top_p",
                                 set_fields=['thinking={"type": "disabled"}', "max_tokens=64"])
        app = create_app(local_srv.url, spillover=target, max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                spilled = await c.post("/v1/chat/completions", json=body)
                local_app.state.release.set()
                await held
                local = await c.post("/v1/chat/completions", json=body)
                snap = (await c.get("/rigtune/hybrid")).json()
    assert spilled.headers["x-rigtune-route"] == "spillover" and local.headers["x-rigtune-route"] == "local"
    sent = cloud_app.state.requests[-1]
    assert sent == {"model": "cloud-70b", "messages": [{"role": "user", "content": "hi"}],
                    "chat_template_kwargs": {"enable_thinking": False}, "thinking": {"type": "disabled"},
                    "max_tokens": 64}
    got = local_app.state.requests[-1]
    assert got["temperature"] == 0 and got["top_p"] == 0.9 and "thinking" not in got and got["model"] == "local-7b"
    assert snap["spilled_fields_left_out"] == ["temperature", "top_p"]
    assert snap["spilled_fields_set"] == ["thinking", "max_tokens"]


def test_which_spilled_request_edits_are_refused():
    from rigtune.serve.hybrid import spill_body

    for omit, sets, says in (
        ("model", None, "URL@MODEL"),
        ("stream", None, "depend on it"),
        (None, ["messages=[]"], "depend on it"),
        ("temp-erature", None, "not a request field name"),
        (None, ["thinking={not json"], "not JSON"),
        (None, ["thinking"], "FIELD=JSON"),
        ("temperature", ["temperature=1"], "both left out and set"),
        ("top_p,top_p", None, "edited once"),
        (" , ", None, "at least one field"),
        (None, ["temperature=NaN"], "not JSON"),  # a remote cannot parse it
        (None, ["top_p=Infinity"], "not JSON"),
    ):
        with pytest.raises(ValueError, match=says):
            parse_spillover("https://api.example.com/v1@m", omit=omit, set_fields=sets)
    with pytest.raises(ValueError) as err:  # a malformed item's value is never repeated back
        parse_spillover("https://api.example.com/v1@m", set_fields=['metadata:{"user_id": "SECRET"}'])
    assert "SECRET" not in str(err.value) and "FIELD=JSON" in str(err.value)
    target = parse_spillover("https://api.example.com/v1@m", omit="temperature")
    assert spill_body(b"not json", target) == b"not json" and spill_body(b"[1, 2]", target) == b"[1, 2]"
    assert json.loads(spill_body(b'{"model": "x", "temperature": 0}', target)) == {"model": "m"}
    assert "omit_fields=('temperature',)" in repr(target)


def test_spillover_needs_its_local_limit():
    target = parse_spillover("https://api.example.com/v1@m")
    with pytest.raises(ValueError):
        create_app("http://127.0.0.1:1", spillover=target)
    with pytest.raises(ValueError):
        create_app("http://127.0.0.1:1", max_local_in_flight=4)


def test_the_cli_refuses_spillover_options_it_cannot_honour():
    from typer.testing import CliRunner

    from rigtune import cli

    runner = CliRunner()
    r = runner.invoke(cli.app, ["serve", "org/m", "--spillover-price", "0.5,1.5"])
    assert r.exit_code == 2 and "--spillover-endpoint" in r.output
    for edit in (["--spillover-omit", "temperature"], ["--spillover-set", "thinking={}"], ["--spillover-omit", ""]):
        r = runner.invoke(cli.app, ["serve", "org/m", *edit], env={"COLUMNS": "250"})
        assert r.exit_code == 2 and "need --spillover-endpoint" in r.output, edit
    r = runner.invoke(cli.app, ["serve", "org/m", "--spillover-endpoint", "https://api.example.com/v1@m",
                                "--spillover-omit", "model"], env={"COLUMNS": "250"})
    assert r.exit_code == 2 and "URL@MODEL" in r.output and "--spillover-omit/--spillover-set" in r.output
    r = runner.invoke(cli.app, ["serve", "org/m", "--spillover-endpoint", "https://api.example.com/v1@m",
                                "--max-in-flight", "4"])
    assert r.exit_code == 2 and "spillover-max-local" in r.output
    r = runner.invoke(cli.app, ["serve", "org/m", "--spillover-endpoint", "ftp://nope"])
    assert r.exit_code == 2


def _serve_with(monkeypatch, profile, args):
    """Run `rigtune serve m ARGS` up to uvicorn.run with `profile` and fake engines; return (result, app or None)."""
    import uvicorn
    from typer.testing import CliRunner

    import rigtune.backends
    import rigtune.layout
    import rigtune.pipeline as pipeline
    import rigtune.serve
    from rigtune import cli

    class FakeSupervisor:
        def __init__(self, *a, **kw):
            self.urls = ["http://127.0.0.1:9", "http://127.0.0.1:10"]
            self.base_url = self.urls[0]
            self.groups, self.gpus = [[0], [1]], [0, 1]  # as ReplicaSupervisor reports them

        def start(self):
            pass

        def stop(self):
            pass

        def status(self):
            return {"alive": True, "ready": True}

    captured = {}
    monkeypatch.delenv("RIGTUNE_API_KEY", raising=False)
    monkeypatch.setattr(pipeline, "resolve_profile", lambda *a, **kw: profile)
    monkeypatch.setattr(rigtune.backends, "get_backend",
                        lambda *a, **kw: type("B", (), {"materialize": lambda self, *x: None})())
    monkeypatch.setattr(rigtune.serve, "Supervisor", FakeSupervisor)
    monkeypatch.setattr(rigtune.layout, "ReplicaSupervisor", FakeSupervisor)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: captured.setdefault("app", app))
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    r = CliRunner().invoke(cli.app, ["serve", "m", *args], env={"COLUMNS": "250"})
    return r, captured.get("app")


@pytest.mark.parametrize("replicas,tp,extra,expected", [
    (2, 1, [], 6), (2, 1, ["--spillover-max-local", "3"], 3), (2, 1, ["--layout", "replicas"], 6), (1, 1, [], 6),
    (1, 2, [], 6),
])
def test_serve_spills_past_the_limit_over_all_replicas(monkeypatch, hw_a100, spec, prepared_vllm,
                                                       replicas, tp, extra, expected):
    """A replicas profile is served with the hybrid front end: the local limit is the profile's measured level (the
    replicas layout's own measurement) or the one given, counted over all the replicas; the GPU price is one GPU's,
    and the report prices every GPU the profile runs on."""
    from fastapi.testclient import TestClient

    from tests.test_cache_and_pipeline import _profile

    profile = _profile(hw_a100, spec, prepared_vllm)
    profile.replicas = replicas
    profile.config = profile.config.model_copy(update={"batch": 64, "tp": tp})
    profile.served_concurrency = 6
    r, app = _serve_with(monkeypatch, profile, ["--spillover-endpoint", "https://api.example.com/v1@m",
                                                "--gpu-hourly-usd", "2.5", "--optimise", "cost_per_mtok", *extra])
    assert r.exit_code == 0, r.output
    assert f"up to {expected} requests in flight locally" in r.output
    assert (f"over {replicas} replicas" in r.output) == (replicas > 1)
    with TestClient(app) as client:
        snap = client.get("/rigtune/hybrid").json()
        assert snap["enabled"] and snap["max_local_in_flight"] == expected
        assert snap["cost_usd"]["local_gpus_hourly_usd"] == 2.5 * replicas * tp
        assert (client.get("/rigtune/cluster").status_code == 200) == (replicas > 1)


@pytest.mark.parametrize("replicas,args,routing,said", [
    (2, [], "balanced", False), (2, ["--routing", "Sticky"], "sticky", False), (1, ["--routing", "sticky"], None, True),
    (1, [], None, False)])
def test_serve_routes_between_replicas_as_asked(monkeypatch, hw_a100, spec, prepared_vllm, replicas, args, routing,
                                                said):
    from fastapi.testclient import TestClient

    from tests.test_cache_and_pipeline import _profile

    profile = _profile(hw_a100, spec, prepared_vllm)
    profile.replicas = replicas
    r, app = _serve_with(monkeypatch, profile, args)
    assert r.exit_code == 0 and ("changes nothing here" in r.output) == said, r.output
    if routing:
        with TestClient(app) as client:
            assert client.get("/rigtune/cluster").json()["routing"] == routing
    r, app = _serve_with(monkeypatch, profile, ["--routing", "loose"])
    assert r.exit_code == 2 and app is None and "balanced, sticky" in r.output


def test_serve_takes_a_gpu_price_for_the_hybrid_report_alone(monkeypatch, hw_a100, spec, prepared_vllm):
    """With --spillover-endpoint, --gpu-hourly-usd prices the report without a cost goal; without it, a price that
    prices nothing is still refused."""
    from fastapi.testclient import TestClient

    from tests.test_cache_and_pipeline import _profile

    profile = _profile(hw_a100, spec, prepared_vllm)
    profile.replicas = 2
    r, app = _serve_with(monkeypatch, profile, ["--spillover-endpoint", "https://api.example.com/v1@m",
                                                "--gpu-hourly-usd", "2.0"])
    assert r.exit_code == 0, r.output
    with TestClient(app) as client:
        assert client.get("/rigtune/hybrid").json()["cost_usd"]["local_gpus_hourly_usd"] == 4.0
    r, app = _serve_with(monkeypatch, profile, ["--gpu-hourly-usd", "2.0"])
    assert r.exit_code == 2 and "price cost_per_mtok" in r.output and app is None
    for bad in ("-2", "0", "nan", "inf"):  # refused before anything starts, not by the report after it
        r, app = _serve_with(monkeypatch, profile, ["--spillover-endpoint", "https://api.example.com/v1@m",
                                                    "--gpu-hourly-usd", bad])
        assert r.exit_code == 2 and "price above 0" in r.output and app is None, bad
    for named in (["--optimise", "COST_PER_MTOK"], ["--limit", "Cost_per_mtok<=5"]):  # the metric in any case
        r, app = _serve_with(monkeypatch, profile, ["--spillover-endpoint", "https://api.example.com/v1@m",
                                                    "--gpu-hourly-usd", "2.0", *named])
        assert r.exit_code == 0, (named, r.output)


@pytest.mark.parametrize("decodes,over", [([1], ""), ([1, 2, 3], " over 3 decode engines")])
def test_serve_spills_from_disaggregated_engines(monkeypatch, hw_a100, spec, prepared_vllm, decodes, over):
    """A disaggregated profile is served with the hybrid front end: the local limit is its measured level, capped by
    what its decode engines batch, and the report prices every GPU of both pools."""
    from fastapi.testclient import TestClient

    import rigtune.disagg
    from rigtune.models import DisaggSpec
    from tests.test_cache_and_pipeline import _profile

    class FakePD:
        def __init__(self, *a, **kw):
            self.prefill_urls = ["http://127.0.0.1:9"]
            self.decode_urls = [f"http://127.0.0.1:{10 + i}" for i in range(len(decodes))]

        def start(self):
            pass

        def stop(self):
            pass

        def status(self):
            return {"alive": True, "ready": True}

    monkeypatch.setattr(rigtune.disagg, "DisaggSupervisor", FakePD)
    profile = _profile(hw_a100, spec, prepared_vllm)
    profile.disagg = DisaggSpec(prefill=profile.config, decode=profile.config.model_copy(update={"batch": 4}),
                                prefill_gpus=[0], decode_gpus=decodes)
    profile.served_concurrency = 6
    r, app = _serve_with(monkeypatch, profile, ["--spillover-endpoint", "https://api.example.com/v1@m",
                                                "--gpu-hourly-usd", "2.5"])
    assert r.exit_code == 0, r.output
    expected = min(6, 4 * len(decodes))
    assert f"up to {expected} requests in flight locally{over}, the rest to" in r.output
    with TestClient(app) as client:
        snap = client.get("/rigtune/hybrid").json()
        assert snap["enabled"] and snap["max_local_in_flight"] == expected
        assert snap["cost_usd"]["local_gpus_hourly_usd"] == 2.5 * (1 + len(decodes))
        cluster = client.get("/rigtune/cluster").json()  # the fake engines' URLs answer nothing: the limit now is
        assert len(cluster["decode"]) == len(decodes) and "max_local_in_flight_now" in cluster  # the poll's to say


async def test_a_spillover_url_with_a_path_and_query_is_used_as_given():
    local_app = _make_fake_backend("local")
    cloud_app = _make_fake_backend("cloud", prefix="/api")
    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        target = parse_spillover(f"{cloud_srv.url}/api/v1?api-version=2024-10@cloud-70b")
        app = create_app(local_srv.url, spillover=target, max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                r = await c.post("/v1/chat/completions?key=client-secret", json={"model": "local-7b", "messages": []})
                local_app.state.release.set()
                await held
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "spillover"
    assert r.json()["id"] == "chatcmpl-cloud"  # reached /api/v1/chat/completions, not /api/v1/api/v1/...
    assert cloud_app.state.queries == ["api-version=2024-10"]  # the URL's own query, never the client's


def test_the_remote_credentials_come_one_way_and_the_client_is_built_on_the_origin():
    with pytest.raises(ValueError, match="one way"):
        parse_spillover("https://user:pw@gw.example.com/v1@m", key_env="K", environ={"K": "sk-x"})
    t = parse_spillover("https://user:pw@gw.example.com/v1?a=1@m")
    assert t.origin == "https://user:pw@gw.example.com" and t.query_params == [("a", "1")]
    assert t.endpoint_path("chat/completions") == "/v1/chat/completions"
    assert parse_spillover("https://openrouter.ai/api/v1@m").endpoint_path("chat/completions") == \
        "/api/v1/chat/completions"


async def test_a_remote_refusal_is_logged_without_the_key_or_the_url_query(monkeypatch, caplog):
    local_app = _make_fake_backend("local")
    with _Server(local_app) as local_srv:
        target = parse_spillover("http://127.0.0.1:9/v1?token=qsecret@m", key_env="K", environ={"K": "sk-secret-xyz"})
        real_send = httpx.AsyncClient.send

        async def send(self, request, **kw):
            if request.url.port == 9:
                raise httpx.ConnectError(f"cannot reach {request.url} with sk-secret-xyz", request=request)
            return await real_send(self, request, **kw)

        monkeypatch.setattr(httpx.AsyncClient, "send", send)
        app = create_app(local_srv.url, spillover=target, max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                with caplog.at_level("WARNING", logger="rigtune.serve.proxy"):
                    refused = asyncio.create_task(c.post("/v1/chat/completions", json={"model": "m", "messages": []}))
                    await asyncio.sleep(0.3)
                    local_app.state.release.set()
                    await held
                    r = await refused
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "local"
    logged = " ".join(rec.getMessage() for rec in caplog.records)
    assert "refused a request" in logged and "[REDACTED]" in logged
    assert "sk-secret-xyz" not in logged and "qsecret" not in logged


@pytest.mark.parametrize("status", [429, 503, 401, 400, 413, 422])
async def test_which_remote_refusals_are_served_locally(status):
    local_app = _make_fake_backend("local")
    cloud_app = FastAPI()

    @cloud_app.post("/v1/chat/completions")
    async def refuse(req: Request):
        return JSONResponse({"error": {"message": f"remote says {status}"}}, status_code=status)

    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        app = create_app(local_srv.url, spillover=parse_spillover(f"{cloud_srv.url}@m"), max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                second = asyncio.create_task(c.post("/v1/chat/completions", json={"model": "m", "messages": []}))
                await asyncio.sleep(0.3)
                local_app.state.release.set()
                await held
                r = await second
                snap = (await c.get("/rigtune/hybrid")).json()
    assert r.headers["x-rigtune-route"] == "local"
    assert r.status_code == 200 and snap["served_locally_instead_of_spilling"] == 1
    assert snap["spilled_requests"] == 0 and snap["local_in_flight"] == 0
    if status in (400, 413, 422):  # this request's matter: counted apart, nothing paused
        assert snap["spillover_rejected_requests"] == 1 and snap["spillover_refusals"] == 0
        assert snap["spillover_paused_for_s"] == 0.0 and not snap["spillover_paused_paths"]
    else:
        assert snap["spillover_refusals"] == 1 and snap["spillover_rejected_requests"] == 0


async def test_a_request_the_remote_will_not_take_is_served_locally_and_the_rest_still_spill(caplog):
    local_app = _make_fake_backend("local")
    cloud_app = FastAPI()
    cloud_app.state.calls = 0

    @cloud_app.post("/v1/chat/completions")
    async def picky(req: Request):
        cloud_app.state.calls += 1
        if "temperature" in await req.json():
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message":
                                 "temperature: only the default is supported for this model (key sk-remote)"}},
                                status_code=400)
        return JSONResponse({"id": "chatcmpl-cloud", "choices": [{"message": {"content": "hi"}}]})

    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        target = parse_spillover(f"{cloud_srv.url}@m", key_env="K", environ={"K": "sk-remote"})
        app = create_app(local_srv.url, spillover=target, max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                with caplog.at_level("WARNING", logger="rigtune.serve.proxy"):
                    rejected = []
                    for _ in range(2):
                        rejected.append(asyncio.create_task(c.post(
                            "/v1/chat/completions", json={"model": "m", "messages": [], "temperature": 0})))
                        await asyncio.sleep(0.3)
                    plain = await c.post("/v1/chat/completions", json={"model": "m", "messages": []})
                    snap = (await c.get("/rigtune/hybrid")).json()
                    local_app.state.release.set()
                    await held
                    replies = [await task for task in rejected]
    assert [r.headers["x-rigtune-route"] for r in replies] == ["local", "local"]
    assert all(r.status_code == 200 for r in replies)
    assert plain.headers["x-rigtune-route"] == "spillover"  # one client's rejected requests stop no one else
    assert cloud_app.state.calls == 3  # nothing paused: each was asked
    assert snap["spillover_rejected_requests"] == 2 and snap["spillover_refusals"] == 0
    assert not snap["spillover_paused_paths"] and snap["spillover_paused_for_s"] == 0.0
    warnings = [rec.getMessage() for rec in caplog.records if "would not take" in rec.getMessage()]
    assert len(warnings) == 1  # at most once a minute per path
    assert "HTTP 400: temperature: only the default is supported" in warnings[0]
    assert "sk-remote" not in warnings[0] and "[REDACTED]" in warnings[0]


async def test_a_refusal_whose_body_stalls_is_still_served_locally_soon():
    local_app = _make_fake_backend("local")
    cloud_app = FastAPI()

    @cloud_app.post("/v1/chat/completions")
    async def stalls(req: Request):
        async def gen():
            yield b'{"error": {"message": "overloa'
            await asyncio.sleep(30)  # the rest never comes in time; the client has no read timeout

        return StreamingResponse(gen(), status_code=503, media_type="application/json")

    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        app = create_app(local_srv.url, spillover=parse_spillover(f"{cloud_srv.url}@m"), max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                t0 = time.monotonic()
                second = asyncio.create_task(c.post("/v1/chat/completions", json={"model": "m", "messages": []}))
                await asyncio.sleep(0.3)
                local_app.state.release.set()
                await held
                r = await asyncio.wait_for(second, timeout=15)
                waited = time.monotonic() - t0
                snap = (await c.get("/rigtune/hybrid")).json()
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "local"
    assert waited < 10 and snap["spillover_refusals"] == 1 and snap["spillover_paused_for_s"] > 0


def test_an_error_reply_is_summed_up_in_one_short_line_without_secrets_or_the_request():
    from rigtune.serve.hybrid import error_hint

    key = "sk-live-" + "0123456789" * 30  # longer than the hint: scrubbed before it is shortened
    target = parse_spillover("https://gw.example.com/v1?sig=QSECRET@m", key_env="K", environ={"K": key})
    assert error_hint(b'{"error": {"message": "bad\\n  temperature"}}') == "bad temperature"
    assert error_hint(b'{"error": "plain string"}') == "plain string"
    assert error_hint(b'{"detail": "not found"}') == "not found"
    assert error_hint(b'{"error": {"type": "overloaded_error"}}') == "overloaded_error"
    assert error_hint(b"<html>Bad Gateway</html>") == "" and error_hint(b"") == ""  # not JSON: no hint
    assert error_hint(json.dumps({"message": "x" * 500}).encode()) == "x" * 157 + "..."
    said = error_hint(json.dumps({"error": {"message": f"bad key {key} for gw?sig=QSECRET"}}).encode(), target)
    assert "sk-live" not in said and "QSECRET" not in said and said.startswith("bad key [REDACTED]")
    # A server that echoes the request back: its prompt never reaches the log.
    fastapi_422 = {"detail": [{"loc": ["body", "messages"], "msg": "bad", "input": {"content": "my SSN is 078"}}]}
    assert "SSN" not in error_hint(json.dumps(fastapi_422).encode())
    pydantic = {"error": {"message": "1 validation error: field required [type=missing, input_value={'messages': "
                                     "[{'content': 'my SSN is 078'}]}, input_type=dict]"}}
    said = error_hint(json.dumps(pydantic).encode())
    assert "SSN" not in said and said == "1 validation error: field required (the rest left out)"
    for echoed in ("Unexpected message {'role': 'user', 'content': 'my SSN is 078'}",
                   'bad body ["messages", {"content": "my SSN is 078"}]'):
        assert "SSN" not in error_hint(json.dumps({"error": {"message": echoed}}).encode())
    # One query value on its own, and a key the remote masked itself.
    said = error_hint(json.dumps({"error": {"message": "signature QSECRET has expired"}}).encode(), target)
    assert "QSECRET" not in said
    said = error_hint(json.dumps({"error": {"message": f"invalid key {key[:20]}****"}}).encode(), target)
    assert "0123456789" not in said and "[REDACTED]" in said


async def test_a_stream_the_client_drops_counts_as_an_error():
    local_app = _make_fake_backend("local")
    cloud_app = FastAPI()

    @cloud_app.post("/v1/chat/completions")
    async def slow_stream(req: Request):
        async def gen():
            yield f"data: {json.dumps({'choices': [{'delta': {'content': 'first'}}]})}\n\n"
            await asyncio.sleep(5)  # the client is gone long before this
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        proxy = create_app(local_srv.url, spillover=parse_spillover(f"{cloud_srv.url}@m"), max_local_in_flight=1)
        with _Server(proxy) as proxy_srv:  # a real server: it sees the client leave
            async with httpx.AsyncClient(base_url=proxy_srv.url) as c:
                held = await _hold_local(c, local_app)
                async with c.stream("POST", "/v1/chat/completions",
                                    json={"model": "m", "messages": [], "stream": True}) as r:
                    assert r.headers["x-rigtune-route"] == "spillover"
                    async for _ in r.aiter_bytes():
                        break  # the client goes away after the first chunk
                local_app.state.release.set()
                await held
                snap = {}
                for _ in range(200):
                    snap = (await c.get("/rigtune/hybrid")).json()
                    if snap["spilled_requests"]:
                        break
                    await asyncio.sleep(0.02)
    assert snap["spilled_requests"] == 1 and snap["spilled_errors"] == 1 and snap["local_in_flight"] == 0


async def test_a_client_that_leaves_at_done_has_a_complete_answer():
    local_app = _make_fake_backend("local")
    cloud_app = FastAPI()

    @cloud_app.post("/v1/chat/completions")
    async def done_then_linger(req: Request):
        async def gen():
            yield 'data: {"choices": [{"delta": {"content": "all of it"}}]}' + "\n\n"
            yield "data: [DONE]" + "\n\n"
            await asyncio.sleep(1)  # the connection stays open a moment after [DONE]

        return StreamingResponse(gen(), media_type="text/event-stream")

    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        proxy = create_app(local_srv.url, spillover=parse_spillover(f"{cloud_srv.url}@m"), max_local_in_flight=1)
        with _Server(proxy) as proxy_srv:
            async with httpx.AsyncClient(base_url=proxy_srv.url) as c:
                held = await _hold_local(c, local_app)
                async with c.stream("POST", "/v1/chat/completions",
                                    json={"model": "m", "messages": [], "stream": True}) as r:
                    async for line in r.aiter_lines():
                        if line == "data: [DONE]":
                            break  # a hand-written client stops here
                local_app.state.release.set()
                await held
                snap = {}
                for _ in range(200):
                    snap = (await c.get("/rigtune/hybrid")).json()
                    if snap["spilled_requests"]:
                        break
                    await asyncio.sleep(0.02)
    assert snap["spilled_requests"] == 1 and snap["spilled_errors"] == 0


def test_how_long_spilling_pauses_after_a_refusal():
    from rigtune.serve.hybrid import refusal_pause_s

    assert refusal_pause_s(401) == refusal_pause_s(404) == 60.0  # a wrong key, URL or model will not mend soon
    assert refusal_pause_s(429, "2") == 2.0
    assert refusal_pause_s(429, "0") == 1.0 and refusal_pause_s(429, "99999") == 300.0
    assert refusal_pause_s(429, "Wed, 21 Oct 2026 07:28:00 GMT") == 5.0
    assert refusal_pause_s(503) == refusal_pause_s(None) == refusal_pause_s(429) == 5.0


async def test_after_a_refusal_overflow_stays_local_without_asking_again(caplog):
    local_app = _make_fake_backend("local")
    cloud_app = FastAPI()
    cloud_app.state.calls = 0

    @cloud_app.post("/v1/chat/completions")
    async def wrong_key(req: Request):
        cloud_app.state.calls += 1
        return JSONResponse({"error": {"message": "invalid api key"}}, status_code=401)

    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        app = create_app(local_srv.url, spillover=parse_spillover(f"{cloud_srv.url}@m"), max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                with caplog.at_level("WARNING", logger="rigtune.serve.proxy"):
                    overflow = []
                    for _ in range(4):
                        overflow.append(asyncio.create_task(
                            c.post("/v1/chat/completions", json={"model": "m", "messages": []})))
                        await asyncio.sleep(0.2)
                    local_app.state.release.set()
                    await held
                    replies = [await task for task in overflow]
                snap = (await c.get("/rigtune/hybrid")).json()
    assert [r.headers["x-rigtune-route"] for r in replies] == ["local"] * 4
    assert cloud_app.state.calls == 1  # asked once; the next three waited for the local engine
    assert snap["spillover_refusals"] == 1 and snap["served_locally_instead_of_spilling"] == 4
    assert snap["spillover_paused_for_s"] > 50
    assert sum("refused a request" in rec.getMessage() for rec in caplog.records) == 1


async def test_a_refused_spill_reaches_the_local_engine_as_the_client_sent_it():
    local_app = _make_fake_backend("local")
    cloud_app = FastAPI()

    @cloud_app.post("/v1/chat/completions")
    async def down(req: Request):
        return JSONResponse({"error": {"message": "overloaded"}}, status_code=503)

    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        target = parse_spillover(f"{cloud_srv.url}@cloud-70b", key_env="K", environ={"K": "sk-remote"})
        app = create_app(local_srv.url, spillover=target, max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                refused = asyncio.create_task(c.post("/v1/chat/completions?client_q=1",
                                                     json={"model": "local-7b", "messages": []},
                                                     headers={"X-Custom": "mine"}))
                await asyncio.sleep(0.3)
                local_app.state.release.set()
                await held
                assert (await refused).headers["x-rigtune-route"] == "local"
    assert local_app.state.requests[-1]["model"] == "local-7b"  # not the remote's model name
    assert local_app.state.queries[-1] == "client_q=1"
    sent = local_app.state.headers[-1]
    assert sent.get("x-custom") == "mine" and "sk-remote" not in json.dumps(sent)



async def test_a_404_pauses_spilling_only_for_its_own_path():
    local_app = _make_fake_backend("local")
    cloud_app = _make_fake_backend("cloud")  # serves chat, not embeddings
    with _Server(local_app) as local_srv, _Server(cloud_app) as cloud_srv:
        app = create_app(local_srv.url, spillover=parse_spillover(f"{cloud_srv.url}@m"), max_local_in_flight=1)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://proxy") as c:
                held = await _hold_local(c, local_app)
                embeddings = asyncio.create_task(c.post("/v1/embeddings", json={"model": "m", "input": "x"}))
                await asyncio.sleep(0.3)
                snap = (await c.get("/rigtune/hybrid")).json()
                chat = await c.post("/v1/chat/completions", json={"model": "m", "messages": []})
                local_app.state.release.set()
                await held
                await embeddings
    assert snap["spillover_paused_for_s"] == 0.0 and list(snap["spillover_paused_paths"]) == ["embeddings"]
    assert chat.headers["x-rigtune-route"] == "spillover" and chat.json()["id"] == "chatcmpl-cloud"


# --------------------------------------------------------------------------- no local engine reachable


def _dead_url() -> str:
    with socket.socket() as s:  # a port bound once and released: nothing listens there
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


@pytest.mark.parametrize("replicas,stream", [(False, False), (True, False), (True, True)])
async def test_a_request_no_local_engine_could_be_reached_for_spills(replicas, stream):
    """The connection to every engine failed, so none got the request: under the limit it spills instead of a 502."""
    cloud_app = _make_fake_backend("cloud")
    with _Server(cloud_app) as cloud_srv:
        dead = [_dead_url(), _dead_url()]
        proxy_app = create_app(dead[0], replicas=dead if replicas else None, poll_s=None,  # the request finds out
                               spillover=parse_spillover(f"{cloud_srv.url}@cloud-70b"), max_local_in_flight=4)
        async with proxy_app.router.lifespan_context(proxy_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy_app), base_url="http://proxy") as c:
                r = await c.post("/v1/chat/completions", json={"model": "local", "messages": [], "stream": stream})
                snap = (await c.get("/rigtune/hybrid")).json()
    assert r.status_code == 200 and r.headers["x-rigtune-route"] == "spillover"
    assert ("data: [DONE]" in r.text) if stream else r.json()["id"] == "chatcmpl-cloud"
    assert snap["spilled_requests"] == 1 and snap["local_requests"] == 0 and snap["local_in_flight"] == 0
    assert snap["tokens"]["spilled_output"] == 50 and len(cloud_app.state.requests) == 1


async def test_a_local_only_request_or_one_while_spilling_is_paused_still_fails_when_no_engine_is_reachable(caplog):
    cloud_app = _make_fake_backend("cloud")
    refusing = FastAPI()
    refusing.state.calls = 0

    @refusing.post("/v1/chat/completions")
    async def busy(req: Request):
        refusing.state.calls += 1
        return JSONResponse({"error": {"message": "overloaded"}}, status_code=503)

    @refusing.post("/v2/v1/chat/completions")  # under another path: a request the remote will not take
    async def rejects(req: Request):
        refusing.state.calls += 1
        return JSONResponse({"error": {"message": "temperature is deprecated"}}, status_code=400)

    with _Server(cloud_app) as cloud_srv, _Server(refusing) as refusing_srv:
        body = {"model": "local", "messages": []}
        proxy_app = create_app(_dead_url(), spillover=parse_spillover(f"{cloud_srv.url}@m"), max_local_in_flight=4)
        async with proxy_app.router.lifespan_context(proxy_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy_app), base_url="http://proxy") as c:
                pinned = await c.post("/v1/chat/completions", json=body, headers={"X-Rigtune-Policy": "local-only"})
        assert pinned.status_code == 502 and not cloud_app.state.requests  # local-only never leaves

        proxy_app = create_app(_dead_url(), spillover=parse_spillover(f"{refusing_srv.url}@m"), max_local_in_flight=4)
        async with proxy_app.router.lifespan_context(proxy_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy_app), base_url="http://proxy") as c:
                first = await c.post("/v1/chat/completions", json=body)  # the remote refuses it too: a 502
                second = await c.post("/v1/chat/completions", json=body)  # spilling is paused: not asked again
                snap = (await c.get("/rigtune/hybrid")).json()
        assert first.status_code == 502 and second.status_code == 502 and refusing.state.calls == 1
        assert "backend unavailable" in first.json()["error"]["message"]
        assert snap["spilled_requests"] == 0 and snap["spillover_refusals"] == 1 and snap["local_in_flight"] == 0

        dead = [_dead_url(), _dead_url()]  # replicas, all gone, and a remote that will not take the request
        proxy_app = create_app(dead[0], replicas=dead, poll_s=None, spillover=parse_spillover(f"{refusing_srv.url}/v2@m"),
                               max_local_in_flight=4)
        async with proxy_app.router.lifespan_context(proxy_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy_app), base_url="http://proxy") as c:
                with caplog.at_level("WARNING", logger="rigtune.serve.proxy"):
                    third = await c.post("/v1/chat/completions", json=body)
                snap = (await c.get("/rigtune/hybrid")).json()
                cluster = (await c.get("/rigtune/cluster")).json()
        assert third.status_code == 502 and third.headers["x-rigtune-route"] == "local"
        assert "replica" in third.json()["error"]["message"]
        assert snap["spilled_requests"] == 0 and snap["spillover_rejected_requests"] == 1 and snap["local_in_flight"] == 0
        assert [r["in_flight"] for r in cluster["replicas"]] == [0, 0]
        rejected = [r.getMessage() for r in caplog.records if "would not take" in r.getMessage()]
        assert rejected and "served locally" not in rejected[0] and "could be reached" in rejected[0]
