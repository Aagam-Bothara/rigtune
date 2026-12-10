"""Thin OpenAI-compatible proxy in front of the supervised backend.

Exposes /v1/chat/completions, /v1/completions, /v1/models (and any other /v1/* the backend
serves), plus /rigtune/profile and /health. Streaming responses are passed through byte-for-byte.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional, Tuple, cast

import anyio
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask

from rigtune.models import Profile
from rigtune.serve.hybrid import (
    PRIVACY_HEADER,
    REQUEST_REJECTIONS,
    HybridTracker,
    SpilloverTarget,
    error_hint,
    extract_usage_tokens,
    refusal_pause_s,
    refused_by_remote,
    scrub_secret,
    spill_body,
    spillover_headers,
    wants_local_only,
)
from rigtune.serve.streaming import ClosingStreamingResponse, StreamObserver

logger = logging.getLogger(__name__)

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
    "transfer-encoding", "upgrade", "content-length", "content-encoding", "host",
}


def _filtered(headers: httpx.Headers) -> Dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


def _ask_for_usage(raw: bytes) -> bytes:
    """Add `stream_options: {"include_usage": true}` to a streaming request, leaving everything else alone.

    A streamed reply carries no token counts unless it was asked for, and most OpenAI clients stream, so without
    this the drift report would only ever see the non-streaming minority. The extra final chunk carries usage and
    an empty `choices`, which the OpenAI clients accept; a request that already set stream_options is untouched.
    """
    if not raw:
        return raw
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return raw
    if not isinstance(body, dict) or not body.get("stream"):
        return raw
    options = body.get("stream_options")
    if isinstance(options, dict) and "include_usage" in options:
        return raw
    body["stream_options"] = {**(options if isinstance(options, dict) else {}), "include_usage": True}
    try:
        return json.dumps(body).encode()
    except (TypeError, ValueError):
        return raw


# Chat content parts that carry an image, audio or video (OpenAI's, and vLLM's own extensions).
MEDIA_PARTS = frozenset({"image_url", "input_image", "image", "input_audio", "audio_url", "video_url", "video"})


def normalize_v1_path(path: str) -> Optional[str]:
    """Normalize a `/v1/{path}` suffix, returning None if it tries to escape `/v1/`."""
    if "\\" in path or "\x00" in path:
        return None
    parts = []
    for seg in path.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            return None
        parts.append(seg)
    return "/".join(parts)


def media_refusal(profile: Optional[Profile], method: str, path: str, raw: bytes) -> Optional[JSONResponse]:
    """HTTP 400 for a chat request with image, audio or video content when the profile is served text-only
    (Config.text_only: vLLM --language-model-only), rather than let the engine fail it obscurely; else None."""
    norm = normalize_v1_path(path)
    if profile is None or not profile.config.text_only or method != "POST" or norm != "chat/completions":
        return None
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
    messages = body.get("messages") if isinstance(body, dict) else None
    for m in messages if isinstance(messages, list) else []:
        content = m.get("content") if isinstance(m, dict) else None
        for part in content if isinstance(content, list) else []:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind in MEDIA_PARTS:
                msg = (f"{profile.model_id} is served text-only (vLLM --language-model-only, since its multimodal "
                       f"start-up failed): it accepts no image, audio or video input, and this request has a "
                       f"{kind!r} part")
                return JSONResponse({"error": {"message": msg, "type": "invalid_request_error",
                                               "code": "text_only"}}, status_code=400)
    return None


class _StreamUsageSink:
    """What a StreamObserver reports to: the drift watch, if any, and the request's token counts for the hybrid
    accounting."""

    def __init__(self, watch: Any = None) -> None:
        self._watch = watch
        self.input_tokens: int = 0
        self.output_tokens: int = 0

    def record_ttft(self, ms: float) -> None:
        if self._watch is not None:
            self._watch.record_ttft(ms)

    def record_response(self, content: bytes, media_type: str = "") -> None:
        self.input_tokens, self.output_tokens = extract_usage_tokens(content, media_type)
        if self._watch is not None:
            self._watch.record_response(content, media_type)


async def _read_head(resp: httpx.Response, limit: int = 4096, wait_s: float = 2.0) -> bytes:
    """What arrives of a reply's body (an error's, for its message) within `wait_s`, up to `limit` bytes: never all
    of a large one, and never waiting on one that stalls (the spillover client has no read timeout)."""
    head = b""
    with anyio.move_on_after(wait_s):
        try:
            async for chunk in resp.aiter_bytes():
                head += chunk
                if len(head) >= limit:
                    break
        except httpx.HTTPError:
            pass
    return head[:limit]


def _with_route(headers: Dict[str, str], route: Optional[str]) -> Dict[str, str]:
    """The response headers, saying where a hybrid request was served (`X-Rigtune-Route: local | spillover`)."""
    if route is None:
        return headers
    out = {k: v for k, v in headers.items() if k.lower() != "x-rigtune-route"}
    out["X-Rigtune-Route"] = route
    return out


def create_app(
    upstream_base_url: str,
    profile: Optional[Profile] = None,
    status_fn=None,
    request_timeout: Optional[float] = None,
    watch=None,
    spillover: Optional[SpilloverTarget] = None,
    max_local_in_flight: Optional[int] = None,
    gpu_hourly_usd: Optional[float] = None,
) -> FastAPI:
    """The proxy in front of the local engine. With `spillover` and `max_local_in_flight`, a POST that finds every
    local slot taken goes to `spillover` instead (hybrid.py), unless it is marked local-only; without them the
    proxy is exactly the plain pass-through it always was."""
    if (spillover is None) != (max_local_in_flight is None):
        raise ValueError("spillover and max_local_in_flight go together")
    tracker: Optional[HybridTracker] = (
        HybridTracker(max_local_in_flight=max_local_in_flight, gpu_hourly_usd=gpu_hourly_usd)
        if spillover is not None and max_local_in_flight is not None else None
    )
    state: Dict[str, Any] = {"client": None, "spillover_client": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        limits = httpx.Limits(max_connections=1024, max_keepalive_connections=128)
        state["client"] = httpx.AsyncClient(base_url=upstream_base_url, timeout=request_timeout, limits=limits)
        if spillover is not None:
            state["spillover_client"] = httpx.AsyncClient(
                base_url=spillover.origin, timeout=httpx.Timeout(None, connect=spillover.connect_timeout_s),
                limits=limits)
        try:
            yield
        finally:
            try:
                await state["client"].aclose()
            finally:
                if state["spillover_client"] is not None:
                    await state["spillover_client"].aclose()

    app = FastAPI(title="rigtune", version=profile.rigtune_version if profile else "dev", lifespan=lifespan)

    @app.get("/health")
    async def health() -> JSONResponse:
        body: Dict[str, Any] = {"status": "ok", "upstream": upstream_base_url}
        if status_fn is not None:
            body["backend"] = status_fn()
            if not body["backend"].get("ready", body["backend"].get("alive", True)):
                body["status"] = "degraded"
        return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)

    @app.get("/rigtune/profile")
    async def get_profile() -> JSONResponse:
        if profile is None:
            return JSONResponse({"error": "no profile (running with defaults)"}, status_code=404)
        data = profile.model_dump(mode="json", exclude={"hardware", "prepared", "prepared_all"})
        # Keep the wire payload small and free of local machine paths/UUIDs.
        data["calibration_table"] = [
            {
                "stage": t["stage"],
                "config": t["config"],
                "ok": t["error"] is None and t["launched"],
                "tok_s": t["metrics"]["tok_s"],
                "ttft_ms": t["metrics"]["ttft_ms"],
                "tpot_ms": t["metrics"]["tpot_ms"],
                "peak_mem_mb": t["metrics"]["peak_mem_mb"],
                "power_w": t["metrics"]["power_w"],
                "joules_per_token": t["metrics"]["joules_per_token"],
                "error": t["error"],
            }
            for t in data.get("calibration_table", [])
        ]
        if status_fn is not None:
            data["runtime"] = status_fn()
        return JSONResponse(data)

    @app.get("/rigtune/drift")
    async def drift() -> JSONResponse:
        """Whether live traffic still looks like the workload this profile was calibrated on."""
        if watch is None:
            return JSONResponse({"error": "no traffic watch (serving without a profile)"}, status_code=404)
        return JSONResponse(watch.report())

    @app.get("/rigtune/hybrid")
    async def hybrid() -> JSONResponse:
        """Hybrid spillover: local and spilled requests, their tokens, and what they cost."""
        if tracker is None or spillover is None:
            return JSONResponse({"enabled": False})
        return JSONResponse(tracker.snapshot(spillover))

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "DELETE", "OPTIONS"])
    async def passthrough(path: str, request: Request) -> Response:
        norm = normalize_v1_path(path)
        if norm is None:
            return JSONResponse({"error": {"message": "invalid request path", "type": "invalid_request_error"}},
                                status_code=400)
        body = await request.body()
        refused = media_refusal(profile, request.method, norm, body)
        if refused is not None:
            return refused

        # Hybrid: a POST takes a local slot, or spills when they are all taken; a local-only one takes a slot
        # whatever the load. Anything else (GET /v1/models, say) is served locally, uncounted.
        route: Optional[str] = None
        acquired_local = False
        if tracker is not None and request.method == "POST":
            if wants_local_only(request.headers):
                tracker.acquire_local_pinned()
                route, acquired_local = "local", True
            elif tracker.try_acquire_local():
                route, acquired_local = "local", True
            elif tracker.spilling_paused(norm):  # the remote refused lately: overflow waits for the engine
                tracker.acquire_local_fallback()
                route, acquired_local = "local", True
            else:
                route = "spillover"

        upstream: Optional[httpx.Response] = None
        finished = False
        watch_began = False
        req_ok = False
        req_input_tokens = 0
        req_output_tokens = 0

        async def finish() -> None:
            """Close the upstream and end the request's accounting, once, however the request ends."""
            nonlocal finished
            if finished:
                return
            finished = True
            try:
                with anyio.CancelScope(shield=True):  # Starlette cancels a response's task on disconnect
                    if upstream is not None:
                        await upstream.aclose()
            finally:
                if acquired_local and tracker is not None:
                    tracker.release_local()
                if route is not None and tracker is not None:
                    tracker.record(route, ok=req_ok, input_tokens=req_input_tokens, output_tokens=req_output_tokens)
                if watch is not None and watch_began:
                    watch.ended()
                    if watch.should_warn():
                        logger.warning("traffic no longer looks like the calibrated workload: %s; "
                                       "`rigtune recalibrate` would re-tune for it", "; ".join(watch.findings()))

        try:
            if watch is not None or route is not None:
                body = _ask_for_usage(body)

            def build(to: Optional[str]) -> Tuple[httpx.AsyncClient, httpx.Request]:
                if to == "spillover" and spillover is not None:
                    remote: httpx.AsyncClient = state["spillover_client"]
                    return remote, remote.build_request(
                        request.method, spillover.endpoint_path(norm),
                        content=spill_body(body, spillover),
                        headers=spillover_headers(request.headers, spillover),
                        params=spillover.query_params)  # the URL's own query, never the client's
                local: httpx.AsyncClient = state["client"]
                drop = HOP_BY_HOP | ({PRIVACY_HEADER} if tracker is not None else set())
                return local, local.build_request(
                    request.method, f"/v1/{norm}", content=body,
                    headers={k: v for k, v in request.headers.items() if k.lower() not in drop},
                    params=request.query_params)

            client, upstream_req = build(route)
            started = time.perf_counter()
            if watch is not None:
                watch.began()
                watch_began = True
            if route == "spillover" and tracker is not None:
                refusal: Optional[str] = None
                rejected = False  # the remote would not take this one request: nothing pauses
                pause_s = refusal_pause_s(None)
                pause_path: Optional[str] = None  # a 404 pauses only its own path
                try:
                    upstream = await client.send(upstream_req, stream=True)
                    status = upstream.status_code
                    if refused_by_remote(status):
                        hint = error_hint(await _read_head(upstream), spillover)
                        refusal = f"HTTP {status}" + (f": {hint}" if hint else "")
                        rejected = status in REQUEST_REJECTIONS
                        pause_s = refusal_pause_s(status, upstream.headers.get("retry-after"))
                        pause_path = norm if status == 404 else None
                        await upstream.aclose()
                        upstream = None
                except httpx.HTTPError as exc:
                    refusal = scrub_secret(str(exc) or type(exc).__name__, spillover)
                if refusal is not None:
                    # Nothing has reached the client yet: serve it locally, past the limit, rather than fail it; after
                    # a refusal of the remote's own (not of this request), keep the next overflow local for a while
                    # instead of asking again.
                    if rejected:
                        if tracker.rejected(norm):
                            logger.warning("the spillover API would not take a request to /v1/%s (%s); it was served "
                                           "locally, as any other it will not take will be, while the rest still "
                                           "spill (said at most once a minute; a field the remote refuses can be "
                                           "left out of spilled requests with --spillover-omit, or set with "
                                           "--spillover-set)", norm, refusal)
                    elif tracker.refused(pause_s, pause_path):
                        logger.warning("the spillover API refused a request to /v1/%s (%s); %s overflow is served "
                                       "locally for the next %.0f s", norm, refusal,
                                       f"/v1/{norm}" if pause_path else "all", pause_s)
                    tracker.acquire_local_fallback()
                    route, acquired_local = "local", True
                    client, upstream_req = build("local")
            if upstream is None:
                upstream = await client.send(upstream_req, stream=True)
            media = upstream.headers.get("content-type", "")
            req_ok = 200 <= upstream.status_code < 400
            if "text/event-stream" in media:
                # The bytes pass through as they arrive; the observer reads each reply's events from a copy, for
                # the drift report's time to first token and token counts (a spilled reply's time is not the
                # local engine's, so only its counts are kept).
                sink: Optional[_StreamUsageSink] = None
                observer: Optional[StreamObserver] = None
                if route is not None:
                    sink = _StreamUsageSink(watch=watch)
                    observer = StreamObserver(cast(Any, sink), started,
                                              time_first=watch is not None and route == "local")
                elif watch is not None:
                    observer = StreamObserver(watch, started)
                stream = upstream
                completed = False  # the whole stream reached the client: its end, or its final `data: [DONE]`

                async def finish_stream() -> None:
                    nonlocal req_input_tokens, req_output_tokens, req_ok
                    if not completed:  # an upstream error, or the client went away before the end
                        req_ok = False
                    if observer is not None:
                        observer.finish()
                    if sink is not None:
                        req_input_tokens, req_output_tokens = sink.input_tokens, sink.output_tokens
                    await finish()

                async def tee():
                    nonlocal completed
                    tail = b""  # the end of the previous chunk, for a [DONE] split across two
                    try:
                        # Decoded: Content-Encoding is dropped from the forwarded headers.
                        async for chunk in stream.aiter_bytes():
                            if observer is not None:
                                observer.feed(chunk)
                            if b"[DONE]" in tail + chunk:  # a client may leave as soon as it has read it
                                completed = True
                            tail = chunk[-16:]
                            yield chunk
                        completed = True
                    finally:
                        await finish_stream()

                return ClosingStreamingResponse(
                    tee(), close=finish_stream, status_code=upstream.status_code,
                    headers=_with_route(_filtered(upstream.headers), route), media_type="text/event-stream",
                    background=BackgroundTask(finish_stream),
                )
            content = await upstream.aread()
            if route is not None:
                req_input_tokens, req_output_tokens = extract_usage_tokens(content, media)
            if watch is not None:
                watch.record_response(content, media)
            await finish()
            return Response(content=content, status_code=upstream.status_code,
                            headers=_with_route(_filtered(upstream.headers), route))
        except httpx.HTTPError as exc:
            req_ok = False
            await finish()
            detail = scrub_secret(str(exc), spillover if route == "spillover" else None)
            logger.warning("upstream error: %s", detail)
            status = 504 if isinstance(exc, httpx.TimeoutException) else 502
            return JSONResponse({"error": {"message": f"backend unavailable: {detail}", "type": "upstream_error"}},
                                status_code=status, headers={"X-Rigtune-Route": route} if route is not None else None)
        except BaseException:
            req_ok = False
            await finish()
            raise

    return app
