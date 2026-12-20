"""Thin OpenAI-compatible proxy in front of the supervised backend: one engine, replicas of it, or disaggregated
prefill and decode engines.

Exposes /v1/chat/completions, /v1/completions, /v1/models (and any other /v1/* the backend
serves), plus /rigtune/profile and /health. Streaming responses are passed through byte-for-byte.
In front of replicas (`replicas=`) each local request goes to the replica a Balancer chooses
(rigtune.serve.affinity), and /rigtune/cluster reports them. In front of disaggregated engines (`prefills=` and
`decodes=`) each completion is split: a prefill engine computes its KV cache, then a decode engine generates from it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple, cast

import anyio
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask

from rigtune.models import Profile
from rigtune.serve.affinity import BIG_BODY, POLL_S, Balancer, Prompt, read_engine_metrics, read_prompt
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


# Response headers the front end's own server sets: the engine's would be sent a second time.
SERVER_SET = {"date", "server"}


def _filtered(headers: httpx.Headers) -> Dict[str, str]:
    """An upstream response's headers, as forwarded to the client."""
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP and k.lower() not in SERVER_SET}


def _with_usage(body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A streaming request with `stream_options: {"include_usage": true}` added, or None when it needs no change (not
    streamed, or include_usage already set)."""
    if not body.get("stream"):
        return None
    options = body.get("stream_options")
    if isinstance(options, dict) and "include_usage" in options:
        return None
    return {**body, "stream_options": {**(options if isinstance(options, dict) else {}), "include_usage": True}}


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
    asked = _with_usage(body) if isinstance(body, dict) else None
    if asked is None:
        return raw
    try:
        return json.dumps(asked).encode()
    except (TypeError, ValueError):
        return raw


# The paths a disaggregated front end splits over a prefill and a decode engine.
PD_SPLIT = frozenset({"completions", "chat/completions"})


def _pd_urls(value: Any) -> List[str]:
    """A URL, a list of them, or a zero-arg callable returning either (a supervisor's, which follows restarts)."""
    got = value() if callable(value) else value
    return [got.rstrip("/")] if isinstance(got, str) else [u.rstrip("/") for u in got]


# OpenAI, Anthropic and vLLM media parts, including the keys used without an explicit type.
MEDIA_PARTS = frozenset({
    "image", "input_image", "image_url", "image_pil", "image_embeds", "image_data", "computer_screenshot",
    "audio", "input_audio", "audio_url", "audio_embeds", "audio_data",
    "video", "input_video", "video_url", "video_embeds", "video_data",
})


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


def _request_media(body: Any) -> Optional[str]:
    """Inspect input parts, leaving text, tool arguments, schemas and metadata opaque."""
    if not isinstance(body, dict):
        return None
    modalities = body.get("modalities")
    if isinstance(modalities, list):
        for kind in modalities:
            if kind in ("image", "audio", "video"):
                return kind

    # Responses and embeddings use input, Anthropic and chat use messages.
    # Only the root's input is a prompt. A tool_use block's input is arbitrary JSON.
    pending = [body, body.get("input"), body.get("inputs"), body.get("prompt"),
               body.get("system"), body.get("documents"), body.get("query"), body.get("data_1"), body.get("data_2")]
    while pending:
        part = pending.pop()
        if isinstance(part, list):  # batches, conversations, content parts
            pending.extend(part)
        elif isinstance(part, dict):
            kind = part.get("type")
            if isinstance(kind, str) and kind in MEDIA_PARTS:
                return kind
            # vLLM renderers/chat_utils/chat_message.py:253-312 also accepts
            # untyped direct fields, including null data with a cached UUID.
            for key, value in part.items():
                if key in MEDIA_PARTS and (value is not None or part.get("uuid") is not None):
                    return key
                if key in ("content", "messages", "output", "multi_modal_data", "multi_modal_uuids", "file"):
                    pending.append(value)
                if key in ("file_data", "file_url") and isinstance(value, str):
                    for media in ("audio", "image", "video"):
                        if value.lstrip()[:12].lower().startswith(f"data:{media}/"):
                            return media
    return None


def media_refusal(profile: Optional[Profile], method: str, path: str, raw: bytes) -> Optional[JSONResponse]:
    """Reject media before a text-only request can reach a replica or spill to another service."""
    if profile is None or not profile.config.text_only or method != "POST":
        return None
    endpoint = (normalize_v1_path(path) or "").partition("/")[0]
    if endpoint in ("audio", "images", "videos"):  # includes multipart audio uploads
        kind: Optional[str] = endpoint
    else:
        try:
            kind = _request_media(json.loads(raw))
        except RecursionError:
            return JSONResponse({"error": {"message": "request body is too deeply nested",
                                           "type": "invalid_request_error"}}, status_code=400)
        except ValueError:
            return None  # malformed JSON belongs to the engine's request validation
    if kind is None:
        return None
    msg = (f"{profile.model_id} is served text-only and accepts no image, audio or video requests "
           f"({kind!r}).")
    return JSONResponse({"error": {"message": msg, "type": "invalid_request_error",
                                   "code": "text_only"}}, status_code=400)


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


async def _end(*tasks: "asyncio.Task[Any]") -> None:
    """Cancel tasks until they have ended. Once is not enough for one inside a network call: a cancellation that
    arrives as the call times out or connects can be lost there, and the task goes on as if never asked. Waited for
    after one, the server never stopped."""
    left = {t for t in tasks if not t.done()}
    while left:
        for task in left:
            task.cancel()
        _, left = await asyncio.wait(left, timeout=0.5)
    for task in tasks:
        if not task.cancelled():
            task.exception()  # read, or it is reported as never retrieved


def create_app(
    upstream_base_url: str,
    profile: Optional[Profile] = None,
    status_fn=None,
    request_timeout: Optional[float] = None,
    watch=None,
    spillover: Optional[SpilloverTarget] = None,
    max_local_in_flight: Optional[int] = None,
    gpu_hourly_usd: Optional[float] = None,
    replicas: Optional[Sequence[str]] = None,
    poll_s: Optional[float] = POLL_S,
    prefills: Any = None,
    decodes: Any = None,
    routing: str = "balanced",
) -> FastAPI:
    """The proxy in front of the local engine. With `spillover` and `max_local_in_flight`, a POST that finds every
    local slot taken goes to `spillover` instead (hybrid.py), unless it is marked local-only; without them the proxy
    is exactly the plain pass-through it always was. With `replicas` (base URLs) it stands in front of replicas of
    one engine instead of `upstream_base_url`: a Balancer picks the replica for each local request, a request whose
    connection to its replica fails goes to another (each tried once), and `max_local_in_flight` counts the requests
    in flight over all of them, scaled down while some cannot be reached (a replica whose connection failed counts
    as gone until it answers again, a request or the poll below; while none answers, every request that may spill
    does). `gpu_hourly_usd` is what all the local GPUs cost per hour together. Every `poll_s` (None: never) it reads
    each replica's /metrics: the engine's queue steers the balancer (vLLM's; SGLang's only with --enable-metrics), a
    refused connection marks the replica gone before a request finds out, and an answer marks it reachable again.

    `routing` "sticky" keeps a conversation on its replica through more extra load than "balanced" does.

    With `prefills` and `decodes` (each a URL, a list of them, or a zero-arg callable returning either, so
    supervisor restarts update the routes) it stands in front of disaggregated engines instead: a completion goes to
    the prefill engine a Balancer picks for its prompt (its prefix cache counts, as for replicas), which computes
    the KV cache and one token, then to the decode engine with the fewest requests in flight (its queue counting, as
    a replica's), which streams the reply. Every `poll_s` it reads every engine's /metrics in both pools, as it
    reads replicas'. GET /v1/models is answered by the first decode engine that can be reached; any other path is
    refused (404), never spilled. A request whose connection to an engine fails (so that engine never saw it) goes
    to another of the same pool, each tried once; one that no prefill engine, or after the prefill answered no
    decode engine, could be reached for (so no engine has begun the reply) may spill with `spillover`, as one no
    engine could be reached for does. While every decode engine has refused lately, a completion is not prefilled at
    all. `max_local_in_flight` then counts the requests in flight over every engine, scaled to the smaller share of
    either pool that can be reached (an engine counts as gone once its connection fails, a request's or the poll's,
    and back once it answers)."""
    if (spillover is None) != (max_local_in_flight is None):
        raise ValueError("spillover and max_local_in_flight go together")
    if replicas is not None and not replicas:
        raise ValueError("load balancer needs at least one upstream")
    if (prefills is None) != (decodes is None):
        raise ValueError("prefills and decodes go together")
    pd = prefills is not None
    if pd and replicas is not None:
        raise ValueError("replicas, or prefills and decodes, not both")
    if pd and any(not callable(v) and not _pd_urls(v) for v in (prefills, decodes)):
        raise ValueError("a disaggregated front end needs at least one prefill and one decode engine")
    if pd:  # here, not at the top: rigtune.disagg imports the calibration code, which a plain proxy never needs
        from rigtune.disagg import decode_request_body, prefill_request_body
    urls: List[str] = [u.rstrip("/") for u in replicas] if replicas is not None else []
    bal: Optional[Balancer] = Balancer(len(urls), routing=routing) if urls else None
    tracker: Optional[HybridTracker] = (
        HybridTracker(max_local_in_flight=max_local_in_flight, gpu_hourly_usd=gpu_hourly_usd)
        if spillover is not None and max_local_in_flight is not None else None
    )
    state: Dict[str, Any] = {"client": None, "spillover_client": None, "unreached_warned_at": -60.0,
                             "pd_balancers": {}}

    def local_limit_now() -> Optional[int]:
        """The hybrid limit scaled to the engines that can be reached: the replicas, or for disaggregated engines the
        smaller of the two pools' shares (a request needs one of each; 0 while a pool has no engine running). None
        for one engine: the limit as it is."""
        assert tracker is not None
        if bal is not None:
            return bal.share_up(tracker.max_local_in_flight)
        if pd:
            pools = (("prefill", _pd_urls(prefills)), ("decode", _pd_urls(decodes)))
            return min(pd_balancer(phase, urls_).share_up(tracker.max_local_in_flight) if urls_ else 0
                       for phase, urls_ in pools)
        return None

    def pd_balancer(phase: str, pool_urls: Sequence[str]) -> Balancer:
        """The prefill or decode pool's balancer, new when the pool's engines changed (a supervisor's restart): what
        the old one knew was about engines that are gone."""
        known = state["pd_balancers"].get(phase)
        if known is None or known[0] != tuple(pool_urls):
            known = state["pd_balancers"][phase] = (tuple(pool_urls), Balancer(len(pool_urls)))
        return known[1]

    def engine_poller() -> httpx.AsyncClient:
        """The client the polls read /metrics with: a connect timeout of 3 s, so a refusal (2 s on Windows) is seen
        as one; uncompressed, which costs the engine less to send."""
        return httpx.AsyncClient(timeout=httpx.Timeout(2.0, connect=3.0), headers={"Accept-Encoding": "identity"})

    async def read_engine(poller: httpx.AsyncClient, pool: Balancer, i: int, url: str) -> None:
        """Read engine i's /metrics into its balancer: gone if it refuses, reachable again if it answers, and its
        queue if it reports one."""
        try:
            resp = await poller.get(f"{url}/metrics")
        except httpx.ConnectError:
            pool.mark_down(i, request=False)  # refused, so gone: a request need not find out
            return
        except httpx.HTTPError:
            return  # slow, or a connection not accepted in time (busy): a reading is missed, nothing more
        pool.reached(i)  # it answers; vLLM and SGLang listen only once they can serve
        reading = read_engine_metrics(resp.text) if resp.status_code == 200 else None
        if reading is not None:
            pool.observe(i, reading)

    async def poll_pools() -> None:
        """Read every engine's /metrics in both disaggregated pools every poll_s, each on its own (a slow or hung one
        delays no other: its next read starts once its last has ended), the pools' engines read afresh each round (a
        supervisor's restart changes them), until cancelled."""
        assert poll_s is not None
        reading: Dict[Tuple[str, str], "asyncio.Task[None]"] = {}
        failing_round = False
        failing: set = set()  # the engines whose last reading failed: each is logged once, not every second

        async def read_one(poller: httpx.AsyncClient, pool: Balancer, i: int, url: str, key: Tuple[str, str]) -> None:
            try:
                await read_engine(poller, pool, i, url)
                failing.discard(key)
            except Exception:  # never let one bad reading end the polling
                if key not in failing:
                    logger.exception("reading a disaggregated engine's /metrics (%s) failed", url)
                failing.add(key)

        async with engine_poller() as poller:
            try:
                while True:
                    try:
                        current = set()
                        for phase, value in (("prefill", prefills), ("decode", decodes)):
                            pool_urls = _pd_urls(value)
                            if not pool_urls:
                                continue
                            pool = pd_balancer(phase, pool_urls)
                            for i, url in enumerate(pool_urls):
                                current.add((phase, url))
                                last = reading.get((phase, url))
                                if last is None or last.done():
                                    reading[(phase, url)] = asyncio.create_task(
                                        read_one(poller, pool, i, url, (phase, url)))
                        for key in [k for k, t in reading.items() if k not in current and t.done()]:
                            del reading[key]  # an engine no longer in its pool
                        failing_round = False
                    except Exception:  # never let one bad round end the polling
                        if not failing_round:
                            logger.exception("reading the disaggregated engines' /metrics failed")
                        failing_round = True
                    await anyio.sleep(poll_s)
            finally:
                await _end(*reading.values())

    async def poll_replicas() -> None:
        """Read each replica's /metrics every poll_s, each on its own (a slow one delays no other), until cancelled."""
        assert bal is not None and poll_s is not None
        async with engine_poller() as poller:
            async def keep_reading(i: int, url: str) -> None:
                failing = False
                while True:
                    try:
                        await read_engine(poller, bal, i, url)
                        failing = False
                    except Exception:  # never let one bad reading end the polling
                        if not failing:
                            logger.exception("reading replica %d's /metrics failed", i)
                        failing = True
                    await anyio.sleep(poll_s)

            await asyncio.gather(*(keep_reading(i, url) for i, url in enumerate(urls)))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        limits = httpx.Limits(max_connections=1024, max_keepalive_connections=128)
        state["client"] = httpx.AsyncClient(base_url=upstream_base_url, timeout=request_timeout, limits=limits)
        if spillover is not None:
            state["spillover_client"] = httpx.AsyncClient(
                base_url=spillover.origin, timeout=httpx.Timeout(None, connect=spillover.connect_timeout_s),
                limits=limits)
        poller = (asyncio.create_task(poll_replicas() if bal is not None else poll_pools())
                  if (bal is not None or pd) and poll_s else None)
        try:
            yield
        finally:
            if poller is not None:
                await _end(poller)  # the clients below must still close, whatever it raised
            try:
                await state["client"].aclose()
            finally:
                if state["spillover_client"] is not None:
                    await state["spillover_client"].aclose()

    title = "rigtune (replicas)" if bal is not None else "rigtune (disaggregated prefill/decode)" if pd else "rigtune"
    app = FastAPI(title=title, version=profile.rigtune_version if profile else "dev", lifespan=lifespan)
    if bal is not None:
        app.state.lb = {"inflight": bal.inflight, "chosen": bal.chosen, "balancer": bal}

        @app.get("/rigtune/cluster")
        async def cluster() -> JSONResponse:
            """Each replica's requests in flight, the requests it was chosen for, and its failed connections."""
            assert bal is not None
            snap = bal.snapshot()
            for url, rep in zip(urls, snap["replicas"]):
                rep["url"] = url
            if tracker is not None:  # the hybrid limit, scaled to the replicas that can be reached
                snap["max_local_in_flight_now"] = bal.share_up(tracker.max_local_in_flight)
            return JSONResponse(snap)

    if pd:
        @app.get("/rigtune/cluster")
        async def pd_cluster() -> JSONResponse:
            """Each pool's engines: requests in flight, chosen, and (prefill) sent where the prefix was expected
            cached."""
            out: Dict[str, Any] = {}
            for phase, pool in (("prefill", _pd_urls(prefills)), ("decode", _pd_urls(decodes))):
                if not pool:  # a supervisor's pool, between its engines
                    out[phase] = []
                    continue
                snap = pd_balancer(phase, pool).snapshot()
                for url, rep in zip(pool, snap["replicas"]):
                    rep["url"] = url
                out[phase] = snap["replicas"]
            if tracker is not None:  # the hybrid limit, scaled to the engines that can be reached
                out["max_local_in_flight_now"] = local_limit_now()
            return JSONResponse(out)

    @app.get("/health")
    async def health() -> JSONResponse:
        body: Dict[str, Any]
        if pd:  # a pair's engines as URLs, a pool's as lists
            pre_urls, dec_urls = _pd_urls(prefills), _pd_urls(decodes)
            body = {"status": "ok", "prefill": pre_urls[0] if len(pre_urls) == 1 else pre_urls,
                    "decode": dec_urls[0] if len(dec_urls) == 1 else dec_urls}
        else:
            body = ({"status": "ok", "replicas": urls} if bal is not None
                    else {"status": "ok", "upstream": upstream_base_url})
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

    @app.get("/rigtune/scheduler")
    async def scheduler() -> JSONResponse:
        """The admission queue's classes, waits and refusals; served by the limits middleware in front of this app
        when --max-in-flight is set (serve/limits.py), so here it is off."""
        return JSONResponse({"enabled": False})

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
        parsed: Optional[Dict[str, Any]] = None  # a disaggregated completion's body, for its two engines
        if pd:
            if request.method == "POST" and norm in PD_SPLIT:
                try:
                    loaded = json.loads(body)
                except (ValueError, UnicodeDecodeError):
                    return JSONResponse({"error": {"message": "request body must be valid JSON",
                                                   "type": "invalid_request_error"}}, status_code=400)
                if not isinstance(loaded, dict):
                    return JSONResponse({"error": {"message": "request body must be a JSON object",
                                                   "type": "invalid_request_error"}}, status_code=400)
                parsed = loaded
            elif not (request.method == "GET" and norm == "models"):
                return JSONResponse({"error": {"message": f"/v1/{norm} is not served in front of disaggregated "
                                               "engines: only completions, chat/completions and models are",
                                               "type": "invalid_request_error"}}, status_code=404)

        # Hybrid: a POST takes a local slot, or spills when they are all taken; a local-only one takes a slot
        # whatever the load. Anything else (GET /v1/models, say) is served locally, uncounted.
        route: Optional[str] = None
        acquired_local = False
        may_spill = False  # admitted under the limit: it could spill if no engine can be reached
        if tracker is not None and request.method == "POST":
            if wants_local_only(request.headers):
                tracker.acquire_local_pinned()
                route, acquired_local = "local", True
            elif tracker.try_acquire_local(local_limit_now()):
                route, acquired_local, may_spill = "local", True, True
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
        replica: Optional[int] = None  # the replica holding a slot for this request (replicas only)
        replica_epoch = 0
        replica_answered = False  # it answered 2xx: its engine has the prompt's prefix
        tried: List[int] = []
        prompt = Prompt()
        pd_phase: Optional[str] = None  # the disaggregated engine a request was last sent to: prefill or decode
        pd_decode: Optional[Tuple[Balancer, int]] = None  # the decode slot it holds until it ends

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
                if pd_decode is not None:
                    pd_decode[0].release(pd_decode[1])
                if replica is not None and bal is not None:
                    bal.release(replica)
                    if replica_answered:
                        bal.answered(replica, prompt, replica_epoch)
                    elif prompt.ends:
                        bal.unspend(replica, prompt, replica_epoch)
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
                body = _ask_for_usage(body)  # a spilled request is sent as these bytes
                if parsed is not None:
                    parsed = _with_usage(parsed) or parsed

            def local_headers() -> Dict[str, str]:
                drop = HOP_BY_HOP | ({PRIVACY_HEADER} if tracker is not None else set())
                return {k: v for k, v in request.headers.items() if k.lower() not in drop}

            def build_engine() -> httpx.Request:
                """The request to the one engine (not used with replicas)."""
                return state["client"].build_request(request.method, f"/v1/{norm}", content=body,
                                                     headers=local_headers(), params=request.query_params)

            async def on_pool(phase: str, pool_urls: List[str], about: Prompt,
                              send: Callable[[str], Awaitable[httpx.Response]]
                              ) -> Tuple[Balancer, int, int, httpx.Response]:
                """`send` to the engine of the pool its balancer picks: (the balancer, the engine, its epoch when sent,
                the response), with a slot taken on that engine for the caller to release. An engine whose connection
                fails (so it never saw the request) is marked down and the next one tried; when every one has failed,
                the last failure is raised."""
                pool = pd_balancer(phase, pool_urls)
                refused: List[int] = []
                while True:
                    i = pool.choose(about, exclude=refused)
                    epoch = pool.epoch(i)
                    try:
                        resp = await send(pool_urls[i])
                    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                        pool.release(i)
                        pool.mark_down(i)
                        refused.append(i)
                        if len(refused) == len(pool_urls):
                            raise
                        logger.warning("%s engine %d unreachable (%s); sending the request to another", phase, i, exc)
                        continue
                    except BaseException:
                        pool.release(i)
                        raise
                    pool.reached(i)
                    return pool, i, epoch, resp

            async def send_pd(local: httpx.AsyncClient) -> httpx.Response:
                """The request split over the disaggregated engines: the prefill engine's KV cache, then the decode
                engine's reply (or the prefill engine's, if it refused). In each pool an engine that cannot be reached
                is left out, as a replica is. GET /v1/models goes to the first decode engine that can be reached."""
                nonlocal pd_phase, pd_decode
                pre_urls, dec_urls = _pd_urls(prefills), _pd_urls(decodes)
                if parsed is None:
                    pd_phase = "decode"
                    failure: Exception = httpx.ConnectError("no decode engine is running")
                    for url in dec_urls:
                        try:
                            return await local.send(local.build_request(request.method, f"{url}/v1/{norm}",
                                                                        headers=local_headers(),
                                                                        params=request.query_params), stream=True)
                        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                            failure = exc
                    raise failure
                request_body: Dict[str, Any] = parsed  # for the senders below
                for phase, pool_urls in (("prefill", pre_urls), ("decode", dec_urls)):
                    if not pool_urls:  # a supervisor's pool, between its engines: none can be reached
                        pd_phase = phase
                        raise httpx.ConnectError(f"no {phase} engine is running")
                if pd_balancer("decode", dec_urls).share_up(1) == 0:
                    # Every decode engine refused its last connection, lately: a prefill now would only leave its KV
                    # cache on the prefill engine until the transfer times out. One is tried again once left out long
                    # enough (DOWN_S).
                    pd_phase = "decode"
                    raise httpx.ConnectError("no decode engine can be reached")
                # One request id for both halves; only the client's credentials besides.
                headers = {"X-Request-Id": request.headers.get("x-request-id") or uuid.uuid4().hex}
                if request.headers.get("authorization"):
                    headers["Authorization"] = request.headers["authorization"]
                cached = Prompt()
                if len(pre_urls) > 1:  # its prefix decides only among several; a large body is digested off the loop
                    cached = (read_prompt(body) if len(body) < BIG_BODY
                              else await anyio.to_thread.run_sync(read_prompt, body))
                pd_phase = "prefill"
                pre_bal, p, epoch, pre = await on_pool(
                    "prefill", pre_urls, cached,
                    lambda url: local.post(f"{url}/v1/{norm}", json=prefill_request_body(request_body),
                                           headers=headers))
                pre_bal.release(p)  # read whole: its slot ends here
                if pre.status_code != 200:
                    logger.warning("prefill engine returned HTTP %d: %s", pre.status_code, pre.text[:300])
                    return pre
                try:
                    handed: Any = pre.json()
                    problem = "JSON that is not an object"
                except ValueError:
                    handed, problem = None, "a non-JSON response"
                if not isinstance(handed, dict):  # no KV handle to give the decode engine
                    logger.warning("prefill/decode front end: prefill engine returned %s", problem)
                    return httpx.Response(502, json={"error": {"message": f"prefill engine returned {problem}",
                                                               "type": "upstream_error"}})
                pre_bal.answered(p, cached, epoch)  # that engine now holds the prompt's prefix
                pd_phase = "decode"  # any decode engine can pull the KV cache: the handle names the prefill engine
                dec_bal, d, _, resp = await on_pool(
                    "decode", dec_urls, Prompt(),
                    lambda url: local.send(local.build_request("POST", f"{url}/v1/{norm}",
                                                               json=decode_request_body(request_body, handed),
                                                               headers=headers), stream=True))
                pd_decode = (dec_bal, d)
                return resp

            async def send_local(built: Optional[httpx.Request]) -> httpx.Response:
                """Send the request to the engine (`built`, if it was built already), to the replica the balancer
                picks (a replica whose connection fails, so its engine never saw the request, is marked down and the
                next one tried), or over the disaggregated engines."""
                nonlocal replica, replica_epoch, prompt
                local: httpx.AsyncClient = state["client"]
                if pd:
                    return await send_pd(local)
                if bal is None:
                    return await local.send(built if built is not None else build_engine(), stream=True)
                headers = local_headers()
                if request.method == "POST":  # a large body (images) is digested off the event loop
                    ends = bal.routing == "sticky"
                    prompt = (read_prompt(body, ends) if len(body) < BIG_BODY
                              else await anyio.to_thread.run_sync(read_prompt, body, ends))
                while True:
                    replica = bal.choose(prompt, exclude=tried)
                    replica_epoch = bal.epoch(replica)
                    try:
                        return await local.send(local.build_request(
                            request.method, f"{urls[replica]}/v1/{norm}", content=body, headers=headers,
                            params=request.query_params), stream=True)
                    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                        # Down or restarting: its cache is empty, and the request never reached it, so another
                        # replica can take it. One that did reach its engine (a read timeout, a dropped connection)
                        # is never resent: it fails below.
                        bal.release(replica)
                        bal.mark_down(replica)
                        tried.append(replica)
                        replica = None
                        if len(tried) == len(urls):
                            raise
                        logger.warning("replica %d unreachable (%s); sending the request to another", tried[-1], exc)

            def build_spill() -> httpx.Request:
                assert spillover is not None
                remote: httpx.AsyncClient = state["spillover_client"]
                return remote.build_request(
                    request.method, spillover.endpoint_path(norm),
                    content=spill_body(body, spillover),
                    headers=spillover_headers(request.headers, spillover),
                    params=spillover.query_params)  # the URL's own query, never the client's

            # Built before the watch counts the request, so one that cannot be built (a 500) is not counted.
            spill_req = build_spill() if route == "spillover" and spillover is not None else None
            engine_req = build_engine() if bal is None and not pd and spill_req is None else None
            started = time.perf_counter()
            if watch is not None:
                watch.began()
                watch_began = True
            async def try_spill(spill: httpx.Request, local_after: bool = True) -> Optional[httpx.Response]:
                """Send the request to the spillover API: its response, or None when it refused it before replying
                (counted, logged, and the overflow paused as due), for the caller to serve it locally, or with
                `local_after` false (no local engine could be reached for it) to fail it."""
                assert spillover is not None and tracker is not None
                refusal: Optional[str] = None
                rejected = False  # the remote would not take this one request: nothing pauses
                pause_s = refusal_pause_s(None)
                pause_path: Optional[str] = None  # a 404 pauses only its own path
                resp: Optional[httpx.Response] = None
                try:
                    resp = await state["spillover_client"].send(spill, stream=True)
                    status = resp.status_code
                    if refused_by_remote(status):
                        hint = error_hint(await _read_head(resp), spillover)
                        refusal = f"HTTP {status}" + (f": {hint}" if hint else "")
                        rejected = status in REQUEST_REJECTIONS
                        pause_s = refusal_pause_s(status, resp.headers.get("retry-after"))
                        pause_path = norm if status == 404 else None
                        await resp.aclose()
                        resp = None
                except httpx.HTTPError as exc:
                    refusal = scrub_secret(str(exc) or type(exc).__name__, spillover)
                if refusal is not None:
                    # Nothing has reached the client yet: serve it locally, past the limit, rather than fail it; after
                    # a refusal of the remote's own (not of this request), keep the next overflow local for a while
                    # instead of asking again.
                    if rejected:
                        if tracker.rejected(norm):
                            logger.warning("the spillover API would not take a request to /v1/%s (%s); %s, as any "
                                           "other it will not take will be, while the rest still spill (said at most "
                                           "once a minute; a field the remote refuses can be left out of spilled "
                                           "requests with --spillover-omit, or set with --spillover-set)", norm,
                                           refusal, "it was served locally" if local_after
                                           else "no local engine could be reached for it either, so it failed")
                    elif tracker.refused(pause_s, pause_path):
                        logger.warning("the spillover API refused a request to /v1/%s (%s); %s overflow is served "
                                       "locally for the next %.0f s", norm, refusal,
                                       f"/v1/{norm}" if pause_path else "all", pause_s)
                return resp

            if route == "spillover" and tracker is not None:
                assert spill_req is not None
                upstream = await try_spill(spill_req)
                if upstream is None:
                    tracker.acquire_local_fallback()
                    route, acquired_local = "local", True
            if upstream is None:
                try:
                    upstream = await send_local(engine_req)
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    # No engine could be reached, so none got it: a request admitted under the limit may spill, as one
                    # past it would. Otherwise (local-only, or the remote refused lately) it fails as it always did.
                    if not (may_spill and tracker is not None and not tracker.spilling_paused(norm)):
                        raise
                    tracker.release_local()
                    acquired_local, route = False, "spillover"
                    if time.monotonic() - state["unreached_warned_at"] >= 60.0:
                        state["unreached_warned_at"] = time.monotonic()
                        logger.warning("no local engine could be reached for /v1/%s (%s); such requests spill "
                                       "(said at most once a minute)", norm, scrub_secret(str(exc), None))
                    upstream = await try_spill(build_spill(), local_after=False)
                    if upstream is None:  # refused too: the local failure is the answer
                        route = "local"
                        raise exc
                else:
                    if replica is not None and bal is not None:
                        bal.reached(replica)
                    replica_answered = replica is not None and 200 <= upstream.status_code < 300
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
            failed = replica if replica is not None else (tried[-1] if tried else None)
            where = f"replica {failed}" if bal is not None and route != "spillover" and failed is not None \
                else f"{pd_phase} engine" if pd_phase is not None and route != "spillover" else "backend"
            logger.warning("upstream error (%s): %s", where, detail)
            status = 504 if isinstance(exc, httpx.TimeoutException) else 502
            return JSONResponse({"error": {"message": f"{where} unavailable: {detail}", "type": "upstream_error"}},
                                status_code=status, headers={"X-Rigtune-Route": route} if route is not None else None)
        except BaseException:
            req_ok = False
            await finish()
            raise

    return app
