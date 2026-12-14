"""Opt-in limits at the public ASGI boundary of `rigtune serve`: admission control with a bounded, ordered wait
queue, an idle timeout between streamed chunks, a request-body cap and read timeout, and a bearer API key.

Every limit is off unless asked for, and with all of them off `rigtune serve` does not install this middleware, so
it serves exactly as it did before they existed: no request is refused, delayed or cut short by rigtune itself.

The wait queue is ordered by class. A request that continues a conversation (its history holds an assistant turn or a
tool call or result) is a `followup`, one marked `X-Rigtune-Priority: background` is `background`, and the rest are
`interactive`; the header may also name either of the other two, and is trusted. A follow-up ranks as if it had
arrived FOLLOWUP_BONUS_S earlier and a background request as if BACKGROUND_PENALTY_S later, so an agent's next step
goes ahead of new conversations and bulk work. That is a trade: under a steady stream of follow-ups a new
conversation waits longer than it would in arrival order, past the queue timeout if the queue is long. Background
requests hold at most a share of the slots, even when the rest are idle, and give up their places in a full queue
to anything else. `order="fifo"` serves in arrival order, as before; classes are then only counted.

Only the header decides whether a request may take a free slot (background or not); the body decides its place in
the queue. A request admitted at once is read after admission, and one that waits reads its body while it waits;
but in priority order a headerless request that has to wait is read whole before it queues (its body sets its
place), within --queue-timeout, at most as many at once as the queue holds, and never when nothing its body could
say would get it into a full queue. It then queues from the moment its body is in: an upload is not time waited."""
from __future__ import annotations

import collections
import heapq
import hmac
import itertools
import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple, Union

import anyio
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

DEFAULT_QUEUE_FACTOR = 2  # --queue defaults to this many waiting requests per admitted one
DEFAULT_QUEUE_TIMEOUT_S = 30.0

CLASSES = ("followup", "interactive", "background")
ORDERS = ("priority", "fifo")
PRIORITY_HEADER = b"x-rigtune-priority"
# A follow-up ranks as if it had come this much earlier, a background request this much later: an agent's next step
# passes new conversations that arrived up to 10 s before it, and bulk work yields to new conversations up to 10 s
# newer and follow-ups up to 20 s newer. In a simulation of open-loop agent tasks (benchmarks/sim_admission.py) a
# 30 s bonus gained more on average but held new tasks' first steps near the 30 s queue timeout.
FOLLOWUP_BONUS_S = 10.0
BACKGROUND_PENALTY_S = 10.0
DEFAULT_BACKGROUND_SHARE = 0.5  # of --max-in-flight: below the limit, batch interference is what hurts
WAIT_SAMPLES = 2048  # queue waits kept per class for /rigtune/scheduler


@dataclass(frozen=True)
class ServingLimits:
    max_in_flight: Optional[int] = None  # inference requests (POST /v1/*) served at once; None = no limit
    queue: Optional[int] = None  # requests that may wait for a slot; None = DEFAULT_QUEUE_FACTOR x max_in_flight
    queue_timeout: float = DEFAULT_QUEUE_TIMEOUT_S  # how long a queued request waits before a 429
    idle_timeout: Optional[float] = None  # seconds a streamed reply may go without a chunk; None = no limit
    max_body_bytes: Optional[int] = None  # None = no cap
    body_timeout: Optional[float] = None  # seconds to receive the whole request body; None = no limit
    api_key: Optional[str] = None
    order: str = "priority"  # how the queue is served: "priority" (by class, then arrival) or "fifo"
    background_share: float = DEFAULT_BACKGROUND_SHARE  # of max_in_flight that background requests may hold

    def __post_init__(self) -> None:
        for name in ("max_in_flight", "max_body_bytes"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name.replace('_', '-')} must be at least 1")
        if self.queue is not None and self.queue < 0:
            raise ValueError("queue must not be negative")
        if self.order not in ORDERS:
            raise ValueError(f"queue-order must be one of {', '.join(ORDERS)}, not {self.order!r}")
        if not (math.isfinite(self.background_share) and 0 < self.background_share <= 1):
            raise ValueError("background-share must be above 0 and at most 1")
        for name in ("queue_timeout", "idle_timeout", "body_timeout"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name.replace('_', '-')} must be a finite number of seconds above 0")

    @property
    def active(self) -> bool:
        return any(v is not None for v in (self.max_in_flight, self.idle_timeout, self.max_body_bytes,
                                           self.body_timeout, self.api_key or None))

    @property
    def waiting_room(self) -> int:
        if self.max_in_flight is None:
            return 0
        return self.queue if self.queue is not None else DEFAULT_QUEUE_FACTOR * self.max_in_flight

    @property
    def background_slots(self) -> int:
        """Slots background requests may hold at once: all of them in arrival order, else their share (at least 1)."""
        if self.max_in_flight is None:
            return 0
        if self.order == "fifo":
            return self.max_in_flight
        return max(1, math.floor(self.background_share * self.max_in_flight + 1e-9))  # 0.57 x 100 is 57

    def describe(self) -> List[str]:
        out = []
        if self.max_in_flight is not None:
            out.append(f"{self.max_in_flight} inference requests at once, {self.waiting_room} more waiting up to "
                       f"{self.queue_timeout:g} s, then 429")
            out.append("the queue in arrival order" if self.order == "fifo" else
                       f"the queue in priority order (follow-ups first, background last, background on at most "
                       f"{self.background_slots} of the {self.max_in_flight} slots)")
        if self.idle_timeout is not None:
            out.append(f"streams closed after {self.idle_timeout:g} s without a chunk")
        if self.max_body_bytes is not None:
            out.append(f"request bodies up to {self.max_body_bytes / 2**20:g} MiB")
        if self.body_timeout is not None:
            out.append(f"request bodies received within {self.body_timeout:g} s")
        if self.api_key:
            out.append("a bearer API key on every route but /health")
        return out


def measured_in_flight(profile: Any) -> int:
    """--max-in-flight measured: the busiest concurrency at which the calibrated pick met its constraints
    (Profile.served_concurrency), capped by what the engines can batch (each engine's batch x engines), since a
    request beyond that waits inside the engine anyway. Without a measured level, the batch capacity."""
    engines = max(1, int(getattr(profile, "replicas", 1) or 1))
    disagg = getattr(profile, "disagg", None)
    if disagg is not None:  # the decode engines hold the requests in flight
        engines = len(getattr(disagg, "decode_pool", None) or [getattr(disagg, "decode_gpu", 0)])
    batch = (disagg.decode.batch if disagg is not None else profile.config.batch) or 1
    capacity = batch * engines
    measured = getattr(profile, "served_concurrency", None)
    return max(1, min(measured, capacity)) if measured else capacity


# Words a continuation's body must hold: a body with none of them is not parsed to classify it.
_CONTINUATION_MARKS = (b"assistant", b"tool", b"function", b"previous_response_id", b"_call", b"reasoning",
                       b"item_reference", b"mcp_")
# Responses input items that are not a turn of the conversation's own text: a message, or a content part given
# where a message would be. Any other item (a tool call or its output, reasoning, a reference) continues one.
_FIRST_TURN_ITEMS = ("message", "input_text", "input_image", "input_file", "input_audio")


def header_class(headers: Sequence[Sequence[bytes]], strict: bool = True) -> Optional[str]:
    """The class X-Rigtune-Priority names, or None without one. A value naming no class is a ValueError when
    `strict` (priority order), and ignored otherwise (arrival order, which never used the header)."""
    given = dict((k, v) for k, v in headers).get(PRIORITY_HEADER)
    if given is None:
        return None
    value = given.decode("latin-1").strip().lower()
    if value in CLASSES:
        return value
    if strict:
        raise ValueError(f"X-Rigtune-Priority must be one of {', '.join(CLASSES)}")
    return None


def body_class(body: bytes) -> str:
    """`followup` for a request that continues a conversation (chat messages holding an assistant, tool or function
    turn; Responses input holding an assistant message or any item but a message, such as a tool call or its
    output; or a previous_response_id), else `interactive`. A first request that carries example assistant turns
    counts as a follow-up too."""
    if not any(mark in body for mark in _CONTINUATION_MARKS):
        return "interactive"
    try:
        parsed = json.loads(body)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return "interactive"  # the proxy answers it
    return "followup" if _continues(parsed) else "interactive"


def request_class(headers: Sequence[Sequence[bytes]], body: bytes) -> str:
    """The class a request queues in: its header's (strictly), else its body's."""
    return header_class(headers) or body_class(body)


def _continues(body: Any) -> bool:
    if not isinstance(body, dict):
        return False
    if body.get("previous_response_id"):
        return True
    messages = body.get("messages")
    if isinstance(messages, list) and any(
            isinstance(m, dict) and m.get("role") in ("assistant", "tool", "function") for m in messages):
        return True
    items = body.get("input")
    return isinstance(items, list) and any(
        isinstance(m, dict) and (m.get("role") == "assistant" or m.get("type", "message") not in _FIRST_TURN_ITEMS)
        for m in items)


@dataclass(eq=False)
class _Waiter:
    cls: str
    key: float  # the queue is served lowest key first: arrival, less a follow-up's bonus, plus background's penalty
    seq: int  # ties go to the earlier arrival
    arrived: float
    event: Any  # anyio.Event, set when the waiter is admitted or evicted
    state: str = "waiting"  # waiting | admitted | evicted | timed_out | left
    waited: float = 0.0  # seconds from arrival to admission


@dataclass
class _ClassCounts:
    admitted: int = 0
    queued: int = 0  # admitted after waiting
    refused_full: int = 0
    timed_out: int = 0
    evicted: int = 0
    left: int = 0  # the client went away while it waited
    waits: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=WAIT_SAMPLES))


_ADMITTED = "admitted"
_FULL = "full"


class _Admission:
    """--max-in-flight slots and the queue for them. A freed slot goes straight to the best eligible waiter, so a
    request that arrives meanwhile cannot take it first; a background waiter is eligible while background requests
    hold fewer than their share of slots. In priority order, a newcomer to a full queue takes the place of its worst
    background waiter, if it is not one itself, or else of its worst waiter if it ranks ahead of it; that waiter gets
    429, as does a newcomer that takes no place. In arrival order the newcomer gets the 429.

    Counts per class are kept by the caller's calls: `settle` once a request's class is final (after admission, for
    one whose body had not been read), `refused` for one turned away before it queued."""

    def __init__(self, limits: ServingLimits, clock: Callable[[], float]):
        self.cap = limits.max_in_flight or 1
        self.room = limits.waiting_room
        self.priority = limits.order == "priority"
        self.background_slots = limits.background_slots or self.cap
        self.clock = clock
        self.running = dict.fromkeys(CLASSES, 0)
        self.heaps: Dict[bool, List[Tuple[float, int, _Waiter]]] = {False: [], True: []}  # keyed by background?
        self.live: Set[_Waiter] = set()
        self.counts = {cls: _ClassCounts() for cls in CLASSES}
        self.reading = 0  # requests reading their body before they can queue (priority order)
        self._seq = itertools.count()

    @property
    def in_flight(self) -> int:
        return sum(self.running.values())

    def _may_run(self, cls: str) -> bool:
        return cls != "background" or self.running["background"] < self.background_slots

    def free_for(self, cls: str) -> bool:
        """Whether a request of this class would be admitted at once."""
        return self.in_flight < self.cap and self._may_run(cls)

    def _key(self, cls: str, arrived: float) -> float:
        if not self.priority:
            return arrived
        return arrived - {"followup": FOLLOWUP_BONUS_S, "background": -BACKGROUND_PENALTY_S}.get(cls, 0.0)

    def hopeless(self, arrived: float) -> bool:
        """Whether a foreground request arriving now would be refused whatever its body says: the queue is full, holds
        no background waiter to displace, and its worst waiter ranks ahead of even a follow-up."""
        if len(self.live) < self.room:
            return False
        if any(w.cls == "background" for w in self.live):
            return False
        worst = max(self.live, key=lambda w: (w.key, w.seq), default=None)
        return worst is None or worst.key <= self._key("followup", arrived)

    def arrive(self, cls: str, arrived: float) -> Union[str, _Waiter]:
        """_ADMITTED (a slot is taken), _FULL (refused), or a waiter whose event is set when its turn is decided."""
        if self.free_for(cls):
            self.running[cls] += 1
            return _ADMITTED
        waiter = _Waiter(cls, self._key(cls, arrived), next(self._seq), arrived, anyio.Event())
        if len(self.live) >= self.room:
            victims = [w for w in self.live if w.cls == "background"] if cls != "background" else []
            worst = max(victims or self.live, key=lambda w: (w.key, w.seq), default=None)
            if (not self.priority or worst is None
                    or (not victims and (worst.key, worst.seq) < (waiter.key, waiter.seq))):
                self.refused(cls)
                return _FULL
            self._leave(worst, "evicted")
            worst.event.set()
        self.live.add(waiter)
        heapq.heappush(self.heaps[cls == "background"], (waiter.key, waiter.seq, waiter))
        return waiter

    def refused(self, cls: str) -> None:
        self.counts[cls].refused_full += 1

    def settle(self, held: str, cls: str, waited: float, queued: bool) -> None:
        """An admitted request's class is final: move its slot to that class (a body only tells follow-up from
        interactive, so both are foreground) and count it."""
        if cls != held:
            self.running[held] -= 1
            self.running[cls] += 1
        counts = self.counts[cls]
        counts.admitted += 1
        counts.queued += queued
        counts.waits.append(max(0.0, waited))

    def release(self, cls: str) -> None:
        self.running[cls] -= 1
        while self.in_flight < self.cap:
            waiter = self._best()
            if waiter is None:
                return
            heapq.heappop(self.heaps[waiter.cls == "background"])
            self.live.discard(waiter)
            waiter.state = "admitted"
            waiter.waited = self.clock() - waiter.arrived
            self.running[waiter.cls] += 1
            waiter.event.set()

    def give_up(self, waiter: _Waiter, how: str) -> None:
        """A waiter stops waiting (timed_out or left); its heap entry is skipped when it comes up."""
        if waiter.state == "waiting":
            self._leave(waiter, how)

    def _leave(self, waiter: _Waiter, how: str) -> None:
        waiter.state = how
        self.live.discard(waiter)
        counts = self.counts[waiter.cls]
        setattr(counts, how, getattr(counts, how) + 1)
        background = waiter.cls == "background"
        heap = self.heaps[background]
        if len(heap) > 64 + 2 * len(self.live):  # gone entries a blocked heap never pops: drop them now and then
            self.heaps[background] = [e for e in heap if e[2].state == "waiting"]
            heapq.heapify(self.heaps[background])

    def _top(self, background: bool) -> Optional[_Waiter]:
        heap = self.heaps[background]
        while heap and heap[0][2].state != "waiting":
            heapq.heappop(heap)
        return heap[0][2] if heap else None

    def _best(self) -> Optional[_Waiter]:
        found = [w for w in (self._top(False), self._top(True) if self._may_run("background") else None) if w]
        return min(found, key=lambda w: (w.key, w.seq), default=None)

    def waiting(self, cls: Optional[str] = None) -> int:
        return sum(1 for w in self.live if cls is None or w.cls == cls)

    def snapshot(self, limits: ServingLimits) -> Dict[str, Any]:
        classes = {}
        for cls in CLASSES:
            c = self.counts[cls]
            waits = sorted(c.waits)
            classes[cls] = {
                "in_flight": self.running[cls], "waiting": self.waiting(cls), "admitted": c.admitted,
                "queued": c.queued, "refused_full": c.refused_full, "timed_out": c.timed_out, "evicted": c.evicted,
                "left": c.left,
                # over the admitted requests kept: one turned away is in the counts above, not here
                "queue_wait_p50_s": _rank(waits, 0.50), "queue_wait_p95_s": _rank(waits, 0.95),
                "queue_wait_max_s": round(waits[-1], 3) if waits else None}
        out: Dict[str, Any] = {"enabled": True, "order": limits.order, "max_in_flight": self.cap,
                               "waiting_room": self.room, "queue_timeout_s": limits.queue_timeout,
                               "in_flight": self.in_flight, "waiting": len(self.live),
                               "reading": self.reading}  # bodies being read before they can queue
        if self.priority:
            out.update(background_slots=self.background_slots, followup_bonus_s=FOLLOWUP_BONUS_S,
                       background_penalty_s=BACKGROUND_PENALTY_S)
        out["classes"] = classes
        return out


def _rank(ordered: List[float], q: float) -> Optional[float]:
    """Nearest-rank quantile of sorted values, over the admitted requests kept (an immediate admission waits 0 s)."""
    if not ordered:
        return None
    return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 3)


class ServingMiddleware:
    def __init__(self, app: ASGIApp, limits: ServingLimits, clock: Callable[[], float] = time.monotonic):
        self.app = app
        self.limits = limits
        self.clock = clock
        self.admission = _Admission(limits, clock) if limits.max_in_flight is not None else None

    @property
    def in_flight(self) -> int:
        return self.admission.in_flight if self.admission is not None else 0

    @property
    def waiting(self) -> int:
        return self.admission.waiting() if self.admission is not None else 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        limits = self.limits
        if limits.api_key:
            if path == "/health":  # open for probes, and saying only whether the backend is up
                await self._minimal_health(scope, receive, send)
                return
            headers = list(scope.get("headers", []))
            given = dict(headers).get(b"authorization", b"")
            scheme, _, credentials = given.strip().partition(b" ")
            # The scheme is case-insensitive (RFC 7235); the key itself is compared exactly, in constant time.
            if scheme.lower() != b"bearer" or not hmac.compare_digest(credentials.strip(),
                                                                     limits.api_key.encode()):
                await _error(scope, receive, send, 401, "a valid bearer API key is required",
                             {"www-authenticate": "Bearer"})
                return
            # rigtune's key is for rigtune: the engines behind it are launched without one, so it is not passed on
            # to them, where it could only end up in their logs.
            scope = {**scope, "headers": [(k, v) for k, v in headers if k.lower() != b"authorization"]}
        if self.admission is not None and path == "/rigtune/scheduler" and scope.get("method") == "GET":
            await JSONResponse(self.admission.snapshot(limits))(scope, receive, send)
            return
        body: Optional[bytes] = None
        if limits.max_body_bytes is not None or limits.body_timeout is not None:
            body = await self._read_body(scope, receive, send)
            if body is None:
                return
        if self.admission is not None and scope.get("method") == "POST" and path.startswith("/v1/"):
            try:
                given = header_class(scope.get("headers", []), strict=self.admission.priority)
            except ValueError as exc:
                await _error(scope, receive, send, 400, str(exc))
                return
            await self._admitted(scope, receive, send, body, given)
        else:
            await self._serve(scope, _replay(body, receive) if body is not None else receive, send)

    # ---- admission

    async def _admitted(self, scope: Scope, receive: Receive, send: Send, read: Optional[bytes],
                        given: Optional[str]) -> None:
        """Admit, queue or refuse an inference request, then serve it. `read` is its body when already read (body
        limits, or priority order for a request that has to wait); `given` is the class its header names, if any."""
        admission = self.admission
        assert admission is not None
        arrived = self.clock()
        body = _Body(read)
        known = given or (body_class(read) if read is not None and admission.priority else None)
        cls = known or "interactive"  # until its body says otherwise (follow-up and interactive share eligibility)
        if known is None and admission.priority and not admission.free_for(cls):
            # It has to wait, and its body sets its place: read it first, unless nothing it says could get it in.
            if admission.hopeless(arrived) or admission.reading >= max(1, admission.room):
                admission.refused(cls)
                await _error(scope, receive, send, 429, "inference capacity and its queue are full; retry later",
                             {"retry-after": "1"})
                return
            admission.reading += 1
            whole = in_time = False
            try:
                with anyio.move_on_after(self.limits.queue_timeout):  # a stalled upload must not hold its place
                    whole = await body.read(receive)
                    in_time = True
            finally:
                admission.reading -= 1
            if not in_time:
                admission.counts[cls].timed_out += 1
                await _error(scope, receive, send, 429, f"the request body did not arrive within "
                             f"{self.limits.queue_timeout:g} s while inference capacity was full; retry later",
                             {"retry-after": "1"})
                return
            if not whole:
                admission.counts[cls].left += 1
                return
            cls = known = body_class(body.data)
            arrived = self.clock()  # it queues from now: its upload is neither time waited nor a claim to a place
        got = admission.arrive(cls, arrived)
        if got == _FULL:
            await _error(scope, receive, send, 429, "inference capacity and its queue are full; retry later",
                         {"retry-after": "1"})
            return
        queued, waited = False, self.clock() - arrived
        if isinstance(got, _Waiter):
            try:
                gone = await self._wait(got, body, receive)
            except BaseException:  # cancelled while waiting (the server shutting down): give back what it holds
                if got.state == "admitted":
                    admission.release(cls)
                admission.give_up(got, "left")
                raise
            if got.state == "evicted":
                if not gone:
                    await _error(scope, receive, send, 429, "a request ahead in priority took this request's place "
                                 "in the full queue; retry later", {"retry-after": "1"})
                return
            if got.state != "admitted":
                admission.give_up(got, "left" if gone else "timed_out")
                if not gone:
                    await _error(scope, receive, send, 429, f"waited {self.limits.queue_timeout:g} s for "
                                 "inference capacity; retry later", {"retry-after": "1"})
                return
            if gone:  # admitted as the client went away: the slot goes to the next waiter
                admission.release(cls)
                return
            queued, waited = True, got.waited
        held = cls
        try:
            if not await body.read(receive):  # the rest of a body not yet read whole, now that it holds a slot
                admission.counts[held].left += 1
                return
            final = known or body_class(body.data)
            admission.settle(held, final, waited, queued)
            held = final
            await self._serve(scope, _replay(bytes(body.data), receive), send)
        finally:
            admission.release(held)

    async def _wait(self, waiter: _Waiter, body: "_Body", receive: Receive) -> bool:
        """Wait for the waiter's turn to be decided, at most the queue timeout, reading its body meanwhile if it has
        not been read; True if the client went away. Once the body has been read, the only message a server sends
        a request is its disconnect."""
        gone = False
        with anyio.move_on_after(self.limits.queue_timeout):
            async with anyio.create_task_group() as tg:
                async def watch() -> None:
                    nonlocal gone
                    if not await body.read(receive) or (await receive())["type"] == "http.disconnect":
                        gone = True
                        tg.cancel_scope.cancel()

                tg.start_soon(watch)
                await waiter.event.wait()
                tg.cancel_scope.cancel()
        return gone

    # ---- the request body

    async def _read_body(self, scope: Scope, receive: Receive, send: Send) -> Optional[bytes]:
        cap = self.limits.max_body_bytes
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            declared = -1
        if declared < 0:
            await _error(scope, receive, send, 400, "invalid Content-Length")
            return None
        if cap is not None and declared > cap:
            await _error(scope, receive, send, 413, "request body exceeds the configured size limit")
            return None
        body = bytearray()
        try:
            with anyio.fail_after(self.limits.body_timeout):  # None: no limit
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return None
                    body.extend(message.get("body", b""))
                    if cap is not None and len(body) > cap:  # a chunked upload declares no length
                        await _error(scope, receive, send, 413, "request body exceeds the configured size limit")
                        return None
                    if not message.get("more_body", False):
                        return bytes(body)
        except TimeoutError:
            await _error(scope, receive, send, 408, f"the request body did not arrive within "
                         f"{self.limits.body_timeout:g} s")
            return None

    # ---- the response

    async def _serve(self, scope: Scope, receive: Receive, send: Send) -> None:
        idle = self.limits.idle_timeout
        if idle is None:
            await self.app(scope, receive, send)
            return
        # The clock starts at a stream's first chunk of body, not at its headers: engines send headers at once and
        # the first token after queueing and prefill, which can take as long as a prompt needs and is not a stall.
        # It is stamped once a chunk has been sent, and not judged while a send is under way, so a client that reads
        # slowly does not count against the engine.
        state: Dict[str, Any] = {"stream": False, "armed": False, "done": False, "sending": False,
                                 "last": self.clock()}

        async def tracked(message: Message) -> None:
            if message["type"] == "http.response.start":
                kinds = [v for k, v in message.get("headers", []) if k.lower() == b"content-type"]
                state["stream"] = any(b"text/event-stream" in v for v in kinds)
            state["sending"] = True
            try:
                await send(message)
            finally:
                state["sending"] = False
            if message["type"] == "http.response.body":
                if not message.get("more_body", False):
                    state["done"] = True
                elif message.get("body"):
                    state["armed"] = True
            state["last"] = self.clock()

        timed_out = False
        error: Optional[Exception] = None
        async with anyio.create_task_group() as tg:
            async def run() -> None:
                nonlocal error
                try:
                    await self.app(scope, receive, tracked)
                except Exception as exc:  # re-raised below as itself, not wrapped in the task group's exception group
                    error = exc
                finally:
                    tg.cancel_scope.cancel()

            async def watch() -> None:
                nonlocal timed_out
                while True:
                    # Only between a stream's chunks: a whole reply, or the wait for a stream's first chunk, has no
                    # idle time to judge, since a long prefill or a long answer is not a stalled one.
                    judged = state["stream"] and state["armed"] and not state["done"] and not state["sending"]
                    wait = state["last"] + idle - self.clock() if judged else idle
                    if judged and wait <= 0:
                        timed_out = True
                        tg.cancel_scope.cancel()
                        return
                    await anyio.sleep(max(wait, 0.01))

            tg.start_soon(run)
            tg.start_soon(watch)
        if error is not None:
            raise error
        if timed_out and not state["done"]:
            logger.warning("closed a stream that sent nothing for %g s (--idle-timeout)", idle)
            event = {"error": {"message": f"the stream sent nothing for {idle:g} s and was closed",
                               "type": "timeout", "code": "idle_timeout"}}
            await send({"type": "http.response.body", "body": b"data: " + json.dumps(event).encode() + b"\n\n",
                        "more_body": False})

    async def _minimal_health(self, scope: Scope, receive: Receive, send: Send) -> None:
        """/health with an API key configured: whether the backend is alive and ready, and nothing else (no pid,
        upstream address or error text, which the full body carries for a local operator)."""
        status, chunks = 200, []

        async def capture(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self.app(scope, receive, capture)
        try:
            body = json.loads(b"".join(chunks))
        except ValueError:
            body = {}
        found = body.get("backend") if isinstance(body, dict) else None
        backend: Dict[str, Any] = found if isinstance(found, dict) else {}
        alive = bool(backend.get("alive", status == 200))
        minimal = {"status": "ok" if status == 200 else "degraded", "alive": alive,
                   "ready": bool(backend.get("ready", alive)) and status == 200}
        await JSONResponse(minimal, status_code=status)(scope, receive, send)


class _Body:
    """A request body read in parts: some while it waits, the rest once admitted. Cancelling a read between
    messages loses nothing; a server's receive gives up no message it was cancelled waiting for."""

    def __init__(self, read: Optional[bytes]):
        self.data = bytearray(read or b"")
        self.done = read is not None

    async def read(self, receive: Receive) -> bool:
        """Read the rest; False if the client disconnected first."""
        while not self.done:
            message = await receive()
            if message["type"] == "http.disconnect":
                return False
            self.data.extend(message.get("body", b""))
            self.done = not message.get("more_body", False)
        return True


def _replay(body: bytes, receive: Receive) -> Receive:
    """The request's receive, with the body already read delivered first."""
    delivered = False

    async def replay() -> Message:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay


async def _error(scope: Scope, receive: Receive, send: Send, status: int, message: str,
                 headers: Optional[Dict[str, str]] = None) -> None:
    response = JSONResponse({"error": {"message": message, "type": "serving_limit_error"}}, status_code=status,
                            headers=headers)
    await response(scope, receive, send)
