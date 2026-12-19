"""Which replica should take a request: the one that already holds its prompt prefix, unless that one is busier.

Each replica's engine keeps a prefix cache. A balancer that ignores it computes a conversation's history again on
whichever GPU the next turn lands on. One that only follows it piles every request that shares a system prompt onto
the replica that served the first one: the others never compute that prompt, so they never look warm. So every replica
is scored the same way, the prompt tokens it would compute, minus the ones it is expected to hold, plus a fixed cost for
each request it already has in flight, and no replica may run further ahead of the least busy one than a small bound
(max_ahead). The cheapest replica within the bound wins; ties go round robin, so idle replicas still alternate. The
bound sends the overflow of a warm replica to the others, which then hold the shared prefix too.

A request waiting in an engine's own queue counts twice: the front end's in-flight count cannot tell a running request
from one the engine has queued (out of KV cache or batch slots), and the engine's /metrics can. The front end polls
it (POLL_S); a reading older than READING_FRESH_S is ignored, so an engine that stops answering never keeps a stale
queue. vLLM serves these gauges, updated as it schedules (unless started with --disable-log-stats). SGLang serves
/metrics only when started with --enable-metrics, which rigtune does not pass, so its replicas get no readings, and
when it does serve them its queue gauge is updated only every few dozen decode steps.

What a replica holds is a guess. The directory remembers, per replica, the prompts it answered (2xx) recently, as keyed
digests of 256-character blocks of a canonical form of the request (never the text; the key is random per process).
The engine evicts on its own, so an entry also expires after a while, and a replica's entries are dropped when it
cannot be reached. A wrong guess costs little: the load term and the bound keep the replicas level.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

BLOCK_CHARS = 256  # about 64 tokens
MAX_BLOCKS = 512  # digests up to about 32k tokens of prompt; a longer one is scored on its first 32k
CHARS_PER_TOKEN = 4
# The cost of one more request in flight on a replica, in prompt tokens it would compute. Larger keeps a conversation
# on its replica under more load; smaller spreads sooner. A starting point, not a measured value.
LOAD_TOKENS = 1024
TTL_S = 600.0
MAX_ENTRIES = 16384  # per replica: about 1M tokens of distinct prefixes
DOWN_S = 5.0  # a replica that could not be reached is left out for this long
BIG_BODY = 256 * 1024  # bytes: a request body this large is digested in a worker thread
AHEAD_MIN = 2  # a replica may run this many requests ahead of the least busy one,
AHEAD_SHARE = 0.25  # or this share of the average load per replica, if that is more
# `sticky` routing's bound, for a request that continues a prompt the replica answered. With few requests in flight and
# long conversations waiting on their tools, the bound above moves a 40k-token history for two extra requests. A new
# conversation keeps the bound above, whatever system prompt it shares, or a few users would all sit on one replica. The
# cost per request in flight still applies. Simulated only (benchmarks/sim_cache_levels.py): not the default until a GPU
# has measured it.
STICKY_AHEAD_MIN = 8
STICKY_AHEAD_SHARE = 1.0
ROUTINGS = ("balanced", "sticky")
POLL_S = 1.0  # how often the front end reads each replica's /metrics (each read costs vLLM's API server a few ms)
READING_FRESH_S = 3.0  # an engine reading older than this is ignored

_METRIC = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)")
_RUNNING = ("vllm:num_requests_running", "sglang:num_running_reqs")
_WAITING = ("vllm:num_requests_waiting", "sglang:num_queue_reqs")
_KV_USE = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage")

_KEY = os.urandom(16)


@dataclass(frozen=True)
class EngineReading:
    """What an engine's /metrics says about its load: requests running, requests queued, KV cache in use (0-1)."""

    running: int
    waiting: int
    kv_usage: Optional[float] = None


def read_engine_metrics(text: str) -> Optional[EngineReading]:
    """An EngineReading from vLLM's or SGLang's Prometheus text (summed over label sets, the largest KV use), or None
    when it carries neither running nor waiting counts."""
    running = waiting = 0.0
    kv: Optional[float] = None
    found = False
    for line in text.splitlines():
        if not line.startswith(("vllm:num_requests_", "vllm:kv_cache", "vllm:gpu_cache", "sglang:")):
            continue  # the other few hundred lines, cheaply
        m = _METRIC.match(line)
        if m is None:
            continue
        try:
            value = float(m.group(2))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        name = m.group(1)
        if name in _RUNNING:
            running, found = running + value, True
        elif name in _WAITING:
            waiting, found = waiting + value, True
        elif name in _KV_USE:
            kv = value if kv is None else max(kv, value)
    if not found or not (math.isfinite(running) and math.isfinite(waiting)):
        return None
    return EngineReading(max(0, round(running)), max(0, round(waiting)), kv)


@dataclass(frozen=True)
class Prompt:
    """A request's prompt as the balancer sees it: cumulative block digests and a token estimate, and for sticky routing
    a digest of everything up to the end of each message."""

    blocks: Tuple[bytes, ...] = ()
    tokens: int = 0
    ends: Tuple[bytes, ...] = ()


def _text(body: Mapping[str, Any], limit: int = MAX_BLOCKS * BLOCK_CHARS) -> str:
    """A canonical form of what the engine reads first: the model, tools and system instructions, then each message
    (or the prompt), each as sorted JSON so no two different requests read alike. Stops after `limit` characters."""
    head = {k: body[k] for k in ("model", "tools", "system", "instructions") if k in body}
    messages = body.get("messages")
    if isinstance(messages, list):
        items: List[Any] = messages
    elif "prompt" in body:
        items = [{"prompt": body["prompt"]}]
    elif "input" in body:
        items = [{"input": body["input"]}]
    else:
        return ""
    parts = [json.dumps(head, sort_keys=True, ensure_ascii=False)]
    n = len(parts[0])
    for item in items:
        if n >= limit:
            break
        parts.append(json.dumps(item, sort_keys=True, ensure_ascii=False))
        n += len(parts[-1]) + 1
    return "\n".join(parts)[:limit]


def _ends(body: Mapping[str, Any]) -> Tuple[bytes, ...]:
    """Per message, a digest of the prompt up to and with it, however long: a conversation's next request holds the last
    one's messages and more. Blocks cannot tell that apart from a shared system prompt: a short question ends inside
    one, and they stop at MAX_BLOCKS. None for a prompt that is not a list of messages."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        messages = body.get("input")
    if not isinstance(messages, list):
        return ()
    h = hashlib.blake2b(key=_KEY, digest_size=8)
    out: List[bytes] = []
    for item in [{k: body[k] for k in ("model", "tools", "system", "instructions") if k in body}, *messages]:
        h.update(json.dumps(item, sort_keys=True).encode() + b"\n")  # ASCII, so any text encodes
        out.append(h.digest())
    return tuple(out[1:])


def read_prompt(raw: bytes, ends: bool = False) -> Prompt:
    """Digest a request body's prompt, with each message's end if asked. Anything that is not a JSON object with a
    prompt gives an empty Prompt."""
    if not raw:
        return Prompt()
    try:
        body = json.loads(raw)
        text = _text(body) if isinstance(body, dict) else ""
        marks = _ends(body) if ends and text else ()
    except (ValueError, UnicodeDecodeError, RecursionError):
        return Prompt()
    if not text:
        return Prompt()
    h = hashlib.blake2b(key=_KEY, digest_size=8)
    blocks: List[bytes] = []
    for i in range(len(text) // BLOCK_CHARS):
        h.update(text[i * BLOCK_CHARS:(i + 1) * BLOCK_CHARS].encode("utf-8", "surrogatepass"))
        blocks.append(h.digest())  # cumulative: block i's digest covers blocks 0..i
    return Prompt(tuple(blocks), -(-len(text) // CHARS_PER_TOKEN), marks)


class PrefixDirectory:
    """Per replica, the prompt blocks it answered recently (least recently used first). Thread-safe."""

    def __init__(self, n: int, ttl_s: float = TTL_S, max_entries: int = MAX_ENTRIES,
                 clock: Callable[[], float] = time.monotonic):
        self._seen: List[OrderedDict[bytes, float]] = [OrderedDict() for _ in range(n)]
        self._ends: List[OrderedDict[bytes, float]] = [OrderedDict() for _ in range(n)]  # where each prompt ended
        self._spent: List[OrderedDict[bytes, float]] = [OrderedDict() for _ in range(n)]  # ends spent by in-flight turns
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()

    def cached_tokens(self, prompt: Prompt) -> List[int]:
        """Per replica, the prompt tokens it is expected to hold: its longest remembered prefix of this prompt."""
        if not prompt.blocks:
            return [0] * len(self._seen)
        cutoff = self._clock() - self.ttl_s
        out = []
        with self._lock:
            for seen in self._seen:
                # Digests are cumulative, so block k remembered means the prefix up to k was computed there, even if
                # a shorter block has since been dropped: look from the longest down.
                n = next((k + 1 for k in range(len(prompt.blocks) - 1, -1, -1)
                          if seen.get(prompt.blocks[k], cutoff - 1.0) >= cutoff), 0)
                out.append(n * BLOCK_CHARS // CHARS_PER_TOKEN)
        return out

    def record(self, i: int, prompt: Prompt) -> None:
        """Replica i has answered this prompt."""
        if not prompt.blocks:
            return
        now = self._clock()
        with self._lock:
            seen = self._seen[i]
            for b in prompt.blocks:
                seen[b] = now
                seen.move_to_end(b)
            while len(seen) > self.max_entries:
                seen.popitem(last=False)
            if not prompt.ends:
                return
            for prior in prompt.ends[:-1]:  # superseded turns: clear from every replica (including migrations)
                for other_ends, other_spent in zip(self._ends, self._spent):
                    other_ends.pop(prior, None)
                    other_spent.pop(prior, None)
            ends = self._ends[i]
            ends[prompt.ends[-1]] = now
            ends.move_to_end(prompt.ends[-1])
            while len(ends) > self.max_entries:
                ends.popitem(last=False)

    def continued(self, prompt: Prompt) -> List[Optional[bytes]]:
        """Per replica, the end of the longest prompt it answered that this one goes on from with more messages, or None.
        The same prompt again, or one that shares only a system prompt, is not a conversation coming back."""
        cutoff = self._clock() - self.ttl_s
        with self._lock:
            return [next((b for b in reversed(prompt.ends[:-1]) if ends.get(b, cutoff - 1.0) >= cutoff), None)
                    for ends in self._ends]

    def spend(self, i: int, end: bytes) -> None:
        """A request now goes on from `end` on replica i: no other does, until that one is answered."""
        with self._lock:
            ts = self._ends[i].pop(end, None)
            if ts is not None:
                spent = self._spent[i]
                spent[end] = ts
                spent.move_to_end(end)
                while len(spent) > self.max_entries:
                    spent.popitem(last=False)

    def unspend(self, i: int, prompt: Prompt) -> None:
        """Restore the turn end a failed request spent on replica i so a retry can still find its warm cache."""
        if not prompt.ends:
            return
        cutoff = self._clock() - self.ttl_s
        with self._lock:
            spent = self._spent[i]
            for b in reversed(prompt.ends[:-1]):
                ts = spent.pop(b, None)
                if ts is not None:
                    if ts >= cutoff and b not in self._ends[i]:
                        ends = self._ends[i]
                        ends[b] = ts
                        ends.move_to_end(b)
                        while len(ends) > self.max_entries:
                            ends.popitem(last=False)
                    return

    def forget(self, i: int) -> None:
        """Replica i restarted or could not be reached: whatever it held is gone."""
        with self._lock:
            self._seen[i].clear()
            self._ends[i].clear()
            self._spent[i].clear()

    def sizes(self) -> List[int]:
        """Per replica, the blocks it is still expected to hold."""
        cutoff = self._clock() - self.ttl_s
        with self._lock:
            return [sum(1 for t in s.values() if t >= cutoff) for s in self._seen]


class Balancer:
    """Choose a replica for each request and keep the in-flight counts. Thread-safe.

    `inflight` and `chosen` are plain lists that a caller may read (app.state.lb); only this class changes them.
    `chosen` counts attempts: a request whose connection failed is counted on each replica it was tried on.
    """

    def __init__(self, n: int, load_tokens: float = LOAD_TOKENS, directory: Optional[PrefixDirectory] = None,
                 clock: Callable[[], float] = time.monotonic, routing: str = "balanced"):
        if n < 1:
            raise ValueError("a balancer needs at least one replica")
        if routing not in ROUTINGS:
            raise ValueError(f"routing must be one of {', '.join(ROUTINGS)}")
        self.routing = routing
        self.inflight = [0] * n
        self.chosen = [0] * n
        self.chosen_cached = [0] * n  # chosen where the directory expected some of the prompt cached
        self.connect_failures = [0] * n  # attempts whose connection failed (mark_down)
        self._cut_off = [False] * n  # its last attempt failed to connect, and none has reached it since
        self._reading: List[Optional[EngineReading]] = [None] * n
        self._read_at = [0.0] * n
        self.load_tokens = float(load_tokens)
        self.directory = directory or PrefixDirectory(n, clock=clock)
        self._down_until = [0.0] * n
        self._epoch = [0] * n  # bumped when a replica is marked down: an answer from before then is not remembered
        self._clock = clock
        self._rr = itertools.count()
        self._lock = threading.Lock()

    def max_ahead(self, pool: Sequence[int], returning: bool = False) -> int:
        """How many requests a replica may have beyond the least busy one in `pool`; more, under `sticky`, for a
        conversation `returning` to it."""
        mean = sum(self.inflight[i] for i in pool) / len(pool)
        if returning:
            return max(STICKY_AHEAD_MIN, math.ceil(STICKY_AHEAD_SHARE * mean))
        return max(AHEAD_MIN, math.ceil(AHEAD_SHARE * mean))

    def choose(self, prompt: Prompt, exclude: Sequence[int] = ()) -> int:
        """The cheapest replica not in `exclude` and not too far ahead of the least busy one, with a slot taken on
        it; release it with release(). A replica that could not be reached lately is left out unless every one is."""
        cached = self.directory.cached_tokens(prompt)
        now = self._clock()
        with self._lock:
            ends = self.directory.continued(prompt) if self.routing == "sticky" else [None] * len(cached)
            pool = [i for i in range(len(self.inflight)) if i not in exclude]
            if not pool:
                raise ValueError("no replica to choose from")
            pool = [i for i in pool if self._down_until[i] <= now] or pool
            least = min(self.inflight[i] for i in pool)
            ahead, back = self.max_ahead(pool), self.max_ahead(pool, returning=True)
            pool = [i for i in pool  # the least busy always qualifies
                    if self.inflight[i] < least + (back if ends[i] is not None else ahead)]
            # Beyond MAX_BLOCKS, cached_tokens saturates; credit a returning replica up to its sticky bound.
            bonus = self.load_tokens * back if len(prompt.blocks) >= MAX_BLOCKS else 0
            costs = {i: (max(0, prompt.tokens - cached[i]) + self.load_tokens * (self.inflight[i] + self._queued(i, now))
                         - (bonus if ends[i] is not None else 0))
                     for i in pool}
            low = min(costs.values())
            tied = [i for i in pool if costs[i] == low]
            i = tied[next(self._rr) % len(tied)]
            end = ends[i]
            if end is not None:
                self.directory.spend(i, end)
            self.inflight[i] += 1
            self.chosen[i] += 1
            if cached[i]:
                self.chosen_cached[i] += 1
            return i

    def _queued(self, i: int, now: float) -> int:
        """Replica i's engine queue from a fresh reading, else 0. Call with the lock held."""
        r = self._reading[i]
        return r.waiting if r is not None and now - self._read_at[i] <= READING_FRESH_S else 0

    def observe(self, i: int, reading: EngineReading) -> None:
        """Replica i's engine reported this load just now."""
        with self._lock:
            self._reading[i] = reading
            self._read_at[i] = self._clock()

    def release(self, i: int) -> None:
        with self._lock:
            self.inflight[i] = max(0, self.inflight[i] - 1)

    def epoch(self, i: int) -> int:
        """Take this when a request is sent to replica i, and give it to answered() when the request ends."""
        with self._lock:
            return self._epoch[i]

    def answered(self, i: int, prompt: Prompt, epoch: int) -> None:
        """Replica i answered this prompt (2xx): remember it, unless the replica was marked down since it was sent."""
        with self._lock:  # held while recording, so a mark_down cannot slip in between (lock order: this, then the
            if self._epoch[i] == epoch:  # directory's; nothing takes them the other way round)
                self.directory.record(i, prompt)

    def unspend(self, i: int, prompt: Prompt, epoch: int) -> None:
        """A request on replica i failed without answering: give back any turn end it spent if the replica stayed up."""
        with self._lock:
            if self._epoch[i] == epoch:
                self.directory.unspend(i, prompt)

    def mark_down(self, i: int, for_s: float = DOWN_S, request: bool = True) -> None:
        """Replica i could not be reached: leave it out for a while, and forget what it held (a restart empties it).
        `request` false: found by the front end's own poll, not counted among the requests' failed connections."""
        with self._lock:
            self._down_until[i] = self._clock() + for_s
            self._epoch[i] += 1
            if request:
                self.connect_failures[i] += 1
            self._cut_off[i] = True
        self.directory.forget(i)

    def reached(self, i: int) -> None:
        """Replica i answered (a request, or the front end's poll, whatever the status): it can be reached again,
        and is chosen again at once."""
        with self._lock:
            self._cut_off[i] = False
            self._down_until[i] = 0.0

    def share_up(self, total: int) -> int:
        """`total` scaled to the replicas that can be reached: a replica whose last connection failed counts as gone
        until it answers again (reached()), not just for the DOWN_S it is left out of choose(). With none reachable,
        1 once one may be tried again (a request at a time finds out whether it is back), else 0; the front end's
        poll, which marks each down again while it refuses, usually finds out first."""
        now = self._clock()
        with self._lock:
            up = self._cut_off.count(False)
            if up == 0:
                return 1 if any(t <= now for t in self._down_until) else 0
            return math.ceil(total * up / len(self._cut_off))

    def _engine_view(self, i: int, now: float) -> Optional[Dict[str, Any]]:
        r = self._reading[i]
        if r is None:
            return None
        return {"running": r.running, "waiting": r.waiting, "kv_usage": r.kv_usage,
                "age_s": round(now - self._read_at[i], 1)}

    def snapshot(self) -> Dict[str, Any]:
        sizes = self.directory.sizes()
        now = self._clock()
        with self._lock:
            return {"replicas": [{"in_flight": self.inflight[i], "chosen": self.chosen[i],
                                  "chosen_where_prefix_expected_cached": self.chosen_cached[i],
                                  "could_not_connect": self.connect_failures[i],
                                  "prefix_blocks_remembered": sizes[i],
                                  "unreachable": self._cut_off[i],
                                  "engine": self._engine_view(i, now),
                                  "left_out_for_s": round(max(0.0, self._down_until[i] - now), 1)}
                                 for i in range(len(self.inflight))],
                    "load_tokens": self.load_tokens, "routing": self.routing}
