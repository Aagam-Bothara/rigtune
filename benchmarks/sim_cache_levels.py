"""Simulate KV-cache levels for several engines on one machine: what does a RAM level (L2) save, what does pulling
from another engine's RAM (L3) add, and does evicting by a conversation's place in the prefix tree beat evicting the
least recently used? Free to run; no GPU.

The router is the real one (rigtune.serve.affinity.Balancer) on a simulated clock. Everything else is a model:

- A prompt is a chain of 64-token blocks, so a block stands for one exact prefix, as both engines key their caches.
- L1 is an engine's GPU cache: least recently used first, a prompt's tail before its head, in-flight blocks pinned.
- L2 is an engine's RAM. Every computed block is copied to it at once (vLLM's CPU tier, SGLang's write_through).
- L3 is no storage: a request sent to another engine than the one that knows its prefix names that one, and what its
  L2 holds is pulled (vLLM 0.33's p2p tier, kv_transfer_params remote_kv_source).
- Time: one prefill at a time per engine at --prefill tokens/s, one load at a time at --load tokens/s (--pull from a
  peer), and an answer whose speed falls as more run. These rates are assumptions; the share of prompt tokens read
  again depends on them little, the times depend on them a lot.

Users are closed-loop: each sends a step when the last one is answered and its think time (a tool running, or a person)
is over, and starts a new conversation when one ends. Every setup gets the same conversations; a user's first is not
counted, and users go on until every counted one has ended.

  python benchmarks/sim_cache_levels.py --work coding,memory,chat --overload 1,2,4 --out sim_cache_levels.json
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import random
import statistics
import sys
import time
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rigtune.serve import affinity
from rigtune.serve.affinity import Balancer, EngineReading, PrefixDirectory, Prompt

BLOCK = 64  # tokens, the balancer's own block (256 characters)
DIRECTORY_BLOCKS = 512  # affinity.MAX_BLOCKS: the balancer reads a prompt's first 32k tokens

# name -> (L2 policy or None, L2 pooled over engines, pull from a peer, router)
SETUPS: Dict[str, Tuple[Optional[str], bool, bool, str]] = {
    "gpu": (None, False, False, "today"),
    "gpu-sticky": (None, False, False, "sticky"),
    "gpu-random": (None, False, False, "random"),  # a balancer that knows no caches and reads the load late
    "l2-lru": ("lru", False, False, "today"),
    "l2-sticky": ("lru", False, False, "sticky"),
    "l2-tree": ("tree", False, False, "today"),
    "l2-tree-sticky": ("tree", False, False, "sticky"),
    "l2-random": ("random", False, False, "today"),  # the tree, giving up a random conversation, not the oldest
    "l2-oracle": ("oracle", False, False, "today"),  # knows when each conversation comes back: no real policy can
    "l3": ("lru", False, True, "today"),
    "l3-sticky": ("lru", False, True, "sticky"),
    "l3-free": ("lru", False, True, "load"),  # with a pull to fall back on, route by load alone
    "pooled": ("lru", True, False, "today"),  # one RAM cache all engines share: the most sharing can give
}


class Blind(Balancer):
    """Any replica, whatever it holds."""

    def choose(self, prompt: Prompt, exclude: Sequence[int] = ()) -> int:
        i = random.randrange(len(self.inflight))
        self.inflight[i] += 1
        return i


class Step:
    """One request: its prompt's blocks, the blocks of prompt and answer, token counts, and the wait after it."""

    __slots__ = ("prompt", "held", "tokens", "out", "think", "digest")

    def __init__(self, prompt: Tuple[int, ...], held: Tuple[int, ...], tokens: int, out: int, think: float,
                 ends: Tuple[bytes, ...] = ()):
        self.prompt, self.held, self.tokens, self.out, self.think = prompt, held, tokens, out, think
        self.digest = Prompt(tuple(_name(b) for b in prompt[:DIRECTORY_BLOCKS]), tokens, ends)


COPY = 1 << 40  # a copy's own blocks are numbered from here, past any that `Chains` numbers
_NAMES: List[bytes] = []


def _name(b: int) -> bytes:
    """Block b's digest, one object however many prompts hold it."""
    if b >= COPY:
        return b.to_bytes(8, "big")
    while len(_NAMES) <= b:
        _NAMES.append(len(_NAMES).to_bytes(8, "big"))
    return _NAMES[b]


class Chains:
    """Number each distinct prefix of whole blocks. A prompt is (segment, length) pieces; equal segments hold equal
    tokens."""

    def __init__(self) -> None:
        self.ids: Dict[Any, int] = {}

    def ends(self, pieces: Iterable[Tuple[Any, int]]) -> Tuple[bytes, ...]:
        """A digest of the prompt up to and with each piece, as the balancer takes one at each message."""
        out, parent = [], -1
        for piece in pieces:
            parent = self.ids.setdefault(("end", parent, piece), len(self.ids))
            out.append(_name(parent))
        return tuple(out)

    def blocks(self, pieces: Iterable[Tuple[Any, int]]) -> Tuple[int, ...]:
        out: List[int] = []
        parent, room, cur = -1, BLOCK, []
        for seg, n in pieces:
            at = 0
            while at < n:
                take = min(room, n - at)
                cur.append((seg, at, take))
                at, room = at + take, room - take
                if not room:
                    parent = self.ids.setdefault((parent, tuple(cur)), len(self.ids))
                    out.append(parent)
                    room, cur = BLOCK, []
        return tuple(out)


def _tool_wait(rng: random.Random) -> float:
    return min(300.0, rng.lognormvariate(1.0, 1.2))  # median 2.7 s, now and then a minute's test run


def _person_wait(rng: random.Random) -> float:
    return min(900.0, 5.0 + rng.expovariate(1 / 45.0))


def coding_session(rng: random.Random, name: str, chains: Chains) -> List[Step]:
    """A coding agent, append-only: 12k tokens of instructions and tools every session shares, 3k of one of four
    projects, then steps that each add an answer and a tool's output, to 60k tokens at most. One step in twelve is
    undone and tried again (a branch), one in eight waits for a person. These numbers are assumptions."""
    project = rng.randrange(4)
    pieces: List[Tuple[Any, int]] = [("trunk", 12_000), (("project", project), 3_000),
                                     ((name, "task"), rng.randint(100, 1500))]
    steps: List[Step] = []
    for i in range(max(4, min(80, round(rng.lognormvariate(3.2, 0.6))))):
        tokens = sum(n for _, n in pieces)
        if tokens > 60_000:
            break
        out = max(20, min(2000, round(rng.lognormvariate(5.2, 0.8))))
        answer = ((name, "answer", i), out)
        think = _person_wait(rng) if rng.random() < 1 / 8 else _tool_wait(rng)
        steps.append(Step(chains.blocks(pieces), chains.blocks([*pieces, answer]), tokens, out, think,
                          chains.ends(pieces)))
        if rng.random() < 1 / 12:
            continue  # thrown away: the next step starts from the same history
        pieces += [answer, ((name, "tool", i), max(20, min(8000, round(rng.lognormvariate(6.3, 1.1)))))]
    return steps


def _pieces(messages: Sequence[Any], tokens: Any) -> List[Tuple[Any, int]]:
    out: List[Tuple[Any, int]] = []
    for m in messages:
        out.append((("role", m["role"]), 4))
        out += [(line, tokens(line)) for line in m["content"].split("\n") if line]
    return out


def memory_sessions(n: int, seed: int, chains: Chains) -> List[List[Step]]:
    """rigtune's MemGPT-shaped agent (calibrate/agentgen.py): a 6k-token window whose memory is edited in place, so
    a conversation often leaves its old blocks behind."""
    from rigtune.calibrate.agentgen import AgentShape, approx_tokens, generate

    rng, out = random.Random(f"memory-{seed}"), []
    for line in generate(AgentShape(), n, seed):
        reqs: Any = line["requests"]
        steps = []
        for i, r in enumerate(reqs):
            pieces = _pieces(r["messages"], approx_tokens)
            after = next((m["content"] for m in reversed(reqs[i + 1]["messages"]) if m["role"] == "assistant"),
                         "") if i + 1 < len(reqs) else ""
            answer = _pieces([{"role": "assistant", "content": after or f"last {line['session']}"}], approx_tokens)
            chained = i + 1 < len(reqs) and reqs[i + 1].get("chain")
            steps.append(Step(chains.blocks(pieces), chains.blocks(pieces + answer), sum(k for _, k in pieces),
                              max(20, sum(k for _, k in answer)), _tool_wait(rng) if chained else _person_wait(rng),
                              chains.ends(pieces)))
        out.append(steps)
    return out


def chat_sessions(n: int, seed: int, chains: Chains, path: Path) -> List[List[Step]]:
    """Real ShareGPT conversations of two exchanges or more (benchmarks/make_sharegpt_sessions.py's rules). How long
    people paused was not recorded, so pauses are drawn."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_sharegpt_sessions import conversation  # type: ignore[import-not-found]

    rng = random.Random(f"chat-{seed}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    rng.shuffle(raw)
    out: List[List[Step]] = []
    for record in raw:
        messages = conversation(record)
        if messages is None or len(messages) < 4:
            continue
        steps = []
        for i in range(0, len(messages), 2):
            def tokens(text: str) -> int:
                return max(1, len(text) // 4)
            prompt, held = _pieces(messages[:i + 1], tokens), _pieces(messages[:i + 2], tokens)
            total = sum(k for _, k in prompt)
            steps.append(Step(chains.blocks(prompt), chains.blocks(held), total,
                              max(1, sum(k for _, k in held) - total), _person_wait(rng), chains.ends(prompt)))
        out.append(steps)
        if len(out) == n:
            return out
    raise ValueError(f"only {len(out)} conversations, {n} needed")


class LRU:
    """Blocks, least recently used first."""

    def __init__(self, cap: int):
        self.cap = cap
        self.d: "OrderedDict[int, None]" = OrderedDict()

    def __contains__(self, b: int) -> bool:
        return b in self.d

    def put(self, blocks: Sequence[int], user: int, now: float) -> None:
        for b in reversed(blocks):  # the tail is the older: it goes first
            self.d[b] = None
            self.d.move_to_end(b)
        while len(self.d) > self.cap:
            self.d.popitem(last=False)

    def left(self, user: int, current: Sequence[int], back: float) -> None:
        pass


class Tree:
    """Evict by place in the tree: what no live conversation reads any more (it ended, or went another way), then whole
    conversations from the tail (`tree`: the one idle longest, `oracle`: the one that comes back last, `random`: any,
    until it is all gone), and what several share only when nothing else is left. It needs to be told when a
    conversation ends."""

    def __init__(self, cap: int, choice: str = "tree"):
        self.cap, self.choice = cap, choice
        self.rng, self.victim = random.Random(0), -1
        self.owner: Dict[int, int] = {}  # block -> its one user, or SHARED
        self.private: Dict[int, "OrderedDict[int, None]"] = {}
        self.dead: "OrderedDict[int, None]" = OrderedDict()
        self.shared: "OrderedDict[int, None]" = OrderedDict()
        self.used: Dict[int, float] = {}
        self.back: Dict[int, float] = {}

    def __contains__(self, b: int) -> bool:
        return b in self.owner

    def put(self, blocks: Sequence[int], user: int, now: float) -> None:
        self.used[user] = now
        mine = self.private.setdefault(user, OrderedDict())
        for b in reversed(blocks):
            who = self.owner.get(b)
            if who is None or b in self.dead:
                self.dead.pop(b, None)
                self.owner[b] = user
            elif who not in (user, -1):
                self.private[who].pop(b, None)
                self.owner[b] = -1
            if self.owner[b] == -1:
                self.shared[b] = None
                self.shared.move_to_end(b)
            else:
                mine[b] = None
                mine.move_to_end(b)
        while len(self.owner) > self.cap:
            self._evict()

    def _evict(self) -> None:
        if self.dead:
            b, _ = self.dead.popitem(last=False)
            del self.owner[b]
            return
        live = [u for u, d in self.private.items() if d]
        if not live:
            b, _ = self.shared.popitem(last=False)
            del self.owner[b]
            return
        if self.choice == "random":
            if not self.private.get(self.victim):
                self.victim = self.rng.choice(live)
            u = self.victim
        elif self.choice == "oracle":
            u = max(live, key=lambda u: self.back.get(u, 0.0))
        else:
            u = min(live, key=lambda u: self.used[u])
        d = self.private[u]
        for _ in range(min(len(d), max(1, len(self.owner) - self.cap))):
            b, _ = d.popitem(last=False)
            del self.owner[b]

    def left(self, user: int, current: Sequence[int], back: float) -> None:
        """The user's conversation now stands at `current` (empty: it ended), and comes back at `back`."""
        self.back[user] = back
        mine = self.private.get(user)
        if mine:
            keep = set(current)
            for b in [b for b in mine if b not in keep]:
                del mine[b]
                self.dead[b] = None


class Engine:
    def __init__(self, cap: int, l2: Any):
        self.cap, self.l2 = cap, l2
        self.pins: Dict[int, int] = {}
        self.free: "OrderedDict[int, None]" = OrderedDict()  # cached, not in use: least recently used first
        self.queue: deque = deque()
        self.running = 0
        self.prefill_at = self.load_at = 0.0


def shared_blocks(sessions: List[List[Step]]) -> Set[int]:
    """The blocks more than one conversation holds: system prompts, tools, a project's files."""
    once: Set[int] = set()
    more: Set[int] = set()
    for s in sessions:
        mine = {b for step in s for b in step.held}
        more |= mine & once
        once |= mine
    return more


def copied(session: List[Step], copy: int, shared: Set[int]) -> List[Step]:
    """The same conversation in other words: its own blocks are new, so no cache holds them."""
    def new(blocks: Sequence[int]) -> Tuple[int, ...]:
        return tuple(b if b in shared else copy * COPY + b for b in blocks)

    return [Step(new(t.prompt), new(t.held), t.tokens, t.out, t.think,
                 tuple(copy.to_bytes(4, "big") + e for e in t.digest.ends)) for t in session]


def simulate(setup: str, sessions: List[List[Step]], users: int, rounds: int, l1: int, l2: int, a: Dict[str, Any],
             seed: int) -> Dict[str, Any]:
    """Run `users` users over `sessions` (user u has u, u + users, ...; after them, copies in other words: a user who
    keeps the load up while others finish must not find its conversation cached)."""
    policy, pooled, pull, router = SETUPS[setup]
    random.seed(seed)
    clock = [0.0]
    n = a["engines"]

    def level() -> Any:
        size = l2 * n if pooled else l2
        return None if policy is None else LRU(size) if policy == "lru" else Tree(size, policy)

    pool = level() if pooled else None
    engines = [Engine(l1, pool if pooled else level()) for _ in range(n)]
    directory = PrefixDirectory(n, ttl_s=a["ttl"], max_entries=a["directory"], clock=lambda: clock[0])
    lb = (Blind if router == "random" else Balancer)(n, directory=directory, clock=lambda: clock[0],
                                                     routing="sticky" if router == "sticky" else "balanced")
    seen: Set[int] = set()
    home: Dict[int, int] = {}
    where = [[u, 0] for u in range(users)]  # session index, step
    events: List[Tuple[float, int, str, Any]] = []
    order = itertools.count()
    rng = random.Random(f"start-{seed}")
    for u in range(users):  # users start part way through their first conversation, which is not counted
        where[u][1] = rng.randrange(len(sessions[u]))
        heapq.heappush(events, (rng.uniform(0, 60.0), next(order), "arrive", u))
    left = users * (rounds - 1)
    stat = dict(prompt=0, l1=0, l2=0, l3=0, new=0, again=0, requests=0, moved=0)
    tasks: List[float] = []
    waits: List[float] = []
    began: Dict[int, float] = {}
    shared = shared_blocks(sessions)
    live: Dict[int, List[Step]] = {}  # each user's conversation now
    first = 0.0  # when the first counted request came
    polled = -1.0

    def counted(u: int) -> bool:
        return users <= where[u][0] < users * rounds

    def admit(e: Engine) -> None:
        now = clock[0]
        while e.queue:
            u, step, at, i, peer = e.queue[0]
            blocks = step.held
            fresh = sum(1 for b in blocks if b not in e.pins and b not in e.free)
            idle = sum(1 for b in blocks if b in e.free)
            if len(e.pins) + idle + fresh > e.cap and e.running:
                return  # no room until an answer ends
            e.queue.popleft()
            hits = [0, 0, 0]
            where_from = 0
            usable = step.prompt[:max(0, (step.tokens - 1) // BLOCK)]  # the last token is always computed
            for b in usable:
                if b in e.pins or b in e.free:
                    hits[0] += 1
                elif e.l2 is not None and b in e.l2:
                    hits[1] += 1
                elif peer is not None and b in engines[peer].l2:
                    hits[2] += 1
                else:
                    break
                where_from += 1
            for b in blocks:
                if b in e.pins:
                    e.pins[b] += 1
                else:
                    e.free.pop(b, None)
                    e.pins[b] = 1
            while len(e.pins) + len(e.free) > e.cap and e.free:
                e.free.popitem(last=False)
            compute = step.tokens - where_from * BLOCK
            again = sum(1 for b in usable[where_from:] if b in seen) * BLOCK
            seen.update(step.prompt)
            seen.update(step.held)
            e.load_at = max(now, e.load_at) + hits[1] * BLOCK / a["load"] + hits[2] * BLOCK / a["pull"]
            start = max(now, e.prefill_at, e.load_at if hits[1] or hits[2] else 0.0)
            e.prefill_at = start + compute / a["prefill"]
            e.running += 1
            took = step.out * a["tpot"] * (1 + a["beta"] * (e.running - 1))
            heapq.heappush(events, (e.prefill_at + took, next(order), "done", (u, step, i)))
            if counted(u):
                stat["requests"] += 1
                stat["prompt"] += step.tokens
                for k, h in zip(("l1", "l2", "l3"), hits):
                    stat[k] += h * BLOCK
                stat["again"] += again
                stat["new"] += compute - again
                waits.append(e.prefill_at - at)

    while left and events:
        clock[0], _, kind, what = heapq.heappop(events)
        now = clock[0]
        if kind == "arrive":
            u = what
            s, k = where[u]
            if u not in live:
                copy, at = divmod(s, len(sessions))
                live[u] = copied(sessions[at], copy, shared) if copy else sessions[at]
            step = live[u][k]
            if counted(u) and not stat["requests"] and not first:
                first = now
            if k == 0 or u not in began:
                began[u] = now
            if now - polled >= 1.0:
                polled = now
                for i, e in enumerate(engines):
                    lb.observe(i, EngineReading(e.running, len(e.queue)))
            prompt = Prompt((), step.tokens) if router == "load" else step.digest
            i = lb.choose(prompt)
            peer = None
            if pull:
                cached = directory.cached_tokens(step.digest)
                best = max((j for j in range(n) if j != i), key=lambda j: cached[j])
                peer = best if cached[best] > cached[i] else None
            if counted(u) and k and home.get(u) != i:
                stat["moved"] += 1
            home[u] = i
            engines[i].queue.append((u, step, now, i, peer))
            admit(engines[i])
            continue
        u, step, i = what
        e = engines[i]
        e.running -= 1
        for b in reversed(step.held):
            e.pins[b] -= 1
            if not e.pins[b]:
                del e.pins[b]
                e.free[b] = None
        lb.release(i)
        lb.answered(i, step.digest, lb.epoch(i))
        s, k = where[u]
        chain = live[u]
        last = k + 1 == len(chain)
        back = now + (0.0 if a.get("no_think") else step.think)
        if e.l2 is not None:
            e.l2.put(step.held, u, now)
            for other in ([e] if pooled else engines):
                other.l2.left(u, () if last else step.held, back)
        if last:
            if counted(u):
                tasks.append(now - began[u])
                left -= 1
            where[u] = [s + users, 0]
            del live[u]
        else:
            where[u][1] = k + 1
        heapq.heappush(events, (back, next(order), "arrive", u))
        admit(e)
    p = stat["prompt"]
    tasks.sort()
    waits.sort()
    return {"setup": setup, "reused": (stat["l1"] + stat["l2"] + stat["l3"]) / p, "l1": stat["l1"] / p,
            "l2": stat["l2"] / p, "l3": stat["l3"] / p, "again": stat["again"] / p, "new": stat["new"] / p,
            "moved": stat["moved"] / max(1, stat["requests"]), "requests": stat["requests"],
            "task_s": statistics.fmean(tasks), "task_p95_s": tasks[int(0.95 * (len(tasks) - 1))],
            "first_token_s": statistics.median(waits), "first_token_p95_s": waits[int(0.95 * (len(waits) - 1))],
            "requests_per_s": stat["requests"] / (clock[0] - first)}


def make(work: str, n: int, seed: int, sharegpt: Optional[Path]) -> List[List[Step]]:
    chains = Chains()
    if work == "coding":
        rng = random.Random(f"coding-{seed}")
        return [coding_session(rng, f"{seed}-{i}", chains) for i in range(n)]
    if work == "memory":
        return memory_sessions(n, seed, chains)
    if sharegpt is None:
        raise ValueError("chat needs --sharegpt, the dataset's JSON file")
    return chat_sessions(n, seed, chains, sharegpt)


def working_set(sessions: List[List[Step]]) -> Tuple[float, int]:
    """The blocks one live conversation holds by itself, averaged over its steps, and the blocks most share."""
    count: Dict[int, int] = {}
    for s in sessions:
        for b in {b for step in s for b in step.held}:
            count[b] = count.get(b, 0) + 1
    common = {b for b, c in count.items() if c > max(2, len(sessions) / 50)}
    own = [sum(1 for b in step.held if b not in common) for s in sessions for step in s]
    return statistics.fmean(own), len(common)


def job(args: Tuple[str, float, float, int, Tuple[str, ...], Dict[str, Any]]) -> List[Dict[str, Any]]:
    work, overload, ram, seed, setups, a = args
    if a["sticky_min"]:
        affinity.STICKY_AHEAD_MIN = a["sticky_min"]
    sharegpt = Path(a["sharegpt"]) if a["sharegpt"] else None
    l1 = a["l1"] // BLOCK
    own, common = working_set(make(work, 200, 900 + seed, sharegpt))
    users = a["users"] or max(a["engines"], round(a["engines"] * (overload * l1 - common) / own))
    sessions = make(work, users * (a["rounds"] + 2), seed, sharegpt)
    rows = []
    for setup in setups:
        t = time.perf_counter()
        row = simulate(setup, sessions, users, a["rounds"], l1, round(ram * l1), a, seed)
        rows.append({"work": work, "overload": overload, "ram": ram, "seed": seed, "users": users, **row,
                     "wall_s": round(time.perf_counter() - t, 1)})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--work", default="coding,memory", help="coding, memory, chat")
    p.add_argument("--overload", default="1,2,4", help="live conversations' blocks over the GPU caches' size")
    p.add_argument("--ram", default="2", help="each engine's L2 over its L1")
    p.add_argument("--setups", default=",".join(SETUPS))
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--engines", type=int, default=4)
    p.add_argument("--rounds", type=int, default=3, help="conversations per user, the first not counted")
    p.add_argument("--l1", type=int, default=370_000, help="tokens in one GPU's cache (Qwen3-8B, 55 GB at bf16)")
    p.add_argument("--prefill", type=float, default=10_000, help="prompt tokens an engine computes per second")
    p.add_argument("--load", type=float, default=170_000, help="tokens loaded from RAM per second")
    p.add_argument("--pull", type=float, default=70_000, help="tokens pulled from a peer's RAM per second")
    p.add_argument("--tpot", type=float, default=0.012, help="seconds per answer token, alone")
    p.add_argument("--beta", type=float, default=0.03, help="slow-down per extra request running")
    p.add_argument("--no-think", action="store_true", help="send the next step at once, as our measured runs do")
    p.add_argument("--users", type=int, help="this many users, whatever --overload says")
    p.add_argument("--sticky-min", type=int, help="try another affinity.STICKY_AHEAD_MIN")
    p.add_argument("--ttl", type=float, default=600.0, help="seconds the router remembers a prompt")
    p.add_argument("--directory", type=int, default=16384, help="blocks the router remembers per engine")
    p.add_argument("--sharegpt", help="ShareGPT_V3_unfiltered_cleaned_split.json, for chat")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path)
    a = vars(p.parse_args(argv))
    todo = [(w, float(x), float(r), s, tuple(a["setups"].split(",")), a) for w in a["work"].split(",")
            for x in a["overload"].split(",") for r in a["ram"].split(",") for s in range(a["seeds"])]
    with ProcessPoolExecutor(min(a["jobs"], len(todo))) as ex:
        rows = [row for part in ex.map(job, todo) for row in part]
    print(f"{'work':7}{'over':>5}{'ram':>4}{'users':>6} {'setup':10}{'reuse':>6}{'L1':>5}{'L2':>5}{'L3':>5}{'again':>6}"
          f"{'moved':>6}{'ttft':>7}{'p95':>7}{'task s':>8}{'req/s':>7}")
    keys = list(dict.fromkeys((r["work"], r["overload"], r["ram"], r["setup"]) for r in rows))
    for k in keys:
        group = [r for r in rows if (r["work"], r["overload"], r["ram"], r["setup"]) == k]
        m = {f: statistics.fmean(r[f] for r in group) for f in group[0] if f not in ("work", "setup")}
        print(f"{k[0]:7}{k[1]:5g}{k[2]:4g}{m['users']:6.0f} {k[3]:10}" + "".join(
            f"{100 * m[f]:{w}.0f}" for f, w in (("reused", 6), ("l1", 5), ("l2", 5), ("l3", 5), ("again", 6),
                                                ("moved", 6)))
            + f"{m['first_token_s']:7.2f}{m['first_token_p95_s']:7.1f}{m['task_s']:8.0f}{m['requests_per_s']:7.2f}")
    if a["out"]:
        a["out"].write_text(json.dumps({"params": {k: str(v) if isinstance(v, Path) else v for k, v in a.items()
                                                   if k != "sharegpt"}, "rows": rows}, indent=1) + "\n",
                            encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
