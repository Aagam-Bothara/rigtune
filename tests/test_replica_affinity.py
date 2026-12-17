"""The replicas balancer: send a request where its prompt prefix is cached, without piling onto one replica.

The outcome tests compare against the least-in-flight balancer it replaces, on a simulated engine cache whose truth is
the prompt text itself (the longest prefix a replica has computed), not the balancer's own digests.
"""

from __future__ import annotations

import json
import random

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from rigtune.serve.affinity import BLOCK_CHARS, LOAD_TOKENS, Balancer, PrefixDirectory, Prompt, _text, read_prompt
from tests.test_measure_and_proxy import _Server

SYSTEM = "You are a careful assistant for a large codebase. Follow the house style. " * 12  # ~900 characters


def _chat(*turns: str, system: str = SYSTEM, **extra) -> bytes:
    msgs = [{"role": "system", "content": system}]
    for k, t in enumerate(turns):
        msgs.append({"role": "user" if k % 2 == 0 else "assistant", "content": t})
    return json.dumps({"model": "m", "messages": msgs, **extra}).encode()


def _blocks(raw: bytes):
    return read_prompt(raw).blocks


# --------------------------------------------------------------------------- digests


def test_a_prompt_keeps_no_text_and_shares_blocks_only_with_a_shared_prefix():
    long_q = "q" * 2000
    raw_a, raw_b = _chat(long_q + "@" * 600), _chat(long_q + "#" * 600)
    a, b, c = read_prompt(raw_a), read_prompt(raw_b), read_prompt(_chat("z" * 2600))
    assert all(isinstance(x, bytes) and len(x) == 8 for x in a.blocks)
    assert not any(isinstance(v, str) for v in vars(a).values())
    text_a = _text(json.loads(raw_a))
    shared = text_a.index("@") // BLOCK_CHARS  # whole blocks before the two prompts differ
    assert len(a.blocks) == len(text_a) // BLOCK_CHARS  # only whole blocks are digested
    assert a.blocks[:shared] == b.blocks[:shared] and a.blocks[shared] != b.blocks[shared]
    assert a.blocks[0] == c.blocks[0] and a.blocks[-1] != c.blocks[-1]  # same system prompt, then apart
    assert a.tokens == -(-len(text_a) // 4)


def test_a_later_turn_extends_the_earlier_turns_digests():
    first, later = _blocks(_chat("u" * 3000)), _blocks(_chat("u" * 3000, "a" * 900, "next"))
    assert later[:len(first)] == first and len(later) > len(first)


def test_different_requests_never_read_alike():
    pad, tail = "p" * 600, {"role": "user", "content": "t" * 1200}  # the tail puts the difference in whole blocks
    sys_msg = {"role": "system", "content": SYSTEM}
    chat = lambda msgs, **kw: {"model": "m", "messages": msgs + [tail], **kw}  # noqa: E731
    pairs = [
        (chat([sys_msg, {"role": "user", "content": pad + "\nuser:more"}]),  # one message vs the same text split
         chat([sys_msg, {"role": "user", "content": pad}, {"role": "user", "content": "more"}])),
        (chat([{"role": "user", "content": json.dumps([{"type": "text", "text": pad}])}]),  # a string vs a list
         chat([{"role": "user", "content": [{"type": "text", "text": pad}]}])),
        ({"model": "m", "prompt": "user:" + pad + tail["content"]},  # completions vs chat
         chat([{"role": "user", "content": pad}])),
        (chat([{"role": None, "content": pad}]), chat([{"role": "None", "content": pad}])),
        (chat([sys_msg]), chat([sys_msg], instructions="be terse")),
        (chat([sys_msg]), chat([sys_msg], system="be terse")),
        (chat([sys_msg]), chat([sys_msg], tools=[{"type": "function", "function": {"name": "f"}}])),
        (chat([sys_msg]), {**chat([sys_msg]), "model": "adapter-b"}),
    ]
    for x, y in pairs:
        bx, by = _blocks(json.dumps(x).encode()), _blocks(json.dumps(y).encode())
        assert bx and by and bx != by and bx[-1] != by[-1], (x, y)
    img = lambda u: {"model": "m", "messages": [{"role": "user", "content": [  # noqa: E731
        {"type": "image_url", "image_url": {"url": u * 400}}, {"type": "text", "text": "same"}]}, tail]}
    assert _blocks(json.dumps(img("a")).encode()) != _blocks(json.dumps(img("b")).encode())


def test_junk_gives_an_empty_prompt_and_deep_nesting_never_raises():
    for raw in (b"", b"not json", b"[1, 2]", b'{"model": "m"}', b"\xff\xfe"):
        assert read_prompt(raw) == Prompt()
    for depth in (5_000, 200_000):  # parsed or not depending on the platform's stack: either way, no exception
        deep = '{"model": "m", "messages": [{"role": "user", "content": ' + "[" * depth + "]" * depth + "}]}"
        assert isinstance(read_prompt(deep.encode()), Prompt)


# --------------------------------------------------------------------------- directory


def test_the_directory_finds_the_longest_remembered_prefix_and_forgets_old_or_failed_replicas():
    now = [1000.0]
    d = PrefixDirectory(2, ttl_s=60, max_entries=10_000, clock=lambda: now[0])
    p = read_prompt(_chat("u" * 3000))
    assert d.cached_tokens(p) == [0, 0]
    d.record(1, p)
    assert d.cached_tokens(p) == [0, len(p.blocks) * BLOCK_CHARS // 4]
    longer = read_prompt(_chat("u" * 3000, "answer", "next"))  # the next turn: the old prompt is its prefix
    assert d.cached_tokens(longer)[1] == len(p.blocks) * BLOCK_CHARS // 4
    now[0] += 61
    assert d.cached_tokens(p) == [0, 0] and d.sizes() == [0, 0]  # the engine has probably evicted it by now
    d.record(1, p)
    d.forget(1)
    assert d.cached_tokens(p) == [0, 0]


def test_a_conversation_keeps_its_credit_when_its_client_changes_the_tail_each_turn():
    """Agents that put a fresh environment block on the latest message, or keep reasoning only on the latest answer,
    change the end of the previous request; the history before that point must still count."""
    d = PrefixDirectory(1)
    history = [{"role": "user", "content": "h" * 3000}]
    body = lambda msgs: json.dumps({"model": "m", "messages": msgs}).encode()  # noqa: E731
    for t in range(4):
        sent = [dict(m) for m in history]
        sent[-1]["content"] += f"<env>turn {t} " + "file.py " * 200 + "</env>"
        d.record(0, read_prompt(body(sent)))
        history += [{"role": "assistant", "content": "a" * 400}, {"role": "user", "content": f"next {t}"}]
    credit = d.cached_tokens(read_prompt(body(history)))[0]
    assert credit >= (3000 + 4 * 400) // 4 - 200, credit  # the whole history before the newest tail


def test_a_dropped_short_block_does_not_hide_a_longer_match():
    d = PrefixDirectory(1, max_entries=10_000)
    p = read_prompt(_chat("w" * 4000))
    d.record(0, p)
    d._seen[0].pop(p.blocks[0])  # evicted out of order
    assert d.cached_tokens(p) == [len(p.blocks) * BLOCK_CHARS // 4]


def test_the_directory_is_bounded():
    d = PrefixDirectory(1, max_entries=100)
    for k in range(50):
        d.record(0, read_prompt(_chat(f"{k}-" + "y" * 3000)))
    assert d.sizes() == [100]


# --------------------------------------------------------------------------- choices, against the old balancer


class _LeastInFlight:
    """The balancer this replaces: least in flight, ties round robin."""

    def __init__(self, n: int):
        self.inflight = [0] * n
        self.rr = 0

    def choose(self, _prompt: Prompt) -> int:
        low = min(self.inflight)
        tied = [i for i, x in enumerate(self.inflight) if x == low]
        i = tied[self.rr % len(tied)]
        self.rr += 1
        self.inflight[i] += 1
        return i

    def release(self, i: int) -> None:
        self.inflight[i] -= 1


def _recomputed(engine_texts, i, text) -> int:
    """Simulated engine: the prompt tokens replica i must compute, given every prompt text it has served."""
    best = 0
    for seen in engine_texts[i]:
        n = 0
        for x, y in zip(seen, text):
            if x != y:
                break
            n += 1
        best = max(best, n)
    return (len(text) - best) // 4


def _run_sessions(bal, n_replicas: int, sessions: int, turns: int, rng: random.Random):
    """Agent sessions, each with its own ~6k-token context after the shared system prompt. In each round every
    session sends its next turn in a random order, all of them in flight together, then they all finish."""
    engine = [[] for _ in range(n_replicas)]
    history = {s: [f"session {s} context: " + "".join(rng.choice("abcdef ") for _ in range(24000))]
               for s in range(sessions)}
    recomputed = peak_gap = 0
    for _ in range(turns):
        order = list(range(sessions))
        rng.shuffle(order)
        live = []
        for s in order:
            raw = _chat(*history[s])
            text = _text(json.loads(raw))
            prompt = read_prompt(raw)
            i = bal.choose(prompt)
            recomputed += _recomputed(engine, i, text)
            live.append((i, prompt, text, s))
            peak_gap = max(peak_gap, max(bal.inflight) - min(bal.inflight))
        for i, prompt, text, s in live:
            bal.release(i)
            engine[i].append(text)
            if isinstance(bal, Balancer):
                bal.directory.record(i, prompt)
            history[s] += [f"answer {len(history[s])} " + "r" * 400, f"next question {len(history[s])}"]
    return recomputed, peak_gap


@pytest.mark.parametrize("sessions", [16, 64])
def test_agent_sessions_recompute_far_less_than_least_in_flight_and_stay_level(sessions):
    ours, ours_gap = _run_sessions(Balancer(4), 4, sessions=sessions, turns=6, rng=random.Random(7))
    old, old_gap = _run_sessions(_LeastInFlight(4), 4, sessions=sessions, turns=6, rng=random.Random(7))
    assert ours < 0.6 * old, (ours, old)  # each session's context mostly computed once, not once per replica it hits
    assert ours_gap <= max(2, -(-sessions // 16)) and old_gap <= 1, (ours_gap, old_gap)  # within the bound


def _closed_loop(replicas, users, system, question, n):
    """Each user sends its next request when its last one ends (a random one ends each step). One request ran alone
    first, so only one replica holds the system prompt. Returns the balancer and the widest gap seen."""
    bal = Balancer(replicas)
    first = read_prompt(_chat("hello", system=system))
    i = bal.choose(first)
    bal.release(i)
    bal.directory.record(i, first)
    rng = random.Random(users)
    live, gap = [], 0
    for k in range(users + n):
        if k >= users:
            i, p = live.pop(rng.randrange(len(live)))
            bal.release(i)
            bal.directory.record(i, p)
        p = read_prompt(_chat(question(k), system=system))
        live.append((bal.choose(p), p))
        gap = max(gap, max(bal.inflight) - min(bal.inflight) - bal.max_ahead(range(replicas)))
    return bal, gap


@pytest.mark.parametrize("replicas,users,system_chars,qlen", [
    (2, 4, 16_000, (50, 400)), (2, 8, 40_000, (50, 400)), (4, 8, 40_000, (50, 400)), (2, 16, 40_000, (50, 400)),
    (4, 128, 40_000, (50, 400)), (4, 8, 40_008, (20, 100)), (4, 8, 40_072, (20, 100)), (4, 8, 40_136, (20, 100)),
    (2, 4, 16_000, (0, 0)),  # every user sends the very same prompt
])
def test_users_sharing_a_long_system_prompt_spread_after_a_quiet_start(replicas, users, system_chars, qlen):
    rng = random.Random(system_chars)
    system = "".join(rng.choice("abcdefgh ") for _ in range(system_chars))
    ask = lambda k: "same question" if qlen == (0, 0) else f"Question {k:05d}: " + "x" * rng.randint(*qlen)  # noqa: E731
    bal, over = _closed_loop(replicas, users, system, ask, 300 * replicas)
    assert min(bal.chosen) >= 0.15 * sum(bal.chosen), bal.chosen  # no replica left idle
    assert over <= 0, over  # never further ahead than the bound


def test_the_bound_grows_with_the_load():
    """At 16 requests per replica a replica may run a quarter of that, 4, ahead: a busy cluster keeps more of each
    conversation's history than the floor of 2 would allow."""
    bal = Balancer(4)
    for _ in range(64):
        bal.choose(Prompt())
    assert bal.inflight == [16, 16, 16, 16] and bal.max_ahead(range(4)) == 4
    history = read_prompt(_chat("z" * 40_000))
    bal.directory.record(0, history)
    for _ in range(4):
        assert bal.choose(read_prompt(_chat("z" * 40_000, "a", "q"))) == 0
        assert bal.inflight[0] - min(bal.inflight) <= bal.max_ahead(range(4))
    assert bal.inflight[0] - min(bal.inflight) == 4  # past the floor of 2


def test_no_replica_runs_further_ahead_than_the_bound():
    bal = Balancer(3)
    long_history = read_prompt(_chat("z" * 40_000))
    bal.directory.record(0, long_history)  # worth ~10 requests in flight to the cost alone
    for k in range(60):
        bal.choose(read_prompt(_chat("z" * 40_000, "a", f"q{k}")))
        assert max(bal.inflight) - min(bal.inflight) <= bal.max_ahead(range(3)), bal.inflight


def test_a_burst_sharing_a_system_prompt_spreads_evenly_after_a_quiet_start():
    bal = Balancer(4)
    first = read_prompt(_chat("hello"))
    i = bal.choose(first)
    bal.release(i)
    bal.directory.record(i, first)  # only one replica has the system prompt
    for k in range(64):  # then 64 users at once, each with the same system prompt
        bal.choose(read_prompt(_chat(f"question {k} " + "x" * random.Random(k).randint(50, 400))))
    assert bal.inflight == [16, 16, 16, 16]


def test_a_conversation_stays_on_its_replica_until_the_load_gap_outweighs_its_history():
    short, long = "c" * 6000, "c" * (BLOCK_CHARS * 128)  # ~1.5k and ~8k tokens of one conversation's history
    for context in (short, long):
        bal = Balancer(2)
        bal.directory.record(1, read_prompt(_chat(context)))
        cached = bal.directory.cached_tokens(read_prompt(_chat(context, "a", "q")))[1]
        picks = [bal.choose(read_prompt(_chat(context, "a", f"q{k}"))) for k in range(12)]
        ahead = min(cached // LOAD_TOKENS + 1, 2)  # the cost and the bound (2 here: 12 requests on 2 replicas)
        assert picks[:ahead] == [1] * ahead, (len(context), picks)
        assert 0 < bal.inflight[1] - bal.inflight[0] <= ahead and sum(bal.inflight) == 12


# --------------------------------------------------------------------------- sticky routing


def _answered(bal, i, *turns, system=SYSTEM):
    bal.directory.record(i, read_prompt(_chat(*turns, system=system), True))


def test_sticky_keeps_a_returning_conversation_where_balanced_moves_it():
    """Three more requests on its replica than on the other: balanced sends a 10k-token history away, sticky does not."""
    history = "z" * 40_000
    for routing, home in (("balanced", 1), ("sticky", 0)):
        bal = Balancer(2, routing=routing)
        _answered(bal, 0, history)
        bal.inflight = [3, 0]
        assert bal.choose(read_prompt(_chat(history, "a", "q"), True)) == home, routing


def test_sticky_still_moves_a_conversation_past_its_bound_or_its_worth():
    long, short = "z" * 80_000, "z" * 6_000  # worth about 20 and 1.5 requests in flight
    for history, busy, home in ((long, 7, 0), (long, 8, 1), (short, 1, 0), (short, 3, 1)):
        bal = Balancer(2, routing="sticky")
        _answered(bal, 0, history)
        bal.inflight = [busy, 0]
        assert bal.choose(read_prompt(_chat(history, "a", "q"), True)) == home, (len(history), busy)
    bal = Balancer(2, routing="sticky")
    _answered(bal, 0, long)
    bal.inflight = [30, 18]  # the bound grows with the load: 24 a replica, so 12 ahead is within it
    assert bal.max_ahead([0, 1], returning=True) == 24 and bal.max_ahead([0, 1]) == 6
    assert bal.choose(read_prompt(_chat(long, "a", "q"), True)) == 0


def test_sticky_gives_new_conversations_no_more_room_than_balanced():
    """A long system prompt one replica holds is not a conversation returning to it."""
    system = "s" * 40_000
    for routing in ("balanced", "sticky"):
        bal = Balancer(4, routing=routing)
        _answered(bal, 0, "first question " + "x" * 600, system=system)
        for k in range(8):
            bal.choose(read_prompt(_chat(f"question {k} " + "y" * 600, system=system), True))
        assert max(bal.inflight) - min(bal.inflight) <= 2, (routing, bal.inflight)


@pytest.mark.parametrize("question", ["{:05d}xxxxx", "{:05d}" + "x" * 1000, "the same question"])
@pytest.mark.parametrize("shared", [40_000, BLOCK_CHARS * 512])
def test_sticky_spreads_short_questions_after_one_replica_was_away(question, shared):
    """Each question is a conversation of its own. Their prompts end inside the same block as the system prompt they
    share, or past the blocks read, so by blocks each would look like the last one coming back."""
    system = "s" * shared
    bal = Balancer(2, routing="sticky")
    bal.mark_down(1)
    first = [read_prompt(_chat(question.format(k), system=system), True) for k in (1, 2, 3)]
    for p in first:
        assert bal.choose(p) == 0
    bal.release(0)
    bal.answered(0, first[2], bal.epoch(0))
    bal.reached(1)
    for k in range(10, 110):
        p = read_prompt(_chat(question.format(k), system=system), True)
        i = bal.choose(p)
        bal.release(i)
        bal.answered(i, p, bal.epoch(i))
    assert bal.chosen == [3, 100]


def test_sticky_gives_the_extra_room_to_one_request_per_answer():
    """Two branches of one answered prompt: the first may use its replica's extra room, the second may not."""
    history = "z" * 80_000
    bal = Balancer(2, routing="sticky")
    _answered(bal, 0, history)
    bal.inflight = [3, 0]
    assert [bal.choose(read_prompt(_chat(history, f"a{k}", "q"), True)) for k in range(2)] == [0, 1]


def test_sticky_knows_a_conversation_longer_than_the_blocks_read():
    history = ["u" * 100_000, "a" * 100_000, "v" * 100_000]
    bal = Balancer(2, routing="sticky")
    _answered(bal, 0, *history)
    bal.inflight = [3, 0]
    assert bal.choose(read_prompt(_chat(*history, "b", "next"), True)) == 0


def test_only_messages_that_start_with_all_of_an_answered_prompts_go_on_from_it():
    old = read_prompt(_chat("one", "two", "three"), True)
    d = PrefixDirectory(1)
    d.record(0, old)
    go = lambda *turns, **kw: d.continued(read_prompt(_chat(*turns, **kw), True))[0]  # noqa: E731
    assert len(old.ends) == 4 and go("one", "two", "three", "four") == go("one", "two", "three", "x", "y") == old.ends[-1]
    for other in (("one", "two", "three"), ("one", "two"), ("one", "TWO", "three", "four"), ("one", "two", "three!", "x")):
        assert go(*other) is None, other
    assert go("one", "two", "three", "four", system="edited") is None
    assert go("one", "two", "three", "four", tools=[{"type": "function"}]) is None
    plain = read_prompt(_chat("one", "two", "three"))
    assert plain.ends == () and (plain.blocks, plain.tokens) == (old.blocks, old.tokens)  # balanced reads as before
    assert read_prompt(json.dumps({"model": "m", "prompt": "p" * 900}).encode(), True).ends == ()


def test_sticky_forgets_with_the_replica_and_with_time():
    now = [0.0]
    d = PrefixDirectory(2, ttl_s=60, max_entries=10, clock=lambda: now[0])
    old, prompt = read_prompt(_chat("z" * 4_000), True), read_prompt(_chat("z" * 4_000, "a", "q" * 600), True)
    d.record(0, old)
    assert d.continued(prompt) == [old.ends[-1], None] and d.continued(Prompt()) == [None, None]
    now[0] = 61.0
    assert d.continued(prompt) == [None, None]
    d.record(0, old)
    d.forget(0)
    assert d.continued(prompt) == [None, None]
    for k in range(30):
        d.record(1, read_prompt(_chat(f"{k} " + "y" * 600), True))
    assert len(d._ends[1]) == 10


@pytest.mark.parametrize("replicas,users", [(2, 4), (4, 8), (4, 128)])
def test_sticky_leaves_no_replica_idle_when_users_share_a_long_system_prompt(replicas, users):
    system = "s" * 40_000
    bal, rng = Balancer(replicas, routing="sticky"), random.Random(users)
    _answered(bal, 0, "hello", system=system)
    chats = [[f"user {u} " + "x" * 400] for u in range(users)]
    live = []
    for _ in range(200 * replicas):
        idle = [u for u in range(users) if u not in [v for v, _ in live]]
        if len(live) == users or (live and rng.random() < 0.5) or not idle:
            u, i = live.pop(rng.randrange(len(live)))
            bal.release(i)
            bal.directory.record(i, read_prompt(_chat(*chats[u], system=system), True))
            chats[u] = chats[u][-20:] if len(chats[u]) > 40 else chats[u] + ["a" * 300, "next " + "q" * 300]
        else:
            u = rng.choice(idle)
            live.append((u, bal.choose(read_prompt(_chat(*chats[u], system=system), True))))
    assert min(bal.chosen) >= 0.5 * sum(bal.chosen) / users, bal.chosen  # half of one user's requests, or more


def test_routing_is_checked_and_reported():
    assert Balancer(2).routing == Balancer(2).snapshot()["routing"] == "balanced"
    with pytest.raises(ValueError, match="balanced, sticky"):
        Balancer(2, routing="loose")


def test_requests_without_a_prompt_alternate_like_before():
    bal = Balancer(3)
    picks = []
    for _ in range(6):
        i = bal.choose(Prompt())
        picks.append(i)
        bal.release(i)
    assert sorted(picks) == [0, 0, 1, 1, 2, 2]


def test_an_unreachable_replica_is_left_out_for_a_while_then_tried_again():
    now = [0.0]
    bal = Balancer(2, clock=lambda: now[0])
    p = read_prompt(_chat("k" * 5000))
    bal.directory.record(0, p)
    assert bal.choose(p) == 0
    bal.release(0)
    bal.mark_down(0)
    assert bal.directory.cached_tokens(p)[0] == 0 and bal.snapshot()["replicas"][0]["unreachable"]
    assert [bal.choose(Prompt()) for _ in range(3)] == [1, 1, 1]  # even with less load on replica 0
    now[0] += 6
    assert bal.choose(Prompt()) == 0  # back in rotation
    epoch = bal.epoch(0)
    bal.mark_down(0)  # a stream that began before the replica died ends after it was marked down
    bal.answered(0, p, epoch)
    assert bal.directory.cached_tokens(p)[0] == 0
    bal.answered(1, p, bal.epoch(1))
    assert bal.directory.cached_tokens(p)[1] > 0
    bal.mark_down(1)
    bal.mark_down(0)
    assert bal.choose(Prompt()) in (0, 1)  # every replica down: still choose one rather than fail


# --------------------------------------------------------------------------- through the front end


def _engine(name: str, status: int = 200) -> FastAPI:
    app = FastAPI()
    app.state.count = 0

    async def chat(req: Request):
        body = await req.json()
        app.state.count += 1
        if status != 200:
            return JSONResponse({"error": {"message": "nope"}}, status_code=status)
        if body.get("stream"):
            async def gen():
                yield f"data: {json.dumps({'choices': [{'delta': {'content': name}}]})}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")
        return {"choices": [{"message": {"content": name}}], "usage": {"completion_tokens": 1}}

    app.add_api_route("/v1/chat/completions", chat, methods=["POST"])
    app.add_api_route("/v1/models", lambda: {"data": [{"id": "m"}]}, methods=["GET"])
    app.add_api_route("/health", lambda: {"ok": True}, methods=["GET"])
    return app


def _who(r) -> str:
    if r.headers["content-type"].startswith("text/event-stream"):
        line = next(ln for ln in r.text.splitlines() if ln.startswith("data: {"))
        return json.loads(line[6:])["choices"][0]["delta"]["content"]
    return r.json()["choices"][0]["message"]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_the_front_end_sends_a_returning_conversation_back_to_its_replica(stream):
    from rigtune.layout import create_lb_app

    a, b = _engine("a"), _engine("b")
    with _Server(a) as sa, _Server(b) as sb:
        with TestClient(create_lb_app([sa.url, sb.url])) as client:
            context = "d" * 8000
            first = _who(client.post("/v1/chat/completions", content=_chat(context, stream=stream)))
            for k in range(5):  # the same conversation comes back, one turn at a time
                r = client.post("/v1/chat/completions", content=_chat(context, "ok", f"more {k}", stream=stream))
                assert _who(r) == first
            assert client.get("/v1/models").status_code == 200
            snap = client.get("/rigtune/cluster").json()
            assert [r["url"] for r in snap["replicas"]] == [sa.url, sb.url]
            assert sum(r["chosen_where_prefix_expected_cached"] for r in snap["replicas"]) == 5
            assert [r["in_flight"] for r in snap["replicas"]] == [0, 0]
            assert sorted([a.state.count, b.state.count]) == [0, 6]


@pytest.mark.parametrize("status", [400, 500])
def test_a_prompt_the_engine_refused_is_not_remembered(status):
    from rigtune.layout import create_lb_app

    bad = _engine("bad", status=status)
    with _Server(bad) as sbad:
        app = create_lb_app([sbad.url, sbad.url])
        with TestClient(app) as client:
            for _ in range(3):
                assert client.post("/v1/chat/completions", content=_chat("e" * 8000)).status_code == status
            assert app.state.lb["balancer"].directory.sizes() == [0, 0]
            assert app.state.lb["inflight"] == [0, 0]


def test_an_unreachable_replica_is_forgotten_and_traffic_moves_to_the_live_one():
    from rigtune.layout import create_lb_app

    a, b = _engine("a"), _engine("b")
    with _Server(a) as sa:
        sb = _Server(b).__enter__()
        app = create_lb_app([sb.url, sa.url], poll_s=None)  # b first: the first request goes to it; no poll,
        # so the request is what finds b gone
        with TestClient(app) as client:
            context = "f" * 8000
            assert _who(client.post("/v1/chat/completions", content=_chat(context))) == "b"
            sb.__exit__(None, None, None)  # b's engine dies
            bal = app.state.lb["balancer"]
            bal.mark_down(1)  # bump a's epoch, so an answer paired with the wrong replica's epoch would not count
            bal._down_until[1] = 0.0
            first = client.post("/v1/chat/completions", content=_chat(context, "ok", "t"))  # tries b, then goes to a
            assert _who(first) == "a" and bal.directory.sizes()[1] > 0  # a's answer is remembered against a
            replies = [client.post("/v1/chat/completions", content=_chat(context, "ok", f"t{k}")) for k in range(5)]
            assert [_who(r) for r in replies] == ["a"] * 5
            snap = client.get("/rigtune/cluster").json()["replicas"]
            assert snap[0]["unreachable"] and snap[0]["prefix_blocks_remembered"] == 0
            assert snap[0]["could_not_connect"] == 1 and snap[1]["prefix_blocks_remembered"] > 0  # a's answers count
            assert a.state.count == 6 and app.state.lb["inflight"] == [0, 0]


def test_an_answer_that_ends_after_its_replica_was_marked_down_is_not_remembered():
    """The epoch is taken when the request is sent: a stream that began before the replica was marked down (and so
    lost its cache) must not put the prompt back in the directory when it ends."""
    import threading

    from rigtune.layout import create_lb_app

    go_on = threading.Event()
    eng = FastAPI()

    async def chat(req: Request):
        await req.json()

        async def gen():
            yield "data: {\"choices\": [{\"delta\": {\"content\": \"x\"}}]}\n\n"
            import anyio
            while not go_on.is_set():
                await anyio.sleep(0.02)
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    eng.add_api_route("/v1/chat/completions", chat, methods=["POST"])
    import httpx

    with _Server(eng) as s:
        app = create_lb_app([s.url])
        bal = app.state.lb["balancer"]
        with _Server(app) as front, httpx.Client(timeout=30) as client:  # a real server: TestClient buffers streams
            with client.stream("POST", front.url + "/v1/chat/completions",
                               content=_chat("g" * 8000, stream=True)) as r:
                lines = r.iter_lines()
                assert next(ln for ln in lines if ln.startswith("data: {"))
                bal.mark_down(0)  # the replica is found unreachable while this stream is still open
                go_on.set()
                assert [ln for ln in lines if ln.startswith("data:")][-1] == "data: [DONE]"
            for _ in range(100):  # the front end closes its side just after the client's
                if app.state.lb["inflight"] == [0]:
                    break
                import time
                time.sleep(0.02)
            assert bal.directory.sizes() == [0] and app.state.lb["inflight"] == [0]


def test_when_no_replica_can_be_reached_each_is_tried_once_then_502():
    from rigtune.layout import create_lb_app

    dead = [f"http://127.0.0.1:{_Server(_engine('x')).port}" for _ in range(3)]  # ports bound once, never served
    app = create_lb_app(dead, poll_s=None)  # no poll: the request tries each
    bal = app.state.lb["balancer"]
    for i in range(3):
        bal.mark_down(i)  # all already known down: the down filter keeps every one, so only exclusion stops repeats
    bal.inflight[1] = bal.inflight[2] = 1  # replica 0 is the cheapest every time, unless it is excluded
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", content=_chat("x"))
        message = r.json()["error"]["message"]
        assert r.status_code == 502 and "unavailable" in message
        assert "replica 0 " not in message and ("replica 1 " in message or "replica 2 " in message)  # the last tried
        assert app.state.lb["chosen"] == [1, 1, 1] and app.state.lb["inflight"] == [0, 1, 1]


def test_a_request_that_reached_its_engine_is_never_sent_again():
    """A timeout means the engine may be working on it: sending it elsewhere would run it twice."""
    import time

    from rigtune.layout import create_lb_app

    slow, fast = FastAPI(), _engine("fast")
    slow.state.count = 0

    async def hang(req: Request):
        await req.json()
        slow.state.count += 1
        import anyio
        await anyio.sleep(3)
        return {"choices": [{"message": {"content": "slow"}}]}

    slow.add_api_route("/v1/chat/completions", hang, methods=["POST"])
    with _Server(slow) as ss, _Server(fast) as sf:
        app = create_lb_app([ss.url, sf.url], request_timeout=0.5)
        with TestClient(app) as client:
            t = time.monotonic()
            r = client.post("/v1/chat/completions", content=_chat("x"))  # the first request goes to replica 0, slow
            assert r.status_code == 504 and time.monotonic() - t < 2.5  # a timeout, as from one engine
            assert slow.state.count == 1 and fast.state.count == 0
            assert not client.get("/rigtune/cluster").json()["replicas"][0]["unreachable"]  # slow is not down


def test_a_request_whose_connection_dropped_after_the_engine_read_it_is_never_sent_again():
    """An engine that reads the whole request and then drops the connection may be running it: a 502, not a retry."""
    import socket
    import threading

    from rigtune.layout import create_lb_app

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    seen = []

    def dropper():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:  # closed before its headers (a poll cancelled at shutdown)
                    break
                data += chunk
            if b"\r\n\r\n" not in data:
                conn.close()
                continue
            head, _, rest = data.partition(b"\r\n\r\n")
            length = int(next((ln.split(b":")[1] for ln in head.split(b"\r\n")
                               if ln.lower().startswith(b"content-length")), b"0"))
            while len(rest) < length:
                rest += conn.recv(65536)
            if head.startswith(b"POST"):  # not the front end's GET /metrics polls
                seen.append(len(rest))
            conn.close()  # read it all, then hang up without a reply

    threading.Thread(target=dropper, daemon=True).start()
    fast = _engine("fast")
    try:
        with _Server(fast) as sf:
            app = create_lb_app([f"http://127.0.0.1:{srv.getsockname()[1]}", sf.url])
            with TestClient(app) as client:
                r = client.post("/v1/chat/completions", content=_chat("x"))  # the first request goes to replica 0
                assert r.status_code == 502
                assert len(seen) == 1 and fast.state.count == 0
                snap = client.get("/rigtune/cluster").json()["replicas"]
                assert not snap[0]["unreachable"] and snap[0]["could_not_connect"] == 0
    finally:
        srv.close()


def test_replicas_are_served_like_one_engine():
    """The replicas front end is the single-engine proxy: the engine's headers pass through, /health lists the
    replicas, and the single-engine app still reports its one upstream."""
    from rigtune.layout import create_lb_app
    from rigtune.serve.proxy import create_app

    eng = FastAPI()

    async def chat(req: Request):
        await req.json()
        return JSONResponse({"choices": [{"message": {"content": "x"}}]}, headers={"x-engine-note": "kept"})

    eng.add_api_route("/v1/chat/completions", chat, methods=["POST"])
    with _Server(eng) as s1, _Server(_engine("b")) as s2:
        with TestClient(create_lb_app([s1.url, s2.url])) as client:
            r = client.post("/v1/chat/completions", content=_chat("x"))
            assert r.status_code == 200 and r.headers.get("x-engine-note") == "kept"
            assert client.get("/health").json()["replicas"] == [s1.url, s2.url]
        with TestClient(create_app(s1.url)) as client:
            assert client.get("/health").json()["upstream"] == s1.url
            assert client.get("/rigtune/cluster").status_code == 404


def test_a_connection_that_times_out_while_connecting_goes_to_another_replica(monkeypatch):
    import httpx

    from rigtune.layout import create_lb_app

    a = _engine("a")
    with _Server(a) as sa:
        slow = "http://127.0.0.1:9"  # never connected to: the send below times out for it
        original = httpx.AsyncClient.send

        async def send(self, req, **kw):
            if str(req.url).startswith(slow):
                raise httpx.ConnectTimeout("timed out connecting", request=req)
            return await original(self, req, **kw)

        monkeypatch.setattr(httpx.AsyncClient, "send", send)
        app = create_lb_app([slow, sa.url], poll_s=None)  # the request, not a poll, meets the timeout
        with TestClient(app) as client:
            assert _who(client.post("/v1/chat/completions", content=_chat("x"))) == "a"
            snap = client.get("/rigtune/cluster").json()["replicas"]
            assert snap[0]["could_not_connect"] == 1 and app.state.lb["inflight"] == [0, 0]


def test_a_large_body_is_digested_in_a_worker_thread(monkeypatch):
    import anyio.to_thread

    from rigtune.layout import create_lb_app
    from rigtune.serve.affinity import BIG_BODY

    ran: list = []
    original = anyio.to_thread.run_sync

    async def run_sync(fn, *args, **kw):
        ran.append(getattr(fn, "__name__", ""))
        return await original(fn, *args, **kw)

    monkeypatch.setattr(anyio.to_thread, "run_sync", run_sync)
    a = _engine("a")
    with _Server(a) as sa:
        with TestClient(create_lb_app([sa.url])) as client:
            assert client.post("/v1/chat/completions", content=_chat("s" * 1000)).status_code == 200
            assert "read_prompt" not in ran
            assert client.post("/v1/chat/completions", content=_chat("b" * BIG_BODY)).status_code == 200
            assert "read_prompt" in ran


def test_hybrid_with_replicas_spills_past_the_limit_and_never_forwards_the_privacy_header():
    """The single-engine hybrid rules over replicas: past `max_local_in_flight` (all replicas together) a request
    spills; a local-only one stays; the X-Rigtune-Policy header never reaches a replica."""
    import threading
    import time

    import anyio
    import httpx

    from rigtune.serve.hybrid import parse_spillover
    from rigtune.serve.proxy import create_app

    def recording(name):
        app = FastAPI()
        app.state.headers, app.state.gate = [], threading.Event()
        app.state.gate.set()

        async def chat(req: Request):
            await req.json()
            app.state.headers.append({k.lower() for k in req.headers})
            while not app.state.gate.is_set():
                await anyio.sleep(0.02)
            return {"choices": [{"message": {"content": name}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

        app.add_api_route("/v1/chat/completions", chat, methods=["POST"])
        return app

    a, b, cloud = recording("a"), recording("b"), recording("cloud")
    with _Server(a) as sa, _Server(b) as sb, _Server(cloud) as sc:
        app = create_app(sa.url, replicas=[sa.url, sb.url], spillover=parse_spillover(f"{sc.url}@m"),
                         max_local_in_flight=1)
        with _Server(app) as front, httpx.Client(timeout=30) as client:
            url = front.url + "/v1/chat/completions"
            a.state.gate.clear()
            b.state.gate.clear()
            held = threading.Thread(target=lambda: client.post(url, content=_chat("first")))
            held.start()  # takes the one local slot and waits
            deadline = time.monotonic() + 30  # generous: a loaded machine can take seconds to start the thread
            while not (a.state.headers or b.state.headers) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert a.state.headers or b.state.headers, "the first request never reached a replica"
            spilled = client.post(url, content=_chat("second"))
            assert spilled.headers["x-rigtune-route"] == "spillover" and _who(spilled) == "cloud"
            pinned = threading.Thread(target=lambda: client.post(url, content=_chat("third"),
                                                                headers={"X-Rigtune-Policy": "local-only"}))
            pinned.start()  # stays local past the limit
            deadline = time.monotonic() + 30
            while len(a.state.headers) + len(b.state.headers) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            a.state.gate.set()
            b.state.gate.set()
            held.join()
            pinned.join()
            seen = a.state.headers + b.state.headers
            assert len(seen) == 2 and not any("x-rigtune-policy" in h for h in seen)
            assert app.state.lb["inflight"] == [0, 0]
            snap = client.get(front.url + "/rigtune/hybrid").json()
            assert snap["local_requests"] == 2 and snap["spilled_requests"] == 1, snap


def test_one_engine_still_does_not_count_a_request_it_cannot_build_in_the_drift_watch():
    from rigtune.serve.proxy import create_app

    from types import SimpleNamespace

    counts = {"began": 0, "ended": 0}
    watch = SimpleNamespace(began=lambda: counts.update(began=counts["began"] + 1),
                            ended=lambda: counts.update(ended=counts["ended"] + 1), should_warn=lambda: False)
    a = _engine("a")
    with _Server(a) as sa:
        with TestClient(create_app(sa.url, watch=watch), raise_server_exceptions=False) as client:
            r = client.post("/v1/chat/completions", content=_chat("x"), headers={"x-note": b"caf\xe9"})
            assert r.status_code == 500 and counts == {"began": 0, "ended": 0}


@pytest.mark.parametrize("replicas", [False, True])
def test_the_engines_date_and_server_headers_are_not_sent_twice(replicas):
    import httpx

    from rigtune.serve.proxy import create_app

    with _Server(_engine("a")) as sa:
        app = create_app(sa.url, replicas=[sa.url] if replicas else None)
        with _Server(app) as front, httpx.Client(timeout=30) as client:  # a real server sets its own Date and Server
            r = client.post(front.url + "/v1/chat/completions", content=_chat("x"))
            assert r.status_code == 200
            assert len(r.headers.get_list("date")) == 1 and len(r.headers.get_list("server")) == 1


def test_a_replica_counts_as_gone_until_a_request_reaches_it_again():
    """Being left out of choose() lasts DOWN_S; being out of the hybrid limit lasts until the replica answers, so a
    replica still down after DOWN_S does not hand its share back to the others."""
    now = [0.0]
    bal = Balancer(2, clock=lambda: now[0])
    assert bal.share_up(8) == 8
    bal.mark_down(1)
    assert bal.share_up(8) == 4
    now[0] += 6  # left out no longer, but nothing has reached it
    assert bal.share_up(8) == 4 and bal.choose(Prompt(), exclude=[0]) == 1
    bal.release(1)
    bal.reached(1)  # a request got through
    assert bal.share_up(8) == 8
    bal.mark_down(0)
    bal.mark_down(1)
    assert bal.share_up(8) == 0  # none reachable, none may be tried yet: every request that may spill does
    now[0] += 6
    assert bal.share_up(8) == 1  # one at a time finds out whether one is back
    bal.reached(0)
    assert bal.share_up(8) == 4
    assert [r["unreachable"] for r in bal.snapshot()["replicas"]] == [False, True]


def test_the_hybrid_limit_shrinks_to_the_replicas_that_can_be_reached():
    """With one of two replicas down the live one must not take the whole limit: past its share requests spill."""
    import threading
    import time

    import anyio
    import httpx

    from rigtune.serve.hybrid import parse_spillover
    from rigtune.serve.proxy import create_app

    gate = threading.Event()
    eng, cloud = FastAPI(), _engine("cloud")
    eng.state.count = 0

    async def chat(req: Request):
        await req.json()
        eng.state.count += 1
        while not gate.is_set():
            await anyio.sleep(0.02)
        return {"choices": [{"message": {"content": "a"}}]}

    eng.add_api_route("/v1/chat/completions", chat, methods=["POST"])
    dead = f"http://127.0.0.1:{_Server(_engine('x')).port}"
    with _Server(eng) as sa, _Server(cloud) as sc:
        app = create_app(sa.url, replicas=[sa.url, dead], spillover=parse_spillover(f"{sc.url}@m"), poll_s=None,
                         max_local_in_flight=4)
        bal = app.state.lb["balancer"]
        with _Server(app) as front, httpx.Client(timeout=30) as client:
            url = front.url + "/v1/chat/completions"
            assert client.get(front.url + "/rigtune/cluster").json()["max_local_in_flight_now"] == 4
            bal.mark_down(1, for_s=60)  # found unreachable (left out long enough for the test, however slow)
            assert client.get(front.url + "/rigtune/cluster").json()["max_local_in_flight_now"] == 2
            bal.mark_down(0, for_s=0.0)  # taken for gone too, but it may be tried at once: one request finds out
            assert client.get(front.url + "/rigtune/cluster").json()["max_local_in_flight_now"] == 1
            gate.set()
            probe = client.post(url, content=_chat("probe"))
            assert probe.headers["x-rigtune-route"] == "local" and _who(probe) == "a"
            assert client.get(front.url + "/rigtune/cluster").json()["max_local_in_flight_now"] == 2  # it answered
            gate.clear()
            eng.state.count = 0
            held = [threading.Thread(target=lambda: client.post(url, content=_chat("h"))) for _ in range(2)]
            for t in held:
                t.start()
            for _ in range(200):
                if eng.state.count == 2:
                    break
                time.sleep(0.02)
            third = client.post(url, content=_chat("third"))  # the live replica has its share: this one spills
            assert third.headers["x-rigtune-route"] == "spillover" and _who(third) == "cloud"
            gate.set()
            for t in held:
                t.join()
            bal.mark_down(0, for_s=60)  # none reachable: everything that may spill does
            assert client.get(front.url + "/rigtune/cluster").json()["max_local_in_flight_now"] == 0
            assert client.post(url, content=_chat("fourth")).headers["x-rigtune-route"] == "spillover"


@pytest.mark.parametrize("pools", [False, True])
def test_the_server_stops_though_a_poll_swallowed_its_first_cancellation(monkeypatch, pools):
    """The poll is cancelled inside a network call, where a cancellation that meets a timeout or a finished connection
    can be lost. Cancelled once and waited for, the server then never stopped (seen in CI's container, 16 Dec 2026)."""
    import asyncio
    import threading

    import httpx

    from rigtune.serve.proxy import create_app

    reading, swallowed = threading.Event(), []

    async def get(self, url, **kw):
        reading.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            if swallowed:
                raise
            swallowed.append(1)
            raise httpx.ReadTimeout("cancelled at the same moment") from None

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    urls = ["http://127.0.0.1:9", "http://127.0.0.1:10"]
    app = (create_app(urls[0], None, prefills=urls[0], decodes=urls[1], poll_s=0.05) if pools
           else create_app(urls[0], None, replicas=urls, poll_s=0.05))

    def serve():
        with TestClient(app):
            assert reading.wait(10)

    run = threading.Thread(target=serve, daemon=True)
    run.start()
    run.join(20)
    assert swallowed and not run.is_alive()


def test_a_request_httpx_cannot_build_does_not_leak_a_slot():
    from rigtune.layout import create_lb_app

    a = _engine("a")
    with _Server(a) as sa:
        app = create_lb_app([sa.url])
        with TestClient(app, raise_server_exceptions=False) as client:
            r = client.post("/v1/chat/completions", content=_chat("x"), headers={"x-note": b"caf\xe9"})
            assert r.status_code in (200, 500)
            assert app.state.lb["inflight"] == [0]


# --------------------------------------------------------------------------- engine readings (/metrics)


VLLM_METRICS = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 7.0
vllm:num_requests_running{engine="1",model_name="m"} 1.0
vllm:num_requests_waiting{engine="0",model_name="m"} 3.0
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.91
vllm:num_requests_running_total 99
vllm:prompt_tokens_total{model_name="m"} 12345.0
"""
SGLANG_METRICS = """sglang:num_running_reqs{model_name="m"} 4
sglang:num_queue_reqs{model_name="m"} 2
sglang:token_usage{model_name="m"} 0.5
"""


def test_engine_metrics_are_read_from_vllm_and_sglang_and_nothing_else():
    from rigtune.serve.affinity import EngineReading, read_engine_metrics

    assert read_engine_metrics(VLLM_METRICS) == EngineReading(running=8, waiting=3, kv_usage=0.91)
    assert read_engine_metrics(SGLANG_METRICS) == EngineReading(running=4, waiting=2, kv_usage=0.5)
    for junk in ("", "not prometheus", "vllm:kv_cache_usage_perc 0.5\n", "vllm:num_requests_waiting NaN\n",
                 'vllm:num_requests_running{engine="0"} 1e308\nvllm:num_requests_running{engine="1"} 1e308\n'):
        assert read_engine_metrics(junk) is None


def test_a_queue_the_engine_reports_steers_requests_away_until_the_reading_is_stale():
    from rigtune.serve.affinity import READING_FRESH_S, EngineReading

    now = [0.0]
    bal = Balancer(2, clock=lambda: now[0])
    bal.observe(0, EngineReading(running=4, waiting=3))
    picks = []
    for _ in range(4):
        i = bal.choose(Prompt())
        picks.append(i)
        bal.release(i)
    assert picks == [1, 1, 1, 1]  # replica 0's engine has a queue the front end cannot see
    assert bal.snapshot()["replicas"][0]["engine"] == {"running": 4, "waiting": 3, "kv_usage": None, "age_s": 0.0}
    now[0] += READING_FRESH_S + 0.1  # it stopped reporting: the queue it last reported no longer counts
    picks = []
    for _ in range(4):
        i = bal.choose(Prompt())
        picks.append(i)
        bal.release(i)
    assert sorted(picks) == [0, 0, 1, 1]


def _metrics_engine(name: str, metrics: str) -> FastAPI:
    app = _engine(name)
    app.add_api_route("/metrics", lambda: __import__("fastapi").Response(metrics, media_type="text/plain"),
                      methods=["GET"])
    return app


def test_the_front_end_polls_each_engine_and_avoids_the_one_with_a_queue():
    import time

    from rigtune.layout import create_lb_app

    queued = _metrics_engine("queued", "vllm:num_requests_running 8\nvllm:num_requests_waiting 6\n")
    idle = _metrics_engine("idle", "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n")
    with _Server(queued) as sq, _Server(idle) as si:
        with TestClient(create_lb_app([sq.url, si.url], poll_s=0.05)) as client:
            for _ in range(100):
                engines = [r["engine"] for r in client.get("/rigtune/cluster").json()["replicas"]]
                if all(engines):
                    break
                time.sleep(0.02)
            assert engines[0]["waiting"] == 6 and engines[1]["waiting"] == 0
            whos = [_who(client.post("/v1/chat/completions", content=_chat(f"q{k}"))) for k in range(4)]
            assert whos == ["idle"] * 4


def test_the_poll_finds_a_dead_replica_before_a_request_does_and_sees_it_come_back():
    import time

    from rigtune.layout import create_lb_app

    a, b = _engine("a"), _engine("b")
    with _Server(a) as sa:
        dead_port = _Server(b)  # its port, not yet served
        app = create_lb_app([sa.url, f"http://127.0.0.1:{dead_port.port}"], poll_s=0.05)
        with TestClient(app) as client:
            snap = lambda: client.get("/rigtune/cluster").json()["replicas"]  # noqa: E731
            for _ in range(200):
                if snap()[1]["unreachable"]:
                    break
                time.sleep(0.02)
            assert snap()[1]["unreachable"] and snap()[1]["could_not_connect"] == 0  # the poll found it, no request
            assert [_who(client.post("/v1/chat/completions", content=_chat(f"q{k}"))) for k in range(3)] == ["a"] * 3
            with dead_port:  # it comes up
                for _ in range(300):
                    if not snap()[1]["unreachable"]:
                        break
                    time.sleep(0.02)
                assert not snap()[1]["unreachable"] and snap()[1]["left_out_for_s"] == 0  # back, and chosen at once
                whos = [_who(client.post("/v1/chat/completions", content=_chat(f"r{k}", system="")))
                        for k in range(4)]  # no shared prefix that would keep them on a, which holds it
                assert sorted(whos) == ["a", "a", "b", "b"]


def test_the_poll_survives_a_bad_reading_and_a_busy_engine_is_not_marked_gone(monkeypatch):
    """An exception inside one reading is logged and the polling goes on; a connection the engine does not accept in
    time (busy, not gone) only misses a reading."""
    import time

    import httpx

    import rigtune.serve.proxy as proxy
    from rigtune.layout import create_lb_app

    calls = {"n": 0}
    real = proxy.read_engine_metrics

    def flaky(text):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OverflowError("a reading it cannot take")
        return real(text)

    monkeypatch.setattr(proxy, "read_engine_metrics", flaky)
    busy = _metrics_engine("busy", "vllm:num_requests_running 1\nvllm:num_requests_waiting 0\n")
    a = _metrics_engine("a", "vllm:num_requests_running 2\nvllm:num_requests_waiting 1\n")
    original = httpx.AsyncClient.send
    with _Server(a) as sa, _Server(busy) as sb:
        async def send(self, req, **kw):
            if str(req.url).startswith(sb.url) and req.url.path == "/metrics":
                raise httpx.ConnectTimeout("not accepted in time", request=req)
            return await original(self, req, **kw)

        monkeypatch.setattr(httpx.AsyncClient, "send", send)
        with TestClient(create_lb_app([sa.url, sb.url], poll_s=0.05)) as client:
            for _ in range(200):
                reps = client.get("/rigtune/cluster").json()["replicas"]
                if reps[0]["engine"]:
                    break
                time.sleep(0.02)
            assert calls["n"] >= 2 and reps[0]["engine"]["waiting"] == 1  # it read again after the failure
            assert not reps[1]["unreachable"] and reps[1]["engine"] is None  # busy: no reading, not gone


def test_sticky_choose_is_atomic_and_unspends_on_failure():
    import threading

    bal = Balancer(2, routing="sticky")
    sys_prompt = "s" * 24_000  # ~6,000 tokens: beats 3 x 1024 load penalty on warm replica 0
    t1 = read_prompt(_chat("u1", system=sys_prompt), ends=True)
    bal.answered(0, t1, bal.epoch(0))
    for _ in range(3):
        bal.inflight[0] += 1

    # Two concurrent branches from Turn 1: single-spend must let at most one take warm replica 0.
    t2a = read_prompt(_chat("u1", "a1", "u2a", system=sys_prompt), ends=True)
    t2b = read_prompt(_chat("u1", "a1", "u2b", system=sys_prompt), ends=True)
    barrier = threading.Barrier(2)
    picks = []

    def run(p):
        barrier.wait()
        picks.append(bal.choose(p))

    threads = [threading.Thread(target=run, args=(p,)) for p in (t2a, t2b)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(5)
    assert sorted(picks) == [0, 1]

    # Failed Turn 2 on warm replica 0 restores the spent turn end so a retry goes back to replica 0.
    bal2 = Balancer(2, routing="sticky")
    bal2.answered(0, t1, bal2.epoch(0))
    bal2.inflight[0] = 4
    ep = bal2.epoch(0)
    first = bal2.choose(t2a)
    assert first == 0
    bal2.release(0)
    bal2.unspend(0, t2a, ep)
    retry = bal2.choose(t2a)
    assert retry == 0


def test_sticky_long_prefix_responses_input_and_migration_cleanup():
    # Past MAX_BLOCKS (131,072 chars), a returning conversation still prefers its warm replica at inflight=[1, 0].
    bal = Balancer(2, routing="sticky")
    sys_big = "s" * 131_072
    a1 = read_prompt(_chat("a" * 20_000, system=sys_big), ends=True)
    b1 = read_prompt(_chat("b" * 20_000, system=sys_big), ends=True)
    bal.answered(0, a1, bal.epoch(0))
    bal.answered(1, b1, bal.epoch(1))
    bal.inflight[0] = 1
    a2 = read_prompt(_chat("a" * 20_000, "r1", "next", system=sys_big), ends=True)
    assert bal.choose(a2) == 0

    # OpenAI Responses API `input: [...]` produces message ends.
    resp_raw = json.dumps({"model": "m", "input": [{"role": "user", "content": "hi"}]}).encode()
    assert len(read_prompt(resp_raw, ends=True).ends) == 1

    # When a conversation migrates to replica 1, Turn 1's stale end is removed from replica 0.
    bal3 = Balancer(3, routing="sticky")
    t1 = read_prompt(_chat("u1", system="s" * 2000), ends=True)
    t2 = read_prompt(_chat("u1", "a1", "u2", system="s" * 2000), ends=True)
    t3 = read_prompt(_chat("u1", "a1", "u2", "a2", "u3", system="s" * 2000), ends=True)
    bal3.answered(0, t1, bal3.epoch(0))
    bal3.answered(1, t2, bal3.epoch(1))
    cont = bal3.directory.continued(t3)
    assert cont[0] is None and cont[1] is not None and cont[2] is None
