"""benchmarks/sim_cache_levels.py: the simulated cache levels keep their own rules."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "sim_cache_levels.py"
spec = importlib.util.spec_from_file_location("sim_cache_levels", PATH)
sim = importlib.util.module_from_spec(spec)
sys.modules["sim_cache_levels"] = sim
spec.loader.exec_module(sim)

A = dict(engines=2, prefill=1e4, load=1.7e5, pull=7e4, tpot=0.01, beta=0.03, ttl=600.0, directory=16384)


@pytest.fixture(scope="module")
def sessions():
    return sim.make("coding", 40, 0, None)


def run(setup, sessions, l1=1200, l2=2400, users=8, **a):
    return sim.simulate(setup, sessions, users, 3, l1, l2, {**A, **a}, 0)


def test_blocks_stand_for_one_exact_prefix():
    c = sim.Chains()
    one = c.blocks([("a", 100), ("b", 92)])
    assert len(one) == 3 and c.blocks([("a", 100), ("b", 92), ("c", 63)]) == one  # a part block is not cached
    assert c.blocks([("a", 100), ("x", 92)])[:1] == one[:1] and c.blocks([("a", 100), ("x", 92)])[1] != one[1]
    assert c.blocks([("x", 64), ("a", 100)])[1] not in one  # the same text after another start is another block


@pytest.mark.parametrize("setup", list(sim.SETUPS))
def test_every_setup_answers_the_same_work_and_every_prompt_token_is_accounted_for(setup, sessions):
    r, base = run(setup, sessions), run("gpu", sessions)
    assert r["requests"] == base["requests"] == sum(len(s) for s in sessions[8:24])
    assert r["l1"] + r["l2"] + r["l3"] + r["again"] + r["new"] == pytest.approx(1)
    assert (r["l2"] > 0) == (setup[:3] != "gpu") and (r["l3"] > 0) == (r["moved"] > 0 and setup[:2] == "l3")


def test_nothing_is_read_twice_when_everything_fits_and_one_engine_serves(sessions):
    r = run("gpu", sessions, l1=10**6, engines=1)
    assert r["again"] == 0 and r["moved"] == 0
    assert run("gpu", sessions, engines=1)["again"] > 0.05


def test_a_pool_holds_what_any_engine_read(sessions):
    assert run("pooled", sessions, l2=10**6)["again"] == 0
    assert run("l2-lru", sessions, l2=10**6)["again"] > 0  # moved conversations are read again


def test_lru_drops_a_prompts_tail_before_its_head():
    c = sim.LRU(3)
    c.put([1, 2, 3, 4], 0, 0.0)
    assert list(c.d) == [3, 2, 1]


@pytest.mark.parametrize("choice", ["tree", "oracle"])
def test_tree_drops_dead_branches_then_private_tails_then_what_is_shared(choice):
    c = sim.Tree(6, choice)
    c.put([1, 2, 10, 11], 0, 0.0)
    c.put([1, 2, 20, 21], 1, 1.0)
    assert len(c.owner) == 6
    c.left(0, [1, 2, 10], 50.0)  # user 0 went another way after 10, and comes back last
    c.left(1, [1, 2, 20, 21], 9.0)
    c.put([1, 2, 30], 2, 2.0)
    assert 11 not in c and 10 in c  # the dead branch went first
    c.put([1, 2, 30, 31], 2, 3.0)
    assert 10 not in c and {1, 2, 20, 21, 30, 31} == set(c.owner)  # then the longest idle, or the last one back
    c.left(1, [], 0.0)
    c.put([1, 2, 30, 31, 32, 33], 2, 4.0)
    assert {1, 2, 30, 31, 32, 33} == set(c.owner)


@pytest.mark.parametrize("choice", ["tree", "oracle", "random"])
def test_the_tree_never_holds_more_than_its_size_and_agrees_with_itself(choice):
    rng, c = random.Random(0), sim.Tree(50, choice)
    for k in range(400):
        u = rng.randrange(6)
        blocks = [1, 2, 3] + [100 * u + i for i in range(10, 10 + rng.randrange(1, 30))]
        c.put(blocks, u, float(k))
        c.left(u, blocks if rng.random() < 0.8 else [], k + rng.random() * 9)
        kept = set(c.dead) | set(c.shared) | {b for d in c.private.values() for b in d}
        assert len(c.owner) <= 50 and kept == set(c.owner)


def test_users_who_keep_the_load_up_never_meet_their_own_cache():
    """The review's case: one user's counted conversation is long, the other's are short, and go on until it ends. With
    few conversations supplied or many, a RAM cache must not help work that nobody has sent before."""
    a = dict(A, engines=1, prefill=64, beta=0, no_think=True)
    for n in (8, 800):
        ss = [[sim.Step((i,), (i,), 65, 1, 0)] * (25 if i % 8 == 3 else 1) for i in range(n)]
        rows = [sim.simulate(setup, ss, 2, 2, 3, 32, a, 0) for setup in ("gpu", "l2-lru", "l2-sticky")]
        assert [r["requests"] for r in rows] == [26] * 3, n
        assert [r["task_s"] for r in rows] == pytest.approx([14.40625] * 3), n


def test_a_copy_shares_what_conversations_share_and_nothing_else(sessions):
    shared = sim.shared_blocks(sessions)
    copy = sim.copied(sessions[3], 2, shared)
    old, new = ({b for t in s for b in t.held} for s in (sessions[3], copy))
    assert old & new == old & shared and shared and len(old) == len(new)
    assert [(t.tokens, t.out, len(t.prompt)) for t in copy] == [(t.tokens, t.out, len(t.prompt)) for t in sessions[3]]
    assert not {e for t in copy for e in t.digest.ends} & {e for t in sessions[3] for e in t.digest.ends}


def test_the_rate_counts_from_the_first_counted_request():
    a = dict(A, engines=1, prefill=100, tpot=0.0, no_think=True)
    r = sim.simulate("gpu", [[sim.Step((), (), 50, 1, 0)]] * 2, 1, 2, 10, 10, a, 11)
    assert r["requests"] == 1 and r["task_s"] == pytest.approx(0.5) and r["requests_per_s"] == pytest.approx(2.0)


def test_a_conversation_coming_back_is_one_to_the_router(sessions):
    d = sim.PrefixDirectory(1)
    went_on = 0
    for before, after in zip(sessions[0], sessions[0][1:]):
        d.record(0, before.digest)
        went_on += d.continued(after.digest)[0] == before.digest.ends[-1]
    assert went_on >= 0.7 * (len(sessions[0]) - 1)  # all but the steps tried again
    assert d.continued(sessions[1][0].digest) == [None]
