"""benchmarks/make_sharegpt_sessions.py: ShareGPT conversations as rigtune sessions, disjoint between seeds."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location("make_sharegpt_sessions",
                                                  ROOT / "benchmarks" / "make_sharegpt_sessions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record(i, *turns):
    return {"id": str(i), "conversations": [{"from": f, "value": v} for f, v in turns]}


ASK = "Please explain how a hash map handles collisions."  # past the 20 characters a first turn needs


def test_a_conversation_is_kept_as_alternating_exchanges():
    conv = _script().conversation
    assert conv(_record(1, ("human", ASK), ("gpt", "Chaining or probing."), ("human", "Which is faster?"),
                        ("gpt", "It depends."))) == [
        {"role": "user", "content": ASK}, {"role": "assistant", "content": "Chaining or probing."},
        {"role": "user", "content": "Which is faster?"}, {"role": "assistant", "content": "It depends."}]
    # a last question without its answer is left out; a break in the alternation ends the conversation there
    assert len(conv(_record(2, ("human", ASK), ("gpt", "Yes."), ("human", "And then?")))) == 2
    assert len(conv(_record(3, ("human", ASK), ("gpt", "Yes."), ("gpt", "Also."), ("human", "Hm"), ("gpt", "x")))) == 2
    # nothing usable: a first turn from the assistant, a short first question, no answer, an empty answer
    for bad in (_record(4, ("gpt", ASK), ("human", "ok")), _record(5, ("human", "hi"), ("gpt", "Hello!")),
                _record(6, ("human", ASK)), _record(7, ("human", ASK), ("gpt", "  ")), {"id": "8"}):
        assert conv(bad) is None


def test_a_conversation_is_cut_at_its_caps_on_an_exchange(monkeypatch):
    mod = _script()
    monkeypatch.setattr(mod, "MAX_TURNS", 2)
    many = _record(1, *[("human" if i % 2 == 0 else "gpt", f"{ASK} {i}") for i in range(10)])
    assert len(mod.conversation(many)) == 4
    monkeypatch.setattr(mod, "MAX_TURNS", 8)
    monkeypatch.setattr(mod, "MAX_CHARS", len(ASK) + 30)
    # the answer that would pass the cap goes, and the question it answers with it
    assert mod.conversation(_record(2, ("human", ASK), ("gpt", "x" * 40))) is None
    assert len(mod.conversation(_record(3, ("human", ASK), ("gpt", "short"), ("human", "y" * 40), ("gpt", "z")))) == 2


def test_seeds_take_disjoint_blocks_of_one_fixed_order(monkeypatch):
    mod = _script()
    monkeypatch.setattr(mod, "BLOCK", 10)
    records = [_record(i, ("human", f"{ASK} #{i}"), ("gpt", "Sure.")) for i in range(35)]
    order = mod.ordered(records)
    assert sorted(s["session"] for s in order) == sorted(f"sharegpt-{i}" for i in range(35))
    a, b, c = (mod.block(order, k, 10) for k in range(3))
    names = [s["session"] for s in a + b + c]
    assert len(set(names)) == 30
    assert mod.block(order, 1, 4) == b[:4]  # a smaller file of a seed is the start of its block
    with pytest.raises(ValueError, match="seeds 0 to 2"):
        mod.block(order, 3, 1)
    with pytest.raises(ValueError, match="1 to 10"):
        mod.block(order, 0, 11)


def test_the_order_does_not_depend_on_the_seed_asked_for(monkeypatch):
    mod = _script()
    records = [_record(i, ("human", f"{ASK} #{i}"), ("gpt", "Sure.")) for i in range(50)]
    assert mod.ordered(records) == mod.ordered(records)
    assert [s["session"] for s in mod.ordered(records)] != [f"sharegpt-{i}" for i in range(50)]  # shuffled


def test_the_file_is_read_by_rigtune_as_sessions_replayed_turn_by_turn(tmp_path, monkeypatch):
    from rigtune.calibrate.datasets import read_sessions

    mod = _script()
    monkeypatch.setattr(mod, "BLOCK", 5)
    source = tmp_path / "sharegpt.json"
    source.write_text(json.dumps([_record(i, ("human", f"{ASK} #{i}"), ("gpt", "Sure."), ("human", "And more?"),
                                          ("gpt", "Yes.")) for i in range(10)]), encoding="utf-8")
    out = tmp_path / "s1.jsonl"
    assert mod.main(["-n", "3", "--seed", "1", "--out", str(out), "--source", str(source)]) == 0
    sessions = read_sessions(out)
    assert len(sessions) == 3 and all(s.turns == 2 for s in sessions)
    assert mod.main(["-n", "3", "--seed", "2", "--out", str(out), "--source", str(source)]) == 2
