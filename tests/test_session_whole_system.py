"""A session file's shared system prompt, for its cold pass (review nit): every session's first system message must be
the same whole message. Sessions whose first messages only begin alike (an agent's fixed instructions, then its own
memory) share no prompt a cold pass could be the first fill of."""

from __future__ import annotations

import json

from rigtune.calibrate import datasets
from rigtune.calibrate import measure as M
from rigtune.calibrate.workload import workload_from_file

FIXED = "You are a careful coding agent. Follow the repository's conventions. " * 6


def _write(path, systems):
    lines = [{"session": f"r{k}", "request": 1, "max_tokens": 4,
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": f"task {k}"}]}
             for k, system in enumerate(systems)]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def test_one_whole_system_message_every_session_starts_with_is_a_cold_prefix(tmp_path):
    wl = workload_from_file(_write(tmp_path / "same.jsonl", [FIXED] * 12)).ensure_prompts()
    assert M._cold_prefix(wl)


def test_first_messages_that_only_begin_alike_are_not(tmp_path):
    systems = [FIXED + f"Memory: task {k} touched file_{k}.py." for k in range(12)]
    wl = workload_from_file(_write(tmp_path / "memory.jsonl", systems)).ensure_prompts()
    assert M._shared_system(wl)  # the warm-up still primes their common start, as before
    assert not M._cold_prefix(wl)
    assert M._reads_prefix_counters(wl)  # a session file's levels read the counters either way


def test_one_first_message_that_is_not_a_system_message_is_not_one(tmp_path):
    lines = [{"session": f"r{k}", "request": 1, "max_tokens": 4,
              "messages": [{"role": "user", "content": FIXED}, {"role": "assistant", "content": "ok"},
                           {"role": "user", "content": f"task {k}"}]} for k in range(12)]
    path = tmp_path / "users.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    assert not M._cold_prefix(workload_from_file(path).ensure_prompts())
