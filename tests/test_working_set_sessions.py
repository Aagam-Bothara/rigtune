"""The sessions that make up a level's peak working set are recorded with it. The mean number live over the level is
another figure: multiplied up over a replicas trial's load generators it lost a whole conversation."""

from __future__ import annotations

import dataclasses

import pytest

from rigtune.calibrate import measure as M
from rigtune.calibrate.datasets import Session, Step
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import Workload
from rigtune.models import TrialMetrics, TrialResult


def _workload(n=60, turns=3, pool=5, users=5):
    sessions = [Session(id=f"s{i}", system="", steps=tuple(Step(user=f"q{t}") for t in range(turns))) for i in range(n)]
    return Workload(sessions=True, source="file:unused", session_list=sessions, n_prompts=n, session_pool=pool,
                    prompts=[s.first_turn for s in sessions], fitted=True, concurrencies=(users,))


def _replay(level, users, prompts):
    """The level's outcomes from the real scheduler, in rounds: every user's step sent, then every one answered.
    `prompts[turn - 1]` tokens a prompt and one a reply."""
    sched = M._SessionScheduler(level.session_list, users, level.pool_at(users), level.turn_budget(users),
                                lambda state, messages: True, counter=TokenCounter(encode=lambda s: len(s.split()), name="words"))
    sent = []
    while True:
        batch = []
        while len(batch) < users and (item := sched.next()) is not None:
            batch.append(item)
        if not batch:
            return sent + sched.close()
        for state, messages, meta in batch:
            out = dataclasses.replace(meta, ok=True, prompt_tokens=prompts[meta.turn - 1], tokens=1, text="a",
                                      duration_s=0.1, ttft_s=0.05)
            sched.done(state, messages, out)
            sent.append(out)


def test_the_sessions_behind_the_peak_are_recorded_with_it():
    level = dataclasses.replace(_workload(), level_turns=12)
    m = M._metrics_from(_replay(dataclasses.replace(level, session_pool=2), 2, (20_000, 33_999, 33_999)), 1.0, 2)
    assert (m.working_set_tokens, m.working_set_sessions) == (68_000, 2)


def test_a_session_whose_first_answer_has_not_come_is_not_behind_the_peak():
    sched = M._SessionScheduler(_workload().session_list, 2, 2, 12, lambda state, messages: True)
    first, messages, meta = sched.next()
    assert sched.next() is not None  # live too, and still waiting for its first answer
    sched.done(first, messages, dataclasses.replace(meta, ok=True, prompt_tokens=99, tokens=1, text="a"))
    _, _, again = sched.next()
    assert (again.working_set, again.holding, again.live) == (100, 1, 2)


def test_a_count_of_the_peak_not_of_the_level():
    def step(ws, holding, live):
        return M.RequestOutcome(ok=True, session="a", turn=1, prompt_tokens=10, tokens=1, working_set=ws, live=live,
                                holding=holding)

    m = M._metrics_from([step(100, 1, 4), step(900, 3, 4), step(900, 2, 4), step(200, 4, 4)], 1.0, 4)
    assert (m.working_set_tokens, m.working_set_sessions, m.effective_pool) == (900, 3, 4.0)
    assert M._metrics_from([step(0, 0, 4)], 1.0, 4).working_set_sessions is None


def test_the_trials_summary_keeps_it_and_files_without_it_are_unchanged():
    assert "working_set_sessions" in M._REUSE_FIELDS
    plain = TrialMetrics(tok_s=1.0)
    assert "working_set_sessions" not in plain.model_dump() and "working_set_sessions" not in plain.model_dump_json()
    m = TrialMetrics(tok_s=1.0, working_set_tokens=5, working_set_sessions=2)
    assert TrialMetrics.model_validate_json(m.model_dump_json()).working_set_sessions == 2
    old = m.model_dump()
    del old["working_set_sessions"]
    assert TrialMetrics.model_validate(old).working_set_sessions is None


def _busiest_generator():
    """The review's level: five sessions over four load generators ([2, 1, 1, 1] users, [12, 6, 6, 6] turns)."""
    wl = _workload()
    dealt = M._split_level(wl.session_list, 4, 5, sessions=True)
    users = [u for _, u in dealt]
    assert users == [2, 1, 1, 1] and M._apportion(wl.turn_budget(5), users) == [12, 6, 6, 6]
    out = []
    for i, (sessions, u) in enumerate(dealt):
        shard = M._shard(wl, sessions, concurrency=5, turns=M._apportion(wl.turn_budget(5), users)[i],
                         pool=M._apportion(5, users)[i])
        out += _replay(shard, u, (20_000, 33_999, 33_999))
    return wl, M._metrics_from(out, 1.0, 5)


def test_five_conversations_are_not_placed_as_four(prepared_vllm, monkeypatch, tmp_home):
    from types import SimpleNamespace

    import rigtune.backends.vllm as vl
    from rigtune.backends import get_backend
    from rigtune.calibrate.objectives import Constraints
    from rigtune.memlog import MeasuredMemory
    from rigtune.models import Config, GiB, MemoryObservation
    from rigtune.pipeline import tier_variants_fn
    from tests.test_tpxdp import _gpus

    monkeypatch.setattr(vl, "_offload_features", lambda: frozenset({"cpu", "hma", "shm"}))
    monkeypatch.setattr(vl, "_shm_free", lambda: 500 * GiB)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    hw = _gpus(2)
    hw.cpu.ram_total_bytes = hw.cpu.ram_free_bytes = 400 * GiB
    wl, m = _busiest_generator()
    assert (m.working_set_tokens, m.working_set_sessions, m.effective_pool) == (68_000, 2, 1.4)
    m = m.model_copy(update={"tok_s": 100.0, "ttft_ms": 10.0, "ttft_p95_ms": 20.0, "tpot_ms": 5.0})
    cfg = Config(backend="vllm", quant="bf16", ctx=65_536, batch=64, gpu_memory_utilization=0.9)
    fn = tier_variants_fn(hw, {"vllm": get_backend("vllm")}, SimpleNamespace(prepared={"vllm": prepared_vllm}),
                          "throughput", Constraints(), wl)

    def tier(metrics):
        leader = TrialResult(config=cfg, stage="layout", metrics=metrics, replicas=2,
                             memory=MemoryObservation(measured=MeasuredMemory(kv_mb=10 * 1024)))
        out, note = fn(leader)
        return [c.kv_tier for c in out], note

    tried, note = tier(m)
    assert tried == ["host:13"] and "working set 102,000 tokens on each engine (10.9 GiB, 3 sessions)" in note
    tried, note = tier(m.model_copy(update={"working_set_sessions": None}))  # a profile written before: as it was
    assert tried == [] and "working set 85,000 tokens on each engine (9.1 GiB, 2 sessions)" in note


@pytest.mark.parametrize("at_peak, tokens, sessions", [(None, 4_000, 4), (4, 4_000, 4), (3, 5_000, 3)])
def test_one_engine_counts_a_shared_prompt_once_for_the_sessions_that_hold_it(prepared_vllm, monkeypatch, tmp_home,
                                                                             at_peak, tokens, sessions):
    from types import SimpleNamespace

    import rigtune.backends.vllm as vl
    from rigtune.backends import get_backend
    from rigtune.calibrate.objectives import Constraints
    from rigtune.calibrate.workload import TURN_OVERHEAD
    from rigtune.models import Config
    from rigtune.pipeline import tier_variants_fn
    from tests.conftest import make_hw

    monkeypatch.setattr(vl, "_offload_features", lambda: frozenset({"cpu", "hma", "shm"}))
    once = " ".join(["policy"] * (1000 - TURN_OVERHEAD))
    wl = _workload()
    wl = dataclasses.replace(wl, session_list=[dataclasses.replace(s, system=once) for s in wl.session_list])
    m = TrialMetrics(tok_s=1.0, ttft_ms=1.0, tpot_ms=1.0, requests=48, output_tokens=480, concurrency=4,
                     working_set_tokens=7_000, effective_pool=3.6, working_set_sessions=at_peak)
    cfg = Config(backend="vllm", quant="bf16", ctx=8192, batch=64, gpu_memory_utilization=0.9)
    words = TokenCounter(encode=lambda s: len(s.split()), name="words")
    _, note = tier_variants_fn(make_hw("rtx4090"), {"vllm": get_backend("vllm")},
                               SimpleNamespace(prepared={"vllm": prepared_vllm}), "throughput", Constraints(), wl,
                               words)(TrialResult(config=cfg, stage="batch", metrics=m))
    assert f"working set {tokens:,} tokens" in note and f", {sessions} sessions" in note
