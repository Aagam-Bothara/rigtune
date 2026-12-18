"""The MoE table tuner's decisions, with the GPU worker replaced by a stand-in: a full grid, controls kept unless a
verified candidate is clearly faster, a hard deadline, and a cache that is reused only while it still validates."""

from __future__ import annotations

import inspect

from rigtune import moe_tables as mt
from rigtune import moe_tune as tu

CONTROL = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
           "num_stages": 4}
NAME = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _measure(clock=None, faster=None, wrong=(), control_fails=(), step=1.0):
    """A stand-in worker: every candidate takes 1.0 s; `faster` maps M to (the candidate's index, its seconds);
    candidates in `wrong` gave a different output (None)."""
    calls = []

    def measure(m, base, cands):
        calls.append(m)
        if clock is not None:
            clock.t += step
        if m in control_fails:
            return None, [None] * len(cands)
        times = [1.0] * len(cands)
        if faster and m in faster:
            i, t = faster[m]
            times[i] = t
        for m_wrong, i in wrong:
            if m_wrong == m:
                times[i] = None
        return 1.0, times
    measure.calls = calls
    return measure


def test_the_grid_is_vllms_benchmark_grid_never_a_user_count():
    assert tu.GRID[0] == 1 and tu.GRID[-1] == 4096 and len(tu.GRID) == 18
    assert "user" not in inspect.signature(tu.tune).parameters
    assert "concurrenc" not in inspect.signature(tu.tune).parameters


def test_candidates_are_bounded_reviewed_and_respect_quant_blocks():
    for m in tu.GRID:
        rows = tu.candidate_rows(m)
        assert 1 <= len(rows) <= tu.MAX_CONFIGS and all(mt.validate_table({"1": r}) for r in rows)
        assert len({tuple(sorted(r.items())) for r in rows}) == len(rows)
    assert all(r["BLOCK_SIZE_M"] == 16 for r in tu.candidate_rows(8))
    blocked = tu.candidate_rows(256, block_shape=(128, 128))
    assert blocked and all(128 % r["BLOCK_SIZE_N"] == 0 and 128 % r["BLOCK_SIZE_K"] == 0 for r in blocked)


def test_a_clearly_faster_verified_candidate_replaces_its_row_only():
    res = tu.tune(_measure(faster={64: (0, 0.80)}), lambda m: CONTROL, deadline=float("inf"))
    assert res.tuned == [64] and set(res.table) == {str(m) for m in tu.GRID}
    assert res.table["64"] == tu.candidate_rows(64)[0] and res.table["1"] == CONTROL


def test_a_gain_inside_the_noise_keeps_the_control():
    res = tu.tune(_measure(faster={64: (0, 0.99)}), lambda m: CONTROL, deadline=float("inf"))
    assert res.table == {} and "no candidate beat" in res.note


def test_a_candidate_whose_output_differed_never_wins():
    res = tu.tune(_measure(faster={64: (0, 0.5)}, wrong=[(64, 0)]), lambda m: CONTROL, deadline=float("inf"))
    assert res.table == {} and 64 in res.kept


def test_the_deadline_leaves_later_rows_at_their_control():
    clock = Clock()
    measure = _measure(clock, faster={1: (0, 0.5), 96: (0, 0.5)})
    res = tu.tune(measure, lambda m: CONTROL, deadline=3.0, clock=clock)
    # each row takes 1 s: the third would end at the deadline, so it is not started
    assert measure.calls == [1, 2] and res.tuned == [1] and res.untried == list(tu.GRID[2:])
    assert set(res.table) == {str(m) for m in tu.GRID} and res.table["96"] == CONTROL


def test_a_row_without_a_control_means_no_table():
    res = tu.tune(_measure(faster={1: (0, 0.5)}), lambda m: None if m == 4096 else CONTROL, deadline=float("inf"))
    assert res.table == {} and res.failed == [4096]
    res = tu.tune(_measure(faster={1: (0, 0.5)}, control_fails=(2,)), lambda m: CONTROL, deadline=float("inf"))
    assert res.table == {} and res.failed == [2]


def test_nearest_row_is_vllms_pick_smaller_on_a_tie():
    table = {"16": {"a": 1}, "32": {"a": 2}}
    assert tu.nearest_row(table, 24) == {"a": 1} and tu.nearest_row(table, 25) == {"a": 2}
    assert tu.nearest_row({}, 3) is None


def test_the_cache_reuses_only_a_set_that_still_validates(tmp_home):
    key = tu.identity("org/m", "abc", "0.33.0", NAME, 2816, 8, "gelu", {"torch": "2.14", "triton": "3.5"})
    assert key != tu.identity("org/m", "abd", "0.33.0", NAME, 2816, 8, "gelu", {"torch": "2.14", "triton": "3.5"})
    assert key != tu.identity("org/m", "abc", "0.33.0", NAME, 2816, 8, "gelu", {"torch": "2.14", "triton": "3.6"})
    assert tu.cached(key) is None
    dig = mt.save({NAME: {"1": CONTROL}}, {NAME: "tuned"})
    tu.remember(key, dig)
    assert tu.cached(key) == dig
    (mt.store_dir() / f"{dig}.json").write_text('{"format": 1, "files": {}}')
    assert tu.cached(key) is None


def test_a_row_that_cannot_finish_is_not_started_and_tuned_rows_are_kept():
    import time

    def slow(m, base, cands):  # a stand-in that takes real time, as the worker does
        time.sleep(0.3)
        times = [1.0] * len(cands)
        times[0] = 0.5
        return 1.0, times
    start = time.monotonic()
    res = tu.tune(slow, lambda m: CONTROL, deadline=start + 1.0)
    assert res.tuned == [1, 2, 4][: len(res.tuned)] and 2 <= len(res.tuned) <= 3
    assert time.monotonic() - start < 1.0 + 0.2  # never past the deadline by more than the bookkeeping
    assert set(res.table) == {str(m) for m in tu.GRID} and res.untried


def test_a_worker_stopped_mid_row_keeps_the_rows_already_tuned():
    class Stopped(RuntimeError):
        pass
    calls = []

    def measure(m, base, cands):
        calls.append(m)
        if len(calls) == 3:
            raise Stopped("the tuning deadline passed")
        times = [1.0] * len(cands)
        times[0] = 0.5
        return 1.0, times
    res = tu.tune(measure, lambda m: CONTROL, deadline=float("inf"), interrupted=(Stopped,))
    assert res.tuned == [1, 2] and res.untried == list(tu.GRID[2:]) and res.table["4"] == CONTROL
    assert "stopped" in res.note
