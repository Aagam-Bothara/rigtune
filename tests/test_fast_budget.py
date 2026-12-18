"""Admission arithmetic uses completed attempts, never future or counterfactual measurements."""

import pytest

from tests.test_fast_search import BASE, SEED, Rig, search


def test_cold_does_not_hide_warm_cost_or_replace_missing_evidence():
    from rigtune.calibrate.fast_budget import Costs

    costs = Costs()
    assert costs.estimate(BASE) is None
    costs.observe(BASE, 120, success=True)
    assert costs.estimate(BASE) == 144
    assert costs.estimate(BASE, warm_only=True) is None
    costs.observe(SEED, 40, success=True)
    assert costs.estimate(BASE, warm_only=True) == 48
    assert costs.estimate(BASE.model_copy(update={"quant": "fp8"})) is None
    costs.observe(BASE, 70, success=False)
    assert costs.estimate(BASE) == 84
    for _ in range(18):
        costs.observe(BASE, 50, success=True)
    assert costs.estimate(BASE) == 50  # 20 warm observations, empirical 95th percentile


@pytest.mark.parametrize("seconds,launched", [(50.99, False), (51, True)])
def test_cleanup_and_fresh_pair_must_fit_before_optional_start(seconds, launched):
    rig = Rig(scores=[100, 130, 100, 130])
    winner, _ = search(rig, seed=SEED, budget_s=seconds).run([BASE])
    assert (("batch", BASE.key()) in rig.calls) is launched
    assert winner.stage == "confirm"
    assert rig.clock < seconds


def test_distinct_seed_gets_its_own_reservation_in_all_rounds():
    rig = Rig(scores=[100, 170])
    # At 20s, a third candidate requires itself and three finalists x two fresh rounds.
    # 20 + 12 * 7 + 5 cleanup = 109. A pair alone would have fitted.
    third = BASE.model_copy(update={"batch": 32})
    search(rig, seed=SEED, confirm_rounds=2, budget_s=108).run([BASE, third])
    assert rig.calls[:2] == [("seed", SEED.key()), ("batch", BASE.key())]
    assert rig.calls[2:] == [("confirm", SEED.key()), ("confirm", BASE.key())] * 2


def test_no_time_for_verification_is_never_a_win():
    rig = Rig()
    winner, notes = search(rig, budget_s=14).run([BASE])
    assert not winner and len(rig.calls) == 1
    assert "verified" in str(notes)


def test_small_fast_search_even_without_cap():
    rig = Rig()
    search(rig, seed=SEED).run([BASE.model_copy(update={"batch": b}) for b in range(16, 110, 8)])
    assert [name for name, _ in rig.calls].count("batch") == 3
