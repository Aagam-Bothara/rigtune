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


def test_losing_candidate_cannot_spend_displaced_incumbents_check():
    # At 140s the cost estimates are 144 and 24. Allowing another 24s for a KV trial
    # would only leave 149s to recheck both existing finalists (plus cleanup).
    other = BASE.model_copy(update={"quant": "fp8"})

    class ByKey(Rig):
        def run(self, cfg, stage):
            cost, score = (24, 110) if stage == "kv" else (120, 100) if cfg == BASE else (20, 150)
            self.costs, self.scores = iter([cost]), iter([score])
            return super().run(cfg, stage)

    rig = ByKey()
    variants = [("kv", lambda c: [c.model_copy(update={"kv_dtype": "fp8"})])]
    winner, _ = search(rig, budget_s=313, variant_stages=variants).run([BASE, other])
    assert rig.calls == [("quant", BASE.key()), ("quant", other.key()),
                         ("confirm", BASE.key()), ("confirm", other.key())]
    assert winner is not None and winner.stage == "confirm" and winner.config == other


@pytest.mark.parametrize("budget,admit", [(23.99, False), (24, True)])
def test_each_confirmation_has_room_to_grade(budget, admit):
    s = search(Rig(), budget_s=budget, confirm_rounds=2)
    s._started = 0
    s._costs.observe(SEED, 10, success=True, grading=7)
    assert s._fast_room(SEED, "confirm") is admit  # 12 for worker, 7 for grade, 5 for cleanup


@pytest.mark.parametrize("budget,admit", [(92.99, False), (93, True)])
def test_optional_trial_reserves_the_grade_in_every_round(budget, admit):
    s = search(Rig(), budget_s=budget, confirm_rounds=2, seed=SEED)
    s._started = 0
    s.results.append(s.runner.run(SEED, "seed"))
    s.runner.clock = 0
    s._costs.observe(SEED, 10, success=True, grading=7)
    assert s._fast_room(BASE, "batch") is admit  # 12 + 2 rounds x 2 controls x (12 + 7) + 5
