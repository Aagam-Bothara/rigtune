"""A fast profile answers from complete, fresh comparisons in control order."""

import pytest

from rigtune.ledger import rederive_pick
from rigtune.models import Profile
from rigtune.pipeline import SearchOptions
from tests.test_fast_search import BASE, SEED, Rig, search


def recorded(hw, scores, rounds=1, third=False, grid=None):
    live = search(Rig(scores=scores), seed=SEED, confirm_rounds=rounds)
    if grid is None:
        grid = [BASE, BASE.model_copy(update={"batch": 32})] if third else [BASE]
    winner, _ = live.run(grid)
    opts = SearchOptions(fast=True, confirm_rounds=rounds, seed="vllm serve m --max-num-seqs 8")
    profile = Profile(rigtune_version="0.8", hardware_hash="h", hardware=hw, model_id="m", objective="throughput",
                      backend="vllm", backend_version="0.33.0", config=winner.config if winner else BASE,
                      launch_args=[], calibration_table=live.results, options=opts.key())
    return Profile.model_validate_json(profile.model_dump_json()), winner


@pytest.mark.parametrize("scores,rounds,third,expected", [
    ([100, 150, 100, 101], 1, False, SEED),  # the bigger batch only ties
    ([100, 150, 100, 200, 100, 0], 2, False, SEED),  # one good round cannot win
    ([100, 150, 220, 100, 160, 250, 100, 0, 240], 2, True, SEED),  # broken incumbent blocks promotion
    ([100, 150, 220, 100, 160, 250, 100, 159, 0], 2, True, BASE),
    ([0, 150, 120], 1, False, BASE),  # no seed preference if it did not run
])
def test_replay_agrees_with_live_fast_confirmation(hw_a100, scores, rounds, third, expected):
    profile, live = recorded(hw_a100, scores, rounds, third)
    assert live.config == expected
    winner, score, _ = rederive_pick(profile)
    assert winner.stage == "confirm" and winner.config == expected and score == -live.metrics.tok_s


def test_seed_deduplicated_against_grid_needs_identity_evidence(hw_a100):
    grid = [SEED, BASE.model_copy(update={"quant": "fp8"})]
    profile, winner = recorded(hw_a100, [100, 150, 100, 101], grid=grid)
    assert winner.config == SEED and [r.stage for r in profile.calibration_table[:2]] == ["quant", "quant"]
    assert rederive_pick(profile)[0] is None
    profile.notes.append(f"seed measured as {SEED.key()}")
    assert rederive_pick(profile)[0].config == SEED


@pytest.mark.parametrize("case", ["no-confirm", "failed-control", "missing-control", "truncated", "bad-rounds"])
def test_incomplete_verification_is_unchecked(hw_a100, case):
    profile, _ = recorded(hw_a100, [100, 150, 100, 170, 100, 160], rounds=2)
    table = profile.calibration_table
    if case == "no-confirm":
        table[:] = table[:2]
    elif case == "failed-control":
        table[2].error = "failed"
    elif case == "missing-control":
        table[:] = [r for r in table if r.stage != "confirm" or r.config != SEED]
    elif case == "truncated":
        table[:] = table[:-2]
    else:
        profile.options["rounds"] = "unknown"
    assert rederive_pick(profile)[:2] == (None, None)


def test_truncated_last_round_keeps_only_fully_confirmed_control(hw_a100):
    profile, _ = recorded(hw_a100, [100, 150, 100, 170, 100, 160], rounds=2)
    profile.calibration_table.pop()
    assert rederive_pick(profile)[0].config == SEED
