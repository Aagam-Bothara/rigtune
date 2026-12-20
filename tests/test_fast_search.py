"""A fast calibration reserves real time for fresh matched comparisons."""

from types import SimpleNamespace

import pytest

from rigtune.calibrate.search import StagedSearch
from rigtune.calibrate.workload import Workload
from rigtune.models import Config, TrialMetrics, TrialResult, TrialTiming

BASE = Config(backend="vllm", quant="bf16", batch=16, gpu_memory_utilization=.9)
SEED = BASE.model_copy(update={"batch": 8})


class Rig:
    def __init__(self, costs=(), scores=()):
        self.clock = 0.
        self.costs = iter(costs)
        self.scores = iter(scores)
        self.calls = []

    def run(self, cfg, stage):
        self.calls.append((stage, cfg.key()))
        self.clock += next(self.costs, 10)
        score = next(self.scores, 100)
        m = TrialMetrics(tok_s=score or 100, ttft_ms=100, tpot_ms=3, output_tokens=512, requests=8, concurrency=4)
        timing = TrialTiming(levels={"4": {"windows": [{"valid": True}], "pressure": {}}})
        return TrialResult(config=cfg, stage=stage, metrics=m.model_copy(update={"by_concurrency": {"4": m}}),
                           timing=timing, error=None if score else "failed")


def search(rig, **kwargs):
    return StagedSearch("throughput", rig, workload=Workload(n_prompts=8, concurrencies=(4,)),
                        confirm_top=3, fast=True, clock=lambda: rig.clock, **kwargs)


def test_fast_seed_replaces_only_a_covered_reference():
    rig = Rig()
    s = search(rig, seed=SEED)
    pick, notes = s.run([BASE])
    assert rig.calls[0] == ("seed", SEED.key())
    assert "quant" not in [name for name, _ in rig.calls]
    assert pick.config == SEED and pick.stage == "confirm"
    assert any("anchor" in note for note in notes)


@pytest.mark.parametrize("unsafe", [
    {"ctx": 1024}, {"extra": {"--some-flag": True}}, {"fixed_parallel": True},
    {"kv_dtype": "fp8"}, {"spec_decode": "mtp:3"}, {"quant": "fp8"},
])
def test_seed_does_not_erase_a_required_control(unsafe):
    rig = Rig()
    s = search(rig, seed=SEED.model_copy(update=unsafe))
    s.run([BASE])
    assert rig.calls[0] == ("quant", BASE.key())


def test_second_precision_and_quality_probe_keep_control():
    for extra, kw in [
        ([BASE.model_copy(update={"quant": "fp8"})], {}),
        ([], {"quality": SimpleNamespace(summary=lambda: [])}),
    ]:
        rig = Rig()
        s = search(rig, seed=SEED, **kw)
        s.run([BASE, *extra])
        assert rig.calls[0] == ("quant", BASE.key())


def test_failed_anchor_falls_back_before_variants():
    rig = Rig(scores=[0, 100])
    winner, _ = search(rig, seed=SEED).run([BASE])
    assert rig.calls[:2] == [("seed", SEED.key()), ("quant", BASE.key())]
    assert winner.config == BASE


def test_fast_off_preserves_regular_precision_control():
    rig = Rig()
    s = StagedSearch("throughput", rig, seed=SEED, confirm_top=3)
    s.run([BASE])
    assert rig.calls[0] == ("quant", BASE.key())


def test_challenger_incumbent_and_seed_all_get_fresh_rounds():
    # A 50% win, then a still faster discovery far outside the usual 10% shortlist.
    rig = Rig(scores=[100, 150, 220, 100, 160, 110, 100, 159, 120])
    second = BASE.model_copy(update={"batch": 32})
    winner, _ = search(rig, seed=SEED, confirm_rounds=2).run([BASE, second])
    assert [key for stage, key in rig.calls if stage == "confirm"] == [
        SEED.key(), BASE.key(), second.key()] * 2
    assert winner.config == BASE and winner.stage == "confirm" and winner.metrics.tok_s == 159


@pytest.mark.parametrize("scores,expected", [
    ([100, 170, 100, 0], SEED),
    ([100, 170, 0, 200], None),
    ([100, 170, 0, 0], None),
])
def test_failed_rechecks_cannot_promote_a_discovery_or_displace_an_unchecked_seed(scores, expected):
    rig = Rig(scores=scores)
    winner, notes = search(rig, seed=SEED).run([BASE])
    assert (winner.config if winner else None) == expected
    assert any("incomplete" in note for note in notes)


@pytest.mark.parametrize("state", [False, None])
def test_unknown_or_failed_overlap_cannot_win(state):
    class Missing(Rig):
        def run(self, cfg, stage):
            trial = super().run(cfg, stage)
            if cfg == BASE:
                if state is None:
                    trial.timing = None
                else:
                    trial.timing.levels["4"]["windows"][0]["valid"] = state
            return trial

    rig = Missing(scores=[100, 200, 100, 200])
    winner, _ = search(rig, seed=SEED).run([BASE])
    assert winner.config == SEED
    assert ("confirm", BASE.key()) not in rig.calls


def test_failing_required_round_invalidates_the_pair():
    rig = Rig(scores=[100, 170, 100, 180, 100, 0])
    winner, _ = search(rig, seed=SEED, confirm_rounds=2).run([BASE])
    assert winner.config == SEED and winner.stage == "confirm"


@pytest.mark.parametrize("rounds", [1, 2])
def test_failed_fresh_seed_stops_every_later_launch(rounds):
    rig = Rig(scores=[100, 130, 0, 130])
    trial = search(rig, seed=SEED, confirm_rounds=rounds)
    pick, notes = trial.run([BASE])
    assert rig.calls == [("seed", SEED.key()), ("batch", BASE.key()), ("confirm", SEED.key())]
    assert pick is None and any("incomplete" in n for n in notes)
    assert trial._remeasure(BASE) is None  # a later grading check cannot restart the round
