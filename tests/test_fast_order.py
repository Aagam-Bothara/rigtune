"""A clean win can replace the next similar launch. It never adds a diagnostic start."""

import pytest

from rigtune.calibrate.search import StagedSearch
from rigtune.calibrate.workload import Workload
from tests.test_fast_proposal import winner
from tests.test_fast_search import Rig


class Trace(Rig):
    def __init__(self, gain, source):
        super().__init__()
        self.gain, self.source = gain, source

    def run(self, cfg, stage):
        self.calls.append((stage, cfg))
        self.clock += 10
        result = winner()
        result.config = cfg
        result.stage = stage
        speed = 100 + (self.gain if cfg.spec_decode else 0)
        for m in [result.metrics, result.metrics.by_concurrency["64"]]:
            m.ttft_ms, m.tpot_ms = 600, 5
            m.tok_s = speed
            m.token_count_source = self.source
        return result


def compare(*, gain=35, source="usage", room=True, allowed=True, hook=None):
    base = winner().config
    rig = Trace(gain, source)
    search = StagedSearch(
        "throughput", rig,
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110 if room else 50,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        prefill_variants=lambda cfg: [cfg.model_copy(update={"prefill_budget": 8192})],
        feasible_fn=lambda c: allowed or c.prefill_budget is None)
    if hook:
        search.fast_prefill = hook
    _, notes = search.run([base])
    return rig.calls, notes


def test_promote_only_one_on_current_winner():
    calls, notes = compare()
    assert [name for name, _ in calls[:3]] == ["quant", "spec", "prefill"]
    assert calls[2][1] == calls[1][1].model_copy(update={"prefill_budget": 8192})
    assert not any(c.spec_decode == "mtp:2" for _, c in calls)
    assert sum("replaced" in note for note in notes) == 1
    assert len([s for s, c in calls if s != "confirm"]) <= 4


@pytest.mark.parametrize("change", [{"gain": 0.5}, {"source": "none"}, {"allowed": False}])
def test_no_evidence_or_refused_keeps_order(change):
    calls, notes = compare(**change)
    assert [name for name, _ in calls[:3]] == ["quant", "spec", "spec"]
    assert calls[2][1].spec_decode == "mtp:2"


def test_skip_optional_work_when_checks_would_not_fit():
    calls, _ = compare(room=False)
    assert [stage for stage, _ in calls] == ["quant", "confirm"]


def test_extension_receives_only_the_winning_result_and_selected_users():
    seen = []

    def hook(leader, users):
        seen.append((leader.config.spec_decode, users))
        return leader.config.model_copy(update={"ctx": 512})

    calls, _ = compare(hook=hook)
    assert seen == [("mtp:3", 64)]
    assert all(c.ctx == 16384 for _, c in calls)
