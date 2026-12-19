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


def _long_prefill(leader, users):
    return leader.config.model_copy(update={"long_prefill_token_threshold": 512,
                                            "long_prefill_token_threshold_adaptive": True})


def test_the_long_prefill_trial_changes_only_its_two_scheduler_fields():
    calls, notes = compare(hook=_long_prefill)
    tried = [c for stage, c in calls if stage == "long-prefill"]
    assert len(tried) == 1 and tried[0].long_prefill_token_threshold == 512
    assert tried[0].long_prefill_token_threshold_adaptive
    assert any("replaced" in note and "long-prefill" in note for note in notes)


@pytest.mark.parametrize("keep", [True, False])
def test_the_long_prefill_check_judges_its_trial_against_the_leader(keep):
    base = winner().config
    rig = Trace(35, "usage")
    seen = []

    def judge(baseline, trial, users):
        seen.append((baseline.config.spec_decode, trial.config.long_prefill_token_threshold, users))
        return keep, "short p95 TTFT 40% lower" if keep else "long-prompt p95 TTFT regressed by 60%"

    search = StagedSearch(
        "throughput", rig,
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        fast_prefill=_long_prefill, fast_prefill_judge=judge)
    search.run([base])
    assert seen == [("mtp:3", 512, 64)]
    trial, = [r for r in search.results if r.stage == "long-prefill"]
    assert trial.ok is keep
    if not keep:
        assert trial.failure_kind == "prefill_rejected" and "regressed" in trial.error
    assert any(("long-prefill check" in n) and (("kept" if keep else "rejected") in n) for n in search.notes)


def test_a_long_prefill_trial_that_cannot_be_judged_is_kept_out():
    base = winner().config
    rig = Trace(35, "usage")

    def broken(baseline, trial, users):
        raise KeyError("no samples")

    search = StagedSearch(
        "throughput", rig,
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        fast_prefill=_long_prefill, fast_prefill_judge=broken)
    search.run([base])
    trial, = [r for r in search.results if r.stage == "long-prefill"]
    assert not trial.ok and trial.failure_kind == "prefill_rejected" and "could not be judged" in trial.error


def test_a_rejected_long_prefill_trial_keeps_its_kind_when_reloaded():
    from rigtune.calibrate.search import LONG_PREFILL_REJECTED, failure_kind
    from rigtune.models import TrialResult

    trial = winner()
    trial.error = f"{LONG_PREFILL_REJECTED} long-prompt p95 TTFT regressed by 60%"
    reloaded = TrialResult.model_validate_json(trial.model_dump_json())  # failure_kind is not in a dump
    assert reloaded.failure_kind is None and failure_kind(reloaded) == "prefill_rejected"


@pytest.mark.parametrize("keep", [True, False])
def test_the_notes_say_the_long_prefill_trial_took_the_slot_and_whether_it_won(keep):
    base = winner().config
    rig = Trace(35, "usage")
    search = StagedSearch(
        "throughput", rig,
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        fast_prefill=_long_prefill, fast_prefill_judge=lambda b, t, u: (keep, "judged"))
    pick, notes = search.run([base])
    won = pick is not None and pick.config.long_prefill_token_threshold is not None
    slot = [n for n in notes if "took the fast search's one replacement slot" in n]
    assert len(slot) == 1 and (("it won the pick" in slot[0]) is won) and (("it did not win" in slot[0]) is not won)
    if not keep:
        assert not won


def test_no_slot_note_without_a_long_prefill_trial():
    _, notes = compare()
    assert not any("replacement slot" in n for n in notes)


@pytest.mark.parametrize("model,expected", [("qwen25", 16), ("qwen35", "hybrid"), (None, 16)])
def test_the_proposer_gets_the_leaders_engine_and_model_block(monkeypatch, model, expected):
    from rigtune.calibrate import fast_proposal
    from tests import test_hybrid_memory

    seen = []
    real = fast_proposal.propose

    def spy(leader, users, workload, variants, block_tokens=None):
        seen.append(block_tokens)
        return real(leader, users, workload, variants, block_tokens=block_tokens)

    monkeypatch.setattr(fast_proposal, "propose", spy)
    base = winner().config
    rig = Trace(35, "usage")
    models = {"vllm": getattr(test_hybrid_memory, model)()} if model else {}
    StagedSearch(
        "throughput", rig, models=models,
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        prefill_variants=lambda cfg: [cfg.model_copy(update={"prefill_budget": 8192})]).run([base])
    assert seen
    if expected == "hybrid":
        assert all(b > 16 for b in seen)
    else:
        assert all(b == expected for b in seen)


def test_a_long_prefill_trial_without_verified_load_is_never_judged_kept():
    from rigtune.models import TrialTiming

    class Unloaded(Trace):
        def run(self, cfg, stage):
            result = super().run(cfg, stage)
            if stage == "long-prefill":
                result.timing = TrialTiming()  # no level evidence: its load cannot be verified
            return result

    base = winner().config
    rig = Unloaded(35, "usage")
    judged = []
    search = StagedSearch(
        "throughput", rig,
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        fast_prefill=_long_prefill, fast_prefill_judge=lambda b, t, u: judged.append(t) or (True, "judged"))
    search.run([base])
    trial, = [r for r in search.results if r.stage == "long-prefill"]
    assert not trial.ok and "sustained client load" in trial.error
    assert judged == [] and not any("long-prefill check kept" in n for n in search.notes)


def test_a_runner_with_a_catch_all_attribute_still_has_its_trial_reviewed():
    class Proxy(Trace):
        def __getattr__(self, name):  # answers anything, as a wrapper forwarding to another object might
            return lambda *a, **k: None

    base = winner().config
    rig = Proxy(35, "usage")
    judged = []
    search = StagedSearch(
        "throughput", rig,
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        fast_prefill=_long_prefill, fast_prefill_judge=lambda b, t, u: judged.append(t) or (False, "rejected"))
    search.run([base])
    trial, = [r for r in search.results if r.stage == "long-prefill"]
    assert len(judged) == 1 and trial.failure_kind == "prefill_rejected"


def test_the_slot_note_comes_before_the_winners_closing_line():
    base = winner().config
    rig = Trace(35, "usage")
    search = StagedSearch(
        "throughput", rig,
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        fast_prefill=_long_prefill, fast_prefill_judge=lambda b, t, u: (False, "judged"))
    _, notes = search.run([base])
    slot = next(i for i, n in enumerate(notes) if "replacement slot" in n)
    closing = next(i for i, n in enumerate(notes) if n.startswith("winner scored at"))
    assert slot < closing
