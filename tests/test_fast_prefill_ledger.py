"""A long-prefill trial its check rejects is recorded rejected: the ledger, a rebuilt profile and the re-derived pick all
agree with the live search."""

from __future__ import annotations

import pytest

from rigtune import ledger as lg
from rigtune.calibrate.search import StagedSearch
from rigtune.calibrate.workload import Workload, get_workload
from rigtune.ledger import Ledger, LedgerRunner
from rigtune.models import Profile
from rigtune.pipeline import SearchOptions
from tests.test_fast_order import Trace, _long_prefill, winner
from tests.test_ledger_verify import _assert_same


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("keep", [False, True])
def test_the_check_is_on_the_record_and_replays_as_it_ran(tmp_path, hw_a100, spec, keep):
    def judge(baseline, trial, users):
        return keep, "short p95 TTFT 40% lower" if keep else "long-prompt p95 TTFT regressed by 60%"

    rig = Trace(35, "usage")
    opts = SearchOptions(fast=True)
    book = Ledger.for_calibration(hw_a100, spec, get_workload("default"), "throughput", opts.key(), base=tmp_path)
    search = StagedSearch(
        "throughput", LedgerRunner(rig, book),
        workload=Workload(n_prompts=128, concurrencies=(64,), prefill_tokens=8192, decode_tokens=256),
        fast=True, confirm_top=3, clock=lambda: rig.clock, budget_s=110,
        variant_stages=[("spec", lambda cfg: [cfg.model_copy(update={"spec_decode": f"mtp:{n}"}) for n in [3, 2, 1]])],
        fast_prefill=_long_prefill, fast_prefill_judge=judge)
    live, notes = search.run([winner().config])
    recorded = [r for r in lg.read(book.path) if r["type"] == "trial" and r["stage"] == "long-prefill"]
    assert len(recorded) == 1 and (recorded[0]["outcome"]["kind"] == "ok") is keep
    profile = Profile(rigtune_version="0.8", hardware_hash="h", hardware=hw_a100, model_id=spec.hf_id,
                      objective="throughput", backend="vllm", backend_version="0.33.0", config=live.config,
                      launch_args=[], calibration_table=search.results, options=opts.key(), notes=notes,
                      calibration_trials=len(search.results))
    profile.calibration_id = book.calibration_id
    book.finish(profile)
    rebuilt = lg.rebuild(lg.find(profile.calibration_id, tmp_path))
    _assert_same(rebuilt, profile)
    v = lg.verify(Profile.model_validate_json(profile.model_dump_json()), base=tmp_path)
    assert v.ok, v.findings
    picked, _, _ = lg.rederive_pick(rebuilt)
    assert picked is not None and picked.config == live.config


class _Ran:
    def run(self, cfg, stage):
        return winner()


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("error,raised", [(ValueError("bad sample"), False), (KeyboardInterrupt(), True)])
def test_a_review_that_fails_leaves_the_trial_recorded_as_an_unjudged_rejection(tmp_path, hw_a100, spec, error,
                                                                               raised):
    def review(res):
        raise error

    book = Ledger.for_calibration(hw_a100, spec, get_workload("default"), "throughput", {}, base=tmp_path)
    runner = LedgerRunner(_Ran(), book)
    if raised:
        with pytest.raises(type(error)):
            runner.run(winner().config, "long-prefill", review=review)
    else:
        res = runner.run(winner().config, "long-prefill", review=review)
        assert not res.ok and res.failure_kind == "prefill_rejected" and "could not be judged" in res.error
    record, = [r for r in lg.read(book.path) if r["type"] == "trial"]
    assert record["outcome"]["kind"] == "prefill_rejected"
    assert "could not be judged" in record["trial"]["error"]
