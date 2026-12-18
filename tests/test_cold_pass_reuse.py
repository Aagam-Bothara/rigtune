"""A cold first pass is recorded only for a trial that launched its engine itself, on that engine's first warm-up: an
engine measured again (a power sweep's later points, a disaggregated sweep's) or one rigtune did not start (compare
--endpoint) has a warm cache, and its warm-up is not a cold pass (PLAN-0.8 part F, review item 3)."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure as M
from rigtune.calibrate.objectives import Constraints
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import Workload
from rigtune.models import ModelSpec, TrialMetrics
from tests.test_cold_pass import _fake


def _capturing(seen):
    def run_trial(url, hooks, workload, **kw):
        seen.append(kw.get("first_start", False))
        return TrialMetrics(tok_s=10.0, requests=2, output_tokens=8, concurrency=1, duration_s=1.0)
    return run_trial


def test_run_trial_records_a_cold_pass_only_when_told_the_engine_just_started(monkeypatch):
    shared = Workload(name="x", n_prompts=8, prefill_tokens=128, shared_prefix_tokens=96, decode_tokens=2,
                      concurrencies=(2,))
    _fake(monkeypatch)
    assert M.run_trial("http://x", LlmtraceHooks(), shared, warmup=True, counter=TokenCounter()).cold_pass == {}
    _fake(monkeypatch)
    cold = M.run_trial("http://x", LlmtraceHooks(), shared, warmup=True, counter=TokenCounter(), first_start=True)
    assert cold.cold_pass["requests"] == 2


def test_a_search_trial_launches_its_engine_and_a_power_sweep_only_its_first_point(monkeypatch):
    import rigtune.calibrate.search as S
    from rigtune.power import PowerSetting
    from tests.test_failure_kind import CFG, _LiveBackend

    seen = []
    monkeypatch.setattr(S, "run_trial", _capturing(seen))
    runner = S.SubprocessTrialRunner(backends={"vllm": _LiveBackend("")}, models={"vllm": None}, hw=None,
                                     workload=Workload())
    runner.run(CFG, "s")
    assert seen == [True]
    seen.clear()
    runner.sweep(CFG, [PowerSetting(), PowerSetting(), PowerSetting()], "power")
    assert seen == [True, False, False]


def test_replicas_launched_per_trial_are_cold_each_time(monkeypatch):
    import rigtune.layout as L
    from rigtune.models import Config
    from tests.conftest import make_hw
    from tests.test_doctor import _Router
    from tests.test_supervisor import FakeBackend

    seen = []
    monkeypatch.setattr(L, "launch_replicas", lambda *a, **k: (SimpleNamespace(urls=["http://a", "http://b"],
                                                                                stop=lambda: None), None))
    monkeypatch.setattr(L, "ProcessServer", _Router)
    monkeypatch.setattr(L, "run_trial", _capturing(seen))
    runner = L.LayoutTrialRunner(FakeBackend(), None, make_hw("cpu"), Workload())
    cfg = Config(backend="fake", quant="none", ctx=128, batch=1)
    runner.run_replicas(cfg, [0, 1], "layout")
    runner.run_replicas(cfg, [0, 1], "layout")
    assert seen == [True, True]


def test_a_disaggregated_pair_is_cold_once_per_launch_and_not_on_its_sweeps_later_points(monkeypatch):
    from rigtune import disagg as D
    from rigtune.power import PowerSetting
    from tests.conftest import make_hw
    from tests.test_doctor import _Router
    from tests.test_phases import FakePDBackend, _pd_spec

    class Pair:
        prefill_url, decode_url = "http://p", "http://d"
        prefill_urls, decode_urls = ["http://p"], ["http://d"]

        def stop(self):
            pass

    seen = []
    monkeypatch.setattr(D, "launch_pair", lambda *a, **kw: (Pair(), None))
    monkeypatch.setattr(D, "ProcessServer", _Router)
    monkeypatch.setattr(D, "run_trial", _capturing(seen))
    runner = D.DisaggTrialRunner(FakePDBackend(), None, make_hw("cpu"), Workload(n_prompts=2, concurrencies=(1,)),
                                 power_for_gpu=lambda i: None)
    runner.run(_pd_spec(), "pd")
    assert seen == [True]
    seen.clear()
    runner.sweep(_pd_spec(), [PowerSetting(), PowerSetting()], "pd-power")
    assert seen == [True, False]


def test_an_endpoint_rigtune_did_not_start_is_never_cold(monkeypatch):
    compare = importlib.import_module("rigtune.bench.compare")
    seen = []
    monkeypatch.setattr(M, "run_trial", _capturing(seen))
    ep = compare.parse_endpoint("theirs=http://127.0.0.1:9/v1")
    compare._run_endpoint_row(ep, ModelSpec(hf_id="org/m"), Workload(), "throughput", Constraints(), None)
    assert seen == [False]
