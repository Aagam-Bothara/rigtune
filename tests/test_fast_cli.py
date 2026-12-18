"""The faster search is explicit, separately cached and limited to supported calibrations."""

import dataclasses

import pytest
import typer
from typer.testing import CliRunner

from rigtune import cli, hardware, pipeline
from rigtune.models import Config
from rigtune.pipeline import OptionRefused, PlanResult, SearchOptions


def test_only_fast_picks_have_a_separate_cache_identity():
    opts = SearchOptions(budget_s=600)
    assert opts.fast is False and opts.key() == {"budget": "600s"}
    assert dataclasses.replace(opts, fast=True).key() == {"budget": "600s", "fast": "on"}


@pytest.mark.parametrize("command", ["bench", "recalibrate", "compare", "serve", "drop-in"])
def test_fast_reaches_each_calibration_without_reducing_the_budget(monkeypatch, hw_a100, spec, command):
    from rigtune.calibrate import deadline

    monkeypatch.setattr(deadline, "deadline_supported", lambda: True)
    seen = []

    def stop(*args, **kwargs):
        seen.append(kwargs["options"])
        raise typer.Exit(0)

    monkeypatch.setattr(hardware, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "select", lambda *a, **k: (["vllm"], {}))
    monkeypatch.setattr(pipeline, "prepare_and_plan", lambda *a, **k: PlanResult(hw_a100, spec, ["vllm"]))
    monkeypatch.setattr(cli, "_calibrating", stop)
    if command == "drop-in":
        argv = cli.drop_in_argv(["--fast", "vllm", "serve", spec.hf_id], {})
    else:
        argv = [command, spec.hf_id, "--fast", "--budget", "15m", "--backend", "vllm"]
    result = CliRunner().invoke(cli.app, argv)
    assert result.exit_code == 0, (result.output, result.exception)
    opts, = seen
    assert opts.fast and opts.confirm and opts.budget_s == (1200 if command == "drop-in" else 900)
    if command == "drop-in":
        assert opts.seed == f"vllm serve {spec.hf_id}" and opts.keep == ("precision", "kv", "context")


@pytest.mark.parametrize("change,options", [
    ({"layout": "tp"}, {}), ({"phases": "auto"}, {}), ({"power_mode": "clock"}, {}),
    ({"force_backend": "vllm-cpu"}, {}), ({"skip_calibration": True}, {}), ({}, {"confirm": False}),
    ({}, {"arrival_rate": 1}), ({}, {"seed": "vllm serve m --tensor-parallel-size 2"}),
    ({}, {"seed": "vllm serve m --data-parallel-size 2"}), ({}, {"kernel": "auto", "tune_kernels": 5}),
])
def test_refuse_before_cache_lookup_or_planning(hw_a100, spec, monkeypatch, change, options):
    def unexpected(*a, **kw):
        pytest.fail("should have been refused before calibration")

    monkeypatch.setattr(pipeline.profile_cache, "load", unexpected)
    monkeypatch.setattr(pipeline, "select", unexpected)
    with pytest.raises(OptionRefused, match="--fast"):
        pipeline.resolve_profile(spec, hw=hw_a100, options=SearchOptions(fast=True, **options), **change)


def test_no_gpu_or_cpu_fallback(hw_cpu, hw_a100, spec, monkeypatch):
    monkeypatch.setattr(pipeline, "select", lambda *a, **kw: (["llamacpp-cpu"], {}))
    monkeypatch.setattr(pipeline, "prepare_and_plan", lambda *a, **kw: pytest.fail("CPU fallback"))
    for hw in (hw_cpu, hw_a100):
        with pytest.raises(OptionRefused, match="--fast"):
            pipeline.resolve_profile(spec, hw=hw, recalibrate=True, options=SearchOptions(fast=True))


@pytest.mark.usefixtures("no_network", "tmp_home")
def test_fast_passed_to_search_and_parallel_trials_refused(monkeypatch, hw_a100, spec):
    from rigtune.calibrate import deadline

    monkeypatch.setattr(deadline, "deadline_supported", lambda: True)

    class ReachedSearch(Exception):
        pass

    def capture(**kwargs):
        assert kwargs["fast"] and kwargs["confirm_top"] and kwargs["budget_s"] == 720
        raise ReachedSearch

    monkeypatch.setattr(pipeline, "StagedSearch", capture)
    candidates, reg = pipeline.select(hw_a100, spec)
    plan = pipeline.prepare_and_plan(hw_a100, spec, candidates, reg)
    args = (hw_a100, spec, "throughput", plan, reg)
    options = SearchOptions(fast=True, budget_s=720)
    with pytest.raises(ReachedSearch):
        pipeline.calibrate(*args, runner=object(), options=options)
    with pytest.raises(OptionRefused, match="--fast"):
        pipeline.calibrate(*args, runner=object(), options=options, power_points=[object()])
    for overrides in ({"tp": 2}, {"fixed_parallel": True, "extra": {"data_parallel_size": 2}}):
        plan.feasible["vllm"] = [(Config(backend="vllm", quant="bf16", **overrides), None)]
        with pytest.raises(OptionRefused, match="--fast"):
            pipeline.calibrate(*args, runner=object(), options=options)


def test_unsupported_capped_fast_refuses_before_cache_or_download(hw_a100, spec, monkeypatch):
    from rigtune.calibrate import deadline

    def unexpected(*a, **kw):
        pytest.fail("unsupported deadline reached profile lookup, selection or download")

    monkeypatch.setattr(deadline, "deadline_supported", lambda: False)
    monkeypatch.setattr(pipeline.profile_cache, "load", unexpected)
    monkeypatch.setattr(pipeline, "select", unexpected)
    monkeypatch.setattr(pipeline, "prepare_and_plan", unexpected)
    with pytest.raises(OptionRefused, match="--fast --budget.*Linux"):
        pipeline.resolve_profile(spec, hw=hw_a100, options=SearchOptions(fast=True, budget_s=20))
    pipeline.check_fast_options(SearchOptions(fast=True), hw_a100, "off")
    pipeline.check_fast_options(SearchOptions(budget_s=20), hw_a100, "off")


@pytest.mark.usefixtures("no_network", "tmp_home")
def test_unverified_fast_prefix_alone_serves_original_seed(monkeypatch, hw_a100, spec):
    from rigtune.calibrate import deadline

    monkeypatch.setattr(deadline, "deadline_supported", lambda: True)
    monkeypatch.setattr(hardware, "probe", lambda: hw_a100)
    candidates, reg = pipeline.select(hw_a100, spec, force="vllm")
    plan = pipeline.prepare_and_plan(hw_a100, spec, candidates, reg)

    def unavailable(search, *args):
        search.fast_interrupted = True
        return None, ["fast search has no verified choice"]

    monkeypatch.setattr(pipeline.StagedSearch, "run", unavailable)
    seed = ["vllm", "serve", spec.hf_id, "--max-num-seqs", "8"]

    def fail():
        opts = SearchOptions(fast=True, seed=" ".join(seed))
        pipeline.calibrate(hw_a100, spec, "throughput", plan, reg, runner=object(), options=opts)

    with pytest.raises(RuntimeError, match="calibration failed"):
        fail()
    seen = []

    def app(args, prog_name):
        seen.append(args)
        if "--as-is" not in args:
            fail()

    monkeypatch.setattr(type(cli.app), "__call__", lambda self, **kw: app(**kw))
    cli.main(["--fast", *seed])
    first, retry = seen
    assert retry == [arg for arg in first if arg != "--fast"] + ["--as-is"]
    assert retry[retry.index("--seed") + 1] == " ".join(seed)
    with pytest.raises(RuntimeError, match="calibration failed"):
        cli.main(["bench", spec.hf_id, "--fast"])


@pytest.mark.usefixtures("no_network", "tmp_home")
@pytest.mark.parametrize("fast", [True, False])
def test_fast_tries_no_kernel_candidates_and_says_so(monkeypatch, hw_a100, spec, fast):
    from rigtune.calibrate import deadline

    monkeypatch.setattr(deadline, "deadline_supported", lambda: True)
    seen = {}

    class ReachedSearch(Exception):
        pass

    def capture(**kwargs):
        seen.update(kwargs)
        raise ReachedSearch

    monkeypatch.setattr(pipeline, "StagedSearch", capture)
    candidates, reg = pipeline.select(hw_a100, spec)
    plan = pipeline.prepare_and_plan(hw_a100, spec, candidates, reg)
    with pytest.raises(ReachedSearch):
        pipeline.calibrate(hw_a100, spec, "throughput", plan, reg, runner=object(),
                           options=SearchOptions(fast=fast, kernel="auto"))
    assert (seen["kernel_variants"] is None) is fast
    assert (pipeline.FAST_KERNEL_NOTE in pipeline.fast_kernel_notes(SearchOptions(fast=fast, kernel="auto"))) is fast
    assert pipeline.fast_kernel_notes(SearchOptions(fast=True)) == []


@pytest.mark.usefixtures("no_network", "tmp_home")
@pytest.mark.parametrize("fast", [True, False])
def test_the_kernel_note_reaches_a_fast_profile(monkeypatch, hw_a100, spec, fast):
    from rigtune.calibrate import deadline
    from tests.test_objectives_and_search import FakeRunner

    monkeypatch.setattr(deadline, "deadline_supported", lambda: True)
    runner = FakeRunner()

    def decided(self, feasible):
        trial = runner.run(feasible[0], "confirm")
        self.results.append(trial)
        return trial, []

    monkeypatch.setattr(pipeline.StagedSearch, "run", decided)
    candidates, reg = pipeline.select(hw_a100, spec, force="vllm")
    plan = pipeline.prepare_and_plan(hw_a100, spec, candidates, reg)
    profile = pipeline.calibrate(hw_a100, spec, "throughput", plan, reg, runner=runner,
                                 options=SearchOptions(fast=fast, kernel="auto"))
    assert (pipeline.FAST_KERNEL_NOTE in profile.notes) is fast
