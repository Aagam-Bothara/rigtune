"""A model no single GPU holds: planned and searched on the fewest GPUs that do, then compared with the other splits."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from rigtune import pipeline as pl
from rigtune.calibrate.workload import get_workload
from rigtune.models import GiB, TrialResult
from tests.test_layout_by_level import _metrics
from tests.test_objectives_and_search import FakeRunner
from tests.test_tpxdp import _gpus

pytestmark = pytest.mark.usefixtures("no_network")


@pytest.fixture
def big(monkeypatch):
    """big(GiB): every vLLM model weighs that much, whatever its precision. An A100 here has 79 GiB free."""
    from rigtune.backends.vllm import VllmBackend

    real = VllmBackend.prepare

    def weigh(gib):
        def prepare(self, *a, **kw):
            pm = real(self, *a, **kw)
            return pm.model_copy(update={"weights_bytes": {q: gib * GiB for q in pm.weights_bytes}})

        monkeypatch.setattr(VllmBackend, "prepare", prepare)

    return weigh


def _plan(hw, spec, **kw):
    wl = get_workload("chat")
    candidates, reg = pl.select(hw, spec, force="vllm", workload=wl)
    return pl.prepare_and_plan(hw, spec, candidates, reg, workload=wl, **kw), reg


class Runner(FakeRunner):
    """Speed by shape: {(tp, replicas): tok/s}; the search's own trials are FakeRunner's."""

    def __init__(self, speeds=None, fail=()):
        super().__init__()
        self.speeds, self.fail, self.shapes = speeds or {}, fail, []

    def _shape(self, cfg, replicas, stage):
        self.shapes.append((cfg.tp, replicas))
        if (cfg.tp, replicas) in self.fail:
            return TrialResult(config=cfg, stage=stage, metrics=_metrics({8: 1.0}).model_copy(update={"requests": 0}),
                               replicas=replicas, error="engine did not start")
        speed = self.speeds.get((cfg.tp, replicas), 10)
        return TrialResult(config=cfg, stage=stage, metrics=_metrics({1: speed, 4: speed, 8: speed}), replicas=replicas)

    def run_replicas(self, cfg, gpus, stage):
        return self._shape(cfg, len(gpus) // cfg.tp, stage)

    def run(self, cfg, stage):
        return self._shape(cfg, 1, stage) if stage == "layout" else super().run(cfg, stage)


def _layouts(hw, spec, runner, layout="auto"):
    """The search on the fewest GPUs, then the layouts, both measured by `runner`."""
    from rigtune.layout import calibrate_layout

    plan, reg = _plan(hw, spec, layout=layout)
    base = pl.calibrate(hw, spec, "throughput", plan, reg, runner=runner, workload=get_workload("chat"))
    return base, calibrate_layout(hw, "throughput", base, reg, layout, replica_runner=runner, tp_runner=runner,
                                  workload=get_workload("chat"), tune_trials=0)


def test_it_is_planned_on_the_fewest_gpus_that_hold_it(spec, big):
    big(100)
    for layout in ("auto", "tp"):
        plan, _ = _plan(_gpus(4), spec, layout=layout)
        assert plan.sharded == {"vllm": 2} and {c.tp for c in plan.all_feasible} == {2} and not plan.errors
        assert any("does not fit on one GPU, so the search runs on tp=2" in n for n in plan.notes)
    big(220)  # tp=3 would hold it, but its 8 KV heads and 24 query heads do not split three ways
    assert _plan(_gpus(8), spec, layout="auto")[0].sharded == {"vllm": 4}


def test_weights_whose_size_is_known_only_once_prepared_are_planned_again_the_same_way(spec, big, monkeypatch):
    from rigtune.backends.vllm import VllmBackend

    big(100)

    def materialize(self, prepared, quants):
        prepared.weights_bytes = {q: 220 * GiB for q in prepared.weights_bytes}

    monkeypatch.setattr(VllmBackend, "materialize", materialize)
    plan, _ = _plan(_gpus(8), spec, layout="auto", materialize=True)
    assert plan.sharded == {"vllm": 4} and {c.tp for c in plan.all_feasible} == {4}


def test_without_a_layout_the_error_says_what_to_add(spec, big):
    big(100)
    for layout in ("single", "replicas"):
        plan, reg = _plan(_gpus(4), spec, layout=layout)
        assert plan.all_feasible == [] and plan.needs_gpus == {"vllm": 2} and not plan.sharded
        with pytest.raises(RuntimeError, match="Add --layout auto to split it over 2 or more"):
            pl.calibrate(_gpus(4), spec, "throughput", plan, reg, runner=FakeRunner(), workload=get_workload("chat"))
    for hw, gib in ((_gpus(1), 100), (_gpus(2), 900)):  # nothing here holds it
        big(gib)
        plan, reg = _plan(hw, spec)
        assert not plan.needs_gpus
        with pytest.raises(RuntimeError, match="try a smaller model or quant"):
            pl.calibrate(hw, spec, "throughput", plan, reg, runner=FakeRunner(), workload=get_workload("chat"))


def test_a_model_that_fits_on_one_gpu_is_planned_as_it_was(spec):
    alone, _ = _plan(_gpus(4), spec)
    for layout in ("auto", "tp", "replicas"):
        plan, _ = _plan(_gpus(4), spec, layout=layout)
        assert [c.key() for c in plan.all_feasible] == [c.key() for c in alone.all_feasible]
        assert not plan.sharded and plan.notes == alone.notes


def test_every_split_that_holds_it_is_compared_and_none_that_does_not(spec, big):
    big(100)
    runner = Runner({(2, 2): 900, (4, 1): 700})
    base, p = _layouts(_gpus(4), spec, runner)
    assert base.config.tp == 2 and set(runner.shapes) == {(2, 2), (4, 1)}  # never one engine a GPU
    assert (p.config.tp, p.replicas, p.layout) == (2, 2, "auto")
    assert any("vs tp=2 " in n and "2 replicas of tp=2 wins" in n for n in p.notes)
    assert "one GPU" not in " ".join(n for n in p.notes if "does not fit" not in n)


def test_the_first_split_is_served_where_no_other_beats_it(spec, big):
    big(100)
    runner = Runner()
    base, p = _layouts(_gpus(8), spec, runner)
    assert set(runner.shapes) == {(2, 4), (4, 2), (8, 1)}
    assert (p.config.key(), p.replicas) == (base.config.key(), 1) and "auto: serving on tp=2, which measured better" in p.notes
    assert any("; tp=2 wins under throughput" in n for n in p.notes)
    _, tp = _layouts(_gpus(8), spec, Runner(), layout="tp")  # tensor parallelism was asked for, and tp=2 is that
    assert (tp.config.tp, tp.layout) == (2, "tp")


def test_layouts_that_all_fail_leave_the_split_that_ran(spec, big):
    big(100)
    _, p = _layouts(_gpus(4), spec, Runner(fail={(2, 2), (4, 1)}))
    assert p.config.tp == 2 and any("every multi-GPU trial failed" in n and "serving on tp=2" in n for n in p.notes)
    _, p = _layouts(_gpus(4), spec, Runner(fail={(4, 1)}), layout="tp")  # the split that ran is what was asked for
    assert p.config.tp == 2


def test_a_model_that_takes_every_gpu_is_served_so(spec, big):
    big(100)
    for layout in ("auto", "tp"):
        runner = Runner()
        base, p = _layouts(_gpus(2), spec, runner, layout)
        assert runner.shapes == [] and p.config.key() == base.config.key() and p.layout == layout
        assert p.options["layout"] == layout and any("no other arrangement of these 2 GPUs" in n for n in p.notes)


def test_only_widths_the_engine_can_split_it_into_are_tried(spec, big):
    """Llama-3.2-3B: 24 query heads, 8 KV heads. Six GPUs divide the query heads but not the KV heads."""
    big(100)
    runner = Runner()
    _layouts(_gpus(6), spec, runner)
    assert set(runner.shapes) == {(2, 3), (4, 1)}


def test_replicas_need_not_be_of_a_multiple_of_the_first_split():
    """Three GPUs hold it and eight are here: two engines on four each leave none idle."""
    from types import SimpleNamespace

    from rigtune.layout import _wider

    arch = SimpleNamespace(num_attention_heads=24, num_kv_heads=24, full_kv_heads=None, mla_head_dim=None,
                           tp_linear_heads=(), routed_experts=None, tp_intermediate_sizes=(), tp_fp8_block=None)
    assert _wider(SimpleNamespace(arch=arch, backend="vllm"), 3, 8) == ([3, 4], 8)
    assert _wider(SimpleNamespace(arch=arch, backend="vllm"), 8, 8) == ([], None)


def test_a_first_gpu_that_is_not_the_machines_first_is_not_called_a_split(spec, big, monkeypatch):
    big(40)
    hw = _gpus(2)
    hw.gpus[0] = hw.gpus[0].model_copy(update={"vram_total_bytes": 24 * GiB, "vram_free_bytes": 23 * GiB})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    plan, _ = _plan(hw, spec, layout="auto")
    assert not plan.sharded and not plan.needs_gpus and plan.all_feasible == []


def test_replicas_of_a_model_one_gpu_cannot_hold_are_refused(spec, big):
    from rigtune.layout import calibrate_layout

    big(100)
    hw = _gpus(4)
    plan, reg = _plan(hw, spec, layout="auto")
    base = pl.calibrate(hw, spec, "throughput", plan, reg, runner=Runner(), workload=get_workload("chat"))
    with pytest.raises(RuntimeError, match="the model needs 2 GPUs, and replicas run one engine on each"):
        calibrate_layout(hw, "throughput", base, reg, "replicas", replica_runner=Runner(), tp_runner=Runner())


def test_a_command_with_its_own_tp_is_treated_as_before(spec, big):
    """A --seed's tp says nothing of what fits: where one GPU holds the model, one engine on each is still measured."""
    from rigtune.layout import calibrate_layout

    hw = _gpus(4)
    plan, reg = _plan(hw, spec)
    base = pl.calibrate(hw, spec, "throughput", plan, reg, runner=Runner(), workload=get_workload("chat"))
    key = base.config.key()
    base.config = base.config.model_copy(update={"tp": 2})
    for r in base.calibration_table:
        if r.config.key() == key:
            r.config = base.config
    runner = Runner()
    calibrate_layout(hw, "throughput", base, reg, "auto", replica_runner=runner, tp_runner=runner, tune_trials=0,
                     workload=get_workload("chat"))
    assert (1, 4) in runner.shapes


@pytest.mark.parametrize("layout, saved", [("auto", 1), ("single", 0)])
def test_the_whole_way_from_a_request_to_a_profile(spec, big, monkeypatch, tmp_home, layout, saved):
    from rigtune import cache, layout as lay

    big(100)
    runner, kept, hw = Runner({(2, 2): 900}), [], _gpus(4)
    monkeypatch.setattr(pl, "SubprocessTrialRunner", lambda *a, **kw: runner)
    monkeypatch.setattr("rigtune.calibrate.search.SubprocessTrialRunner", lambda *a, **kw: runner)
    monkeypatch.setattr(lay, "LayoutTrialRunner", lambda *a, **kw: runner)
    real = cache.save
    monkeypatch.setattr(cache, "save", lambda p, s: kept.append(p) or real(p, s))

    def resolve():
        return pl.resolve_profile(spec, "throughput", force_backend="vllm", workload=get_workload("chat"), hw=hw,
                                  layout=layout)

    if layout == "single":
        with pytest.raises(RuntimeError, match="Add --layout auto"):
            resolve()
    else:
        p = resolve()
        assert (p.config.tp, p.replicas, p.layout) == (2, 2, "auto")
        before = len(runner.calls) + len(runner.shapes)
        assert resolve().config.key() == p.config.key() and len(runner.calls) + len(runner.shapes) == before  # cached
    assert len(kept) == saved and all(k.layout == "auto" for k in kept)  # the split search is no one-GPU profile


def test_plan_says_how_many_gpus_it_needs(spec, big, monkeypatch):
    import rigtune.hardware as hwmod
    from rigtune.cli import app

    big(100)
    monkeypatch.setattr(hwmod, "probe", lambda: _gpus(4))
    r = CliRunner().invoke(app, ["plan", spec.hf_id, "--backend", "vllm"], env={"COLUMNS": "200"})
    assert r.exit_code == 0 and "split over 2 it does" in r.output.replace("\n", " "), r.output
