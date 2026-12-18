"""TP x DP: replicas of tensor-parallel engines on 4+ GPUs, measured under --layout auto and served as calibrated."""

from __future__ import annotations

import pytest

from rigtune.models import Config, TrialMetrics, TrialResult
from tests.conftest import make_hw


def _gpus(n: int, kind: str = "a100"):
    hw = make_hw(kind)
    for i in range(1, n):
        hw.gpus.append(hw.gpus[0].model_copy(update={"index": i, "uuid": f"GPU-{i}"}))
    return hw


def test_gpus_are_cut_into_consecutive_groups_one_per_replica():
    from rigtune.layout import gpu_groups

    assert gpu_groups([0, 1, 2, 3], 2) == [[0, 1], [2, 3]]
    assert gpu_groups([0, 1, 2, 3], 1) == [[0], [1], [2], [3]]
    assert gpu_groups([4, 5, 6, 7, 0, 1, 2, 3], 4) == [[4, 5, 6, 7], [0, 1, 2, 3]]
    assert gpu_groups([0, 1, 2], 2) == [[0, 1]]  # a GPU left over is not used
    with pytest.raises(ValueError):
        gpu_groups([0], 2)


def test_tp_x_dp_shapes_need_four_gpus_and_leave_at_least_two_replicas():
    from rigtune.layout import TP_MAX_GPU_MEMORY_UTILIZATION, tp_replica_candidates

    cfg = Config(backend="vllm", quant="bf16", ctx=4096, batch=32, gpu_memory_utilization=0.95)
    assert tp_replica_candidates(cfg, 2) == [] and tp_replica_candidates(cfg, 3) == []
    four = tp_replica_candidates(cfg, 4)
    assert [(c.tp, c.batch) for c in four] == [(2, 32), (2, 64)]  # sharded, and with the freed memory on batch
    assert all(c.gpu_memory_utilization == TP_MAX_GPU_MEMORY_UTILIZATION for c in four)
    assert [(c.tp, c.batch) for c in tp_replica_candidates(cfg, 8)] == [(2, 32), (2, 64), (4, 32), (4, 64)]


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("first_pair_has_nvlink", [True, False])
@pytest.mark.parametrize("group_has_nvlink", [True, False])
def test_a_replica_group_is_pinned_and_judged_by_its_own_nvlink(monkeypatch, prepared_vllm, group_has_nvlink,
                                                                first_pair_has_nvlink, engine):
    """A replica on GPUs 2 and 3 decides peer-to-peer from its own pair, whatever GPUs 0 and 1 have."""
    import importlib

    from rigtune.backends import get_backend

    links = {(0, 1): first_pair_has_nvlink, (2, 3): group_has_nvlink}
    monkeypatch.setattr(importlib.import_module(f"rigtune.backends.{engine}"), "nvlink_between",
                        lambda ids: links.get(tuple(ids)))
    cfg = Config(backend=engine, quant="bf16", ctx=4096, batch=32, tp=2)
    spec = get_backend(engine).replica_launch_spec(cfg, prepared_vllm, 8000, [2, 3])
    assert spec.env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert any(a in spec.args for a in ("--tensor-parallel-size", "--tp-size", "--tp"))
    assert (spec.env.get("NCCL_P2P_DISABLE") == "1") is not group_has_nvlink
    assert ("--disable-custom-all-reduce" in spec.args) is not group_has_nvlink
    one = get_backend(engine).replica_launch_spec(cfg.model_copy(update={"tp": 1}), prepared_vllm, 8001, 3)
    assert one.env["CUDA_VISIBLE_DEVICES"] == "3" and "NCCL_P2P_DISABLE" not in one.env


class _GroupRunner:
    """Replicas whose throughput depends on their shape; TrialResult.replicas counts groups, as the real runner."""

    def __init__(self, tok_s_by_tp):
        self.tok_s_by_tp = tok_s_by_tp
        self.calls = []

    def run_replicas(self, cfg, gpus, stage):
        from rigtune.layout import gpu_groups

        groups = gpu_groups(gpus, max(1, cfg.tp))
        self.calls.append((cfg.tp, cfg.batch, len(groups)))
        m = TrialMetrics(tok_s=self.tok_s_by_tp[cfg.tp] * (1.01 if cfg.batch > 32 else 1.0), ttft_ms=40, tpot_ms=6,
                         requests=48, output_tokens=6000)
        return TrialResult(config=cfg, stage=stage, metrics=m, replicas=len(groups))


class _TPRunner:
    def __init__(self, tok_s):
        self.tok_s = tok_s

    def run(self, cfg, stage):
        m = TrialMetrics(tok_s=self.tok_s, ttft_ms=40, tpot_ms=6, requests=48, output_tokens=6000)
        return TrialResult(config=cfg, stage=stage, metrics=m)


@pytest.fixture
def four_gpu_winner(no_network, spec):
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    hw = _gpus(4)
    candidates, reg = select(hw, spec, force="vllm")
    base = calibrate(hw, spec, "throughput", prepare_and_plan(hw, spec, candidates, reg), reg, runner=FakeRunner())
    return hw, reg, base


def test_layout_auto_measures_replicas_of_tensor_parallel_engines_and_can_serve_them(four_gpu_winner):
    from rigtune.calibrate.objectives import gpus_of
    from rigtune.layout import _single_reference, calibrate_layout

    hw, reg, base = four_gpu_winner
    ref = _single_reference(base).metrics.tok_s
    runner = _GroupRunner({1: ref * 3.0, 2: ref * 3.6})
    p = calibrate_layout(hw, "throughput", base, reg, "auto", replica_runner=runner, tp_runner=_TPRunner(ref * 2.0))
    assert runner.calls[0] == (1, base.config.batch, 4)  # one engine per GPU first
    assert (2, base.config.batch, 2) in runner.calls and (2, base.config.batch * 2, 2) in runner.calls
    assert p.replicas == 2 and p.config.tp == 2 and "--tensor-parallel-size" in p.launch_args
    assert any("2 replicas of tp=2 wins" in n for n in p.notes)
    picked = next(r for r in p.calibration_table if r.replicas == 2 and r.config.tp == 2 and r.config == p.config)
    assert gpus_of(picked) == 4
    plain = calibrate_layout(hw, "throughput", base, reg, "replicas", replica_runner=_GroupRunner({1: ref * 3.0}))
    assert plain.replicas == 4 and plain.config.tp == 1  # --layout replicas stays one engine per GPU


def test_two_gpus_measure_no_tp_x_dp(no_network, spec):
    from rigtune.layout import _single_reference, calibrate_layout
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    hw = _gpus(2)
    candidates, reg = select(hw, spec, force="vllm")
    base = calibrate(hw, spec, "throughput", prepare_and_plan(hw, spec, candidates, reg), reg, runner=FakeRunner())
    ref = _single_reference(base).metrics.tok_s
    runner = _GroupRunner({1: ref * 1.8, 2: ref * 9.0})
    calibrate_layout(hw, "throughput", base, reg, "auto", replica_runner=runner, tp_runner=_TPRunner(ref * 1.2),
                     tune_trials=0)  # the layouts measured, before any is tuned
    assert [c[0] for c in runner.calls] == [1]


def test_a_supervisor_per_group_and_the_cache_counts_every_gpu(hw_a100, spec, prepared_vllm):
    from rigtune.cache import portable_problems
    from rigtune.layout import ReplicaSupervisor
    from tests.test_cache_and_pipeline import _profile
    from tests.test_supervisor import FakeBackend

    sup = ReplicaSupervisor(FakeBackend(), Config(backend="fake", quant="none", ctx=128, batch=1, tp=2), None,
                            [0, 1, 2, 3])
    assert sup.groups == [[0, 1], [2, 3]] and [s.gpu_index for s in sup.supervisors] == [[0, 1], [2, 3]]
    assert all(s.cfg.tp == 2 for s in sup.supervisors)

    profile = _profile(_gpus(4), spec, prepared_vllm)
    profile.replicas = 2
    profile.config = profile.config.model_copy(update={"tp": 2})
    refuse, _ = portable_problems(profile, _gpus(2))
    assert any("needs 4 GPU(s)" in r for r in refuse)
    refuse, _ = portable_problems(profile, _gpus(4))
    assert not any("GPU(s)" in r for r in refuse)


def test_serve_starts_each_replica_on_its_group(monkeypatch, spec, prepared_vllm):
    import uvicorn
    from typer.testing import CliRunner

    import rigtune.backends
    import rigtune.layout
    import rigtune.pipeline as pipeline
    from rigtune import cli
    from tests.test_cache_and_pipeline import _profile

    profile = _profile(_gpus(4), spec, prepared_vllm)
    profile.replicas = 2
    profile.config = profile.config.model_copy(update={"tp": 2})
    seen = {}

    class Sup:
        def __init__(self, backend, cfg, model, gpus, **kw):
            seen["gpus"], seen["tp"] = list(gpus), cfg.tp
            self.groups = rigtune.layout.gpu_groups(gpus, cfg.tp)
            self.gpus = list(gpus)
            self.urls = ["http://127.0.0.1:9", "http://127.0.0.1:10"]

        def start(self):
            pass

        def stop(self):
            pass

        def status(self):
            return {"alive": True, "ready": True}

    monkeypatch.delenv("RIGTUNE_API_KEY", raising=False)
    monkeypatch.setattr(pipeline, "resolve_profile", lambda *a, **kw: profile)
    monkeypatch.setattr(rigtune.backends, "get_backend",
                        lambda *a, **kw: type("B", (), {"materialize": lambda self, *x: None})())
    monkeypatch.setattr(rigtune.layout, "ReplicaSupervisor", Sup)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    r = CliRunner().invoke(cli.app, ["serve", "m"], env={"COLUMNS": "250"})
    assert r.exit_code == 0, r.output
    assert seen == {"gpus": [0, 1, 2, 3], "tp": 2} and "[[0, 1], [2, 3]]" in r.output


def test_the_real_runner_starts_one_engine_per_group_and_counts_groups_as_replicas(tmp_path):
    from typing import List

    from rigtune.calibrate.workload import Workload
    from rigtune.layout import LayoutTrialRunner
    from tests.test_supervisor import FakeBackend

    class Counting(FakeBackend):
        def __init__(self):
            super().__init__()
            self.pinned: List[str] = []

        def replica_launch_spec(self, cfg, model, port, gpu_index):
            spec = super().replica_launch_spec(cfg, model, port, gpu_index)
            self.pinned.append(spec.env["CUDA_VISIBLE_DEVICES"])
            return spec

    be = Counting()
    wl = Workload(n_prompts=4, prefill_tokens=8, decode_tokens=4, concurrencies=(2,))
    res = LayoutTrialRunner(be, None, make_hw("cpu"), wl, log_dir=tmp_path, startup_timeout=15).run_replicas(
        Config(backend="fake", quant="none", ctx=128, batch=1, tp=2), [0, 1, 2, 3], "layout")
    assert res.ok, res.error
    assert res.replicas == 2 and res.config.tp == 2 and be.pinned == ["0,1", "2,3"]


def test_layout_replicas_stays_one_engine_per_gpu_when_the_pick_carries_a_tp(four_gpu_winner):
    """A seed command can give the single-GPU pick tp=2; --layout replicas still measures one engine per GPU."""
    from rigtune.layout import _single_reference, calibrate_layout

    hw, reg, base = four_gpu_winner
    ref = _single_reference(base).metrics.tok_s
    base = base.model_copy(update={"config": base.config.model_copy(update={"tp": 2})})
    runner = _GroupRunner({1: ref * 3.0, 2: ref * 3.6})
    p = calibrate_layout(hw, "throughput", base, reg, "replicas", replica_runner=runner, tune_trials=0)
    assert runner.calls == [(1, base.config.batch, 4)] and p.replicas == 4 and p.config.tp == 1


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_seed_commands_own_custom_all_reduce_flag_is_not_repeated(monkeypatch, prepared_vllm, engine):
    import importlib

    from rigtune.backends import get_backend

    monkeypatch.setattr(importlib.import_module(f"rigtune.backends.{engine}"), "nvlink_between", lambda ids: False)
    cfg = Config(backend=engine, quant="bf16", ctx=4096, batch=32, tp=2, extra={"disable_custom_all_reduce": True})
    spec = get_backend(engine).launch_spec(cfg, prepared_vllm, 8000)
    assert spec.args.count("--disable-custom-all-reduce") == 1 and spec.env.get("NCCL_P2P_DISABLE") == "1"


def test_replicas_must_fit_all_copies_of_the_host_table(four_gpu_winner):
    from rigtune.layout import calibrate_layout
    from rigtune.models import GiB

    hw, reg, base = four_gpu_winner
    pm = base.prepared_all[base.backend]
    pm.engram[base.config.quant] = (GiB, GiB)
    hw.cpu.ram_free_bytes = 36 * GiB  # one table + reserve fits but four do not
    runner = _GroupRunner({1: 1000})
    with pytest.raises(RuntimeError, match="host RAM.*Engram"):
        calibrate_layout(hw, "throughput", base, reg, "replicas", replica_runner=runner)
    assert not runner.calls
