"""Single-engine splits compete on the original measurements and share the layout tuning budget."""

import pytest

from rigtune.backends import get_backend
from rigtune.layout import calibrate_layout, layout_label
from rigtune.models import Config, Profile, TrialResult
from tests.test_layout_by_level import _metrics
from tests.test_parallel import arch
from tests.test_tpxdp import _gpus


class Runner:
    def __init__(self, pressure, speed=2000):
        self.calls = []
        self.pressure = pressure
        self.speed = speed

    def run(self, cfg, stage):
        self.calls.append(cfg)
        t = self.speed if cfg.dcp > 1 else 1000
        metrics = _metrics({4: t, 32: t})
        metrics.by_concurrency["32"].cache_pressure = self.pressure
        return TrialResult(config=cfg, stage=stage, metrics=metrics, error="failed" if not t else None)


@pytest.fixture
def job(prepared_vllm, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    hw = _gpus(4)
    hw.backends["vllm"].version = "0.33.0"
    prepared_vllm.arch = arch()
    config = Config(backend="vllm", quant="bf16", batch=32, ctx=4096)
    base = Profile(rigtune_version="0.7", hardware_hash="local", hardware=hw, model_id=prepared_vllm.spec.hf_id,
                   backend="vllm", backend_version="0.33.0", objective="throughput", prepared=prepared_vllm,
                   config=config, launch_args=[])
    return hw, base


def measure(job, runner, **kw):
    hw, base = job
    return calibrate_layout(hw, "throughput", base, {base.backend: get_backend(base.backend)}, "tp",
                            tp_runner=runner, **kw)


@pytest.mark.parametrize("pressure,why", [
    ({"cache_peak": .899, "waiting_peak": 1}, "pressure"),
    ({}, "unknown"), ({"waiting_peak": 3}, "pressure"), ({"cache_peak": 0.2, "waiting_peak": 8}, "pressure"),
    ({"cache_peak": 0.95}, "pressure"), ({"cache_peak": 1, "waiting_peak": 0, "preempted": 0}, "pressure"),
])
def test_no_dcp_without_measured_contention(job, pressure, why):
    runner = Runner(pressure)
    out = measure(job, runner)
    assert all(c.dcp == 1 for c in runner.calls)
    assert any("DCP" in n and why in n.lower() for n in out.notes)


@pytest.mark.parametrize("pressure", [{"preempted": 1}, {"cache_peak": 0.98, "waiting_peak": 2}])
def test_single_dcp_trial_can_win_and_round_trip(job, pressure):
    runner = Runner(pressure)
    out = measure(job, runner)
    assert [c.dcp for c in runner.calls].count(2) == 1 and len(runner.calls) <= 2 + 4
    assert out.config.tp == 4 and out.config.dcp == 2
    assert "--decode-context-parallel-size" in out.launch_args
    saved = Profile.model_validate_json(out.model_dump_json())
    row = next(r for r in saved.calibration_table if r.config.dcp == 2)
    assert "dcp=2" in layout_label(row, saved.calibration_table).lower()
    assert saved.config.key() == row.config.key()
    assert any("DCP" in n and "32" in n for n in out.notes)


@pytest.mark.parametrize("speed", [0, 1000, 1001])
def test_no_win_on_failure_or_noise_and_no_extra_budget(job, speed):
    job[1].config.batch, job[1].config.prefill_budget = 512, 32768
    runner = Runner({"preempted": 2}, speed)
    out = measure(job, runner, tune_trials=1)
    assert [c.dcp for c in runner.calls] == [1, 1, 2]
    assert out.config.dcp == 1


@pytest.mark.parametrize("case", ["version", "draft", "zero", "qwen4", "weak_rank", "seed"])
def test_skip_unverified_layout_even_when_full(job, case):
    hw, base = job
    if case == "version":
        hw.backends["vllm"].version = "0.29.0"
    if case == "draft":
        base.config.spec_decode = "ngram:2"
    if case == "qwen4":
        base.prepared.arch.architecture = "Qwen4MoeForConditionalGeneration"
    if case == "weak_rank":
        hw.gpus[-1].vram_free_bytes = 1024
    if case == "seed":
        base.config.extra = {"decode_context_parallel_size": 2}
        base.config.tp = 4
    runner = Runner({"preempted": 1})
    out = measure(job, runner, tune_trials=0 if case == "zero" else 4)
    assert not any(c.dcp > 1 for c in runner.calls)
    assert any("DCP" in n for n in out.notes)
    if case == "seed":
        assert not runner.calls and out.config == base.config


def test_only_fitting_width_still_gets_a_trial(job):
    hw, base = job
    base.config.tp = 4
    base.prepared.weights_bytes["bf16"] = 160 * 2**30
    runner = Runner({"preempted": 2})
    base.calibration_table = [runner.run(base.config, "grid")]
    runner.calls.clear()
    out = measure(job, runner)
    assert len(runner.calls) == 1 and out.config.dcp == 2


@pytest.mark.parametrize("mode", ["old", "replicas", "unsupported"])
def test_portable_profile_cannot_bypass_dcp_guards(job, mode):
    from rigtune.cache import portable_problems

    hw, base = job
    base.config.tp = 2
    base.config.dcp = 2
    base.prepared.arch.num_kv_heads = 1
    if mode == "old":
        base.backend_version = hw.backends["vllm"].version = "0.29.0"
    if mode == "replicas":
        base.replicas = 2
    if mode == "unsupported":
        base.prepared.arch.architecture = "Qwen4MoeForConditionalGeneration"
    reasons, _ = portable_problems(base, hw)
    assert any("DCP" in reason for reason in reasons)


def test_cli_names_the_split_and_width(job, monkeypatch):
    import io
    from rich.console import Console
    from rigtune import cli

    out = measure(job, Runner({"preempted": 1}))
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=180))
    cli._print_profile(out)
    assert "tensor parallel across 4 GPUs, DCP 2" in stream.getvalue()


def test_do_not_mix_pressure_between_levels(job):
    class SplitSignals(Runner):
        def run(self, cfg, stage):
            row = super().run(cfg, stage)
            row.metrics.by_concurrency["4"].cache_pressure = {"cache_peak": 0.99}
            return row

    runner = SplitSignals({"waiting_peak": 16})
    out = measure(job, runner)
    assert all(c.dcp == 1 for c in runner.calls)
    assert any("no measured KV pressure" in n for n in out.notes)
