"""One extra trial in all for DCP or attention DP, including a failed start."""

import io

import pytest
from rich.console import Console

from rigtune import cli
from rigtune.backends import get_backend
from rigtune.cache import portable_problems
from rigtune.layout import _replica_cfg, _shape_of, calibrate_layout, layout_label
from rigtune.models import Profile, TrialResult
from tests.test_attention_dp import moe
from tests.test_layout_by_level import _metrics
from tests.test_parallel_layout import job, measure  # noqa: F401
from tests.test_tpxdp import _gpus


class Busy:
    def __init__(self, users=32, pressure=True, speed=3000):
        self.calls = []
        self.users, self.pressure, self.speed = users, pressure, speed

    def run(self, cfg, stage):
        self.calls.append(cfg)
        t = self.speed if cfg.attn_dp > 1 else 2000 if cfg.dcp > 1 else 1000
        m = _metrics({self.users: t})
        if self.pressure:
            m.by_concurrency[str(self.users)].cache_pressure = {"preempted": 1}
        return TrialResult(config=cfg, stage=stage, metrics=m, error="failed" if not t else None)


@pytest.fixture
def eight(job):  # noqa: F811
    hw, base = job
    hw.gpus = _gpus(8).gpus
    base.prepared.arch = moe()
    return hw, base


@pytest.mark.parametrize("slots", [0, 1, 2, 4])
def test_at_most_one_extra_split_when_tuning(eight, slots):
    attempts = [(2, 1)] if slots else []
    eight[1].config.batch, eight[1].config.prefill_budget = 512, 32768  # lead already at both limits
    runner = Busy()
    out = measure(eight, runner, tune_trials=slots)
    assert [(c.dcp, c.attn_dp) for c in runner.calls if c.attn_dp > 1 or c.dcp > 1] == attempts
    assert len(runner.calls) == 2 + len(attempts)
    for name in ("DCP", "attention DP"):
        assert any(name in n and ("tried" in n or "skipped" in n) for n in out.notes)
    if slots:
        assert out.config.dcp == 2


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_attention_dp_without_pressure_can_win_and_replay(eight, engine, monkeypatch):
    hw, base = eight
    if engine == "sglang":
        hw.backends[engine] = hw.backends["vllm"].model_copy(update={"version": "0.5.23"})
        base.config.backend = base.backend = base.prepared.backend = engine
        base.backend_version = "0.5.23"
    runner = Busy(pressure=False)
    out = measure(eight, runner)
    assert (out.config.tp, out.config.attn_dp, out.replicas) == (8, 4, 1)
    assert len([c for c in runner.calls if c.attn_dp > 1]) == 1
    assert all(c.dcp == 1 for c in runner.calls)
    assert any("attention DP tried" in n and "32" in n for n in out.notes)
    assert "--data-parallel-size" in out.launch_args or "--attn-dp-size" in out.launch_args
    saved = Profile.model_validate_json(out.model_dump_json())
    row = next(r for r in saved.calibration_table if r.config.attn_dp > 1)
    assert _shape_of(row) != _shape_of(saved.calibration_table[0])
    assert "4 attention groups of 2" in layout_label(row, saved.calibration_table)
    assert row.config.key() == saved.config.key()
    assert not any("attention DP" in r for r in portable_problems(saved, hw)[0])
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=180))
    cli._print_profile(saved)
    assert "4 attention groups of 2 GPUs (8 GPUs total)" in stream.getvalue()
    saved.backend_version = hw.backends[engine].version = "0.1"
    assert any("attention DP" in r for r in portable_problems(saved, hw)[0])
    with pytest.raises(ValueError, match="replica"):
        get_backend(engine).replica_launch_spec(row.config, saved.prepared, 8000, 0)
    with pytest.raises(ValueError, match="replica"):
        _replica_cfg(row.config)


@pytest.mark.parametrize("speed", [0, 1000, 1002])
def test_no_retry_or_win_for_noisy_or_failed_split(eight, speed):
    eight[1].config.batch, eight[1].config.prefill_budget = 512, 32768
    runner = Busy(speed=speed, pressure=False)
    out = measure(eight, runner, tune_trials=1)
    assert [c.attn_dp for c in runner.calls] == [1, 1, 4]
    assert out.config.attn_dp == 1


@pytest.mark.parametrize("case", ["idle", "version", "dense", "already_set", "one_gpu", "no_fit", "draft"])
def test_attention_dp_skips_explain_why(eight, case):
    hw, base = eight
    runner = Busy(users=1 if case == "idle" else 32, pressure=False)
    if case == "version":
        base.backend_version = hw.backends["vllm"].version = "0.28.0"
    elif case == "dense":
        base.prepared.arch.architecture = "LlamaForCausalLM"
    elif case == "already_set":
        base.config.extra = {"data_parallel_size": "2"}
        base.config.tp = 8
    elif case == "one_gpu":
        hw.gpus = hw.gpus[:1]
    elif case == "no_fit":
        base.prepared.weights_bytes["bf16"] = 360 * 2**30
    elif case == "draft":
        base.config.spec_decode = "mtp:1"
    if case == "one_gpu":
        out = calibrate_layout(hw, "throughput", base, {}, "auto", tp_runner=runner)
    else:
        out = measure(eight, runner)
    assert not any(c.attn_dp > 1 for c in runner.calls)
    assert any("attention DP" in n and "skipped" in n for n in out.notes) == (case != "one_gpu")
    if case == "no_fit":
        assert any("expert" in n and "estimate" in n for n in out.notes)
    if case == "already_set":
        assert runner.calls == [] and out.config == base.config


def test_fit_can_reduce_groups_before_spending_one_slot(eight):
    hw, base = eight
    base.prepared.weights_bytes["bf16"] = 160 * 2**30
    runner = Busy(pressure=False)
    out = measure(eight, runner)
    assert [c.attn_dp for c in runner.calls if c.attn_dp > 1] == [2]
    assert out.config.attn_dp == 2


@pytest.mark.parametrize("degree", ["attn_dp", "dcp"])
def test_replay_requires_the_actual_first_gpus_to_support_the_split(eight, degree, monkeypatch):
    from rigtune.cache import invalid_reason
    from rigtune.hardware import hardware_hash

    hw, base = eight
    hw.gpus = hw.gpus[:3]
    hw.gpus[2].compute_capability = (7, 5)
    base.prepared.arch = moe(num_kv_heads=1)
    base.config = base.config.model_copy(update={"tp": 2, degree: 2})
    base.hardware_hash = hardware_hash(hw)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    assert invalid_reason(base, hw) is None
    for order in ("2,0,1", "0"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", order)
        assert base.hardware_hash == hardware_hash(hw)
        assert "GPU" in (invalid_reason(base, hw) or "")
        assert any("GPU" in reason for reason in portable_problems(base, hw)[0])


def test_traffic_mix_cannot_promote_an_unusable_cached_split(eight, monkeypatch):
    from rigtune.layout import repick_for_mix

    profile = measure(eight, Busy(pressure=False))
    assert profile.config.attn_dp == 4
    profile.config = profile.calibration_table[0].config
    assert profile.config.attn_dp == 1
    assert repick_for_mix(profile, {32: 1}, lambda _: []).config.attn_dp == 4
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="GPU"):
        repick_for_mix(profile, {32: 1}, lambda _: [])


def test_busy_routed_mla_can_use_one_gpu_per_attention_group(eight, monkeypatch):
    from tests.test_parallel import mla

    hw, base = eight
    base.prepared.arch = mla()
    skipped = measure(eight, Busy(pressure=False))
    assert skipped.config.attn_dp == 1
    assert any("routed experts" in n for n in skipped.notes)
    base.prepared.arch.routed_experts = 64
    out = measure(eight, Busy(pressure=False))
    assert (out.config.tp, out.config.attn_dp) == (8, 8)
    row = next(r for r in out.calibration_table if r.config.attn_dp == 8)
    assert layout_label(row, out.calibration_table) == "8 attention groups of 1 GPU"
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=180))
    cli._print_profile(out)
    assert "8 attention groups of 1 GPU (8 GPUs total)" in stream.getvalue()


def test_partial_level_is_not_reported_as_a_different_number_of_users(eight):
    # The stand-in finishes 48 requests while the requested level is 64 users.
    out = measure(eight, Busy(users=64, pressure=False))
    assert not any("48 users" in n for n in out.notes)
    assert any("attention DP" in n and "64" in n and "48" in n for n in out.notes)


def test_different_skips_each_report_only_their_own_reason(eight):
    from tests.test_parallel import arch

    hw, base = eight
    base.prepared.arch = arch(num_kv_heads=8)
    notes = measure(eight, Busy()).notes
    assert "DCP skipped: no evenly replicated KV heads" in notes
    assert "attention DP skipped: reserved for verified MoE models" in notes


@pytest.mark.parametrize("pressure,cap", [(True, .79), (False, .51)])
def test_early_pool_leaves_graph_and_activation_room_on_every_rank(eight, pressure, cap):
    from tests.test_parallel import mla

    hw, base = eight
    hw.backends["sglang"] = hw.backends["vllm"].model_copy(update={"version": "0.5.23"})
    hw.gpus[-1].vram_free_bytes = 70 * 2**30
    base.config.backend = base.backend = base.prepared.backend = "sglang"
    base.backend_version = "0.5.23"
    base.prepared.arch = mla(routed_experts=64)
    base.config.batch, base.config.gpu_memory_utilization = 512, .90
    runner = Busy(pressure=pressure)
    out = measure(eight, runner)
    # 70 GiB free. DCP leaves 14.5 GiB. DP8 also leaves 18 GiB for DP and 1.5 for prefill.
    assert [c.gpu_memory_utilization for c in runner.calls if c.dcp > 1 or c.attn_dp > 1] == [cap]
    assert out.config.gpu_memory_utilization == cap and base.config.gpu_memory_utilization == .90
    assert out.launch_args[out.launch_args.index("--mem-fraction-static") + 1] == str(cap)
    name = "DCP" if pressure else "attention DP"
    note, = [n for n in out.notes if n.startswith(name + " tried")]
    assert f"--mem-fraction-static from 0.90 to {cap:.2f}" in note
    base.config.gpu_memory_utilization = .49
    unchanged = measure(eight, Busy(pressure=pressure))
    note, = [n for n in unchanged.notes if n.startswith(name + " tried")]
    assert "--mem-fraction-static from" not in note


def test_only_fitting_width_uses_an_eligible_measured_sibling(eight):
    _, base = eight
    base.config.tp = 8
    base.config.kv_dtype = "fp8_e5m2"
    base.prepared.weights_bytes["bf16"] = 100 * 2**30
    runner = Busy()
    ref = runner.run(base.config, "grid")
    sibling = runner.run(base.config.model_copy(update={"kv_dtype": "auto"}), "grid")
    ref.metrics = _metrics({32: 1600})
    base.calibration_table = [ref, sibling]
    runner.calls.clear()
    out = measure(eight, runner)
    assert [(c.dcp, c.attn_dp) for c in runner.calls] == [(2, 1)]
    assert any("eligible" in n and "control" in n for n in out.notes)
    assert out.config.dcp == 2


def test_splits_use_the_best_eligible_tuned_row_and_run_last(eight):
    _, base = eight
    base.config.kv_dtype = "fp8_e5m2"
    base.config.prefill_budget = 2048
    base.config.batch = 512  # two ordinary steps, then one split

    class Tuned(Busy):
        def run(self, cfg, stage):
            r = super().run(cfg, stage)
            # The ordinary winner uses FP8 KV. Its slower, measured auto KV sibling
            # is the only eligible control, and the only one that saw preemptions.
            r.metrics = _metrics({32: 2000 if cfg.kv_dtype != "auto" else 1000})
            if cfg.kv_dtype == "auto":
                r.metrics.by_concurrency["32"].cache_pressure = {"preempted": 1}
            return r

    runner = Tuned()
    out = measure(eight, runner)
    assert runner.calls[-1].dcp == 2 and all(c.attn_dp == 1 for c in runner.calls)
    assert runner.calls[-1].model_copy(update={"dcp": 1}) in runner.calls[:-1]
    assert any("eligible" in n and "control" in n for n in out.notes)
    assert len(runner.calls) <= 6


@pytest.mark.parametrize("users,requests", [(3, 32), (32, 3)])
def test_two_actual_requests_per_group(eight, users, requests):
    class Partial(Busy):
        def run(self, cfg, stage):
            r = super().run(cfg, stage)
            r.metrics.by_concurrency[str(users)].requests = requests
            return r

    runner = Partial(users=users, pressure=False)
    measure(eight, runner)
    assert not any(c.attn_dp > 1 for c in runner.calls)


def test_replica_cannot_be_a_split_control(eight):
    from rigtune.calibrate.objectives import Constraints
    from rigtune.layout import _split_trials

    hw, base = eight
    row = Busy().run(base.config.model_copy(update={"tp": 4}), "layout")
    row.replicas = 2
    _, spent = _split_trials(hw, base.prepared, get_backend(base.backend), base, [row],
                              lambda *_: pytest.fail("split on replicas"), "throughput", Constraints())
    assert spent == 0


def test_sglang_online_fp8_must_also_fit_during_conversion(eight):
    from rigtune.hfconfig import arch_from_config
    from rigtune.layout import _split_fit

    hw, base = eight
    hw.backends["sglang"] = hw.backends["vllm"].model_copy(update={"version": "0.5.23"})
    for gpu in hw.gpus:
        gpu.compute_capability = (9, 0)
        gpu.vram_total_bytes = gpu.vram_free_bytes = 48 * 2**30
    model = base.prepared
    model.arch = arch_from_config(dict(architectures=["Qwen3MoeForCausalLM"], num_hidden_layers=48,
                                       hidden_size=8192, num_attention_heads=64, num_key_value_heads=1,
                                       num_experts=64, moe_intermediate_size=2048), for_tp=True)
    model.backend = "sglang"
    model.weights_bytes = {"fp8": 151 * 2**30}
    cfg = base.config.model_copy(update=dict(backend="sglang", quant="fp8", tp=8, batch=16, ctx=2048,
                                             attn_dp=8, gpu_memory_utilization=.9))
    reason = _split_fit(hw, model, get_backend("sglang"), cfg)
    assert reason and "conversion" in reason


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("quant", ["fp8", "ckpt-fp8"])
@pytest.mark.parametrize("pressure", [True, False])
def test_fp8_weights_with_auto_kv_split_and_replay(eight, engine, quant, pressure):
    from rigtune.hfconfig import arch_from_config
    from rigtune.layout import _split_fit

    hw, base = eight
    model = base.prepared
    raw = dict(architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3", num_attention_heads=32,
               num_hidden_layers=16, hidden_size=4096, kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128,
               v_head_dim=128, n_routed_experts=8, moe_intermediate_size=1024, intermediate_size=4096)
    if quant == "ckpt-fp8":
        raw["quantization_config"] = dict(quant_method="fp8", activation_scheme="dynamic", weight_block_size=[128, 128])
    model.arch = arch_from_config(raw, for_tp=True)
    model.weights_bytes = {quant: 4 * 2**30}
    base.config.quant = quant
    base.config.backend = base.backend = model.backend = engine
    base.backend_version = "0.5.23" if engine == "sglang" else "0.33.0"
    hw.backends[engine] = hw.backends["vllm"].model_copy(update={"version": base.backend_version})
    for g in hw.gpus:
        g.compute_capability = (9, 0)
    runner = Busy(pressure=pressure)
    out = measure(eight, runner)
    assert (out.config.dcp, out.config.attn_dp) == ((2, 1) if pressure else (1, 8))
    assert ("--quantization" in out.launch_args) == (quant == "fp8")
    restored = Profile.model_validate_json(out.model_dump_json())
    get_backend(engine).launch_spec(restored.config, restored.prepared, 8000)

    def reason():
        return _split_fit(hw, model, get_backend(engine), out.config)

    assert not reason()
    hw.gpus[-1].compute_capability = (8, 0)
    assert "precision" in reason()
    hw.gpus[-1].compute_capability = (9, 0)
    model.arch.tp_intermediate_sizes = (1025,)
    assert "intermediate" in reason()
    if quant == "ckpt-fp8":
        for bad in ({"quant_method": "modelopt"}, {"store_dtype": "mxfp4"}, {"kv_cache_quant_algo": "FP8"},
                    {"activation_scheme": "static"}):
            model.arch = arch_from_config({**raw, "quantization_config": {**raw["quantization_config"], **bad}},
                                          for_tp=True)
            assert reason()


def test_full_lead_tuning_survives_losing_splits(eight):
    _, base = eight
    base.config.kv_dtype = "fp8_e5m2"
    base.config.prefill_budget = 2048

    class Losing(Busy):
        def run(self, cfg, stage):
            r = super().run(cfg, stage)
            score = 2000 if cfg.kv_dtype != "auto" else 2400
            if (cfg.prefill_budget or 0) > 2048:
                score *= 1.27
            if cfg.dcp > 1 or cfg.attn_dp > 1:
                score *= .95
            r.metrics = _metrics({32: score})
            r.metrics.by_concurrency["32"].cache_pressure = {"preempted": 1}
            return r

    runner = Losing()
    out = measure(eight, runner)
    assert (out.config.prefill_budget or 0) > 2048
    assert out.config.kv_dtype == "auto"
    assert any(r.config == out.config and r.metrics.tok_s == 3048 for r in out.calibration_table)
    assert len(runner.calls) <= 6 and runner.calls[-1].dcp == 2


@pytest.mark.parametrize("field", ["dcp", "attn_dp"])
def test_tuned_ordinary_row_wins_noise_even_against_preferred_cheaper_split(eight, field):
    from rigtune.calibrate.objectives import pick
    from rigtune.layout import _layout_pick, choose_for_mix

    _, base = eight
    cfg = base.config.model_copy(update={"tp": 8})
    ordinary = TrialResult(config=cfg.model_copy(update={"prefill_budget": 8192}), stage="layout",
                           metrics=_metrics({32: 1030}))
    split = TrialResult(config=cfg.model_copy(update={field: 2}), stage="layout", metrics=_metrics({32: 1011}))
    for row, energy in ((ordinary, 1.01), (split, 1.00)):
        row.metrics.joules_per_token = row.metrics.by_concurrency["32"].joules_per_token = energy
    rows = [split, ordinary]
    assert pick(rows, "throughput", None)[0] is ordinary
    assert _layout_pick(rows, "throughput", None, prefer=split.config.key())[0] is ordinary
    base.config, base.layout, base.calibration_table = split.config, "tp", rows
    assert choose_for_mix(base, {32: 1}).served.result is ordinary

    ordinary.metrics = _metrics({4: 1100, 32: 1000})
    split.metrics = _metrics({4: 1000, 32: 1100})
    assert _layout_pick(rows, "throughput", None)[0] is ordinary
    assert choose_for_mix(base, {32: 1}).served.result is split


@pytest.mark.parametrize("mode", ["auto", "replicas", "all_failed"])
def test_only_explain_splits_on_a_tp_search(eight, mode):
    hw, base = eight
    if mode == "auto":
        hw.gpus = hw.gpus[:1]

    class Runner(Busy):
        def run_replicas(self, cfg, gpus, stage):
            return self.run(cfg, stage).model_copy(update={"replicas": len(gpus) // cfg.tp})

        def run(self, cfg, stage):
            r = super().run(cfg, stage)
            if mode == "all_failed":
                r.error = "could not start"
            return r

    runner = Runner()
    out = calibrate_layout(hw, "throughput", base, {"vllm": get_backend("vllm")},
                           "auto" if mode == "all_failed" else mode, tp_runner=runner, replica_runner=runner)
    for name in ("DCP", "attention DP"):
        if mode == "all_failed":
            assert any(name in n and "no successful" in n for n in out.notes)
        else:
            assert not any(name in n for n in out.notes)


def test_sglang_dcp_note_describes_the_entire_trial(eight):
    from tests.test_parallel import mla

    hw, base = eight
    base.prepared.arch = mla(routed_experts=64)
    hw.backends["sglang"] = hw.backends["vllm"].model_copy(update={"version": "0.5.23"})
    base.config.backend = base.backend = base.prepared.backend = "sglang"
    base.backend_version = "0.5.23"
    out = measure(eight, Busy())
    note = next(n for n in out.notes if "DCP tried" in n)
    assert "FlashInfer MLA" in note and "prefill graphs off" in note and "before graph capture" in note
    assert "triton" not in note.lower()


@pytest.mark.parametrize("field", ["dcp", "attn_dp"])
@pytest.mark.parametrize("portable", [False, True])
def test_reordered_vram_checked_for_split_replay(monkeypatch, prepared_vllm, field, portable):
    from rigtune import cache
    from rigtune.hardware import hardware_hash
    from rigtune.models import Config, GiB
    from tests.test_parallel import mla

    hw = _gpus(3)
    hw.backends["vllm"].version = "0.33.0"
    hw.gpus[2].vram_total_bytes = 24 * GiB
    hw.gpus[2].vram_free_bytes = 23 * GiB
    prepared_vllm.arch = mla()
    prepared_vllm.weights_bytes = {"bf16": 64 * GiB}
    cfg = Config(backend="vllm", quant="bf16", tp=2, batch=4, **{field: 2})
    p = Profile(rigtune_version="0.7", hardware_hash=hardware_hash(hw), hardware=hw, model_id=prepared_vllm.spec.hf_id,
                backend="vllm", backend_version="0.33.0", objective="throughput", config=cfg,
                launch_args=[], prepared=prepared_vllm)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0,2")
    assert not cache.invalid_reason(p, hw)
    assert not cache.portable_problems(p, hw)[0]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2,1")
    assert cache.portable_problems(p, hw)[0] if portable else cache.invalid_reason(p, hw)



def test_split_replay_checks_recorded_devices_and_engine(eight, monkeypatch):
    from rigtune.cache import parallel_error

    hw, base = eight
    # Calibration actually used indices 1..8. The descriptor stays in NVML order.
    hw.gpus = _gpus(9).gpus
    base.config.tp = 8
    base.prepared.weights_bytes["bf16"] = 90 * 2**30
    base.calibration_table = [Busy(pressure=False).run(base.config, "grid")]
    hw.gpus[0].vram_total_bytes = 24 * 2**30
    hw.gpus[0].vram_free_bytes = 23 * 2**30
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2,3,4,5,6,7,8,0")
    out = Profile.model_validate_json(measure(eight, Busy(pressure=False)).model_dump_json())
    assert out.config.attn_dp > 1 and not parallel_error(out, hw)
    out.config.backend = "sglang"
    assert "engine" in parallel_error(out, hw)
    out.config.backend = "vllm"
    out.config.quant = "fp8"
    assert "FP8" in parallel_error(out, hw)
    out.config.quant = "bf16"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7,8")
    assert "memory" in parallel_error(out, hw)


@pytest.mark.parametrize("pressure,fail", [(True, True), (True, False), (False, False)])
def test_losing_split_never_takes_the_second_layouts_budget_trial(job, pressure, fail):  # noqa: F811
    hw, base = job
    base.prepared.arch = moe()
    base.config.batch = 16
    calls = []

    class Four:
        def trial(self, c, stage, replicas):
            calls.append((replicas, c))
            split = c.dcp > 1 or c.attn_dp > 1
            if split or c.tp == 2:
                rates = {8: 400, 64: 1200}
            elif replicas > 1:
                rates = {8: 745, 64: 2812}
            elif c.prefill_budget:
                rates = {8: 1092, 64: 2543}
            else:
                rates = {8: 900, 64: 1700 if c.batch == 32 else 1850}
            m = _metrics(rates)
            if pressure:
                m.by_concurrency["64"].cache_pressure = {"preempted": 1}
            return TrialResult(config=c, stage=stage, replicas=replicas, metrics=m,
                               error="split failed" if split and fail else None)

        def run_replicas(self, cfg, gpus, stage):
            return self.trial(cfg, stage, len(gpus) // cfg.tp)

        def run(self, cfg, stage):
            return self.trial(cfg, stage, 1)

    runner = Four()
    out = calibrate_layout(hw, "throughput", base, {"vllm": get_backend("vllm")}, "auto",
                           tp_runner=runner, replica_runner=runner)
    # Five initial layouts, then the ordinary tuning in the order it has without any split: a split that is possible
    # must not change which layouts get which turns. Both get the budget step.
    assert [(n, bool(c.prefill_budget)) for n, c in calls[5:-1]] == [
        (4, False), (1, False), (4, True), (1, True)]
    assert len(calls) == 10 and out.calibration_trials == base.calibration_trials + 10
    assert [(c.dcp, c.attn_dp) for _, c in calls if c.dcp > 1 or c.attn_dp > 1] == [
        (2, 1) if pressure else (1, 2)]
    assert calls[-1][1].model_copy(update={"dcp": 1, "attn_dp": 1}) == calls[-2][1]
    assert out.config == calls[-2][1] and out.replicas == 1
    winner = next(r for r in out.calibration_table if r.config == out.config)
    assert {k: v.tok_s for k, v in winner.metrics.by_concurrency.items()} == {"8": 1092, "64": 2543}


@pytest.mark.parametrize("change", [{"quant": "fp8"}, {"ctx": 2048}])
def test_fallback_control_must_match_context_and_precision(eight, change):
    hw, base = eight
    for gpu in hw.gpus:  # both candidate precisions must be legal
        gpu.compute_capability = (9, 0)
    base.config.tp, base.config.kv_dtype = 8, "fp8_e5m2"
    base.prepared.weights_bytes.update(bf16=100 * 2**30, fp8=50 * 2**30)
    runner = Busy()
    sibling = base.config.model_copy(update={"kv_dtype": "auto", **change})
    base.calibration_table = [runner.run(c, "grid") for c in (base.config, sibling)]
    runner.calls.clear()
    cached = Profile.model_validate_json(base.model_dump_json())
    out = measure((hw, cached), runner)
    assert not runner.calls
    assert not any("using the best eligible TP control" in n for n in out.notes)


def test_group_width_is_checked_even_if_the_entire_width_is_legal(eight):
    from rigtune.layout import _split_fit, _tp_width_reason

    hw, base = eight
    model = base.prepared
    hw.gpus = _gpus(12).gpus
    model.arch = moe(num_attention_heads=48, num_kv_heads=2, full_kv_heads=3)
    cfg = base.config.model_copy(update={"tp": 12, "attn_dp": 3})
    assert _tp_width_reason(model, 12) is None
    assert "KV heads" in _split_fit(hw, model, get_backend("vllm"), cfg)


@pytest.mark.parametrize("goal", ["latency", "efficiency"])
def test_losing_split_still_sets_the_relative_throughput_floor(goal):
    from rigtune.calibrate.objectives import Constraints, strict_refusal
    from rigtune.layout import _pick_tuned
    from tests.test_layout_by_level import _trial

    slow = _trial(4, 1, {8: 60})
    fast = _trial(2, 2, {8: 100})
    split = _trial(4, 1, {8: 150})
    split.config.attn_dp = 2
    pool = [slow, fast, split]
    for cost, row in enumerate(pool, 1):
        level = row.metrics.by_concurrency["8"]
        level.tpot_ms, level.joules_per_token = 2 * cost, cost
    cons = Constraints(strict=True)
    # The throughput floor rises from 50 to 75 even though the split is too costly to win.
    assert _pick_tuned(pool[:2], goal, cons, {})[0] is slow
    chosen, _ = _pick_tuned(pool, goal, cons, {})
    assert chosen is fast
    assert strict_refusal(chosen, pool, goal, cons) is None


def test_a_losing_split_cannot_change_the_ordinary_winner_by_rescaling_levels():
    from rigtune.layout import _pick_tuned
    from tests.test_layout_by_level import _trial

    a = _trial(4, 1, {8: 1000, 64: 2250})
    b = _trial(2, 2, {8: 745, 64: 2800})
    split = _trial(4, 1, {8: 1250, 64: 1000})
    split.config.attn_dp = 2
    assert _pick_tuned([a, b], "throughput", None, {})[0] is a
    assert _pick_tuned([a, b, split], "throughput", None, {})[0] is a


@pytest.mark.parametrize("setting", [{"kv_dtype": "fp8_e5m2"}, {"kernels": "attn=TRITON_ATTN"}])
def test_replicas_can_lead_while_tp_tuning_opens_an_extra_trial(job, setting):  # noqa: F811
    hw, base = job
    base.prepared.arch = moe()
    base.config = base.config.model_copy(update={"batch": 16, **setting})

    class Contenders(Busy):
        def run_replicas(self, cfg, gpus, stage):
            t = self.run(cfg, stage)
            t.replicas = len(gpus) // cfg.tp
            t.metrics = _metrics({8: 500, 64: 3000 if cfg.tp == 1 else 1000})
            return t

        def run(self, cfg, stage):
            t = super().run(cfg, stage)
            t.metrics = _metrics({8: 900, 64: 1200})
            return t

    runner = Contenders(pressure=False)
    calibrate_layout(hw, "throughput", base, {"vllm": get_backend("vllm")}, "auto",
                     tp_runner=runner, replica_runner=runner)
    assert len(runner.calls) == 10
    split = runner.calls[-1]
    assert split.attn_dp == 2 and split.tp == 4
    assert split.kv_dtype == "auto" and not split.kernels
    assert split.model_copy(update={"attn_dp": 1}) in runner.calls[:-1]


@pytest.mark.parametrize("old", [False, True])
def test_replay_compares_visible_memory_in_the_hardware_hash_steps(eight, old):
    from rigtune.cache import invalid_reason, parallel_error
    from rigtune.hardware import hardware_hash
    from rigtune.models import GiB, MiB

    hw, base = eight
    for g in hw.gpus:
        g.vram_total_bytes = 80 * GiB + 123 * MiB
    base.hardware_hash = hardware_hash(hw)
    saved = Profile.model_validate_json(measure(eight, Busy()).model_dump_json())
    assert saved.config.dcp == 2
    if old:
        saved.split_vram_bytes = None
    hw.gpus[-1].vram_total_bytes -= MiB
    assert hardware_hash(hw) == saved.hardware_hash
    assert invalid_reason(saved, hw) is None
    assert portable_problems(saved, hw)[0] == []
    hw.gpus[-1].vram_total_bytes = 80 * GiB - MiB
    assert "memory" in parallel_error(saved, hw)
    hw.gpus[-1].vram_total_bytes = 96 * GiB
    assert parallel_error(saved, hw) is None


def test_saved_memory_is_in_visible_order_even_when_a_split_loses(eight, monkeypatch):
    from rigtune.models import GiB

    hw, _ = eight
    for i, g in enumerate(hw.gpus):
        g.vram_total_bytes = (80 + i) * GiB
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,4,3,2,1,0,7,6")
    saved = Profile.model_validate_json(measure(eight, Busy(pressure=False, speed=500)).model_dump_json())
    assert saved.config.attn_dp == 1
    assert any(t.config.attn_dp > 1 for t in saved.calibration_table)
    assert saved.split_vram_bytes == [n * GiB for n in (85, 84, 83, 82, 81, 80, 87, 86)]


def test_cached_deepseek_v2_lite_keeps_its_attention_dp_trial(eight):
    from rigtune.hfconfig import arch_from_config

    hw, base = eight
    base.prepared.arch = arch_from_config(dict(
        architectures=["DeepseekV2ForCausalLM"], model_type="deepseek_v2", num_hidden_layers=27,
        hidden_size=2048, num_attention_heads=16, num_key_value_heads=16, kv_lora_rank=512,
        qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128, n_routed_experts=64,
        moe_intermediate_size=1408, first_k_dense_replace=1, intermediate_size=10944,
    ), for_tp=True)
    base.prepared.weights_bytes = {"bf16": 32 * 2**30}
    cached = Profile.model_validate_json(base.model_dump_json())
    fresh = measure(eight, Busy(pressure=False))
    assert fresh.config.attn_dp == 8
    assert measure((hw, cached), Busy(pressure=False)).config == fresh.config
    assert cached.prepared.arch.tp_intermediate_sizes == (1408, 10944)
    assert cached.prepared.arch.routed_experts == 64
    assert cached.prepared.arch.routed_width == 1408
    assert cached.prepared.arch.routed_params == 26 * 64 * 3 * 1408 * 2048


def test_older_profiles_without_expert_facts_still_explain_the_skip(eight):
    from tests.test_parallel import mla

    hw, base = eight
    base.prepared.arch = mla()
    assert not {"routed_experts", "routed_width", "routed_params"} & base.prepared.arch.model_dump().keys()
    cached = Profile.model_validate_json(base.model_dump_json())
    result = measure((hw, cached), Busy(pressure=False))
    assert result.config.attn_dp == 1
    assert any("routed experts" in n and "profile" in n for n in result.notes)


@pytest.fixture
def moved_split(eight, monkeypatch):
    from tests.test_parallel import mla

    hw, base = eight
    hw.backends["sglang"] = hw.backends["vllm"].model_copy(update={"version": "0.5.23"})
    hw.gpus = _gpus(16).gpus
    for g in hw.gpus:
        g.vram_total_bytes = g.vram_free_bytes = (141 if g.index < 8 else 180) * 2**30
    base.config.backend = base.backend = base.prepared.backend = "sglang"
    base.prepared.arch = mla(routed_experts=64)
    base.backend_version = "0.5.23"
    base.config.tp, base.config.batch, base.config.dcp = 8, 64, 2
    base.config.gpu_memory_utilization = .90
    base.split_vram_bytes = [g.vram_total_bytes for g in hw.gpus]
    base.launch_args = get_backend("sglang").launch_spec(base.config, base.prepared, 0).args
    base.calibration_table = [Busy().run(base.config, "layout")]
    # Same inventory, different first eight GPUs. SGLang now defaults to a 16K chunk.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7")
    assert not portable_problems(base, hw)[0]
    return hw, base


@pytest.mark.parametrize("portable", [False, True])
def test_replay_rechecks_sglang_chunk_on_visible_cards(moved_split, monkeypatch, tmp_path, portable):
    from tests.test_traffic_mix import _Engine, _serve

    hw, saved = moved_split
    file = tmp_path / "profile.json"
    original = saved.model_dump_json()
    file.write_text(original, encoding="utf8")
    args = ("--profile", str(file)) if portable else ("--layout", "auto")
    seen = []
    monkeypatch.setattr(cli, "_print_profile", seen.append)
    code, out, _, _ = _serve(monkeypatch, saved, *args, model=saved.model_id, hw=hw)
    assert code == 0, out
    assert [cfg.gpu_memory_utilization for cfg in _Engine.configs] == [.85]
    active, = seen
    assert active.launch_args[active.launch_args.index("--mem-fraction-static") + 1] == "0.85"
    assert active.calibration_table[0].config.gpu_memory_utilization == .90
    assert any("replay" in n and "0.85" in n and "0.90" in n for n in active.notes)
    assert file.read_text(encoding="utf8") == original


@pytest.mark.parametrize("dcp,groups,saved,expected", [(2, 1, .90, .82), (1, 2, .88, .81), (2, 1, .73, .73)])
def test_agent_replay_uses_lower_of_saved_and_worst_live_rank(moved_split, monkeypatch, dcp, groups, saved, expected):
    from rigtune import agent_engine

    hw, profile = moved_split
    hw.gpus[15].vram_free_bytes = 145 * 2**30
    profile.config = profile.config.model_copy(update={"attn_dp": groups, "dcp": dcp, "gpu_memory_utilization": saved})
    profile.launch_args = get_backend("sglang").launch_spec(profile.config, profile.prepared, 0).args
    monkeypatch.setattr(agent_engine, "probe", lambda: hw)
    agent_engine._checked_model(profile, profile.model_id)
    assert profile.config.gpu_memory_utilization == expected
    assert profile.launch_args[profile.launch_args.index("--mem-fraction-static") + 1] == str(expected)


def test_replay_refuses_an_empty_pool_but_never_edits_a_user_command(moved_split):
    from rigtune.layout import apply_replay_fraction

    hw, profile = moved_split
    hw.gpus[15].vram_free_bytes = 1
    with pytest.raises(ValueError, match="static pool"):
        apply_replay_fraction(profile, hw)
    profile.config = profile.config.model_copy(update={"fixed_parallel": True, "dcp": 1,
                                                       "extra": {"dcp_size": "2", "mem_fraction_static": "0.90"}})
    original = profile.model_dump_json()
    apply_replay_fraction(profile, hw)
    assert original == profile.model_dump_json()
