"""Tests for Part H: adaptive long-prefill token threshold (vLLM scheduler)."""

from __future__ import annotations

import pytest

from rigtune.backends.vllm import VllmBackend
from rigtune.hub.entry import HubError, pack
from rigtune.models import (
    ArchInfo,
    CPUInfo,
    Config,
    GPUInfo,
    HardwareDescriptor,
    ModelSpec,
    PreparedModel,
    Profile,
    TrialMetrics,
    TrialResult,
)


def _model() -> PreparedModel:
    return PreparedModel(
        spec=ModelSpec(hf_id="Qwen/Qwen3-8B", revision="a" * 40),
        backend="vllm",
        arch=ArchInfo(
            architecture="Qwen3ForCausalLM",
            num_layers=36,
            num_kv_heads=8,
            head_dim=128,
            hidden_size=4096,
            num_attention_heads=32,
            max_position_embeddings=32768,
        ),
        weights_bytes={"bf16": 16 * 1024**3},
    )


def _pin_vllm_flags(monkeypatch, *, threshold: bool = True, adaptive: bool = True) -> None:
    import rigtune.backends.vllm as vl

    orig = vl.feature_answer

    def fake(name: str):
        if name == "long_prefill_threshold":
            return threshold, "(test)"
        if name == "long_prefill_threshold_adaptive":
            return adaptive, "(test)"
        return orig(name)

    monkeypatch.setattr(vl, "feature_answer", fake)
    monkeypatch.setattr(vl, "feature", lambda name: fake(name)[0])


def test_config_identity_and_serialization_for_long_prefill_threshold():
    base = Config(backend="vllm", quant="bf16", ctx=8192, batch=64, prefill_budget=8192, gpu_memory_utilization=0.9)
    # Unset fields must not alter legacy keys or dumped JSON.
    dumped = base.model_dump()
    assert "long_prefill_token_threshold" not in dumped
    assert "long_prefill_token_threshold_adaptive" not in dumped

    capped = base.model_copy(update={"long_prefill_token_threshold": 512, "long_prefill_token_threshold_adaptive": True})
    non_adaptive = base.model_copy(update={"long_prefill_token_threshold": 512})
    assert capped.key() != base.key()
    assert capped.key() != non_adaptive.key()
    assert "lpt512a" in capped.key()
    assert "lpt512" in non_adaptive.key() and "lpt512a" not in non_adaptive.key()
    dumped_capped = capped.model_dump()
    assert dumped_capped["long_prefill_token_threshold"] == 512
    assert dumped_capped["long_prefill_token_threshold_adaptive"] is True


def test_vllm_config_refusal_bounds_and_flags(monkeypatch):
    be = VllmBackend()
    pm = _model()
    base = Config(backend="vllm", quant="bf16", ctx=4096, batch=64, prefill_budget=2048, gpu_memory_utilization=0.9)

    _pin_vllm_flags(monkeypatch, threshold=True, adaptive=True)
    # Valid adaptive threshold passes.
    ok = base.model_copy(update={"long_prefill_token_threshold": 256, "long_prefill_token_threshold_adaptive": True})
    assert be.config_refusal(ok, pm) is None

    # Zero threshold is refused (vLLM disables cap at 0).
    zero = base.model_copy(update={"long_prefill_token_threshold": 0, "long_prefill_token_threshold_adaptive": True})
    assert be.config_refusal(zero, pm) is not None

    # Adaptive without threshold is refused (scheduler.py:89-90).
    adapt_only = base.model_copy(update={"long_prefill_token_threshold_adaptive": True})
    assert be.config_refusal(adapt_only, pm) is not None

    # Oversized threshold (> ctx / max_model_len) is refused (scheduler.py:355-360).
    too_big = base.model_copy(update={"long_prefill_token_threshold": 8192, "long_prefill_token_threshold_adaptive": True})
    assert be.config_refusal(too_big, pm) is not None

    # Chunked prefill explicitly disabled is refused.
    no_chunk = ok.model_copy(update={"extra": {"enable_chunked_prefill": False}})
    assert be.config_refusal(no_chunk, pm) is not None

    # Missing installed adaptive flag is refused.
    _pin_vllm_flags(monkeypatch, threshold=True, adaptive=False)
    assert be.config_refusal(ok, pm) is not None
    # Non-adaptive still works if base threshold flag is present.
    assert be.config_refusal(base.model_copy(update={"long_prefill_token_threshold": 256}), pm) is None

    # Missing base threshold flag is refused.
    _pin_vllm_flags(monkeypatch, threshold=False, adaptive=False)
    assert be.config_refusal(base.model_copy(update={"long_prefill_token_threshold": 256}), pm) is not None


def test_vllm_release_support_for_long_prefill_flags(tmp_path):
    """vLLM 0.11 and 0.29 expose --long-prefill-token-threshold only; 0.33 adds --long-prefill-token-threshold-adaptive."""
    from unittest import mock

    import rigtune.backends.vllm as vl
    from tests.engine_trees import installed

    be = VllmBackend()
    pm = _model()
    base = Config(backend="vllm", quant="bf16", ctx=4096, batch=64, prefill_budget=2048, gpu_memory_utilization=0.9)
    plain = base.model_copy(update={"long_prefill_token_threshold": 256})
    adaptive = base.model_copy(update={"long_prefill_token_threshold": 256, "long_prefill_token_threshold_adaptive": True})

    # vLLM 0.29.0 (same flags as 0.11.0): plain threshold works, adaptive is refused.
    with installed("vllm", "0.29.0", tmp_path / "v029"), mock.patch.object(vl, "_engine_facts", lambda: None):
        assert vl.feature("long_prefill_threshold") is True
        assert vl.feature("long_prefill_threshold_adaptive") is False
        assert be.config_refusal(plain, pm) is None
        assert be.config_refusal(adaptive, pm) is not None

    # vLLM 0.33.0: both plain and adaptive work.
    with installed("vllm", "0.33.0", tmp_path / "v033"), mock.patch.object(vl, "_engine_facts", lambda: None):
        assert vl.feature("long_prefill_threshold") is True
        assert vl.feature("long_prefill_threshold_adaptive") is True
        assert be.config_refusal(plain, pm) is None
        assert be.config_refusal(adaptive, pm) is None


def test_vllm_launch_spec_emits_adaptive_flags_and_preserves_manual_extra(monkeypatch):
    be = VllmBackend()
    pm = _model()
    _pin_vllm_flags(monkeypatch, threshold=True, adaptive=True)
    cfg = Config(
        backend="vllm",
        quant="bf16",
        ctx=8192,
        batch=64,
        prefill_budget=4096,
        gpu_memory_utilization=0.9,
        long_prefill_token_threshold=512,
        long_prefill_token_threshold_adaptive=True,
    )
    spec = be.launch_spec(cfg, pm, port=8000)
    idx = spec.args.index("--long-prefill-token-threshold")
    assert spec.args[idx + 1] == "512"
    assert "--long-prefill-token-threshold-adaptive" in spec.args
    # Total step budget stays intact.
    bidx = spec.args.index("--max-num-batched-tokens")
    assert spec.args[bidx + 1] == "4096"

    # Manual extra flag is not duplicated.
    manual = Config(
        backend="vllm",
        quant="bf16",
        ctx=8192,
        batch=64,
        prefill_budget=4096,
        gpu_memory_utilization=0.9,
        extra={"long_prefill_token_threshold": 1024},
    )
    spec_manual = be.launch_spec(manual, pm, port=8000)
    assert spec_manual.args.count("--long-prefill-token-threshold") == 1
    assert spec_manual.args[spec_manual.args.index("--long-prefill-token-threshold") + 1] == "1024"


def test_hub_export_refuses_long_prefill_threshold_in_schema_1():
    pm = _model()
    base_cfg = Config(
        backend="vllm",
        quant="bf16",
        ctx=8192,
        batch=64,
        prefill_budget=4096,
        gpu_memory_utilization=0.9,
    )
    cfg = base_cfg.model_copy(update={"long_prefill_token_threshold": 512, "long_prefill_token_threshold_adaptive": True})
    hw = HardwareDescriptor(
        os="Linux",
        python="3.12",
        cpu=CPUInfo(physical_cores=16, logical_cores=32, ram_total_bytes=128 * 1024**3),
        gpus=[GPUInfo(index=0, vendor="nvidia", name="NVIDIA A100-SXM4-80GB", vram_total_bytes=80 * 1024**3, compute_capability=(8, 0))],
    )
    metrics = TrialMetrics(
        concurrency=8, tok_s=900.0, ttft_ms=120.0, ttft_p95_ms=250.0, requests=32, output_tokens=2048, duration_s=2.3
    )
    base_profile = Profile(
        rigtune_version="0.7.0",
        hardware_hash="0" * 16,
        model_id=pm.spec.hf_id,
        model_revision=pm.spec.revision,
        hardware=hw,
        backend="vllm",
        backend_version="0.33.0",
        config=base_cfg,
        launch_args=[],
        prepared=pm,
        calibration_table=[TrialResult(config=base_cfg, stage="prefill", ok=True, metrics=metrics)],
        objective="balanced",
    )
    assert pack(base_profile) is not None

    profile = base_profile.model_copy(
        update={
            "config": cfg,
            "calibration_table": [TrialResult(config=cfg, stage="prefill", ok=True, metrics=metrics)],
        }
    )
    with pytest.raises(HubError, match="long_prefill_token_threshold"):
        pack(profile)

    non_adaptive_cfg = base_cfg.model_copy(update={"long_prefill_token_threshold": 512})
    non_adaptive_profile = base_profile.model_copy(
        update={
            "config": non_adaptive_cfg,
            "calibration_table": [TrialResult(config=non_adaptive_cfg, stage="prefill", ok=True, metrics=metrics)],
        }
    )
    with pytest.raises(HubError, match="long_prefill_token_threshold"):
        pack(non_adaptive_profile)


# --------------------------------------------------------------------------- H2: proposer, eligibility, and report


def _mixed_observations(
    *,
    short_ttft_p50: float = 110.0,
    short_ttft_tail: float = 480.0,
    long_ttft: float = 650.0,
    cached_tokens: int = 0,
    queue_delay: bool = True,
) -> list:
    from rigtune.calibrate.prefill_limit import PrefillObservation

    obs = []
    # 6 short uncached prompts (180..240 tokens, median 210 -> ceil to 16 = 224)
    short_lens = [180, 195, 205, 215, 230, 240]
    short_ttfts = [short_ttft_p50 * 0.9, short_ttft_p50, short_ttft_p50 * 1.05, short_ttft_p50 * 1.2, short_ttft_tail * 0.85, short_ttft_tail]
    for plen, ttft in zip(short_lens, short_ttfts):
        obs.append(
            PrefillObservation(
                prompt_tokens=plen + cached_tokens,
                cached_tokens=cached_tokens,
                ttft_ms=ttft,
                output_tokens=64,
                queue_delay_ms=ttft * 0.4 if queue_delay else None,
            )
        )
    # 6 long uncached prompts (2400..3600 tokens)
    long_lens = [2400, 2600, 2900, 3100, 3400, 3600]
    for i, plen in enumerate(long_lens):
        obs.append(
            PrefillObservation(
                prompt_tokens=plen + cached_tokens,
                cached_tokens=cached_tokens,
                ttft_ms=long_ttft + i * 25.0,
                output_tokens=64,
                queue_delay_ms=80.0 + i * 10.0 if queue_delay else None,
            )
        )
    return obs


def test_propose_long_prefill_trial_mixed_trace_and_fixed_budget():
    from rigtune.calibrate.search import propose_long_prefill_trial

    base = Config(backend="vllm", quant="bf16", ctx=8192, batch=64, prefill_budget=4096, gpu_memory_utilization=0.9)
    obs = _mixed_observations(cached_tokens=1000)

    proposal = propose_long_prefill_trial(
        base,
        concurrency=8,
        observations=obs,
        objective="balanced",
        ttft_limit_ms=300.0,
        block_size=16,
        duration_s=10.0,
        flags_supported=True,
    )
    assert proposal.candidate is not None
    # Median of [180, 195, 205, 215, 230, 240] is 210 -> ceil(210 / 16) * 16 = 224.
    assert proposal.threshold == 224
    assert proposal.candidate.long_prefill_token_threshold == 224
    assert proposal.candidate.long_prefill_token_threshold_adaptive is True
    # Total step token budget must stay fixed.
    assert proposal.candidate.prefill_budget == base.prefill_budget == 4096
    assert proposal.baseline_report is not None
    assert proposal.baseline_report.short.count == 6
    assert proposal.baseline_report.long.count == 6
    assert proposal.baseline_report.short.ttft_p95_ms is not None
    assert proposal.baseline_report.long.ttft_p95_ms is not None
    assert proposal.baseline_report.queue_delay_p95_ms is not None
    assert proposal.baseline_report.req_s == pytest.approx(1.2)


def test_propose_long_prefill_trial_skips_ineligible_workloads():
    from rigtune.calibrate.prefill_limit import PrefillObservation
    from rigtune.calibrate.search import propose_long_prefill_trial

    base = Config(backend="vllm", quant="bf16", ctx=8192, batch=64, prefill_budget=4096, gpu_memory_utilization=0.9)
    mixed = _mixed_observations()

    # 1. Lone request (concurrency == 1): vLLM bypasses the cap (scheduler.py:757-769).
    p_lone = propose_long_prefill_trial(
        base, concurrency=1, observations=mixed, objective="balanced", ttft_limit_ms=300.0, flags_supported=True
    )
    assert p_lone.candidate is None
    assert "concurrent" in p_lone.reason.lower()

    # 2. Uniform prompt lengths.
    uniform = [
        PrefillObservation(prompt_tokens=1000 + i * 5, ttft_ms=150.0 + i * 40.0, output_tokens=64)
        for i in range(12)
    ]
    p_uniform = propose_long_prefill_trial(
        base, concurrency=8, observations=uniform, objective="balanced", ttft_limit_ms=300.0, flags_supported=True
    )
    assert p_uniform.candidate is None

    # 3. Ambiguous / trimodal prompt lengths.
    ambiguous = [
        PrefillObservation(prompt_tokens=t, ttft_ms=120.0 + i * 50.0, output_tokens=64)
        for i, t in enumerate([200, 210, 220, 950, 980, 1000, 3800, 3900, 4000])
    ]
    p_ambig = propose_long_prefill_trial(
        base, concurrency=8, observations=ambiguous, objective="balanced", ttft_limit_ms=300.0, flags_supported=True
    )
    assert p_ambig.candidate is None

    # 4. No explicit first-token limit: throughput, balanced (CLI default), and latency without ttft_limit_ms all skip.
    for obj in ("throughput", "balanced", "latency"):
        p_no_limit = propose_long_prefill_trial(
            base, concurrency=8, observations=mixed, objective=obj, ttft_limit_ms=None, flags_supported=True
        )
        assert p_no_limit.candidate is None, f"expected skip for objective={obj!r} without explicit TTFT limit"

    # Explicit custom goal naming a ttft_* metric passes even when ttft_limit_ms is None.
    p_goal_ttft = propose_long_prefill_trial(
        base,
        concurrency=8,
        observations=mixed,
        objective="custom",
        ttft_limit_ms=None,
        goal_metrics=("ttft_p95_ms",),
        flags_supported=True,
    )
    assert p_goal_ttft.candidate is not None

    # 5. User lock in Config.extra.
    locked = base.model_copy(update={"extra": {"long_prefill_token_threshold": 512}})
    p_locked = propose_long_prefill_trial(
        locked, concurrency=8, observations=mixed, objective="balanced", ttft_limit_ms=300.0, flags_supported=True
    )
    assert p_locked.candidate is None

    # 6. No short-request TTFT delay (flat fast short requests well under limit).
    fast_short = _mixed_observations(short_ttft_p50=35.0, short_ttft_tail=42.0)
    p_fast = propose_long_prefill_trial(
        base, concurrency=8, observations=fast_short, objective="balanced", ttft_limit_ms=300.0, flags_supported=True
    )
    assert p_fast.candidate is None

    # 7. Threshold >= effective budget (no meaningful split below budget).
    tiny_budget = base.model_copy(update={"prefill_budget": 192})
    p_budget = propose_long_prefill_trial(
        tiny_budget, concurrency=8, observations=mixed, objective="balanced", ttft_limit_ms=300.0, flags_supported=True
    )
    assert p_budget.candidate is None

    # 8. Encoder-decoder or unsupported flags or non-vllm backend.
    assert propose_long_prefill_trial(
        base, concurrency=8, observations=mixed, objective="balanced", ttft_limit_ms=300.0, flags_supported=False
    ).candidate is None
    assert propose_long_prefill_trial(
        base, concurrency=8, observations=mixed, objective="balanced", ttft_limit_ms=300.0,
        flags_supported=True, is_encoder_decoder=True,
    ).candidate is None
    sgl = base.model_copy(update={"backend": "sglang"})
    assert propose_long_prefill_trial(
        sgl, concurrency=8, observations=mixed, objective="balanced", ttft_limit_ms=300.0, flags_supported=True
    ).candidate is None


def test_compare_prefill_trial_accepts_win_and_rejects_starvation_limit_and_tie():
    from rigtune.calibrate.prefill_limit import (
        PrefillObservation,
        compare_prefill_trial,
        summarize_prefill_groups,
    )

    base_obs = _mixed_observations(short_ttft_p50=120.0, short_ttft_tail=520.0, long_ttft=680.0)
    base_rep = summarize_prefill_groups(base_obs, split_tokens=1000, duration_s=10.0)

    # Clear win: short p95 drops from ~500ms to ~180ms, long p95 stays ~700ms, same completed work & 0 errors.
    win_obs = _mixed_observations(short_ttft_p50=95.0, short_ttft_tail=185.0, long_ttft=710.0)
    win_rep = summarize_prefill_groups(win_obs, split_tokens=1000, duration_s=10.0)
    res_win = compare_prefill_trial(base_rep, win_rep, ttft_limit_ms=300.0)
    assert res_win.keep_candidate is True
    assert res_win.verdict == "accept"
    assert res_win.short_ttft_p95_ratio is not None and res_win.short_ttft_p95_ratio < 0.5

    # Tie (within noise: <10% short improvement): rejected.
    tie_obs = _mixed_observations(short_ttft_p50=118.0, short_ttft_tail=495.0, long_ttft=680.0)
    tie_rep = summarize_prefill_groups(tie_obs, split_tokens=1000, duration_s=10.0)
    res_tie = compare_prefill_trial(base_rep, tie_rep, ttft_limit_ms=600.0)
    assert res_tie.keep_candidate is False
    assert res_tie.verdict == "reject_tie"

    # Missed user TTFT limit: short p95 improved from 520ms to 360ms, but still misses 300ms ceiling.
    miss_obs = _mixed_observations(short_ttft_p50=100.0, short_ttft_tail=360.0, long_ttft=700.0)
    miss_rep = summarize_prefill_groups(miss_obs, split_tokens=1000, duration_s=10.0)
    res_miss = compare_prefill_trial(base_rep, miss_rep, ttft_limit_ms=300.0)
    assert res_miss.keep_candidate is False
    assert res_miss.verdict == "reject_limit"

    # Starvation: short p95 wins, but long p95 doubles (1500ms vs ~800ms).
    starve_obs = _mixed_observations(short_ttft_p50=90.0, short_ttft_tail=180.0, long_ttft=1500.0)
    starve_rep = summarize_prefill_groups(starve_obs, split_tokens=1000, duration_s=10.0)
    res_starve = compare_prefill_trial(base_rep, starve_rep, ttft_limit_ms=300.0)
    assert res_starve.keep_candidate is False
    assert res_starve.verdict == "reject_starvation"

    # Error regression: candidate introduces a failed request.
    err_obs = list(win_obs)
    err_obs[-1] = PrefillObservation(prompt_tokens=3600, ttft_ms=None, output_tokens=0, ok=False, error="timeout")
    err_rep = summarize_prefill_groups(err_obs, split_tokens=1000, duration_s=10.0)
    res_err = compare_prefill_trial(base_rep, err_rep, ttft_limit_ms=300.0)
    assert res_err.keep_candidate is False
    assert res_err.verdict == "reject_errors"
    assert err_rep.errors == 1


def test_propose_uses_vllm_default_batched_tokens_instead_of_ctx(hw_a100):
    """Finding 4: when prefill_budget is unset, effective budget comes from vllm_default_batched_tokens(hw), not ctx."""
    from rigtune.calibrate.prefill_limit import PrefillObservation
    from rigtune.calibrate.search import propose_long_prefill_trial

    base = Config(backend="vllm", quant="bf16", ctx=32768, batch=64, prefill_budget=None, gpu_memory_utilization=0.9)
    # Short median ~2200 -> threshold 2208: >= A100 default 2048 (must skip!), < H100 default 8192 (must propose!).
    obs = [
        *[
            PrefillObservation(prompt_tokens=2180 + i * 8, ttft_ms=120.0 if i < 4 else 520.0, output_tokens=64)
            for i in range(6)
        ],
        *[
            PrefillObservation(prompt_tokens=9600 + i * 200, ttft_ms=900.0 + i * 30.0, output_tokens=64)
            for i in range(6)
        ],
    ]

    p_a100 = propose_long_prefill_trial(
        base, concurrency=8, observations=obs, objective="balanced", ttft_limit_ms=300.0, hw=hw_a100, flags_supported=True
    )
    assert p_a100.candidate is None
    assert p_a100.effective_budget == 2048

    # Without hw either, never fall back to ctx (32768); default conservatively to 2048.
    p_no_hw = propose_long_prefill_trial(
        base, concurrency=8, observations=obs, objective="balanced", ttft_limit_ms=300.0, flags_supported=True
    )
    assert p_no_hw.candidate is None
    assert p_no_hw.effective_budget == 2048

    # On an H100 80 GiB (default batched tokens = 8192), threshold 2208 < 8192 is eligible.
    hw_h100 = hw_a100.model_copy(
        update={
            "gpus": [
                hw_a100.gpus[0].model_copy(
                    update={"name": "NVIDIA H100 80GB HBM3", "compute_capability": (9, 0)}
                )
            ]
        }
    )
    p_h100 = propose_long_prefill_trial(
        base, concurrency=8, observations=obs, objective="balanced", ttft_limit_ms=300.0, hw=hw_h100, flags_supported=True
    )
    assert p_h100.candidate is not None
    assert p_h100.effective_budget == 8192
    assert p_h100.threshold == 2208


def test_prefill_limit_zero_baseline_ttft_and_fully_cached_requests():
    """Nits 5 & 6: zero baseline short p95 does not raise, and fully cached (0 uncached) requests leave short p95 intact."""
    from rigtune.calibrate.prefill_limit import (
        PrefillObservation,
        compare_prefill_trial,
        summarize_prefill_groups,
    )

    # Nit 6: adding fully cached requests (prompt_tokens == cached_tokens -> 0 uncached) must not pull short p95 down.
    base_obs = _mixed_observations(short_ttft_p50=120.0, short_ttft_tail=500.0, long_ttft=700.0)
    rep_plain = summarize_prefill_groups(base_obs, split_tokens=1000, duration_s=10.0)
    with_cached = list(base_obs) + [
        PrefillObservation(prompt_tokens=2048, cached_tokens=2048, ttft_ms=5.0, output_tokens=64)
        for _ in range(10)
    ]
    rep_cached = summarize_prefill_groups(with_cached, split_tokens=1000, duration_s=10.0)
    assert rep_cached.short.count == rep_plain.short.count == 6
    assert rep_cached.short.ttft_p95_ms == pytest.approx(rep_plain.short.ttft_p95_ms)
    # Total completed work still counts all requests.
    assert rep_cached.completed_requests == rep_plain.completed_requests + 10

    # Nit 5: baseline short p95 == 0.0 must return a clean rejection even without ttft_limit_ms, never AssertionError.
    zero_obs = _mixed_observations(short_ttft_p50=0.0, short_ttft_tail=0.0, long_ttft=700.0)
    zero_rep = summarize_prefill_groups(zero_obs, split_tokens=1000, duration_s=10.0)
    cmp_zero = compare_prefill_trial(zero_rep, rep_plain, ttft_limit_ms=None)
    assert cmp_zero.keep_candidate is False
    assert cmp_zero.verdict == "reject_errors"


def test_fixed_parallel_vllm_and_sglang_refuse_long_prefill_threshold(monkeypatch):
    """Nit 7: fixed_parallel vLLM configs and SGLang must refuse long_prefill_token_threshold rather than drop it."""
    from rigtune.backends import get_backend

    pm = _model()
    vllm_be = VllmBackend()
    _pin_vllm_flags(monkeypatch, threshold=True, adaptive=True)

    fixed_cfg = Config(
        backend="vllm",
        quant="bf16",
        ctx=4096,
        batch=64,
        fixed_parallel=True,
        extra={"tensor_parallel_size": "2"},
        long_prefill_token_threshold=256,
        long_prefill_token_threshold_adaptive=True,
    )
    assert vllm_be.config_refusal(fixed_cfg, pm) is not None

    sgl_be = get_backend("sglang")
    sgl_pm = pm.model_copy(update={"backend": "sglang"})
    sgl_cfg = Config(
        backend="sglang",
        quant="bf16",
        ctx=4096,
        batch=64,
        long_prefill_token_threshold=256,
    )
    assert sgl_be.config_refusal(sgl_cfg, sgl_pm) is not None
    assert sgl_be.config_refusal(sgl_cfg.model_copy(update={"long_prefill_token_threshold": None, "long_prefill_token_threshold_adaptive": True}), sgl_pm) is not None
