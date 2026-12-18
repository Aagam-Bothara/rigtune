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
