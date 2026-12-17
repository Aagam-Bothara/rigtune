"""Tests for rigtune.hub.fit: hardware/engine compatibility scoring and third-party draft refusal."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import pytest

from rigtune.hub import Fit, fit, parse
from rigtune.models import BackendAvailability, CPUInfo, GPUInfo, HardwareDescriptor

SHA_MODEL = "a" * 40
SHA_DRAFT = "b" * 40


def _hw(
    *,
    gpu_count: int = 1,
    vendor: str = "nvidia",
    name: str = "NVIDIA A100-SXM4-80GB",
    cc: Optional[tuple[int, int]] = (8, 0),
    vram_gib: int = 80,
    backend: str = "vllm",
    version: Optional[str] = "0.33.0",
    available: bool = True,
    libs: Optional[Dict[str, str]] = None,
    ram_gib: int = 256,
    avx512: bool = False,
) -> HardwareDescriptor:
    gpus = [
        GPUInfo(
            vendor=vendor,
            name=name,
            index=i,
            compute_capability=cc,
            vram_total_bytes=vram_gib * 1024**3,
            vram_free_bytes=max(0, vram_gib - 2) * 1024**3,
        )
        for i in range(gpu_count)
    ]
    backends = {}
    if available:
        backends[backend] = BackendAvailability(
            name=backend,
            available=True,
            version=version,
            libs=dict(
                libs
                if libs is not None
                else {"torch": "2.9.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"}
            ),
        )
    return HardwareDescriptor(
        os="Linux",
        python="3.12.4",
        gpus=gpus,
        cpu=CPUInfo(
            model_name="AMD EPYC 9654",
            physical_cores=32,
            logical_cores=64,
            avx2=True,
            avx512=avx512,
            ram_total_bytes=ram_gib * 1024**3,
            ram_free_bytes=max(0, ram_gib - 16) * 1024**3,
            arch="x86_64",
        ),
        backends=backends,
    )


def _entry(**overrides: Any):
    base: Dict[str, Any] = {
        "schema": 1,
        "rigtune_version": "0.7.0",
        "created_at": "2026-12-15T00:00:00Z",
        "title": "a100-80gb-vllm",
        "model": {"id": "Qwen/Qwen3-8B", "revision": SHA_MODEL},
        "hardware": {
            "gpu_vendor": "nvidia",
            "gpu_name": "NVIDIA A100-SXM4-80GB",
            "compute_capability": [8, 0],
            "vram_gib": 80,
            "gpu_count": 1,
            "unified_memory": False,
            "interconnect": "unknown",
        },
        "engine": {
            "name": "vllm",
            "version": "0.33.0",
            "libs": {"torch": "2.9.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"},
        },
        "settings": {
            "quant": "bf16",
            "ctx": 32768,
            "batch": 64,
            "gpu_memory_utilization": 0.90,
            "prefill_budget": 16384,
            "kv_dtype": "auto",
            "prefix_cache": True,
            "spec_decode": None,
            "spec_head_quant": None,
            "spec_revision": None,
            "kernels": None,
            "kv_tier": None,
            "text_only": False,
            "n_gpu_layers": None,
            "n_batch": None,
            "tp": 1,
            "replicas": 1,
            "dcp": 1,
            "attn_dp": 1,
        },
        "workload": {
            "name": "default",
            "objective": "balanced",
            "prompt_tokens_p50": 512,
            "prompt_tokens_p90": 2048,
            "decode_tokens": 256,
            "concurrencies": [1, 8],
            "in_flight": 8,
            "overload": None,
            "ttft_ceiling_ms": None,
            "tpot_ceiling_ms": None,
        },
        "metrics": {
            "served_concurrency": 8,
            "tok_s": 1136.0,
            "requests": 300,
            "failed": 0,
            "duration_s": 68.4,
        },
        "accuracy": None,
    }
    for section, patch in overrides.items():
        if isinstance(patch, dict) and isinstance(base.get(section), dict):
            base[section].update(patch)
        else:
            base[section] = patch
    return parse(json.dumps(base).encode("utf-8"))


# --------------------------------------------------------------------------- same fit


def test_fit_same_on_matching_hardware_engine_and_libs():
    res = fit(_entry(), _hw(), {})
    assert isinstance(res, Fit)
    assert res.level == "same"
    assert res.reasons == []


def test_fit_patch_level_torch_drift_stays_same_with_note():
    hw = _hw(libs={"torch": "2.9.1+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"})
    res = fit(_entry(), hw, {})
    assert res.level == "same"
    assert any("torch" in r for r in res.reasons)


# --------------------------------------------------------------------------- close fit


def test_fit_close_on_engine_version_and_versions_override():
    # hw says 0.33.0, but versions override says 0.34.0 -> close.
    res = fit(_entry(), _hw(version="0.33.0"), {"vllm": "0.34.0"})
    assert res.level == "close"
    assert any("0.33.0" in r and "0.34.0" in r for r in res.reasons)

    # hw says 0.34.0, but versions override says 0.33.0 -> same.
    res2 = fit(_entry(), _hw(version="0.34.0"), {"vllm": "0.33.0"})
    assert res2.level == "same"


def test_fit_close_on_minor_lib_or_flashinfer_or_cuda_tag_change():
    # torch minor version change -> close
    res_minor = fit(_entry(), _hw(libs={"torch": "2.10.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"}), {})
    assert res_minor.level == "close"
    assert any("torch" in r for r in res_minor.reasons)

    # torch local CUDA tag change -> close
    res_cu = fit(_entry(), _hw(libs={"torch": "2.9.0+cu126", "transformers": "5.12.0", "flashinfer": "0.2.5"}), {})
    assert res_cu.level == "close"
    assert any("torch" in r for r in res_cu.reasons)

    # flashinfer exact match required -> even patch change is close
    res_fi = fit(_entry(), _hw(libs={"torch": "2.9.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.6"}), {})
    assert res_fi.level == "close"
    assert any("flashinfer" in r for r in res_fi.reasons)


def test_fit_close_on_same_major_cc_more_vram_fewer_replicas_and_interconnect():
    # H100 80GB entry on H200 141GB (both cc 9.0) -> close
    h100 = _entry(hardware={"gpu_name": "NVIDIA H100 80GB HBM3", "compute_capability": [9, 0], "vram_gib": 80})
    h200 = _hw(name="NVIDIA H200", cc=(9, 0), vram_gib=141)
    res_h200 = fit(h100, h200, {})
    assert res_h200.level == "close"
    assert any("H100" in r or "H200" in r or "GPU" in r for r in res_h200.reasons)

    # Entry has tp=1, replicas=4 on 4 GPUs; local has 2 GPUs -> close; `rigtune pull` runs a pick as it was
    # published or not at all, so the reason promises no fewer replicas
    rep4 = _entry(hardware={"gpu_count": 4}, settings={"tp": 1, "replicas": 4})
    res_rep = fit(rep4, _hw(gpu_count=2), {})
    assert res_rep.level == "close"
    assert ("entry used 4 GPUs (tp=1, replicas=4); this machine has 2 GPU(s), too few to run it as published"
            in res_rep.reasons)

    # tp=2 on nvlink vs local pcie -> close
    tp2_nvlink = _entry(hardware={"gpu_count": 2, "interconnect": "nvlink"}, settings={"tp": 2})
    res_pcie = fit(tp2_nvlink, _hw(gpu_count=2, name="NVIDIA A100-PCIE-80GB"), {})
    assert res_pcie.level == "close"
    assert any("nvlink" in r.lower() or "pcie" in r.lower() for r in res_pcie.reasons)


def test_fit_kv_tier_checks_host_ram():
    tiered = _entry(settings={"kv_tier": "host:64"})
    # Plenty of RAM (256 GiB) -> close (host-sized tier needs local re-check)
    res_ok = fit(tiered, _hw(ram_gib=256), {})
    assert res_ok.level == "close"
    assert any("kv_tier" in r or "host" in r.lower() for r in res_ok.reasons)

    # Too little RAM (32 GiB for host:64) -> no
    res_small = fit(tiered, _hw(ram_gib=32), {})
    assert res_small.level == "no"
    assert any("ram" in r.lower() or "host" in r.lower() for r in res_small.reasons)


# --------------------------------------------------------------------------- no fit (refusals)


def test_fit_no_on_missing_engine_insufficient_tp_vendor_cc_and_vram():
    # Engine not installed
    res_eng = fit(_entry(), _hw(available=False), {})
    assert res_eng.level == "no"
    assert any("vllm" in r.lower() for r in res_eng.reasons)

    # Fewer GPUs than tp
    res_tp = fit(_entry(hardware={"gpu_count": 4}, settings={"tp": 4}), _hw(gpu_count=2), {})
    assert res_tp.level == "no"
    assert any("tp" in r.lower() or "4" in r for r in res_tp.reasons)

    # Vendor mismatch
    res_vendor = fit(_entry(), _hw(vendor="amd", name="AMD Instinct MI300X", cc=None, vram_gib=192), {})
    assert res_vendor.level == "no"

    # Different major compute capability (Hopper entry on Ampere)
    h100 = _entry(hardware={"gpu_name": "NVIDIA H100 80GB HBM3", "compute_capability": [9, 0], "vram_gib": 80})
    res_cc = fit(h100, _hw(cc=(8, 0), vram_gib=80), {})
    assert res_cc.level == "no"
    assert any("compute capability" in r.lower() or "9.0" in r for r in res_cc.reasons)

    # Smaller VRAM defers exact fit judgement to the memory planner ("close", not guessed "no").
    res_vram = fit(_entry(), _hw(name="NVIDIA A100-PCIE-40GB", cc=(8, 0), vram_gib=40), {})
    assert res_vram.level == "close"
    assert any("vram" in r.lower() or "40" in r for r in res_vram.reasons)


def test_fit_no_uses_backend_capability_and_known_failure_checks():
    # sglang fp8 requires cc >= 8.9 (SglangBackend.precisions)
    sg_fp8 = _entry(
        hardware={"gpu_name": "NVIDIA L40S", "compute_capability": [8, 9], "vram_gib": 48},
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"quant": "fp8"},
    )
    ampere = _hw(name="NVIDIA A100-SXM4-80GB", cc=(8, 0), vram_gib=80, backend="sglang", version="0.5.23", libs={})
    res_sg = fit(sg_fp8, ampere, {})
    assert res_sg.level == "no"
    assert any("fp8" in r.lower() for r in res_sg.reasons)

    # vLLM 0.33 fp8 is broken on Ampere (FP8_ON_AMPERE_BROKEN_FROM)
    vllm_fp8 = _entry(
        hardware={"gpu_name": "NVIDIA L40S", "compute_capability": [8, 9], "vram_gib": 48},
        settings={"quant": "fp8"},
    )
    res_vllm_fp8 = fit(vllm_fp8, _hw(cc=(8, 0), vram_gib=80, version="0.33.0"), {})
    assert res_vllm_fp8.level == "no"
    assert any("fp8" in r.lower() for r in res_vllm_fp8.reasons)

    # vLLM fp8 KV cache (e4m3) refused on Ampere (only fp8_e5m2 via FlashInfer allowed there)
    vllm_fp8_kv = _entry(
        hardware={"gpu_name": "NVIDIA L40S", "compute_capability": [8, 9], "vram_gib": 48},
        settings={"kv_dtype": "fp8"},
    )
    res_kv = fit(vllm_fp8_kv, _hw(cc=(8, 0), vram_gib=80), {})
    assert res_kv.level == "no"
    assert any("kv" in r.lower() or "fp8" in r.lower() for r in res_kv.reasons)

    # vLLM known_failure: MTP + fp8_e5m2 KV cache
    mtp_fp8 = _entry(settings={"spec_decode": "mtp:1", "kv_dtype": "fp8_e5m2"})
    res_kf = fit(mtp_fp8, _hw(cc=(8, 0), vram_gib=80), {})
    assert res_kf.level == "no"
    assert any("mtp" in r.lower() or "flashinfer" in r.lower() for r in res_kf.reasons)


def test_fit_no_on_unsupported_dcp_and_cpu_avx512():
    res_dcp = fit(_entry(settings={"dcp": 2}), _hw(), {})
    assert res_dcp.level == "no"
    assert any("dcp" in r.lower() for r in res_dcp.reasons)

    cpu_entry = _entry(
        hardware={"gpu_vendor": "cpu", "gpu_name": "CPU", "compute_capability": None, "vram_gib": 0, "gpu_count": 0},
        engine={"name": "vllm-cpu", "version": "0.33.0", "libs": {}},
    )
    res_no_avx = fit(cpu_entry, _hw(gpu_count=0, backend="vllm-cpu", version="0.33.0", libs={}, avx512=False), {})
    assert res_no_avx.level == "no"
    res_avx = fit(cpu_entry, _hw(gpu_count=0, backend="vllm-cpu", version="0.33.0", libs={}, avx512=True), {})
    assert res_avx.level == "same"


# --------------------------------------------------------------------------- third-party draft policy (DECISIONS.md §3)


def test_fit_refuses_unknown_third_party_draft_unless_flag_set():
    entry = _entry(
        model={"id": "Qwen/Qwen3-8B", "revision": SHA_MODEL},
        settings={"spec_decode": "eagle3:stranger/evil-head:3", "spec_revision": SHA_DRAFT},
    )
    res_default = fit(entry, _hw(), {})
    assert res_default.level == "no"
    assert any("third-party" in r.lower() or "allow-third-party-draft" in r.lower() for r in res_default.reasons)

    res_allowed = fit(entry, _hw(), {}, allow_third_party_draft=True)
    assert res_allowed.level == "same"


@pytest.mark.parametrize(
    ("target", "spec"),
    [
        # Known EAGLE3 head in rigtune.speculative.EAGLE3_HEADS
        ("Qwen/Qwen3-8B", "eagle3:AngelSlim/Qwen3-8B_eagle3:3"),
        # Known draft in rigtune.speculative.DRAFTS / PAIR_CANDIDATES
        ("Qwen/Qwen3-8B", "draft:Qwen/Qwen3-0.6B:4"),
        # Same HF publisher as target model
        ("acme/Custom-8B", "draft:acme/Custom-1B-draft:4"),
        # Case-insensitive owner match
        ("Acme/Custom-8B", "eagle3:acme/Custom-8B-eagle3:3"),
    ],
)
def test_fit_allows_known_or_same_owner_draft_without_flag(target: str, spec: str):
    entry = _entry(
        model={"id": target, "revision": SHA_MODEL},
        settings={"spec_decode": spec, "spec_revision": SHA_DRAFT},
    )
    res = fit(entry, _hw(), {})
    assert res.level == "same", res.reasons


def test_fit_catches_disk_first_kv_tier_mixed_gpus_incompatible_spec_and_kernels_and_defers_vram():
    # Item 12:
    # 1. disk:4096+host:1024 MUST check host RAM (not only host: prefix!) AND disk tier support.
    disk_first = _entry(
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"kv_tier": "disk:4096+host:1024"},
    )
    res_tier = fit(disk_first, _hw(backend="sglang", version="0.5.23", libs={}, ram_gib=256), {})
    assert res_tier.level == "no"
    assert any("ram" in r.lower() or "host" in r.lower() for r in res_tier.reasons)

    # vLLM has no disk tier (tier_disk_refusal) -> must be "no" even with huge RAM!
    vllm_disk = _entry(settings={"kv_tier": "host:32+disk:64"})
    res_vllm_disk = fit(vllm_disk, _hw(ram_gib=256), {})
    assert res_vllm_disk.level == "no"
    assert any("disk" in r.lower() for r in res_vllm_disk.reasons)

    # 2. Suffix decoding on SGLang -> "no" (SGLang has no suffix speculative decoding).
    sg_suffix = _entry(
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"spec_decode": "suffix:24"},
    )
    res_sg_suffix = fit(sg_suffix, _hw(backend="sglang", version="0.5.23", libs={}), {})
    assert res_sg_suffix.level == "no"
    assert any("suffix" in r.lower() for r in res_sg_suffix.reasons)

    # 3. vLLM-only kernels on SGLang (e.g. O=2, gp=1, mode=3) -> "no".
    sg_vllm_k = _entry(
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"kernels": "O=2,gp=1"},
    )
    res_sg_k = fit(sg_vllm_k, _hw(backend="sglang", version="0.5.23", libs={}), {})
    assert res_sg_k.level == "no"
    assert any("kernel" in r.lower() or "sglang" in r.lower() for r in res_sg_k.reasons)

    # 4. Mixed A100 + A40 machine on a 2x A100 entry MUST NOT return "same"!
    tp2_a100 = _entry(hardware={"gpu_count": 2}, settings={"tp": 2})
    mixed_hw = _hw(gpu_count=1).model_copy(update={
        "gpus": [
            GPUInfo(
                vendor="nvidia", name="NVIDIA A100-SXM4-80GB", index=0,
                compute_capability=(8, 0), vram_total_bytes=80 * 1024**3, vram_free_bytes=78 * 1024**3,
            ),
            GPUInfo(
                vendor="nvidia", name="NVIDIA A40", index=1,
                compute_capability=(8, 6), vram_total_bytes=48 * 1024**3, vram_free_bytes=46 * 1024**3,
            ),
        ]
    })
    res_mixed = fit(tp2_a100, mixed_hw, {})
    assert res_mixed.level != "same"
    assert any("A40" in r or "8.6" in r or "48" in r for r in res_mixed.reasons)

    # 5. Smaller GPU VRAM (e.g., 40 GiB vs 80 GiB) returns "close" so the memory planner decides, not "no".
    res_smaller_vram = fit(_entry(), _hw(name="NVIDIA A100-PCIE-40GB", cc=(8, 0), vram_gib=40), {})
    assert res_smaller_vram.level == "close"
    assert any("vram" in r.lower() or "40" in r for r in res_smaller_vram.reasons)


def test_fit_refuses_impossible_ctx_batch_own_dspark_on_vllm_033_and_invalid_kv_tier_combos():
    # Group G:
    # 1. ctx=2M with batch=4096 on an 80 GiB GPU cannot be "same" (deferred to "close" for memory planner).
    huge = _entry(settings={"ctx": 2_000_000, "batch": 4096, "prefill_budget": 16384})
    res_huge = fit(huge, _hw(), {})
    assert res_huge.level == "close"
    assert any("ctx" in r.lower() or "batch" in r.lower() or "memory" in r.lower() for r in res_huge.reasons)

    # 2. Checkpoint's own DSpark (dspark:7) on vLLM 0.33.0 or 0.34.0 must NOT be "same" (requires vLLM main post-0.34).
    for ver in ("0.33.0", "0.34.0"):
        own_ds = _entry(engine={"version": ver}, settings={"spec_decode": "dspark:7"})
        res_ds = fit(own_ds, _hw(version=ver), {})
        assert res_ds.level == "no"
        assert any("dspark" in r.lower() for r in res_ds.reasons)

    # 3. kv_tier with tp=2 is refused on BOTH vLLM and SGLang (both backends' tier_refusal refuse tp > 1).
    vllm_tp2_tier = _entry(hardware={"gpu_count": 2}, settings={"tp": 2, "kv_tier": "host:32"})
    res_vllm_tp2 = fit(vllm_tp2_tier, _hw(gpu_count=2, ram_gib=256), {})
    assert res_vllm_tp2.level == "no"
    assert any("tp" in r.lower() or "tensor" in r.lower() for r in res_vllm_tp2.reasons)

    sg_tp2_tier = _entry(
        hardware={"gpu_count": 2},
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"tp": 2, "kv_tier": "host:32"},
    )
    res_sg_tp2 = fit(sg_tp2_tier, _hw(gpu_count=2, backend="sglang", version="0.5.23", libs={}, ram_gib=256), {})
    assert res_sg_tp2.level == "no"
    assert any("tp" in r.lower() or "tensor" in r.lower() for r in res_sg_tp2.reasons)

    # 4. kv_tier with prefix_cache=False on SGLang is refused (SGLang refuses --disable-radix-cache with hicache).
    sg_noprefix = _entry(
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"prefix_cache": False, "kv_tier": "host:32"},
    )
    res_sg_np = fit(sg_noprefix, _hw(backend="sglang", version="0.5.23", libs={}, ram_gib=256), {})
    assert res_sg_np.level == "no"
    assert any("prefix" in r.lower() or "radix" in r.lower() for r in res_sg_np.reasons)


def test_fit_missing_disk_budget_and_triton_fp8_kernel_refusals(monkeypatch):
    # Missing test #5: disk_tier_budget smaller than requested disk_gib must return "no"!
    import importlib

    from rigtune.backends.sglang import SglangBackend

    fit_mod = importlib.import_module("rigtune.hub.fit")
    monkeypatch.setattr(SglangBackend, "tier_disk_refusal", lambda self: None)
    monkeypatch.setattr("rigtune.kvtier.refusal", lambda: None)
    sg_disk = _entry(
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"kv_tier": "host:32+disk:500"},
    )
    monkeypatch.setattr(fit_mod, "disk_tier_budget", lambda _root: 100 * 1024**3)
    res_small_disk = fit(sg_disk, _hw(backend="sglang", version="0.5.23", libs={}, ram_gib=256), {})
    assert res_small_disk.level == "no"
    assert any("disk" in r.lower() for r in res_small_disk.reasons)

    monkeypatch.setattr(fit_mod, "disk_tier_budget", lambda _root: 1000 * 1024**3)
    res_big_disk = fit(sg_disk, _hw(backend="sglang", version="0.5.23", libs={}, ram_gib=256), {})
    assert res_big_disk.level == "close"

    # Missing test #7: vLLM TRITON_ATTN + fp8 KV cache on Ampere (cc 8.0 < 8.9) must be refused
    # (catches removing BOTH kernels.vllm_refusal and backend.kernels_refusal together!).
    triton_fp8 = _entry(
        engine={"name": "vllm", "version": "0.33.0", "libs": {"flashinfer": "0.2.5"}},
        settings={"kv_dtype": "fp8_e5m2", "kernels": "attn=TRITON_ATTN"},
    )
    res_triton = fit(triton_fp8, _hw(cc=(8, 0), version="0.33.0"), {})
    assert res_triton.level == "no"
    assert any("triton" in r.lower() or "8.9" in r for r in res_triton.reasons)


def test_m3_paged_engines_return_close_for_large_ctx_batch_while_llamacpp_refuses():
    # M3: plain vLLM/SGLang on H100 with ctx=1,010,000 and batch=1024 (e.g. Qwen2.5-7B-Instruct-1M)
    # pages KV cache and needs room for one full request, so fit() must say "close" (not "no" and not "same")
    # and leave the exact decision to rigtune's memory planner.
    h100_1m = _entry(
        hardware={"gpu_name": "NVIDIA H100 80GB HBM3", "compute_capability": [9, 0], "vram_gib": 80},
        settings={"ctx": 1_010_000, "batch": 1024, "prefill_budget": 16384},
    )
    hw_h100 = _hw(name="NVIDIA H100 80GB HBM3", cc=(9, 0), vram_gib=80)
    res_vllm = fit(h100_1m, hw_h100, {})
    assert res_vllm.level == "close"
    assert any("memory planner" in r.lower() or "ctx" in r.lower() for r in res_vllm.reasons)

    # SGLang also pages KV cache -> "close", not "no".
    sg_1m = _entry(
        hardware={"gpu_name": "NVIDIA H100 80GB HBM3", "compute_capability": [9, 0], "vram_gib": 80},
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"ctx": 1_010_000, "batch": 1024, "prefill_budget": 16384},
    )
    res_sg = fit(sg_1m, _hw(name="NVIDIA H100 80GB HBM3", cc=(9, 0), vram_gib=80, backend="sglang", version="0.5.23", libs={}), {})
    assert res_sg.level == "close"

    # llama.cpp allocates ctx * batch slots up front -> still "no"!
    llama_huge = _entry(
        engine={"name": "llamacpp-cuda", "version": "b5000", "libs": {}},
        settings={"quant": "Q4_K_M", "ctx": 1_010_000, "batch": 1024, "prefill_budget": None, "gpu_memory_utilization": None},
    )
    res_llama = fit(llama_huge, _hw(backend="llamacpp-cuda", version="b5000", libs={}), {})
    assert res_llama.level == "no"


def test_s1_llamacpp_gguf_pick_never_returns_same_and_warns_weights_may_differ():
    # S1: a llama.cpp Q4_K_M pick pins only the base model, so fit() must never return "same"
    # and must warn that resolved GGUF weights may not match the measured ones.
    llama_entry = _entry(
        engine={"name": "llamacpp-cuda", "version": "b5000", "libs": {}},
        settings={
            "quant": "Q4_K_M",
            "ctx": 8192,
            "batch": 8,
            "prefill_budget": None,
            "gpu_memory_utilization": None,
        },
    )
    res = fit(llama_entry, _hw(backend="llamacpp-cuda", version="b5000", libs={}), {})
    assert res.level == "close"
    assert any("gguf" in r.lower() and "measured" in r.lower() for r in res.reasons)


def test_fit_checks_a_kv_tier_on_an_engine_with_a_second_model():
    """SGLang's second pool is sized from the draft's own config, which a pick does not carry: fit asks for the tier's
    RAM alone and leaves the rest to the launch."""
    pick = _entry(
        engine={"name": "sglang", "version": "0.5.23", "libs": {}},
        settings={"kv_tier": "host:64", "spec_decode": "mtp:1"},
    )
    assert fit(pick, _hw(backend="sglang", version="0.5.23", libs={}, ram_gib=256), {}).level == "close"
    short = fit(pick, _hw(backend="sglang", version="0.5.23", libs={}, ram_gib=70), {})
    assert short.level == "no" and any("host RAM" in r for r in short.reasons)


def test_f6_kv_tier_counts_all_replica_engines_and_refuses_disk_with_multiple_engines(monkeypatch):
    # F6: kv_tier="host:64" on 4 replica engines needs 4 * (64 GiB + reserve), so 256 GiB host RAM
    # MUST return "no" (while 512 GiB returns "close"); disk tier with engines > 1 MUST return "no"!
    entry_host4 = _entry(
        hardware={"gpu_count": 4, "interconnect": "nvlink"},
        settings={"tp": 1, "replicas": 4, "kv_tier": "host:64"},
    )
    hw_256 = _hw(gpu_count=4, ram_gib=256)
    res_no = fit(entry_host4, hw_256, {})
    assert res_no.level == "no"
    assert any("host ram" in r.lower() or "kv_tier" in r.lower() for r in res_no.reasons)

    hw_512 = _hw(gpu_count=4, ram_gib=512)
    res_close = fit(entry_host4, hw_512, {})
    assert res_close.level == "close"

    # Disk part with engines > 1 MUST be refused even when disk mount and budget look fine!
    import importlib

    fit_mod = importlib.import_module("rigtune.hub.fit")
    monkeypatch.setattr("rigtune.kvtier.refusal", lambda: None)
    monkeypatch.setattr(fit_mod, "disk_tier_budget", lambda _root: 1024 * 1024**3)
    entry_disk2 = _entry(
        hardware={"gpu_count": 2, "interconnect": "nvlink"},
        settings={"tp": 1, "replicas": 2, "kv_tier": "host:16+disk:32"},
    )
    res_disk_no = fit(entry_disk2, _hw(gpu_count=2, ram_gib=512), {})
    assert res_disk_no.level == "no"
    assert any("disk" in r.lower() and ("engine" in r.lower() or "replica" in r.lower()) for r in res_disk_no.reasons)
