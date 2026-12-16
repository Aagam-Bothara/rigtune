"""Verified single-engine splits. Width is always the physical GPU count, even in a saved profile."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from rigtune.models import ArchInfo, Config, flag_name

VERSIONS = {"vllm": "0.33.0", "sglang": "0.5.23"}
_FULL = {"LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "GemmaForCausalLM"}
_MLA = {"DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"}


@dataclass(frozen=True)
class Choices:
    dcp: tuple[int, ...] = ()
    attn_dp: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()


def _reason(backend: str, version: str, arch: ArchInfo, tp: int) -> Optional[str]:
    if backend not in VERSIONS or version != VERSIONS[backend]:
        return f"unverified engine version {backend} {version or 'unknown'}"
    if tp < 2:
        return "one GPU has no peers"
    if (arch.multimodal_arch or arch.is_hybrid or arch.sliding_window or arch.sliding_layers or arch.linear_layers
            or arch.loop_extra_layers or arch.layout_note):
        return "requires uniform full attention"
    if arch.mla_unknown:
        return "unknown MLA cache"
    if arch.mla_head_dim is not None:
        if arch.architecture not in _MLA or arch.mla_head_dim != 576:
            return "unverified MLA implementation"
        if backend == "vllm" and os.getenv("VLLM_MLA_DISABLE", "0") != "0":
            return "native MLA disabled"
    elif arch.architecture not in _FULL or arch.head_dim not in (64, 128, 256):
        return f"unverified attention implementation for {arch.architecture}"
    if arch.num_attention_heads <= 0 or arch.num_attention_heads % tp:
        return "query heads cannot split evenly"
    return None


def choices(backend: str, version: str, arch: ArchInfo, tp: int) -> Choices:
    """DCP groups must fit wholly inside a run of ranks holding the same KV head."""
    if reason := _reason(backend, version, arch, tp):
        return Choices(notes=(reason,))
    if backend == "sglang" and arch.architecture == "Qwen3MoeForCausalLM":
        return Choices(notes=("unverified CUDA fused KV writes with DCP",))
    heads = 1 if arch.mla_head_dim is not None else arch.num_kv_heads
    if heads <= 0 or tp % heads or arch.num_attention_heads % heads or tp <= heads:
        return Choices(notes=("no evenly replicated KV heads",))
    copies = tp // heads
    return Choices(dcp=tuple(d for d in range(2, copies + 1) if copies % d == 0))


def explicit_parallel(cfg: Config) -> bool:
    """A seed can carry the user's own flags in extra. Do not derive other layouts from it."""
    names = ("decode_context_parallel_size", "dcp_size")
    return cfg.dcp > 1 or any(name.startswith(flag_name(k)) for name in names for k in cfg.extra)


def config_error(cfg: Config) -> Optional[str]:
    """Checks that do not need the checkpoint, including when checking a portable pick."""
    if cfg.dcp == 1:
        return None
    if cfg.backend not in VERSIONS or cfg.dcp < 1 or cfg.tp < 2 or cfg.tp % cfg.dcp:
        return "DCP must divide the GPUs of one supported engine"
    if cfg.spec_decode or cfg.kv_tier or cfg.kernels or cfg.extra:
        return "DCP needs the standard kernels without speculation, KV tiers or extra engine flags"
    if cfg.kv_dtype != "auto" or cfg.quant not in ("bf16", "fp16"):
        return "DCP requires ordinary half-precision weights and automatic KV dtype"
    return None


def validate_parallel(cfg: Config, arch: ArchInfo) -> None:
    """Repeat structural checks at launch. Older profiles can lack planner-only geometry."""
    if reason := config_error(cfg):
        raise ValueError(reason)
    options = choices(cfg.backend, VERSIONS.get(cfg.backend, ""), arch, cfg.tp)
    if cfg.dcp not in options.dcp:
        raise ValueError("DCP unavailable: " + ("; ".join(options.notes) or "degree crosses KV head groups"))
