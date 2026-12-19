"""Verified single-engine splits. Width is always the physical GPU count, even in a saved profile."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

from rigtune.models import ArchInfo, Config, flag_name

VERSIONS = {"vllm": "0.33.0", "sglang": "0.5.23"}
_FULL = {"LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "GemmaForCausalLM"}
_MLA = {"DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"}


@dataclass(frozen=True)
class Choices:
    dcp: tuple[int, ...] = ()
    attn_dp: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()

    def reason_for(self, name: str) -> str:
        """Prefer the specific split's reason. Unlabelled reasons apply to both trials."""
        prefix = name + ": "
        return next((s.removeprefix(prefix) for s in self.notes if s.startswith(prefix)),
                    "; ".join(s for s in self.notes if not s.startswith(("DCP: ", "attention DP: "))))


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
    """DCP splits copies of one head. Attention DP partitions requests across legal attention groups."""
    if reason := _reason(backend, version, arch, tp):
        return Choices(notes=(reason,))
    heads = 1 if arch.mla_head_dim is not None else arch.num_kv_heads
    if heads <= 0 or arch.num_attention_heads % heads or (tp % heads and heads % tp):
        return Choices(notes=("KV heads cannot split or replicate evenly",))
    notes = []
    dcp = groups = ()
    if backend == "sglang" and arch.mla_head_dim is None:
        # 0.5.23 layers/attention/triton_backend.py:2085-2092 returns on an empty
        # rank-local prefix before peers gather. Page alignment alone is not proof.
        notes.append("DCP: SGLang can skip a collective on an empty local prefix")
    elif tp <= heads:
        notes.append("DCP: no evenly replicated KV heads")
    else:
        copies = tp // heads
        dcp = tuple(d for d in range(2, copies + 1) if copies % d == 0)
    # Target MoE: expert weights stay distributed across the engine. Dense internal vLLM DP
    # duplicates the independent engines the ordinary replicas trial already measures.
    if arch.architecture in _MLA or arch.architecture == "Qwen3MoeForCausalLM":
        groups = tuple(a for a in range(2, tp + 1) if tp % a == 0
                       and (heads % (tp // a) == 0 or (tp // a) % heads == 0))
    else:
        notes.append("attention DP: reserved for verified MoE models")
    return Choices(dcp=dcp, attn_dp=groups, notes=tuple(notes))


PARALLEL_SIZES = ("decode-context-parallel-size", "dcp-size", "data-parallel-size", "attn-dp-size",
                  "attention-data-parallel-size", "dp-size")


def sglang_dcp_warning(extra: Mapping, arch: Optional[ArchInfo] = None) -> Optional[str]:
    """Warn before starting a user command. Raw recipes do not inspect the checkpoint."""
    if arch and (arch.mla_head_dim is not None or arch.mla_unknown):
        return None
    try:
        size = int(extra.get("dcp_size", extra.get("decode_context_parallel_size", 1)))
    except (TypeError, ValueError, OverflowError):
        return None  # leave invalid raw flags for the engine to diagnose
    if size > 1:
        # 0.5.23 flashinfer_backend.py:1400 writes the cache without DCP handling.
        return ("SGLang --dcp-size above 1 may hang on non-MLA models with the default attention kernels. "
                "Keeping your command as given.")
    return None


def explicit_parallel_flags(keys: Iterable[str]) -> bool:
    """The legacy SGLang switch takes its degree from dp-size, which also defaults to one."""
    for key in keys:
        name = flag_name(key).replace("_", "-")
        if not any(size.startswith(name) for size in PARALLEL_SIZES):
            continue
        value = keys[key] if isinstance(keys, Mapping) and "=" not in key else key.partition("=")[2]
        if str(value).strip() != "1":
            return True  # includes ambiguous or invalid counts, never tune through them
    return False


def explicit_parallel(cfg: Config) -> bool:
    """A seed can carry the user's own flags in extra. Do not derive other layouts from it."""
    return cfg.dcp > 1 or cfg.attn_dp > 1 or explicit_parallel_flags(cfg.extra)


def attention_groups(cfg: Config) -> int:
    """Seeds keep the user's own parallel flags in extra. Config.tp is still physical width."""
    groups = cfg.attn_dp
    if cfg.extra and groups == 1:
        keys = ("data_parallel_size",) if cfg.backend == "vllm" else ("attn_dp_size", "attention_data_parallel_size")
        if cfg.backend == "sglang" and cfg.extra.get("enable_dp_attention"):
            keys += ("dp_size", "data_parallel_size")
        for key in keys:
            if key in cfg.extra:
                try:
                    groups = int(cfg.extra[key])
                except (ValueError, TypeError):
                    raise ValueError("invalid attention DP group count") from None
                break
    if groups < 1 or cfg.tp % groups:
        raise ValueError("attention DP groups must divide the GPUs in one engine")
    return groups


def attention_label(cfg: Config) -> str:
    groups = attention_groups(cfg)
    width = cfg.tp // groups
    return f"{groups} attention groups of {width} GPU" + ("s" if width != 1 else "")


def config_error(cfg: Config) -> Optional[str]:
    """Checks that do not need the checkpoint, including when checking a portable pick."""
    if cfg.dcp == cfg.attn_dp == 1:
        return None
    if cfg.dcp > 1 and cfg.attn_dp > 1:
        return "DCP and attention DP cannot be combined in an automatic layout"
    label, degree = ("DCP", cfg.dcp) if cfg.dcp != 1 else ("attention DP", cfg.attn_dp)
    if cfg.backend not in VERSIONS or degree < 1 or cfg.tp < 2 or cfg.tp % degree:
        return f"{label} must divide the GPUs of one supported engine"
    if cfg.attn_dp > 1 and cfg.backend == "sglang":
        if cfg.batch < degree or cfg.batch % degree:
            return "attention DP needs an even split of SGLang's request limit"
        # Default chunks are multiples of 2048. Prove alignment after integer division by A.
        chunk = cfg.prefill_budget if cfg.prefill_budget is not None else 2048
        if chunk <= 0 or chunk % (64 * degree):
            return "attention DP needs page-aligned SGLang prefill chunks per group"
    if reason := control_error(cfg):
        return f"{label}: {reason}"
    return None


def control_error(cfg: Config) -> Optional[str]:
    if cfg.spec_decode or cfg.kv_tier or cfg.kernels or cfg.extra:
        return "splits need standard kernels without speculation, KV tiers or extra engine flags"
    if cfg.kv_dtype != "auto" or cfg.quant not in ("bf16", "fp16", "fp8", "ckpt-fp8"):
        return "splits require half-precision or FP8 weights and automatic KV dtype"
    return None


def validate_parallel(cfg: Config, arch: ArchInfo) -> None:
    """Repeat structural checks at launch. Older profiles can lack planner-only geometry."""
    if reason := config_error(cfg):
        raise ValueError(reason)
    if cfg.quant == "ckpt-fp8" and not arch.native_fp8:
        raise ValueError("cannot verify native dynamic FP8 weights without a KV override")
    if cfg.quant == "fp8" and (arch.checkpoint_quant or arch.native_fp8):
        raise ValueError("online FP8 requires unquantized weights")
    if cfg.quant in ("fp8", "ckpt-fp8") and arch.torch_dtype not in ("bfloat16", "float16", "bf16", "fp16"):
        raise ValueError("FP8 split needs half-precision activations")
    options = choices(cfg.backend, VERSIONS.get(cfg.backend, ""), arch, cfg.tp)
    if cfg.dcp > 1 and cfg.dcp not in options.dcp:
        raise ValueError("DCP unavailable: " + (options.reason_for("DCP") or "degree crosses KV head groups"))
    if cfg.attn_dp > 1 and cfg.attn_dp not in options.attn_dp:
        raise ValueError("attention DP unavailable: " + (options.reason_for("attention DP") or "invalid groups"))
