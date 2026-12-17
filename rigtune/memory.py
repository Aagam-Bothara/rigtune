"""Memory planner (runs before any benchmark).

    estimated = weights + kv_cache(ctx, batch, dtype) + runtime_workspace + safety_margin
    keep config only if estimated <= 0.95 * available_memory
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from rigtune.hfconfig import kv_element_bytes
from rigtune.models import ArchInfo, Config, GiB, HardwareDescriptor, MemoryEstimate, MiB, PreparedModel, flag_name

logger = logging.getLogger(__name__)

BUDGET_FRACTION = 0.95
MIN_SAFETY_MARGIN = 512 * MiB
DEFAULT_MARGIN_FRACTION = 0.05


def safety_margin(available: int, fraction: float = DEFAULT_MARGIN_FRACTION) -> int:
    """`fraction` of available (default 5%) or 512 MB, whichever is larger."""
    return max(int(fraction * available), MIN_SAFETY_MARGIN)


@dataclass(frozen=True)
class HybridKV:
    """How one engine sizes its cache for a hybrid-attention layout, for one Config.

    Only backends whose rules were read from the engine's source supply one (MemoryModel.hybrid_fn); every
    other backend keeps the every-layer-full estimate for hybrid models, with a logged note. The defaults
    describe an engine that allocates exactly per token and per layer; vLLM's fields add its block and layer
    granularity, its in-flight sliding tokens and its start-up check.
    """

    state_slots: int  # recurrent-state copies the engine holds so that cfg.batch sequences can run at once
    state_bytes: Optional[int] = None  # bytes of one state copy, when not arch.linear_state_bytes
    # SGLang's radix-cache SWA pool holds this many sliding tokens per full-attention token.
    swa_full_tokens_ratio: Optional[float] = None
    # SGLang's radix-cache mamba pool takes this share of the cache budget, the KV pool the rest.
    state_share: Optional[float] = None
    # A fixed sliding-window pool in tokens (SGLang without the radix cache); replaces min(per-seq, window) x seqs.
    swa_pool_tokens: Optional[int] = None
    full_block: int = 1  # a sequence's full-layer tokens are allocated in blocks of this many
    sliding_block: int = 1  # likewise its sliding-layer tokens
    full_layers: Optional[int] = None  # full-layer pages after the engine's layer-group padding
    sliding_layers: Optional[int] = None  # likewise for sliding layers
    swa_extra_tokens: int = 0  # sliding tokens held once across the batch (vLLM: scheduled, not yet settled)
    sliding_cap: Optional[int] = None  # the most sliding tokens one sequence can hold, in-flight ones included
    min_bytes: int = 0  # the cache the engine needs before it starts at all; the plan is never below it
    # Bytes every running sequence holds whatever its length (vLLM main's blocks for Inkling 2's conv states and its
    # drafter's window), counted once per sequence of cfg.batch; and bytes held once across the batch (the conv
    # states' in-flight tokens).
    request_bytes: int = 0
    shared_bytes: int = 0


def _round_up(n: float, block: int) -> int:
    return math.ceil(n / block) * block if block > 1 else math.ceil(n)


def kv_heads_held(heads: int, tp: int) -> int:
    """KV heads a `tp`-way tensor-parallel engine holds over all its GPUs together. Each GPU holds ceil(heads / tp)
    of them, so past tp = heads every head is copied to tp / heads GPUs (vLLM and SGLang replicate KV heads so) and
    the attention layers' KV cache per GPU stops shrinking: Qwen4-35B-A3B has 2, and at tp=4 each GPU holds one, half
    of that cache and not a quarter. (Both engines refuse a tp that neither divides the heads nor is divided by
    them.)"""
    tp = max(tp, 1)
    return -(-max(heads, 1) // tp) * tp


def mla_size_note(model: PreparedModel, cfg: Optional[Config] = None) -> Optional[str]:
    """Warn when a plan relies on the ordinary-attention approximation."""
    if reason := _unknown_mla(model, cfg):
        return (f"{reason}. The size is an estimate from ordinary attention and may be far from the actual "
                "cache size.")
    return None


def cache_arch(model: PreparedModel, cfg: Config) -> ArchInfo:
    """Use the pre-MLA geometry for this estimate only, retaining the original metadata for warnings and TP."""
    if _unknown_mla(model, cfg):
        return model.arch.model_copy(update={"mla_head_dim": None, "mla_unknown": None})
    return model.arch


def _unknown_mla(model: PreparedModel, cfg: Optional[Config]) -> Optional[str]:
    arch = model.arch
    if arch.mla_unknown:
        return f"{arch.architecture} MLA cache has unknown size ({arch.mla_unknown})"
    if arch.mla_head_dim is None:
        return None
    if model.backend not in ("vllm", "sglang"):
        return f"MLA cache has unknown size on {model.backend}"
    if model.backend == "vllm" and os.getenv("VLLM_MLA_DISABLE", "0") != "0":
        return "MLA cache has unknown size with VLLM_MLA_DISABLE set"
    if cfg is not None:
        if model.backend == "vllm":
            # render_extra drops False and None, but layer number 0 is a real value. argparse
            # accepts unique prefixes after --kv-cache-dtype (vLLM engine/arg_utils.py:1397,1416).
            for key, value in cfg.extra.items():
                name = flag_name(key)
                if (value is not None and value is not False and len(name) > len("kv_cache_dtype")
                        and "kv_cache_dtype_skip_layers".startswith(name)):
                    return "MLA cache has unknown size with mixed per-layer KV dtypes"
        dtype = cfg.kv_dtype if cfg.kv_dtype != "auto" else arch.torch_dtype
        if dtype.lower() not in ("bf16", "bfloat16", "fp16", "float16", "half", "fp8", "fp8_e4m3", "fp8_e5m2"):
            return f"MLA cache has unknown size for KV dtype {dtype}"
    return None


def kv_cache_bytes(model: PreparedModel, cfg: Config, kv_tokens: int,
                   hybrid: Optional[HybridKV] = None) -> int:
    """KV cache (plus recurrent state) for `kv_tokens` tokens resident across cfg.batch sequences.

    Dense models, and hybrid models on an engine without verified rules (`hybrid` None), get
    `kv_bytes_per_token x kv_tokens` exactly as before. For a recognised hybrid layout, per sequence:
      full layers     x kv_tokens / cfg.batch                (rounded up to the engine's block)
      sliding layers  x min(kv_tokens / cfg.batch, window)   (rounded up, + one block once past the window)
    over cfg.batch sequences, plus the engine's in-flight sliding tokens once, plus
      recurrent state x hybrid.state_slots (fixed per sequence, so the paged-KV fraction does not apply)
    and never less than hybrid.min_bytes.
    """
    arch = cache_arch(model, cfg)
    kv_dtype = cfg.kv_dtype if cfg.kv_dtype != "auto" else arch.torch_dtype
    elem = kv_element_bytes(kv_dtype)
    if hybrid is None or not arch.is_hybrid:
        return int(arch.kv_bytes_per_token(1) * elem * kv_tokens)
    seqs = max(cfg.batch, 1)
    per_seq = kv_tokens / seqs
    full_layers = arch.full_attention_layers or 0
    full_bpt = arch.full_kv_bytes_per_token(elem) * (hybrid.full_layers or full_layers) / max(full_layers, 1)
    full_tokens = _round_up(per_seq, hybrid.full_block) * seqs if hybrid.full_block > 1 else kv_tokens
    swa_tokens = 0
    sliding_bpt = 0.0
    if arch.sliding_layers:
        sliding_bpt = arch.sliding_kv_bytes_per_token(elem) * (hybrid.sliding_layers or arch.sliding_layers) \
            / arch.sliding_layers
        window = arch.sliding_window or 0
        held = _round_up(min(per_seq, window), hybrid.sliding_block)
        if hybrid.sliding_block > 1 and per_seq > window:
            held += hybrid.sliding_block  # a window that starts mid-block spans one block more
        swa_tokens = held * seqs + hybrid.swa_extra_tokens
        if hybrid.sliding_cap is not None:
            swa_tokens = min(swa_tokens, hybrid.sliding_cap * seqs)
        if hybrid.swa_pool_tokens is not None:
            swa_tokens = hybrid.swa_pool_tokens
        elif hybrid.swa_full_tokens_ratio and full_layers:
            # SGLang 0.5.19 model_executor/pool_configurator.HybridSWAPoolConfigurator._solve_pool_sizes:
            # swa_tokens = full_tokens x swa_full_tokens_ratio, so the full pool must also cover swa / ratio.
            full_tokens = max(full_tokens, math.ceil(swa_tokens / hybrid.swa_full_tokens_ratio))
            swa_tokens = int(full_tokens * hybrid.swa_full_tokens_ratio)
    kv = int(full_bpt * full_tokens + sliding_bpt * swa_tokens) + hybrid.request_bytes * seqs + hybrid.shared_bytes
    # Recurrent state keeps its own dtype (conv: model dtype, temporal: mamba_ssm_dtype); --kv-cache-dtype does
    # not shrink it in either engine.
    per_state = hybrid.state_bytes if hybrid.state_bytes is not None else arch.linear_state_bytes
    state = per_state * hybrid.state_slots if arch.linear_layers else 0
    if state and hybrid.state_share:
        # SGLang 0.5.19 mem_cache/kv_cache_configurator._handle_max_mamba_cache: the mamba pool gets
        # share x budget and the KV pool the rest, so the budget must cover whichever needs more.
        total = max(math.ceil(state / hybrid.state_share), math.ceil(kv / (1 - hybrid.state_share)))
    else:
        total = kv + state
    return max(total, hybrid.min_bytes)


class MemoryModel:
    """Backend-provided knobs for the generic estimator."""

    def __init__(self, runtime_workspace: int, kv_tokens_fn, device: str = "gpu",
                 margin_fraction: float = DEFAULT_MARGIN_FRACTION, calibrated: bool = False,
                 hybrid_fn: Optional[Callable[[Config, ArchInfo], HybridKV]] = None,
                 full_kv_fn: Optional[Callable[[ArchInfo], Optional[str]]] = None,
                 extra_weights_fn: Optional[Callable[[Config, PreparedModel], int]] = None,
                 extra_fn: Optional[Callable[[Config], int]] = None,
                 extra_layers_fn: Optional[Callable[[Config, PreparedModel], int]] = None):
        self.runtime_workspace = runtime_workspace
        self.kv_tokens_fn = kv_tokens_fn  # Config -> int tokens resident in KV cache
        self.device = device  # "gpu" | "cpu"
        self.margin_fraction = margin_fraction
        self.calibrated = calibrated  # constants came from measured trials on this machine
        # (Config, ArchInfo) -> HybridKV for engines whose hybrid-layout rules are verified; None elsewhere.
        self.hybrid_fn = hybrid_fn
        # ArchInfo -> why this engine keeps a full KV cache on every layer of a recognised hybrid layout
        # (SGLang for Gemma 2/3); None when it does not.
        self.full_kv_fn = full_kv_fn
        # (Config, PreparedModel) -> weight bytes a setting loads beyond model.weights_for(cfg.quant): vLLM's MTP head
        # for a local checkpoint directory. None everywhere else, so every other plan is unchanged.
        self.extra_weights_fn = extra_weights_fn
        # Config -> bytes a setting takes outside the weights and the KV cache, counted with the runtime workspace:
        # SGLang's CUDA graphs above its default capture size (Config.kernels cgmax). None, or 0 for a config
        # without such a setting, leaves every plan as it was.
        self.extra_fn = extra_fn
        # (Config, PreparedModel) -> attention layers a setting adds to the KV pool, each planned as one of the
        # target's full-attention layers: vLLM's DFlash and DSpark drafters, whose layers take their own KV specs in
        # the target's pool. 0 or None leaves every plan as it was.
        self.extra_layers_fn = extra_layers_fn

    def full_kv_reason(self, arch: ArchInfo) -> Optional[str]:
        return self.full_kv_fn(arch) if (self.full_kv_fn is not None and arch.is_hybrid) else None

    def hybrid_for(self, cfg: Config, arch: ArchInfo) -> Optional[HybridKV]:
        if self.hybrid_fn is None or not arch.is_hybrid or self.full_kv_reason(arch):
            return None
        return self.hybrid_fn(cfg, arch)


def routed_bytes(model: PreparedModel, cfg: Config) -> int:
    """Known routed weights only. Scales, shared experts and all other bytes stay at attention width."""
    a = model.arch
    size = {"bf16": 2, "fp16": 2, "fp8": 1, "ckpt-fp8": 1}.get(cfg.quant, 0)
    if not a.routed_width or a.routed_width % cfg.tp or (cfg.quant == "ckpt-fp8" and not a.native_fp8):
        return 0
    routed = a.routed_params * size
    return routed if 0 < routed <= model.weights_for(cfg.quant) else 0


def estimate(
    hw: HardwareDescriptor,
    model: PreparedModel,
    cfg: Config,
    mm: MemoryModel,
    available: Optional[int] = None,
) -> MemoryEstimate:
    # Choose before TP replication and draft accounting. Both depend on the target's cache layout.
    arch = cache_arch(model, cfg)
    if arch is not model.arch:
        model = model.model_copy(update={"arch": arch})
    deduction, host = model.engram_for(cfg) if mm.device == "gpu" else (0, 0)
    weights = model.weights_for(cfg.quant) - deduction
    if mm.extra_weights_fn is not None:
        weights += int(mm.extra_weights_fn(cfg, model))
    mla = model.arch.mla_head_dim is not None
    width = cfg.tp
    if cfg.attn_dp > 1 or (cfg.tp > 1 and cfg.extra):
        from rigtune.parallel import attention_groups

        # Experts use the full width. Leave a request's entire history with its attention group.
        width //= attention_groups(cfg)
        if width < cfg.tp:
            routed = routed_bytes(model, cfg)
            weights = (weights - routed) // width + routed // cfg.tp
            if routed and cfg.backend == "sglang":
                # 0.5.23 fused_moe_triton/layer.py:427-428,513-525. Allow for FlashInfer TRTLLM
                # rounding each local shard to 128. Padding is absent from the checkpoint.
                shard = arch.routed_width // cfg.tp
                weights += (routed // arch.routed_width) * (-shard % 128)
    if width > 1 and not mla:  # the KV heads as held across the attention group, copies included
        # before a drafter's layers are counted in the target's, which hold heads of their own
        arch = model.arch
        held = {"num_kv_heads": kv_heads_held(arch.num_kv_heads, width)}
        if arch.full_kv_heads:
            held["full_kv_heads"] = kv_heads_held(arch.full_kv_heads, width)
        model = model.model_copy(update={"arch": arch.model_copy(update=held)})
    extra_layers = int(mm.extra_layers_fn(cfg, model)) if mm.extra_layers_fn is not None else 0
    if mla and cfg.spec_decode:
        from rigtune.speculative import own_head

        if own_head(cfg.spec_decode):
            extra_layers += model.arch.mtp_layers
    if extra_layers > 0:  # planned as the target's own full-attention layers, which the engine's groups pad alike
        arch = model.arch
        grown = arch.model_copy(update={
            "num_layers": arch.num_layers + extra_layers,
            "full_attention_layers": (arch.full_attention_layers + extra_layers
                                      if arch.full_attention_layers is not None else None)})
        model = model.model_copy(update={"arch": grown})
    tokens = mm.kv_tokens_fn(cfg)
    if cfg.dcp > 1:
        # Uniform full attention only. One local page covers D logical pages across the group.
        # Allow larger page alignment for MLA. This is a planning estimate, not measured capacity.
        page = 64 if mla else 16
        streams = max(1, cfg.batch)
        tokens = -(-tokens // (streams * page * cfg.dcp)) * streams * page
    kv = kv_cache_bytes(model, cfg, tokens, mm.hybrid_for(cfg, model.arch))

    # Partial GPU offload (llama.cpp): only the offloaded fraction lands on the device.
    if mm.device == "gpu" and cfg.n_gpu_layers is not None:
        frac = min(1.0, max(0.0, cfg.n_gpu_layers / max(model.arch.num_layers, 1)))
        weights = int(weights * frac)
        kv = int(kv * frac)

    # Tensor parallel: weights and KV are sharded across GPUs (the KV as its heads are held, above, so a head copied
    # to several GPUs counts on each), and recurrent state evenly; workspace and margin stay per GPU.
    if width > 1:
        if width == cfg.tp:
            weights //= width
        if not mla:  # Each TP rank already holds the entire compressed row.
            kv //= width

    if available is None:
        available = hw.gpu.vram_free_bytes if (mm.device == "gpu" and hw.gpu) else hw.cpu.ram_free_bytes
    margin = safety_margin(available, mm.margin_fraction)
    workspace = mm.runtime_workspace + (int(mm.extra_fn(cfg)) if mm.extra_fn is not None else 0)
    total = weights + kv + workspace + margin

    # vLLM/SGLang cap their own allocation at gpu_memory_utilization x total VRAM.
    budget = int(BUDGET_FRACTION * available)
    if cfg.gpu_memory_utilization is not None and hw.gpu is not None and mm.device == "gpu":
        budget = min(budget, int(cfg.gpu_memory_utilization * hw.gpu.vram_total_bytes))
        # ... and cannot use more than what is actually free right now.
        budget = min(budget, int(BUDGET_FRACTION * available))

    # The engine reserves gpu_memory_utilization x total at start-up and refuses to start when less than that is free
    # (vLLM's worker checks the requested memory against free memory). On a card of its own free is close to total;
    # where it is not (a unified-memory GPU, whose free is the system's available memory, or a card another process
    # holds memory on) a fraction can ask for more than there is.
    reserve_fits = True
    if cfg.gpu_memory_utilization is not None and hw.gpu is not None and mm.device == "gpu":
        reserve_fits = cfg.gpu_memory_utilization * hw.gpu.vram_total_bytes <= available
        if mla and cfg.backend == "sglang" and (cfg.dcp > 1 or cfg.attn_dp > 1):
            # These automatic layouts leave graphs and activations OUTSIDE the static
            # pool. Test both limits without charging those graphs against it again.
            static = int(cfg.gpu_memory_utilization * min(available, hw.gpu.vram_total_bytes))
            budget = min(int(BUDGET_FRACTION * available), static + workspace + margin)
            reserve_fits = static > 0

    return MemoryEstimate(
        config_key=cfg.key(),
        weights=weights,
        kv_cache=kv,
        runtime_workspace=workspace,
        safety_margin=margin,
        total=total,
        budget=budget,
        feasible=total <= budget and reserve_fits and (host == 0 or host <= host_tier_budget(hw)),
    )


def layout_note(model: PreparedModel, mm: MemoryModel, configs: Sequence[Config] = ()) -> Optional[str]:
    """Explain a fallback to ordinary attention for MLA, or to a full cache for a hybrid model.

    Three cases: the config's layer layout was not recognised (ArchInfo.layout_note); this backend has no hybrid
    rules read from its engine's source (MemoryModel.hybrid_fn); or the engine itself keeps every layer full for
    this architecture (MemoryModel.full_kv_fn: SGLang for Gemma 2 and 3). Dense models get None.
    """
    arch = model.arch
    if reason := mla_size_note(model):
        return reason
    if arch.mla_head_dim is not None:
        reasons = dict.fromkeys(n for c in configs if (n := mla_size_note(model, c)))
        if reasons:
            return " ".join(reasons)
    if arch.layout_note:
        return (f"{arch.architecture}: {arch.layout_note}; KV is planned as if every layer kept a full cache, "
                "which overstates it for sliding-window layers and leaves out any recurrent state")
    if arch.is_hybrid and mm.hybrid_fn is None:
        return (f"{arch.architecture} has a hybrid attention layout, but {model.backend}'s hybrid KV rules are not "
                "verified; KV is planned as if every layer kept a full cache")
    reason = mm.full_kv_reason(arch)
    if reason:
        return f"{reason}; KV is planned that way"
    return None


def spec_state_notes(hw: HardwareDescriptor, model: PreparedModel, mm: MemoryModel, base: Config,
                     variants: Sequence[Config]) -> List[str]:
    """Notes for speculation settings the planner does not fit at `base`'s batch because of recurrent state.

    Only models with linear-attention layers can need this: each speculative token adds a state per sequence
    (see the backends' hybrid rules), so a method that fits a dense model can be refused for state memory. The
    search does not step the batch down for a speculation setting (that would change dense searches too), so
    the note says what the method would need. A checkpoint's own MTP head is the exception: it is tried at a
    smaller batch or not at all, which the speculation stage notes (BaseBackend.own_head_fit).
    """
    if not model.arch.linear_layers or not estimate(hw, model, base, mm).feasible:
        return []
    notes = []
    for v in variants:
        if not v.spec_decode or estimate(hw, model, v, mm).feasible:
            continue
        hk = mm.hybrid_for(v, model.arch)
        if hk is None:
            continue
        per = hk.state_bytes if hk.state_bytes is not None else model.arch.linear_state_bytes
        need = per * hk.state_slots
        notes.append(f"{v.backend} {v.spec_decode} at batch {v.batch} does not fit: its recurrent state alone is "
                     f"{need / 2**30:.1f} GiB ({hk.state_slots} states of {per / 2**20:.1f} MiB); the search does "
                     "not lower the batch for a speculation setting")
    return notes


# --------------------------------------------------------------------------- KV-cache tiers (--kv-tier)

# Host RAM a KV-cache tier leaves to everything else: the OS, the engine's own host memory (weights pass
# through it while loading), the load generator. A starting point, not a measurement; SGLang keeps 10 GiB.
HOST_TIER_RESERVE = 8 * GiB


def host_tier_budget(hw: HardwareDescriptor, reserve: int = HOST_TIER_RESERVE) -> int:
    """Host RAM a KV-cache tier may take: 0.95 x free RAM (which hardware.probe_cpu caps by a container's
    memory limit) less the safety margin and `reserve`. Never negative."""
    free = hw.cpu.ram_free_bytes
    return max(0, int(BUDGET_FRACTION * free) - safety_margin(free) - reserve)


def disk_tier_budget(root: Path) -> int:
    """Disk a KV-cache tier under `root` may take: 0.95 x the free space of the filesystem it is (or would be
    created) on, less the safety margin; 0 when that cannot be read. SGLang 0.5.19's file backend has no cap
    unless one is set, so rigtune sets this one (backends/sglang.py) and removes the files after every trial
    (rigtune.kvtier); vLLM 0.29's fs tier has no cap at all and is not offered."""
    probe = Path(root)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return 0
    return max(0, int(BUDGET_FRACTION * free) - safety_margin(free))


def working_set_bytes(model: PreparedModel, cfg: Config, tokens: int, sessions: int, mm: MemoryModel) -> int:
    """Bytes `sessions` conversations holding `tokens` tokens between them take in `cfg`'s KV cache, in the
    same units as the GPU pool they are compared with: the hybrid planner's per-layer-type rules where the
    backend has them (full layers hold every token, sliding layers at most a window per conversation, linear
    layers one state each), the dense formula elsewhere. What sizes the engine's pools for running requests
    does not apply to what is cached: the start-up floor (HybridKV.min_bytes, one request at max_model_len),
    speculation's extra states (a running request holds them for its draft tokens), and SGLang's split of its
    budget between pools (its mamba share and slots per running request, its SWA-to-full ratio).

    For linear-attention layers this is a lower bound: one state per conversation. vLLM 0.29 caches a state at
    block boundaries for prefix reuse (mamba_cache_mode "align"), and how many of those reach its offloading
    tier per conversation was not read from its source; the GPU validation measures the tier's occupancy."""
    held = cfg.model_copy(update={"batch": max(1, int(sessions)), "spec_decode": None})
    hybrid = mm.hybrid_for(held, model.arch)
    if hybrid is not None:
        hybrid = dataclasses.replace(hybrid, min_bytes=0, state_slots=held.batch, state_share=None,
                                     swa_full_tokens_ratio=None, swa_pool_tokens=None,
                                     shared_bytes=0)  # in-flight tokens are a running batch's, not a cached session's
    return kv_cache_bytes(model, held, max(0, int(tokens)), hybrid)


def plan(
    hw: HardwareDescriptor,
    model: PreparedModel,
    configs: Sequence[Config],
    mm: MemoryModel,
) -> List[Tuple[Config, MemoryEstimate]]:
    """Return (config, estimate) pairs that fit. Also checks host RAM for CPU-offloaded layers."""
    note = layout_note(model, mm, configs)
    if note:
        logger.info("%s: %s", model.backend, note)
    kept: List[Tuple[Config, MemoryEstimate]] = []
    for cfg in configs:
        est = estimate(hw, model, cfg, mm)
        if not est.feasible:
            if model.engram and model.engram_for(cfg)[1] > host_tier_budget(hw):
                logger.info("drop %s: insufficient host RAM for Engram tables", cfg.key())
            else:
                logger.debug("drop %s: %.2f GiB > budget %.2f GiB", cfg.key(), est.total / 2**30, est.budget / 2**30)
            continue
        if mm.device == "gpu" and cfg.n_gpu_layers is not None and cfg.n_gpu_layers < model.arch.num_layers:
            # Remainder lives in host RAM; make sure that fits too.
            frac_cpu = 1.0 - cfg.n_gpu_layers / max(model.arch.num_layers, 1)
            host_need = int(model.weights_for(cfg.quant) * frac_cpu) + safety_margin(hw.cpu.ram_free_bytes)
            if host_need > BUDGET_FRACTION * hw.cpu.ram_free_bytes:
                logger.debug("drop %s: host RAM insufficient for offload remainder", cfg.key())
                continue
        kept.append((cfg, est))
    return kept
