"""Hardware, engine, library, and draft-publisher fit scoring for Hub entries.

`fit()` answers whether a pulled pick can run on the local machine as-is ("same"), can run after
local re-measurement because hardware or libraries differ slightly ("close"), or cannot safely run
here ("no"). GPU precision/KV/kernel rules are delegated to rigtune's own backend classes so they
cannot drift apart from launch validation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

from rigtune import cache, kernels, kvtier, speculative
from rigtune.backends import get_backend
from rigtune.backends import vllm as vllm_backend
from rigtune.hub.entry import HubEntry, HubError, config_of
from rigtune.memory import disk_tier_budget
from rigtune.models import GiB, GPUInfo, HardwareDescriptor, parse_kv_tier
from rigtune.quantized import PREQUANTIZED

FitLevel = Literal["same", "close", "no"]

_VER_PAIR_RE = re.compile(r"(\d+)\.(\d+)")


@dataclass(frozen=True)
class Fit:
    """How well a Hub entry matches the local machine and installed engine."""

    level: FitLevel
    reasons: List[str]


def _version_pair(version: Optional[str]) -> Optional[Tuple[int, int]]:
    if not version:
        return None
    m = _VER_PAIR_RE.match(version.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def is_known_drafter(target_model_id: str, draft_repo: str) -> bool:
    """True when `draft_repo` is trusted without an explicit opt-in flag (DECISIONS.md §1 #3).

    Trusted drafters are:
      1. Repositories under the same Hugging Face owner as `target_model_id`.
      2. Pairs listed in `rigtune.speculative.candidates_for(target_model_id)`.
      3. EAGLE3 heads listed in `rigtune.speculative.eagle3_heads_for(target_model_id)`.
    """
    target_owner = target_model_id.split("/", 1)[0].lower()
    draft_owner = draft_repo.split("/", 1)[0].lower()
    if target_owner == draft_owner:
        return True
    known = {repo.lower() for _, repo in speculative.candidates_for(target_model_id)}
    known.update(repo.lower() for repo in speculative.eagle3_heads_for(target_model_id))
    return draft_repo.lower() in known


def draft_publisher_problem(entry: HubEntry) -> Optional[str]:
    """Return a refusal message if `entry` names an unknown third-party draft model, else None."""
    if not entry.settings.spec_decode:
        return None
    kind, second, _ = speculative.parse(entry.settings.spec_decode)
    if kind not in speculative.SECOND_MODEL or not second:
        return None
    if is_known_drafter(entry.model.id, second):
        return None
    draft_owner = second.split("/", 1)[0]
    target_owner = entry.model.id.split("/", 1)[0]
    return (
        f"draft model {second} is from third-party publisher {draft_owner!r} "
        f"(not {target_owner!r} or rigtune's known drafters); pass --allow-third-party-draft to accept"
    )


def _compare_libs(entry_libs: Dict[str, str], local_libs: Dict[str, str]) -> Tuple[List[str], List[str]]:
    """Compare engine library versions using `rigtune.cache.LIBRARY_MATCH` rules.

    Returns `(breaking_or_minor_changes, patch_only_notes)`. Compared only when both sides recorded
    libraries, matching `rigtune.cache.library_changes`.
    """
    if not entry_libs or not local_libs:
        return [], []
    changed: List[str] = []
    patch: List[str] = []
    for name in sorted(set(entry_libs) | set(local_libs)):
        a, b = entry_libs.get(name), local_libs.get(name)
        if a == b:
            continue
        text = f"{name} {a or 'absent'} -> {b or 'absent'}"
        depth = cache.LIBRARY_MATCH.get(name)
        ra = cache._release(a) if a else None
        rb = cache._release(b) if b else None
        same_local = a is not None and b is not None and cache._local_tag(a) == cache._local_tag(b)
        if depth is not None and ra is not None and rb is not None and ra[:depth] == rb[:depth] and same_local:
            patch.append(text)
        else:
            changed.append(text)
    return changed, patch


def _local_interconnect(hw: HardwareDescriptor, count: int) -> str:
    """Best-effort interconnect hint from `HardwareDescriptor` without calling live NVML.

    `HardwareDescriptor` does not currently store NVLink topology (NVML is queried at launch time),
    so only form-factor hints already present in the GPU name are inspected here.
    """
    used = hw.gpus[: max(1, count)]
    if not used:
        return "unknown"
    names = [g.name.lower() for g in used]
    if all("pcie" in n for n in names):
        return "pcie"
    if all("sxm" in n or "hgx" in n for n in names):
        return "nvlink"
    return "unknown"


def _append_unique(items: List[str], reason: str) -> None:
    if reason not in items:
        items.append(reason)


def _check_spec_support(
    entry: HubEntry,
    local_version: Optional[str],
    no_reasons: List[str],
    close_reasons: List[str],
) -> None:
    """Ask rigtune's speculative helpers whether `entry.engine.name` can run this speculation setting."""
    spec = entry.settings.spec_decode
    head_quant = entry.settings.spec_head_quant
    if not spec:
        if head_quant is not None:
            _append_unique(no_reasons, "spec_head_quant requires spec_decode")
        return

    engine_name = entry.engine.name
    try:
        kind, _second, k = speculative.parse(spec)
    except ValueError as exc:
        _append_unique(no_reasons, f"invalid spec_decode {spec!r}: {exc}")
        return

    if engine_name == "vllm":
        try:
            speculative.vllm_config(
                spec,
                revision=entry.settings.spec_revision or entry.model.revision,
                head_quant=head_quant,
            )
        except ValueError as exc:
            _append_unique(no_reasons, f"vllm refuses spec_decode {spec!r}: {exc}")
            return
        if speculative.own_drafter(spec):
            # vllm.py:1157-1158: checkpoint's own DSpark drafter requires vLLM main after 0.34 (PR #69028).
            ver = _version_pair(local_version)
            is_dev = bool(local_version and "dev" in local_version.lower())
            if ver is not None and ver <= (0, 34) and not is_dev:
                _append_unique(
                    no_reasons,
                    f"vllm {local_version} does not support a checkpoint's own DSpark drafter "
                    "(requires vLLM main after 0.34)",
                )
            elif not vllm_backend._vllm_runs_own_drafter():
                _append_unique(
                    close_reasons,
                    "vllm support for a checkpoint's own DSpark drafter was not confirmed locally",
                )
            pb = entry.settings.prefill_budget
            if pb is not None and pb // (k + 1) < entry.settings.batch:
                _append_unique(
                    no_reasons,
                    f"vllm prefill_budget {pb} cannot run batch {entry.settings.batch} with own DSpark "
                    f"(needs at least {entry.settings.batch * (k + 1)})",
                )
        if local_version:
            if kind == "draft" and not speculative.vllm_supports_draft(local_version):
                _append_unique(no_reasons, f"vllm {local_version} does not support draft-model speculation")
            elif kind == "ngram_gpu" and not speculative.vllm_supports_ngram_gpu(local_version):
                _append_unique(no_reasons, f"vllm {local_version} does not support ngram_gpu speculation")
            elif kind == "eagle3" and not speculative.vllm_supports_eagle3(local_version):
                _append_unique(no_reasons, f"vllm {local_version} does not support eagle3 speculation")
            elif kind == "suffix" and not speculative.vllm_suffix_release(local_version):
                _append_unique(no_reasons, f"vllm {local_version} does not support suffix decoding")
            elif kind in speculative.BLOCK_DRAFTERS and not speculative.vllm_supports_block_drafter(
                kind, local_version
            ):
                _append_unique(no_reasons, f"vllm {local_version} does not support {kind} speculation")
    elif engine_name == "sglang":
        if head_quant is not None:
            _append_unique(no_reasons, "sglang does not support spec_head_quant")
        try:
            speculative.sglang_config(
                spec,
                model_path=entry.model.id,
                revision=entry.model.revision,
                draft_revision=entry.settings.spec_revision,
            )
        except ValueError as exc:
            _append_unique(no_reasons, str(exc))
    elif engine_name in ("llamacpp-cuda", "llamacpp-cpu"):
        if head_quant is not None:
            _append_unique(no_reasons, f"{engine_name} does not support spec_head_quant")
        if kind not in ("ngram", "draft"):
            _append_unique(no_reasons, f"{engine_name} does not support {kind!r} speculative decoding")
    else:
        _append_unique(no_reasons, f"{engine_name} does not support speculative decoding ({spec!r})")


def _check_kernels_for_gpu(
    entry: HubEntry,
    backend: object,
    hw_view: HardwareDescriptor,
    cfg: object,
    local_version: Optional[str],
    no_reasons: List[str],
) -> None:
    """Validate `cfg.kernels` keys and rules against `entry.engine.name` and one GPU view."""
    kstr = entry.settings.kernels
    if not kstr:
        return
    engine_name = entry.engine.name
    try:
        parsed_k = kernels.parse(kstr)
    except ValueError as exc:
        _append_unique(no_reasons, f"invalid kernel settings {kstr!r}: {exc}")
        return

    if engine_name == "vllm":
        for key in sorted(parsed_k):
            if key not in kernels.VLLM_KEYS and not key.startswith(kernels.PASS_PREFIX):
                _append_unique(no_reasons, f"vllm has no kernel setting {key!r}")
        cap = hw_view.gpu.compute_capability if hw_view.gpu is not None else None
        ver_for_rules = local_version or entry.engine.version
        refusal = kernels.vllm_refusal(parsed_k, entry.settings.kv_dtype, ver_for_rules, cap)
        if refusal:
            _append_unique(no_reasons, refusal)
        if "moecfg" in parsed_k and entry.moe_tables is not None:
            from rigtune import moe_tables

            if kernels.release(ver_for_rules, 2) != (0, 33):
                _append_unique(no_reasons, f"its MoE kernel table is staged through VLLM_TUNED_CONFIG_FOLDER as vLLM "
                                           f"0.33 reads it, and this machine has vLLM {ver_for_rules}")
            card = moe_tables.vllm_device_name(hw_view.gpu.name) if hw_view.gpu is not None else None
            for name in sorted(entry.moe_tables["files"]):
                parsed_t = moe_tables.parse_name(name)
                if parsed_t is not None and parsed_t.device != card:
                    _append_unique(no_reasons, f"its MoE kernel table is for {parsed_t.device}, and this card is "
                                               f"{card or 'not an NVIDIA GPU'}")
    elif engine_name == "sglang":
        for key in sorted(parsed_k):
            if key not in kernels.SGLANG_KEYS:
                _append_unique(no_reasons, f"sglang has no kernel setting {key!r}")
        if parsed_k.get("tc") == "0" and "tcmax" in parsed_k:
            _append_unique(no_reasons, "sglang refuses tcmax when tc=0")
    else:
        _append_unique(no_reasons, f"{engine_name} does not support kernel settings ({kstr!r})")

    kernel_refusal = backend.kernels_refusal(cfg, hw_view)  # type: ignore[attr-defined]
    if kernel_refusal:
        _append_unique(no_reasons, f"{engine_name} refuses kernel settings: {kernel_refusal}")


def _check_backend_capabilities(
    entry: HubEntry,
    hw: HardwareDescriptor,
    used_gpus: List[GPUInfo],
    local_version: Optional[str],
    local_libs: Dict[str, str],
    no_reasons: List[str],
    close_reasons: List[str],
) -> None:
    """Delegate precision, KV cache, speculation, kernel, KV-tier, and known-failure checks to rigtune's backend."""
    try:
        cfg, _ = config_of(entry)
    except HubError as exc:
        _append_unique(no_reasons, str(exc))
        return

    try:
        backend = get_backend(entry.engine.name)
    except KeyError:
        _append_unique(no_reasons, f"unknown engine {entry.engine.name!r}")
        return

    # Deduplicate identical GPU profiles while checking EVERY distinct GPU in `used_gpus`.
    hw_views: List[HardwareDescriptor] = []
    if used_gpus:
        seen_sigs = set()
        for g in used_gpus:
            sig = (g.vendor, g.name, g.compute_capability, g.vram_total_bytes)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                hw_views.append(hw.model_copy(update={"gpus": [g]}))
    else:
        hw_views.append(hw)

    for hw_view in hw_views:
        # 1. Quantization support via backend.supported_quants(hw_view).
        if cfg.quant.lower() in PREQUANTIZED:
            _append_unique(
                no_reasons,
                f"pre-quantized precision {cfg.quant!r} loads weights from an unpinned external repository",
            )
        supported_quants = backend.supported_quants(hw_view)
        if supported_quants and not cfg.quant.startswith("ckpt-"):
            allowed_quants = set(supported_quants)
            if "bf16" in allowed_quants:
                # precisions(hw) chooses bf16 as the search default on Ampere+, while fp16 still runs.
                allowed_quants.add("fp16")
            if cfg.quant not in allowed_quants:
                _append_unique(
                    no_reasons,
                    f"{entry.engine.name} does not support quant {cfg.quant!r} on {hw_view.gpu.name if hw_view.gpu else 'this hardware'} "
                    f"(supported: {', '.join(supported_quants)})",
                )
        # VllmBackend.precisions() checks importlib.metadata for vllm version, which may be absent when
        # vllm lives in another environment or tests pass `versions=`; apply the same version rule here.
        if (
            entry.engine.name == "vllm"
            and cfg.quant == "fp8"
            and hw_view.gpu is not None
            and (8, 0) <= hw_view.gpu.cc < (8, 9)
        ):
            ver = _version_pair(local_version)
            if ver is not None and ver >= vllm_backend.FP8_ON_AMPERE_BROKEN_FROM:
                _append_unique(
                    no_reasons,
                    f"vllm {local_version} cannot run fp8 weights on Ampere (cc {hw_view.gpu.cc[0]}.{hw_view.gpu.cc[1]})",
                )

        # 2. KV cache dtype support via backend.kv_dtypes(hw_view).
        if cfg.kv_dtype != "auto":
            allowed_kv = list(backend.kv_dtypes(hw_view))
            kv_ok = cfg.kv_dtype in allowed_kv
            if not kv_ok and entry.engine.name == "vllm" and hw_view.gpu is not None:
                # VllmBackend.kv_dtypes() checks find_spec("flashinfer") in the current interpreter;
                # also honour flashinfer recorded in hw.backends["vllm"].libs.
                if (
                    cfg.kv_dtype == vllm_backend.AMPERE_FP8_KV
                    and hw_view.gpu.cc >= (8, 0)
                    and "flashinfer" in local_libs
                ):
                    kv_ok = True
                elif (
                    cfg.kv_dtype == vllm_backend.INT8_KV
                    and hw_view.gpu.cc >= (8, 9)
                    and (_version_pair(local_version) or (0, 0)) >= vllm_backend.INT8_KV_FROM
                ):
                    kv_ok = True
                    _append_unique(
                        close_reasons,
                        f"kv_dtype {cfg.kv_dtype!r} was not confirmed by local vllm probe; verify on launch",
                    )
            if not kv_ok:
                _append_unique(
                    no_reasons,
                    f"{entry.engine.name} does not support kv_dtype {cfg.kv_dtype!r} on this hardware",
                )

        # 3. Kernel settings compatibility & source refusals per GPU.
        _check_kernels_for_gpu(entry, backend, hw_view, cfg, local_version, no_reasons)

    # 4. Speculative decoding compatibility with this engine.
    _check_spec_support(entry, local_version, no_reasons, close_reasons)

    # 4b. Basic engine batch/prefill and physical KV lower-bound sanity checks.
    if entry.engine.name == "vllm" and cfg.prefill_budget is not None and cfg.prefill_budget < cfg.batch:
        _append_unique(
            no_reasons,
            f"vllm requires prefill_budget ({cfg.prefill_budget}) >= batch ({cfg.batch})",
        )
    is_llamacpp = entry.engine.name.startswith("llamacpp")
    if is_llamacpp:
        _append_unique(
            close_reasons,
            "llama.cpp resolves GGUF weights locally (schema 1 pins only the base model); "
            "weights may not be the measured GGUF file",
        )
    kv_frac = 1.0 if is_llamacpp else 0.25
    # Conservative 1 KiB/token lower bound. llama.cpp allocates ctx * batch slots up front, while paged
    # engines (vLLM, SGLang) only need room for active tokens — so defer paged engines to "close" and
    # let rigtune's real memory planner decide after pull.
    min_kv_bytes = int(cfg.ctx * cfg.batch * kv_frac * 1024)
    if entry.engine.name.endswith("-cpu"):
        pool_bytes = hw.cpu.ram_total_bytes
    else:
        pool_bytes = sum(g.vram_total_bytes for g in used_gpus[: max(1, cfg.tp)])
    if pool_bytes > 0 and min_kv_bytes > pool_bytes:
        if is_llamacpp:
            _append_unique(
                no_reasons,
                f"ctx={cfg.ctx} with batch={cfg.batch} exceeds physical memory lower bound for llama.cpp "
                f"(>= {min_kv_bytes / GiB:.0f} GiB KV > {pool_bytes / GiB:.0f} GiB available)",
            )
        else:
            _append_unique(
                close_reasons,
                f"large ctx={cfg.ctx} with batch={cfg.batch} on {entry.engine.name}; "
                "memory planner will verify exact KV fit",
            )

    # 5. Known engine failure combinations.
    failure = backend.known_failure(cfg)
    if failure:
        _append_unique(no_reasons, f"{entry.engine.name} known failure: {failure}")

    # 6. KV-cache tier (host RAM and disk) using rigtune's parse_kv_tier + backend rules.
    if entry.settings.kv_tier is not None:
        if entry.engine.name not in ("vllm", "sglang"):
            _append_unique(no_reasons, f"{entry.engine.name} does not support kv_tier")
        else:
            host_gib, disk_gib = parse_kv_tier(entry.settings.kv_tier)
            engines = max(1, min(entry.settings.replicas, len(hw.gpus) // max(1, cfg.tp)))
            tier_failed = False
            if cfg.tp > 1:
                _append_unique(
                    no_reasons,
                    f"{entry.engine.name} does not offer kv_tier with tensor parallelism (tp={cfg.tp})",
                )
                tier_failed = True
            if entry.engine.name == "sglang" and cfg.prefix_cache is False:
                _append_unique(
                    no_reasons,
                    "sglang's hierarchical KV cache refuses prefix_cache=False (--disable-radix-cache)",
                )
                tier_failed = True
            if host_gib > 0 and hw.cpu.ram_total_bytes > 0:
                reserve = backend.tier_host_reserve()
                # The tier alone: what an engine adds for a second model (tier_host_need) depends on that model's
                # config, which a pick does not carry. The launch checks it with the model at hand.
                need_bytes = engines * (host_gib * GiB + reserve)
                if hw.cpu.ram_total_bytes < need_bytes:
                    eng_note = f" across {engines} engines" if engines > 1 else ""
                    _append_unique(
                        no_reasons,
                        f"kv_tier={entry.settings.kv_tier!r} needs ~{need_bytes / GiB:.0f} GiB host RAM"
                        f"{eng_note} (including reserve); local machine has {hw.cpu.ram_total_bytes / GiB:.0f} GiB",
                    )
                    tier_failed = True
            if disk_gib > 0:
                if engines > 1:
                    _append_unique(
                        no_reasons,
                        f"kv_tier={entry.settings.kv_tier!r} disk tier is not supported across {engines} engines",
                    )
                    tier_failed = True
                else:
                    disk_refusal = backend.tier_disk_refusal()
                    if disk_refusal:
                        _append_unique(no_reasons, disk_refusal)
                        tier_failed = True
                    else:
                        mount_refusal = kvtier.refusal()
                        if mount_refusal:
                            _append_unique(no_reasons, mount_refusal)
                            tier_failed = True
                        else:
                            disk_budget = disk_tier_budget(kvtier.tier_root())
                            if disk_budget <= 0:
                                _append_unique(
                                    no_reasons,
                                    f"kv_tier={entry.settings.kv_tier!r} needs {disk_gib} GiB disk space, "
                                    "but free local disk space could not be verified",
                                )
                                tier_failed = True
                            elif disk_gib * GiB > disk_budget:
                                _append_unique(
                                    no_reasons,
                                    f"kv_tier={entry.settings.kv_tier!r} needs {disk_gib} GiB disk space; "
                                    f"local disk budget is {disk_budget / GiB:.0f} GiB",
                                )
                                tier_failed = True
            if not tier_failed:
                _append_unique(
                    close_reasons,
                    f"entry uses kv_tier={entry.settings.kv_tier!r}, sized for another host's RAM/disk",
                )


def fit(
    entry: HubEntry,
    hw: HardwareDescriptor,
    versions: Dict[str, str],
    *,
    allow_third_party_draft: bool = False,
) -> Fit:
    """Classify how `entry` fits `hw` and installed engine `versions`.

    `versions` overrides `hw.backend_version(engine)` when the engine key is present (useful for
    tests and explicit overrides). Unknown third-party draft models are refused ("no") unless
    `allow_third_party_draft=True`.
    """
    no_reasons: List[str] = []
    close_reasons: List[str] = []
    notes: List[str] = []

    # 1. Third-party draft policy (DECISIONS.md §1 #3).
    draft_problem = draft_publisher_problem(entry)
    if draft_problem and not allow_third_party_draft:
        no_reasons.append(draft_problem)

    # 2. Engine availability & version.
    engine_name = entry.engine.name
    if engine_name in versions:
        local_version: Optional[str] = versions[engine_name] or None
        engine_available = bool(local_version)
    else:
        engine_available = hw.backend_available(engine_name)
        local_version = hw.backend_version(engine_name)

    if not engine_available:
        no_reasons.append(f"{engine_name} is not installed on this machine")
    elif not local_version:
        close_reasons.append(
            f"local {engine_name} version is unknown (entry measured on {entry.engine.version})"
        )
    elif local_version != entry.engine.version:
        close_reasons.append(
            f"entry measured on {engine_name} {entry.engine.version}, local is {local_version}"
        )

    # 3. Engine libraries (rigtune.cache.LIBRARY_MATCH).
    local_backend_info = hw.backends.get(engine_name)
    local_libs = dict(local_backend_info.libs) if local_backend_info is not None else {}
    lib_changed, lib_patch = _compare_libs(entry.engine.libs, local_libs)
    if lib_changed:
        close_reasons.append(f"{engine_name} libraries differ ({', '.join(lib_changed)})")
    if lib_patch:
        notes.append(f"{engine_name} patch-level library difference ({', '.join(lib_patch)})")

    # 4. Hardware checks: CPU-only vs GPU entries (never let gpu_count == 0 skip GPU checks on a GPU engine).
    is_cpu_entry = engine_name.endswith("-cpu")
    used_gpus: List[GPUInfo] = []
    if is_cpu_entry:
        if engine_name == "vllm-cpu" and not hw.cpu.avx512:
            _append_unique(no_reasons, "vllm-cpu requires CPU AVX-512 support")
    else:
        if not hw.gpus:
            _append_unique(
                no_reasons, f"entry requires {entry.settings.tp} GPU(s), but this machine has none"
            )
        else:
            need_tp = max(1, entry.settings.tp)
            need_total = need_tp * max(1, entry.settings.replicas)
            if len(hw.gpus) < need_tp:
                _append_unique(
                    no_reasons,
                    f"entry requires tp={need_tp} GPUs, but this machine has {len(hw.gpus)}",
                )
            elif len(hw.gpus) < need_total:
                # rigtune pull measures a pick as published, so `pull OWNER/MODEL` must go on to one that fits here.
                _append_unique(
                    no_reasons,
                    f"entry used {need_total} GPUs (tp={need_tp}, replicas={entry.settings.replicas}); "
                    f"this machine has {len(hw.gpus)} GPU(s), too few to run it as published",
                )

            used_gpus = hw.gpus[: min(len(hw.gpus), need_total)]
            entry_cc = entry.hardware.compute_capability
            entry_gpu_norm = entry.hardware.gpu_name.strip().lower()
            for gpu in used_gpus:
                if gpu.vendor != entry.hardware.gpu_vendor:
                    _append_unique(
                        no_reasons,
                        f"entry is for {entry.hardware.gpu_vendor} GPUs, local GPU {gpu.index} is {gpu.vendor}",
                    )

                local_cc = gpu.compute_capability
                if local_cc is not None and entry_cc is not None:
                    if local_cc[0] != entry_cc[0]:
                        _append_unique(
                            no_reasons,
                            f"entry is for compute capability {entry_cc[0]}.{entry_cc[1]}, "
                            f"local GPU {gpu.index} ({gpu.name}) is {local_cc[0]}.{local_cc[1]}",
                        )
                    elif local_cc != entry_cc:
                        _append_unique(
                            close_reasons,
                            f"compute capability differs on GPU {gpu.index} "
                            f"({entry_cc[0]}.{entry_cc[1]} -> {local_cc[0]}.{local_cc[1]})",
                        )

                gpu_vram_gib = gpu.vram_total_bytes / GiB
                if entry.hardware.vram_gib > 0 and abs(gpu_vram_gib - entry.hardware.vram_gib) > 1.0:
                    # Leave exact OOM/fit judgement to rigtune's memory planner rather than guessing a VRAM cutoff.
                    _append_unique(
                        close_reasons,
                        f"GPU {gpu.index} VRAM differs ({entry.hardware.vram_gib} GiB -> {gpu_vram_gib:.0f} GiB); "
                        "memory planner will verify fit",
                    )

                if gpu.name.strip().lower() != entry_gpu_norm:
                    _append_unique(
                        close_reasons,
                        f"GPU {gpu.index} model differs ({entry.hardware.gpu_name} -> {gpu.name})",
                    )

            if need_tp > 1 and entry.hardware.interconnect != "unknown":
                local_ic = _local_interconnect(hw, need_tp)
                if local_ic != "unknown" and local_ic != entry.hardware.interconnect:
                    _append_unique(
                        close_reasons,
                        f"multi-GPU interconnect differs ({entry.hardware.interconnect} -> {local_ic})",
                    )

    # 5. Backend capability, speculation, kernels, kv_tier, known_failure, and config_of checks.
    _check_backend_capabilities(entry, hw, used_gpus, local_version, local_libs, no_reasons, close_reasons)

    if no_reasons:
        return Fit(level="no", reasons=no_reasons)
    if close_reasons:
        return Fit(level="close", reasons=close_reasons + notes)
    return Fit(level="same", reasons=notes)
