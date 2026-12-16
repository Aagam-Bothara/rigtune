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

from rigtune import cache, speculative
from rigtune.backends import get_backend
from rigtune.backends import vllm as vllm_backend
from rigtune.hub.entry import HubEntry, HubError, config_of
from rigtune.memory import HOST_TIER_RESERVE
from rigtune.models import GiB, HardwareDescriptor

FitLevel = Literal["same", "close", "no"]

_HOST_TIER_RE = re.compile(r"^host:(\d+)")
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


def _check_backend_capabilities(
    entry: HubEntry,
    hw: HardwareDescriptor,
    local_version: Optional[str],
    local_libs: Dict[str, str],
    no_reasons: List[str],
    close_reasons: List[str],
) -> None:
    """Delegate precision, KV cache, kernel, and known-failure checks to rigtune's backend."""
    try:
        cfg, _ = config_of(entry)
    except HubError as exc:
        no_reasons.append(str(exc))
        return

    try:
        backend = get_backend(entry.engine.name)
    except KeyError:
        no_reasons.append(f"unknown engine {entry.engine.name!r}")
        return

    # 1. Quantization support via backend.supported_quants(hw).
    supported_quants = backend.supported_quants(hw)
    if supported_quants and not cfg.quant.startswith("ckpt-"):
        allowed_quants = set(supported_quants)
        if "bf16" in allowed_quants:
            # precisions(hw) chooses bf16 as the search default on Ampere+, while fp16 still runs.
            allowed_quants.add("fp16")
        if cfg.quant not in allowed_quants:
            no_reasons.append(
                f"{entry.engine.name} does not support quant {cfg.quant!r} on this hardware "
                f"(supported: {', '.join(supported_quants)})"
            )
    # VllmBackend.precisions() checks importlib.metadata for vllm version, which may be absent when
    # vllm lives in another environment or tests pass `versions=`; apply the same version rule here.
    if (
        entry.engine.name == "vllm"
        and cfg.quant == "fp8"
        and hw.gpu is not None
        and (8, 0) <= hw.gpu.cc < (8, 9)
    ):
        ver = _version_pair(local_version)
        if ver is not None and ver >= vllm_backend.FP8_ON_AMPERE_BROKEN_FROM:
            no_reasons.append(
                f"vllm {local_version} cannot run fp8 weights on Ampere (cc {hw.gpu.cc[0]}.{hw.gpu.cc[1]})"
            )

    # 2. KV cache dtype support via backend.kv_dtypes(hw).
    if cfg.kv_dtype != "auto":
        allowed_kv = list(backend.kv_dtypes(hw))
        kv_ok = cfg.kv_dtype in allowed_kv
        if not kv_ok and entry.engine.name == "vllm" and hw.gpu is not None:
            # VllmBackend.kv_dtypes() checks find_spec("flashinfer") in the current interpreter;
            # also honour flashinfer recorded in hw.backends["vllm"].libs.
            if (
                cfg.kv_dtype == vllm_backend.AMPERE_FP8_KV
                and hw.gpu.cc >= (8, 0)
                and "flashinfer" in local_libs
            ):
                kv_ok = True
            elif (
                cfg.kv_dtype == vllm_backend.INT8_KV
                and hw.gpu.cc >= (8, 9)
                and (_version_pair(local_version) or (0, 0)) >= vllm_backend.INT8_KV_FROM
            ):
                kv_ok = True
                close_reasons.append(
                    f"kv_dtype {cfg.kv_dtype!r} was not confirmed by local vllm probe; verify on launch"
                )
        if not kv_ok:
            no_reasons.append(
                f"{entry.engine.name} does not support kv_dtype {cfg.kv_dtype!r} on this hardware"
            )

    # 3. Known engine failure combinations & kernel refusals.
    failure = backend.known_failure(cfg)
    if failure:
        no_reasons.append(f"{entry.engine.name} known failure: {failure}")

    kernel_refusal = backend.kernels_refusal(cfg, hw)
    if kernel_refusal:
        no_reasons.append(f"{entry.engine.name} refuses kernel settings: {kernel_refusal}")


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

    # 4. Hardware checks: CPU-only vs GPU entries.
    is_cpu_entry = engine_name.endswith("-cpu") or entry.hardware.gpu_count == 0
    if is_cpu_entry:
        if engine_name == "vllm-cpu" and not hw.cpu.avx512:
            no_reasons.append("vllm-cpu requires CPU AVX-512 support")
    else:
        if not hw.gpus:
            no_reasons.append(f"entry requires {entry.settings.tp} GPU(s), but this machine has none")
        else:
            need_tp = max(1, entry.settings.tp)
            need_total = need_tp * max(1, entry.settings.replicas)
            if len(hw.gpus) < need_tp:
                no_reasons.append(
                    f"entry requires tp={need_tp} GPUs, but this machine has {len(hw.gpus)}"
                )
            elif len(hw.gpus) < need_total:
                close_reasons.append(
                    f"entry used {need_total} GPUs (tp={need_tp}, replicas={entry.settings.replicas}); "
                    f"this machine has {len(hw.gpus)} GPU(s), so replicas will scale down"
                )

            used = hw.gpus[: min(len(hw.gpus), need_total)]
            first = used[0]
            if first.vendor != entry.hardware.gpu_vendor:
                no_reasons.append(
                    f"entry is for {entry.hardware.gpu_vendor} GPUs, local GPU is {first.vendor}"
                )

            local_cc = first.compute_capability
            entry_cc = entry.hardware.compute_capability
            if local_cc is not None and entry_cc is not None:
                if local_cc[0] != entry_cc[0]:
                    no_reasons.append(
                        f"entry is for compute capability {entry_cc[0]}.{entry_cc[1]}, "
                        f"local GPU is {local_cc[0]}.{local_cc[1]}"
                    )
                elif local_cc != entry_cc:
                    close_reasons.append(
                        f"compute capability differs ({entry_cc[0]}.{entry_cc[1]} -> "
                        f"{local_cc[0]}.{local_cc[1]})"
                    )

            local_vram_gib = min(g.vram_total_bytes for g in used) / GiB
            if entry.hardware.vram_gib > 0:
                if local_vram_gib < entry.hardware.vram_gib * 0.90:
                    no_reasons.append(
                        f"entry was measured on {entry.hardware.vram_gib} GiB VRAM; "
                        f"local GPU has {local_vram_gib:.0f} GiB"
                    )
                elif abs(local_vram_gib - entry.hardware.vram_gib) > 1.0:
                    close_reasons.append(
                        f"GPU VRAM differs ({entry.hardware.vram_gib} GiB -> {local_vram_gib:.0f} GiB)"
                    )

            if first.name.strip().lower() != entry.hardware.gpu_name.strip().lower():
                close_reasons.append(
                    f"GPU model differs ({entry.hardware.gpu_name} -> {first.name})"
                )

            if need_tp > 1 and entry.hardware.interconnect != "unknown":
                local_ic = _local_interconnect(hw, need_tp)
                if local_ic != "unknown" and local_ic != entry.hardware.interconnect:
                    close_reasons.append(
                        f"multi-GPU interconnect differs ({entry.hardware.interconnect} -> {local_ic})"
                    )

    # 5. Host KV-tier check.
    if entry.settings.kv_tier is not None:
        m = _HOST_TIER_RE.match(entry.settings.kv_tier)
        if m and hw.cpu.ram_total_bytes > 0:
            need_bytes = int(m.group(1)) * GiB + HOST_TIER_RESERVE
            if hw.cpu.ram_total_bytes < need_bytes:
                no_reasons.append(
                    f"kv_tier={entry.settings.kv_tier!r} needs ~{need_bytes / GiB:.0f} GiB host RAM "
                    f"(including reserve); local machine has {hw.cpu.ram_total_bytes / GiB:.0f} GiB"
                )
            else:
                close_reasons.append(
                    f"entry uses kv_tier={entry.settings.kv_tier!r}, sized for another host's RAM"
                )
        else:
            close_reasons.append(
                f"entry uses kv_tier={entry.settings.kv_tier!r}, sized for another host's RAM"
            )

    # 6. Backend capability, known_failure, kernels_refusal, and config_of checks.
    _check_backend_capabilities(entry, hw, local_version, local_libs, no_reasons, close_reasons)

    if no_reasons:
        return Fit(level="no", reasons=no_reasons)
    if close_reasons:
        return Fit(level="close", reasons=close_reasons + notes)
    return Fit(level="same", reasons=notes)
