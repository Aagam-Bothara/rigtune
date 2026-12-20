"""Profile cache: ~/.rigtune/profiles/<hardware_hash>/<model_id>/<objective>.json"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from rigtune import paths
from rigtune.hardware import hardware_hash
from rigtune.hfconfig import snapshot_revision
from rigtune.models import HardwareDescriptor, ModelSpec, Profile, is_flags_file_flag, is_trust_remote_code_flag

logger = logging.getLogger(__name__)

# How much of each engine library's version must match for a cached profile to be reused: torch, transformers and
# tokenizers change kernels and model code in minor releases, and a patch release only reuses with a note. FlashInfer
# ships the attention kernels themselves, so any release of it can change what was measured. A library not listed
# here is compared exactly.
LIBRARY_MATCH: Dict[str, Optional[int]] = {"torch": 2, "transformers": 2, "tokenizers": 2, "flashinfer": None}


def rigtune_home() -> Path:
    return paths.home()


def profiles_dir() -> Path:
    return rigtune_home() / "profiles"


def logs_dir() -> Path:
    return rigtune_home() / "logs"


_EXTRA_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_UNSAFE_PORTABLE_EXTRA = frozenset({
    "trust_remote_code", "host", "port", "api_key", "admin_api_key", "hf_token", "token",
    "ssl_keyfile", "ssl_certfile", "ssl_ca_certs", "ssl_keyfile_password",
})


def _looks_local_path(p: str) -> bool:
    """True for POSIX absolute, Windows drive/UNC absolute, or relative dot paths on any OS."""
    return (os.path.isabs(p) or p.startswith(("/", "\\", "."))
            or (len(p) >= 2 and p[0].isalpha() and p[1] == ":"))


def _safe_token(text: str) -> str:
    s = str(text).replace("/", "_").replace("\\", "_").replace(":", "_")
    if ".." in s:
        return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]
    return s


def _ensure_under(root: Path, target: Path) -> Path:
    """`target`, refused unless it lies inside `root`. Compared as normalised absolute paths (`..` folded in), not
    through the filesystem: resolving a directory another process is creating at that moment can give another form
    of the same path on Windows, which made a profile inside the cache look outside it."""
    base = os.path.normcase(os.path.abspath(root))
    full = os.path.normcase(os.path.abspath(target))
    try:
        inside = full != base and os.path.commonpath([base, full]) == base
    except ValueError:  # on another drive
        inside = False
    if not inside:
        raise ValueError(f"path {target} escapes {root}")
    return target


def profile_path(hw_hash: str, model: ModelSpec, objective: str, workload: str = "default",
                 power: str = "off", phases: str = "unified", options: Optional[Dict[str, str]] = None) -> Path:
    name = _safe_token(objective if workload == "default" else f"{objective}-{workload}")
    if power != "off":
        name += f"-power-{_safe_token(power)}"
    if phases != "unified":
        name += f"-phases-{_safe_token(phases)}"
    for k in sorted(options or {}):
        name += f"-{_safe_token(k)}-{_safe_token(str(options[k]))}"
    if model.revision is not None:  # an explicitly requested revision (ModelSpec.revision) is its own profile
        name += "-rev-" + hashlib.sha256(model.revision.encode()).hexdigest()[:16]
    if model.trust_remote_code:  # a profile that runs the repository's code is never reused without the flag
        name += "-trust-remote-code"
    root = profiles_dir()
    return _ensure_under(root, root / _safe_token(hw_hash) / model.safe_id / f"{name}.json")


def _trusts_remote_code(profile: Profile) -> bool:
    """Whether any of a profile's prepared models was calibrated with --trust-remote-code."""
    models = [profile.prepared, *profile.prepared_all.values()]
    return any(pm is not None and pm.spec.trust_remote_code for pm in models)


def save(profile: Profile, requested: Optional[ModelSpec] = None) -> Path:
    """Write the profile where `load` looks for it: under the revision the user asked for.

    `requested` is the model as the user named it. A verified-drafts calibration pins `prepared.spec.revision` to
    the commit it checked, and a profile filed under that pin would never be found by the next request, which
    names no commit; the pin is recorded in the profile (`model_revision`) and compared on reuse instead. Without
    `requested` the prepared model's revision is used, which is the requested one whenever nothing was pinned, so
    profiles calibrated without verified drafts keep the names they always had."""
    if requested is not None:
        revision, trusting = requested.revision, requested.trust_remote_code
    else:
        revision = profile.prepared.spec.revision if profile.prepared is not None else None
        trusting = _trusts_remote_code(profile)
    path = profile_path(profile.hardware_hash,
                        ModelSpec(hf_id=profile.model_id, revision=revision, trust_remote_code=trusting),
                        profile.objective, profile.workload, profile.power_mode, profile.phases, profile.options)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A staging file of its own per writer, so two saves of one profile never replace each other's half-written
    # file. Its name is short and fixed in length, so a long profile name cannot push it past Windows' MAX_PATH.
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    tmp = Path(staged)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(profile.model_dump_json(indent=2))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    logger.info("saved profile %s", path)
    return path


def load(hw: HardwareDescriptor, model: ModelSpec, objective: str, workload: str = "default",
         power: str = "off", phases: str = "unified", options: Optional[Dict[str, str]] = None) -> Optional[Profile]:
    """Return a cached profile if present and still valid for this hardware + backend version."""
    path = profile_path(hardware_hash(hw), model, objective, workload, power, phases, options)
    if not path.exists():
        return None
    try:
        profile = Profile.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("ignoring unreadable profile %s: %s", path, exc)
        return None
    if _trusts_remote_code(profile) != model.trust_remote_code:
        # Filed under the other name by an older rigtune: never launch remote code this run did not ask for.
        logger.info("cached profile %s trust_remote_code, this run does not; recalibrating",
                    "was calibrated with" if _trusts_remote_code(profile) else "was calibrated without")
        return None
    reason = invalid_reason(profile, hw) or revision_reason(profile, model)
    if reason:
        logger.info("cached profile invalid (%s); recalibrating", reason)
        return None
    for note in reuse_notes(profile, hw, model):
        logger.info("reusing the cached profile: %s", note)
    return profile


def parallel_error(profile: Profile, hw: HardwareDescriptor) -> Optional[str]:
    """Check the active layout, including a different row selected for a traffic mix."""
    from rigtune.parallel import VERSIONS, validate_parallel

    cfg = profile.config
    if cfg.dcp == cfg.attn_dp == 1:
        return None
    from rigtune.layout import split_devices

    label = "DCP" if cfg.dcp > 1 else "attention DP"
    devices = split_devices(hw, cfg.tp)
    if not devices:
        return f"{label} needs {cfg.tp} visible Ampere or newer NVIDIA GPUs"
    if cfg.quant in ("fp8", "ckpt-fp8") and any(g.cc < (8, 9) for g in devices):
        return f"{label} with FP8 needs compute capability 8.9 or newer on every selected GPU"
    recorded = profile.split_vram_bytes
    if recorded is None:
        # An old profile has only the probe's order. Require capacity for any
        # possible original group, including the largest cards in the probe.
        recorded = sorted((g.vram_total_bytes for g in profile.hardware.gpus if g.vendor == "nvidia"), reverse=True)
    before = sorted(_vram_step(size) for size in recorded[:cfg.tp])
    now = sorted(_vram_step(g.vram_total_bytes) for g in devices)
    if len(before) != cfg.tp or not before[0] or any(n < b for n, b in zip(now, before)):
        return f"{label} needs at least the GPU memory of the calibrated group. Check CUDA_VISIBLE_DEVICES."
    if (profile.backend not in VERSIONS or hw.backend_version(profile.backend) != VERSIONS[profile.backend]
            or cfg.backend != profile.backend or profile.backend_version != VERSIONS[profile.backend]):
        return f"{label} requires a verified engine version"
    if profile.replicas != 1 or profile.disagg or not profile.prepared:
        return f"{label} requires one prepared engine"
    try:
        validate_parallel(cfg, profile.prepared.arch)
    except ValueError as exc:
        return str(exc)
    return None


def invalid_reason(profile: Profile, hw: HardwareDescriptor) -> Optional[str]:
    if profile.hardware_hash != hardware_hash(hw):
        return "hardware changed"
    if why := parallel_error(profile, hw):
        return why
    current = hw.backend_version(profile.backend)
    if profile.backend_version != current:
        return f"{profile.backend} version changed ({profile.backend_version} -> {current})"
    if not hw.backend_available(profile.backend):
        return f"{profile.backend} no longer available"
    changed, _ = library_changes(profile, hw)
    if changed:
        return f"{profile.backend} libraries changed ({', '.join(changed)})"
    old = [(g.driver_version, g.cuda_version) for g in profile.hardware.gpus]
    new = [(g.driver_version, g.cuda_version) for g in hw.gpus]
    if old != new:
        return f"GPU driver or CUDA version changed ({_drivers(old)} -> {_drivers(new)})"
    return None


def _vram_step(size: int) -> int:
    """Compare capacities at the same resolution as hardware_hash, including reordered GPUs."""
    return size // (256 * 1024 * 1024)


def _gpu_shape(g) -> Tuple[str, str, Optional[Tuple[int, int]], int]:
    """What hardware_hash keys a GPU by: vendor, name, compute capability, and VRAM in 256 MiB steps."""
    return g.vendor, g.name, g.compute_capability, _vram_step(g.vram_total_bytes)


def _gpu_text(g) -> str:
    return f"{g.name} ({g.vram_total_bytes / 2**30:.0f} GiB)"


def in_cache(path: Path) -> bool:
    """Whether `path` is a file in this machine's own profile cache (profiles_dir), where serving by model name
    finds a profile as well."""
    try:
        return Path(path).resolve().is_relative_to(profiles_dir().resolve())
    except OSError:
        return False


def _staged_moe(profile: Profile) -> Optional[str]:
    from rigtune import kernels

    return kernels.parse(profile.config.kernels).get("moecfg") if profile.config.kernels else None


def portable_problems(profile: Profile, hw: HardwareDescriptor,
                      own_trusting: bool = False, carried_moe: Optional[str] = None) -> Tuple[List[str], List[str]]:
    """Whether a profile calibrated on another machine can be served on this one (`rigtune serve --profile`):
    (reasons to refuse, warnings).

    A machine's own cache refuses a profile after any hardware change, its CPU and RAM included, and after any
    driver change (invalid_reason). That is right for a cache, which can recalibrate, and too strict for a pick
    carried to another machine with the same GPU, where what the GPU work depends on must match: the GPUs, the engine
    and its libraries, and a model it can load. A pick that leans on the host (a KV-cache tier sized for its RAM,
    llama.cpp layers on its CPU, a CPU-only engine) is refused when the host differs; otherwise a different CPU, RAM,
    driver or CUDA is a warning. A profile that runs a repository's own code (trust_remote_code, in its model or in
    its flags, any spelling) is always refused: what it would load is the file's to say, so it is calibrated on the
    machine that runs it, with the flag."""
    refuse: List[str] = []
    warn: List[str] = []
    moe = _staged_moe(profile)
    if moe is not None and moe != carried_moe:  # `carried_moe`: a bundle that brings the set with it
        from rigtune import moe_tables

        try:
            here = moe_tables.load(moe) is not None
        except ValueError:
            here = False
        if not here:
            refuse.append(f"it stages MoE kernel table set {moe}, which is not on this machine; carry the pick with "
                          "`rigtune bundle export` and `rigtune bundle import`")
    old_cpu, new_cpu = profile.hardware.cpu, hw.cpu
    cpu_differs = (old_cpu.model_name, old_cpu.physical_cores) != (new_cpu.model_name, new_cpu.physical_cores)
    ram_differs = old_cpu.ram_total_bytes // 2**30 != new_cpu.ram_total_bytes // 2**30
    if profile.disagg is not None:
        refuse.append("it serves disaggregated prefill and decode on fixed GPUs; calibrate it on this machine")
    need = max(1, profile.config.tp or 1) * max(1, profile.replicas)  # replicas of tensor-parallel engines too
    old_gpus, new_gpus = profile.hardware.gpus[:need], hw.gpus[:need]
    if old_gpus and len(new_gpus) < len(old_gpus):
        refuse.append(f"it needs {len(old_gpus)} GPU(s) and this machine has {len(hw.gpus)}")
    for old, new in zip(old_gpus, new_gpus):
        if _gpu_shape(old) != _gpu_shape(new):
            refuse.append(f"it was calibrated on {_gpu_text(old)} and this machine has {_gpu_text(new)}")
    if not hw.backend_available(profile.backend):
        refuse.append(f"{profile.backend} is not installed here")
    elif profile.backend_version != hw.backend_version(profile.backend):
        refuse.append(f"it was calibrated on {profile.backend} {profile.backend_version} and this machine has "
                      f"{hw.backend_version(profile.backend)}")
    changed, _ = library_changes(profile, hw)
    if changed:
        refuse.append(f"{profile.backend}'s libraries differ ({', '.join(changed)})")
    if why := parallel_error(profile, hw):
        refuse.append(why)
    cfg, prepared = profile.config, profile.prepared
    host = []
    if cfg.kv_tier is not None:
        host.append(f"its {cfg.kv_tier} KV-cache tier was sized for that machine's host memory")
    if not old_gpus or profile.backend.endswith("-cpu"):
        host.append("it runs on the CPU")
    if (cfg.n_gpu_layers is not None and prepared is not None and prepared.arch is not None
            and cfg.n_gpu_layers < prepared.arch.num_layers):
        host.append(f"it keeps {prepared.arch.num_layers - cfg.n_gpu_layers} layers on the CPU")
    if host and (cpu_differs or ram_differs):
        refuse.extend(f"{why}, and this machine's CPU or RAM differs" for why in host)
    if cfg.extra:
        bad_keys = [k for k in sorted(cfg.extra)
                    if not _EXTRA_KEY_RE.match(k) or k.replace("-", "_").lower() in _UNSAFE_PORTABLE_EXTRA
                    or is_trust_remote_code_flag(k) or is_flags_file_flag(k)]
        if bad_keys:
            refuse.append(f"its extra flags include {', '.join(bad_keys)}, which --profile does not allow")
    # A profile that runs the model repository's own code is refused unless it is this machine's own, served from
    # its cache with --trust-remote-code (`own_trusting`), as serving by model name would serve it: one shared or
    # copied in never turns that code on.
    if _trusts_remote_code(profile) and not own_trusting:
        refuse.append("it runs the model repository's own code (trust_remote_code); calibrate it on this machine "
                      "with --trust-remote-code, and serve it from this machine's cache with --trust-remote-code")
    if prepared is not None:
        if prepared.spec.hf_id.lower() != profile.model_id.lower():
            refuse.append(f"its prepared model ({prepared.spec.hf_id}) does not match {profile.model_id}")
        local = [p for p in (prepared.hf_path, *prepared.gguf_paths.values(), *prepared.hf_paths.values(),
                             *prepared.draft_paths.values())
                 if p and _looks_local_path(p) and not Path(p).exists()]
        refuse.extend(f"its model files are at {p}, which this machine does not have" for p in local)
    if not host:
        if cpu_differs:
            warn.append(f"calibrated with a {old_cpu.model_name} ({old_cpu.physical_cores} cores), served on a "
                        f"{new_cpu.model_name} ({new_cpu.physical_cores} cores)")
        if ram_differs:
            warn.append(f"calibrated with {old_cpu.ram_total_bytes / 2**30:.0f} GiB of RAM, served with "
                        f"{new_cpu.ram_total_bytes / 2**30:.0f} GiB")
    old_drv = [(g.driver_version, g.cuda_version) for g in old_gpus]
    new_drv = [(g.driver_version, g.cuda_version) for g in new_gpus]
    if old_drv != new_drv:
        warn.append(f"GPU driver or CUDA differs ({_drivers(old_drv)} -> {_drivers(new_drv)})")
    return refuse, warn


def _drivers(pairs: List[Tuple[Optional[str], Optional[str]]]) -> str:
    return ", ".join(f"driver {d or '?'} CUDA {c or '?'}" for d, c in dict.fromkeys(pairs)) or "no GPU"


def _release(version: str) -> Optional[Tuple[int, ...]]:
    m = re.match(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", version)
    return tuple(int(x) for x in m.groups() if x is not None) if m else None


def _local_tag(version: str) -> str:
    """PEP 440 local version tag (e.g. 'cu124' in '2.5.1+cu124'), or ''."""
    return version.partition("+")[2]


def library_changes(profile: Profile, hw: HardwareDescriptor) -> Tuple[List[str], List[str]]:
    """The winning engine's libraries that differ from calibration: (changes that invalidate the profile, changes
    that only earn a note), per LIBRARY_MATCH. Libraries are compared only when both sides recorded some: profiles
    and probes from before they were read, or an engine environment that could not be asked, record none."""
    recorded = profile.hardware.backends.get(profile.backend)
    present = hw.backends.get(profile.backend)
    old = recorded.libs if recorded is not None else {}
    new = present.libs if present is not None else {}
    if not old or not new:
        return [], []
    changed: List[str] = []
    patch: List[str] = []
    for name in sorted(set(old) | set(new)):
        a, b = old.get(name), new.get(name)
        if a == b:
            continue
        text = f"{name} {a or 'absent'} -> {b or 'absent'}"
        depth = LIBRARY_MATCH.get(name)
        ra, rb = (_release(a), _release(b)) if a and b else (None, None)
        same_local = (a is not None and b is not None and _local_tag(a) == _local_tag(b))
        if depth is not None and ra is not None and rb is not None and ra[:depth] == rb[:depth] and same_local:
            patch.append(text)
        else:
            changed.append(text)
    return changed, patch


def revision_reason(profile: Profile, model: ModelSpec) -> Optional[str]:
    """Set when the local snapshot of the model is no longer the commit the profile was calibrated on. Compared
    only when both are known; resolving the current commit never asks the Hub.

    A profile whose calibration pinned the model to a commit the request did not name (verified drafts) launches
    at that commit whatever the local `main` points at, so it is not compared: `rigtune recalibrate` moves it."""
    pinned = profile.prepared.spec.revision if profile.prepared is not None else None
    if pinned is not None and pinned != model.revision and re.fullmatch(r"[a-f0-9]{40}", pinned):
        return None
    current = snapshot_revision(model) if profile.model_revision else None
    if current is not None and current != profile.model_revision:
        return f"{model.hf_id} is now commit {current[:12]}, calibrated on {profile.model_revision[:12]}"
    return None


def reuse_notes(profile: Profile, hw: HardwareDescriptor, model: ModelSpec) -> List[str]:
    """What a reused profile cannot vouch for: patch-level library changes, and a model commit that cannot be
    resolved offline."""
    _, patch = library_changes(profile, hw)
    notes = [f"{profile.backend} libraries changed at patch level only ({', '.join(patch)})"] if patch else []
    if profile.model_revision and snapshot_revision(model) is None:
        notes.append(f"the current commit of {model.hf_id} cannot be resolved offline; calibrated on "
                     f"{profile.model_revision[:12]}")
    return notes


def delete(hw: HardwareDescriptor, model: ModelSpec, objective: Optional[str] = None,
           workload: str = "default") -> int:
    root = profiles_dir()
    base = _ensure_under(root, root / hardware_hash(hw) / model.safe_id)
    n = 0
    if objective:
        p = profile_path(hardware_hash(hw), model, objective, workload)
        if p.exists():
            p.unlink()
            n = 1
    elif base.exists():
        for p in base.glob("*.json"):
            p.unlink()
            n += 1
    return n


def iter_profiles() -> Iterator[Tuple[Path, Profile]]:
    root = profiles_dir()
    if not root.exists():
        return
    for path in sorted(root.glob("*/*/*.json")):
        try:
            yield path, Profile.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("skipping %s: %s", path, exc)


def list_profiles() -> List[Tuple[Path, Profile]]:
    return list(iter_profiles())


def pulled_from(profile: Profile) -> Optional[str]:
    """Where a profile `rigtune pull` saved came from, as its own note says it; None for one calibrated here. It holds
    somebody else's settings and two measurements, not a search, so it never stands in for a calibrated one."""
    if "pulled" not in profile.options:
        return None
    return next((n for n in profile.notes if n.startswith("pulled from ")), "pulled from the Hugging Face Hub")
