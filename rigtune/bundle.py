"""Carry a calibrated pick, and the caches that start it warm, to another machine with the same GPU.

A bundle is a tar file of three parts: `profile.json`, the profile as calibrated; `kernel-cache/`, rigtune's kernel
cache (paths.kernel_cache_dir: Triton's kernels, vLLM's compile and AOT caches and startup plans, FlashInfer's
kernels); and `rigtune-bundle.json`, a manifest of what the bundle is for and the sha256 of every file. On a fresh
A100, these caches started Qwen3.5-9B's pick in 140 s against 280 s cold (benchmarks/sessions/2026-11/
modal-warm-serve).

Importing checks the profile against the machine as `rigtune serve --profile` does (cache.portable_problems),
extracts only regular files and directories inside the kernel cache, never overwrites a file already there, and
checks each file it writes against the manifest. Compiled caches can hold the exporting machine's paths, so a bundle
is meant for machines its owner controls.

A pick that stages a fused-MoE kernel table (kernels `moecfg`, rigtune.moe_tables) also carries `moe-tables.json`:
the set as data only (moe_tables.transport_record), a sibling card's shipped table by name and sha256, rebuilt from
the importing machine's own vLLM, and a tuned table as checked rows. A bundle of any other pick has no such member.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional

from rigtune import __version__, paths
from rigtune.models import HardwareDescriptor, Profile

MANIFEST = "rigtune-bundle.json"
PROFILE = "profile.json"
CACHE = "kernel-cache"
MOE_TABLES = "moe-tables.json"
MAX_MOE_RECORD_BYTES = 256 * 1024
SCHEMA = 1


class BundleError(RuntimeError):
    """A bundle that cannot be written or read."""


@dataclass
class ImportResult:
    profile: Profile
    written: int = 0  # cache files extracted
    kept: int = 0  # cache files already present, left as they were
    refusals: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_files(root: Path) -> Dict[str, Path]:
    """Every regular file under `root`, by its POSIX path relative to it. Links are left out: a cache holds none,
    and one could point anywhere on the importing machine."""
    out: Dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            out[p.relative_to(root).as_posix()] = p
    return out


def manifest_for(profile: Profile, files: Dict[str, str], cache_bytes: int) -> dict:
    """What the bundle was made from: enough to say, before extracting, whether it can start warm here."""
    recorded = profile.hardware.backends.get(profile.backend)
    return {
        "schema": SCHEMA,
        "rigtune": __version__,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"id": profile.model_id, "revision": profile.model_revision},
        "engine": {"name": profile.backend, "version": profile.backend_version,
                   "libs": dict(recorded.libs) if recorded is not None else {}},
        "gpus": [{"name": g.name, "compute_capability": g.compute_capability,
                  "vram_gib": round(g.vram_total_bytes / 2**30)} for g in profile.hardware.gpus],
        "config": profile.config.key(),
        "cache_bytes": cache_bytes,
        "files": files,
    }


def export(profile: Profile, out: Path, cache_dir: Optional[Path] = None) -> dict:
    """Write `profile` and the kernel cache to the tar file `out` (gzipped when its name ends in .gz). Returns the
    manifest."""
    cache_dir = cache_dir if cache_dir is not None else paths.kernel_cache_dir()
    if cache_dir is None:
        raise BundleError("RIGTUNE_KERNEL_CACHE is off, so there is no kernel cache to bundle")
    files = _cache_files(cache_dir) if cache_dir.is_dir() else {}
    out = out.resolve()
    files = {rel: p for rel, p in files.items() if p.resolve() != out}  # a bundle written into the cache itself
    digests = {rel: _sha256(p) for rel, p in files.items()}
    manifest = manifest_for(profile, digests, sum(p.stat().st_size for p in files.values()))
    members = [(MANIFEST, json.dumps(manifest, indent=1).encode()), (PROFILE, profile.model_dump_json(indent=1).encode())]
    moe = _moe_set(profile)
    if moe is not None:
        from rigtune import moe_tables

        try:
            record = moe_tables.transport_record(moe)
        except ValueError as exc:
            raise BundleError(f"this pick stages an MoE kernel table that cannot be carried: {exc}") from None
        members.append((MOE_TABLES, json.dumps(record, sort_keys=True, indent=1).encode()))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz" if out.name.endswith(".gz") else "w") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), int(time.time()), 0o644
            tar.addfile(info, io.BytesIO(data))
        for rel, p in files.items():
            tar.add(p, arcname=f"{CACHE}/{rel}", recursive=False)
    return manifest


def _moe_set(profile: Profile) -> Optional[str]:
    """The MoE table set a profile's config stages (kernels `moecfg`), or None."""
    from rigtune import kernels

    return kernels.parse(profile.config.kernels).get("moecfg") if profile.config.kernels else None


def _moe_record(tar: tarfile.TarFile) -> Optional[object]:
    """The bundle's MoE table record as parsed JSON, or None when it has none."""
    try:
        info = tar.getmember(MOE_TABLES)
    except KeyError:
        return None
    if not info.isfile() or info.size > MAX_MOE_RECORD_BYTES:
        raise BundleError(f"refused: {MOE_TABLES!r} in the bundle is not a regular file of at most "
                          f"{MAX_MOE_RECORD_BYTES} bytes")
    try:
        return json.loads(tar.extractfile(info).read())  # type: ignore[union-attr]
    except (ValueError, RecursionError) as exc:  # nesting too deep for the parser is not a record either
        raise BundleError(f"refused: {MOE_TABLES!r} is not JSON ({type(exc).__name__})") from None


def _member_path(member: tarfile.TarInfo) -> PurePosixPath:
    """A member's path, refused unless it is a plain relative path: no absolute path, drive or `..`."""
    path = PurePosixPath(member.name)
    if path.is_absolute() or ".." in path.parts or ":" in member.name or "\\" in member.name:
        raise BundleError(f"refused: the bundle holds an unsafe path, {member.name!r}")
    return path


def read(bundle: Path) -> tuple:
    """(manifest, profile) from a bundle, without extracting its cache."""
    try:
        with tarfile.open(bundle) as tar:
            for name in (MANIFEST, PROFILE):
                info = tar.getmember(name)
                if not info.isfile():
                    raise BundleError(f"refused: {name!r} in the bundle is not a regular file")
            manifest = json.loads(tar.extractfile(MANIFEST).read())  # type: ignore[union-attr]
            profile = Profile.model_validate_json(tar.extractfile(PROFILE).read())  # type: ignore[union-attr]
    except BundleError:
        raise
    except (OSError, KeyError, ValueError, tarfile.TarError, AttributeError) as exc:
        raise BundleError(f"{bundle} is not a rigtune bundle: {exc}") from None
    if not isinstance(manifest, dict):
        raise BundleError(f"{bundle} is not a rigtune bundle: manifest must be a JSON object")
    if manifest.get("schema") != SCHEMA:
        raise BundleError(f"{bundle} is a bundle of schema {manifest.get('schema')}; this rigtune reads {SCHEMA}")
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in files.items()):
        raise BundleError(f"{bundle} is not a rigtune bundle: manifest files must map paths to hex digests")
    return manifest, profile


def import_(bundle: Path, hw: HardwareDescriptor, cache_dir: Optional[Path] = None) -> ImportResult:
    """Check `bundle` against this machine and, unless it is refused, extract its cache into the kernel cache.
    Nothing is extracted when it is refused."""
    from rigtune.cache import portable_problems

    manifest, profile = read(bundle)
    moe = _moe_set(profile)
    with tarfile.open(bundle) as tar:
        record = _moe_record(tar)
    moe_files = None
    if record is not None or moe is not None:
        from rigtune import moe_tables

        if record is None or moe is None or not isinstance(record, dict) or record.get("set") != moe:
            raise BundleError(f"refused: the bundle's {MOE_TABLES!r} does not match its pick's MoE table set")
        if hw.gpu is None:  # a table is for one card: with none to check against, none is accepted
            return ImportResult(profile=profile, refusals=["its MoE kernel table is for a GPU, and this machine has no "
                                                           "GPU"])
        device = moe_tables.vllm_device_name(hw.gpu.name)
        try:
            moe_files = moe_tables.check_transport(record, device)
        except ValueError as exc:
            return ImportResult(profile=profile, refusals=[f"its MoE kernel table cannot be used here: {exc}"])
    refusals, warnings = portable_problems(profile, hw, carried_moe=moe if moe_files is not None else None)
    result = ImportResult(profile=profile, refusals=refusals, warnings=warnings)
    if refusals:
        return result
    if moe_files is not None:
        from rigtune import moe_tables

        moe_tables.save(*moe_files)
    cache_dir = cache_dir if cache_dir is not None else paths.kernel_cache_dir()
    if cache_dir is None:
        raise BundleError("RIGTUNE_KERNEL_CACHE is off, so there is no kernel cache to import into")
    digests: Dict[str, str] = manifest.get("files", {})
    root = cache_dir.resolve()
    with tarfile.open(bundle) as tar:
        planned = []  # every member is checked and verified before any is committed, so a refusal leaves nothing behind
        seen = set()
        for member in tar.getmembers():
            path = _member_path(member)
            if path.parts[:1] != (CACHE,) or len(path.parts) < 2:
                if member.name in (MANIFEST, PROFILE, MOE_TABLES):
                    if not member.isfile():
                        raise BundleError(f"refused: {member.name!r} in the bundle is not a regular file")
                    continue
                raise BundleError(f"refused: the bundle holds {member.name!r}, outside {CACHE}/")
            if member.isdir():
                continue
            if not member.isfile():
                raise BundleError(f"refused: {member.name!r} in the bundle is not a regular file")
            rel = PurePosixPath(*path.parts[1:]).as_posix()
            if rel in seen:
                raise BundleError(f"refused: duplicate entry {member.name!r} in the bundle")
            seen.add(rel)
            if rel not in digests:
                raise BundleError(f"refused: {member.name!r} is not in the bundle's manifest")
            dest = (root / rel).resolve()
            if root not in dest.parents:
                raise BundleError(f"refused: {member.name!r} would be written outside the kernel cache")
            planned.append((member, rel, dest))
        staged: List[tuple] = []
        root.mkdir(parents=True, exist_ok=True)
        try:
            for member, rel, dest in planned:
                src = tar.extractfile(member)
                if src is None:
                    raise BundleError(f"refused: {member.name!r} could not be read")
                fd, tmp_name = tempfile.mkstemp(dir=root, prefix=".rigtune-import-", suffix=".tmp")
                tmp = Path(tmp_name)
                h = hashlib.sha256()
                try:
                    with os.fdopen(fd, "wb") as fh:
                        for chunk in iter(lambda: src.read(1 << 20), b""):
                            h.update(chunk)
                            fh.write(chunk)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
                if h.hexdigest() != digests[rel]:
                    tmp.unlink(missing_ok=True)
                    raise BundleError(f"refused: {member.name!r} does not match the bundle's manifest")
                staged.append((tmp, dest))
            for tmp, dest in staged:
                if dest.exists():
                    tmp.unlink(missing_ok=True)
                    result.kept += 1
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(tmp, dest)
                    tmp.unlink(missing_ok=True)
                    result.written += 1
                except FileExistsError:
                    tmp.unlink(missing_ok=True)
                    result.kept += 1
                except OSError:
                    if dest.exists():
                        tmp.unlink(missing_ok=True)
                        result.kept += 1
                    else:
                        tmp.replace(dest)
                        result.written += 1
        finally:
            for tmp, _ in staged:
                tmp.unlink(missing_ok=True)
    return result
