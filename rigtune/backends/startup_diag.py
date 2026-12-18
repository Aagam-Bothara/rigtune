"""Passive cache-root and weight-loader diagnostics (Part J0).

Strictly read-only: never installs packages, starts a daemon, creates directories,
loads weights, or modifies the caller's environment.

Grounded in pinned engine sources:
- vLLM 0.33.0:
  - `vllm/utils/deep_gemm.py:281-285`: `DG_JIT_CACHE_DIR` defaults under `VLLM_CACHE_ROOT/deep_gemm`.
  - `vllm/model_executor/warmup/flashinfer_autotune_cache.py:41-54,114-123`: per-rank v1 store under
    `VLLM_CACHE_ROOT/flashinfer_autotune_cache` vs managed v2 store (`VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`
    or FlashInfer's default root).
  - `vllm/model_executor/model_loader/weight_utils.py:1394-1456`: InstantTensor loader.
- SGLang 0.5.23:
  - `sglang/srt/environ.py:1373-1387,2308-2336`: `SGLANG_CACHE_DIR` groups Triton, Inductor, CUDA NV,
    TileLang, FlashInfer workspace base, DeepGEMM (`SGLANG_DG_CACHE_DIR`), and CuTe AOT
    (`SGLANG_CUTE_AOT_CACHE_DIR`).
  - `sglang/srt/arg_groups/model_path_hook.py:264-287`: SGLang rejects explicit `--load-format ipc_cache`
    and uses `--weight-cache-mode client`.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rigtune.backends.facts import EngineFacts, _probe_env

LOADER_DISTS: Dict[str, str] = {
    "instanttensor": "instanttensor",
    "fastsafetensors": "fastsafetensors",
    "runai-model-streamer": "runai-model-streamer",
    "modelexpress": "modelexpress",
    "deep-gemm": "deep_gemm",
}

REMOTE_FS_TYPES = frozenset({
    "nfs", "nfs4", "lustre", "9p", "cifs", "smb3", "ceph", "glusterfs", "gpfs", "wekafs", "beegfs", "juicefs",
    "fuse.s3fs", "fuse.gcsfuse", "fuse.rclone", "fuse.sshfs", "fuse.juicefs",
})

_VERSIONS_SCRIPT = (
    "import importlib.metadata as m, json, sys\n"
    "out = {}\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        out[name] = m.version(name)\n"
    "    except Exception:\n"
    "        pass\n"
    "print(json.dumps(out))\n"
)


@dataclass(frozen=True)
class LoaderStatus:
    """Support status for one optional weight loader (`supported` | `unavailable` | `unknown`)."""

    name: str
    status: str  # "supported" | "unavailable" | "unknown"
    version: Optional[str] = None
    reason: str = ""

    def to_portable_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "version": self.version,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class LoaderDiagnostics:
    """Passive weight-loader inspection for one engine."""

    engine: str
    different_interpreter: Optional[bool]
    load_format_choices: Optional[List[str]]
    load_format_default: Optional[str]
    explicit_load_format: Optional[str]
    weight_cache_mode_choices: Optional[List[str]]
    explicit_weight_cache_mode: Optional[str]
    installed_packages: Dict[str, str]
    loaders: Dict[str, LoaderStatus]
    checkpoint_type: Optional[str] = None  # resolved only when model_path is given
    mount_fs: Optional[str] = None         # resolved only when model_path is given
    remote_mount_hint: Optional[bool] = None

    def to_portable_dict(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "different_interpreter": self.different_interpreter,
            "load_format_choices": list(self.load_format_choices) if self.load_format_choices is not None else None,
            "load_format_default": self.load_format_default,
            "explicit_load_format": self.explicit_load_format,
            "weight_cache_mode_choices": (
                list(self.weight_cache_mode_choices) if self.weight_cache_mode_choices is not None else None
            ),
            "explicit_weight_cache_mode": self.explicit_weight_cache_mode,
            "installed_packages": dict(self.installed_packages),
            "loaders": {k: v.to_portable_dict() for k, v in self.loaders.items()},
            "checkpoint_type": self.checkpoint_type,
            "mount_fs": self.mount_fs,
            "remote_mount_hint": self.remote_mount_hint,
        }


@dataclass(frozen=True)
class CacheRootDiag:
    """Passive status of one compiler/kernel cache root."""

    name: str
    env_var: str
    scope: str  # "rigtune_managed" | "user_override" | "engine_default" | "external_uncaptured"
    path: Optional[str]  # local path; omitted in portable reports
    exists: Optional[bool]
    populated: Optional[bool]
    note: str = ""

    def to_portable_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "env_var": self.env_var,
            "scope": self.scope,
            "exists": self.exists,
            "populated": self.populated,
            "note": self.note,
        }


@dataclass(frozen=True)
class CacheDiagnostics:
    """Passive inspection of all cache roots for one engine."""

    engine: str
    roots: List[CacheRootDiag]
    uncaptured_external_roots: List[str] = field(default_factory=list)
    note: str = "A populated cache directory does not establish a cache hit; require engine log confirmation."

    def to_portable_dict(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "roots": [r.to_portable_dict() for r in self.roots],
            "uncaptured_external_roots": list(self.uncaptured_external_roots),
            "note": self.note,
        }


@dataclass(frozen=True)
class EngineStartupProbe:
    """Combined passive J0 diagnostic for `rigtune probe --engines`."""

    engine: str
    loaders: LoaderDiagnostics
    caches: CacheDiagnostics

    def to_portable_dict(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "loaders": self.loaders.to_portable_dict(),
            "caches": self.caches.to_portable_dict(),
        }


def _norm_exe(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        return str(Path(path).resolve())
    except OSError:
        return os.path.normcase(os.path.abspath(path))


def _query_loader_versions(python: str, dists: Sequence[str]) -> Optional[Dict[str, str]]:
    """Query installed distribution versions in `python` without importing the packages."""
    if _norm_exe(python) == _norm_exe(sys.executable):
        out: Dict[str, str] = {}
        for dist in dists:
            try:
                out[dist] = importlib.metadata.version(dist)
            except Exception:
                pass
        return out
    try:
        proc = subprocess.run(
            [python, "-c", _VERSIONS_SCRIPT, *dists],
            capture_output=True,
            text=True,
            timeout=20,
            env=_probe_env(),
        )
        if proc.returncode != 0:
            return None
        lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
        data = json.loads(lines[-1]) if lines else {}
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else None
    except Exception:
        return None


def _extract_flag_value(args: Optional[Sequence[str]], option: str) -> Optional[str]:
    if not args:
        return None
    prefix = option + "="
    for i, tok in enumerate(args):
        if tok == option and i + 1 < len(args):
            return str(args[i + 1])
        if tok.startswith(prefix):
            return tok[len(prefix) :]
    return None


def _resolve_checkpoint_type(model_path: Path) -> str:
    """Classify local checkpoint weight files strictly via directory listing (never opens weights)."""
    try:
        if model_path.is_file():
            suf = model_path.suffix.lower()
            if suf == ".safetensors":
                return "safetensors"
            if suf == ".gguf":
                return "gguf"
            if suf in (".bin", ".pt", ".pth"):
                return "pytorch_bin"
            return "unknown"
        if not model_path.is_dir():
            return "unknown"
        names = [p.name.lower() for p in model_path.iterdir() if p.is_file()]
    except OSError:
        return "unknown"
    has_st = any(n.endswith(".safetensors") for n in names)
    has_gguf = any(n.endswith(".gguf") for n in names)
    has_bin = any(n.endswith((".bin", ".pt", ".pth")) and "tokenizer" not in n for n in names)
    found = [k for k, ok in (("safetensors", has_st), ("gguf", has_gguf), ("pytorch_bin", has_bin)) if ok]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        return "mixed"
    return "unknown"


def _resolve_mount_fs(model_path: Path, mounts_text: Optional[str] = None) -> Tuple[str, Optional[bool]]:
    """Resolve mount filesystem type for `model_path` from /proc/mounts (or `mounts_text`)."""
    if mounts_text is None:
        proc_mounts = Path("/proc/mounts")
        if not proc_mounts.exists():
            return "unknown", None
        try:
            mounts_text = proc_mounts.read_text("utf-8", errors="replace")
        except OSError:
            return "unknown", None
    target = model_path.as_posix().rstrip("/") or "/"
    best_len = -1
    best_fs: Optional[str] = None
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt = parts[1].replace("\\040", " ").rstrip("/") or "/"
        fstype = parts[2].lower()
        if target == mnt or mnt == "/" or target.startswith(mnt + "/"):
            if len(mnt) > best_len:
                best_len = len(mnt)
                best_fs = fstype
    if not best_fs:
        return "unknown", None
    is_remote = best_fs in REMOTE_FS_TYPES or best_fs.startswith(("nfs", "fuse."))
    return best_fs, is_remote


def inspect_loaders(
    engine: str,
    *,
    facts: Optional[EngineFacts] = None,
    python: Optional[str] = None,
    local_python: Optional[str] = None,
    launch_args: Optional[Sequence[str]] = None,
    model_path: Optional[Path] = None,
    mounts_text: Optional[str] = None,
    query_versions: Optional[Callable[[str, Tuple[str, ...]], Optional[Dict[str, str]]]] = None,
) -> LoaderDiagnostics:
    """Passively inspect weight-loader support in `engine`'s own Python interpreter."""
    local_py = local_python or sys.executable
    diff_interp: Optional[bool] = None
    if python is not None:
        diff_interp = _norm_exe(python) != _norm_exe(local_py)

    load_choices: Optional[List[str]] = None
    load_default: Optional[str] = None
    wcm_choices: Optional[List[str]] = None
    if facts is not None and facts.flags is not None:
        lf = facts.flags.get("--load-format")
        if isinstance(lf, dict):
            if isinstance(lf.get("choices"), list):
                load_choices = [str(c) for c in lf["choices"]]
            if lf.get("default") is not None:
                load_default = str(lf["default"])
        wcm = facts.flags.get("--weight-cache-mode")
        if isinstance(wcm, dict) and isinstance(wcm.get("choices"), list):
            wcm_choices = [str(c) for c in wcm["choices"]]

    installed: Dict[str, str] = {}
    packages_known = False
    if facts is not None and facts.loaders:
        installed = dict(facts.loaders)
        packages_known = True
    elif python is not None:
        fn = query_versions or _query_loader_versions
        queried = fn(python, tuple(LOADER_DISTS.values()))
        if queried is not None:
            packages_known = True
            for key, dist in LOADER_DISTS.items():
                if dist in queried:
                    installed[key] = queried[dist]
                elif key in queried:
                    installed[key] = queried[key]

    ckpt_type: Optional[str] = None
    mount_fs: Optional[str] = None
    remote_hint: Optional[bool] = None
    if model_path is not None:
        p = Path(model_path)
        ckpt_type = _resolve_checkpoint_type(p)
        mount_fs, remote_hint = _resolve_mount_fs(p, mounts_text=mounts_text)

    def _pkg_loader(name: str, choice_name: str, pkg_key: str, *, safetensors_only: bool = False) -> LoaderStatus:
        ver = installed.get(pkg_key)
        if load_choices is not None and choice_name not in load_choices:
            return LoaderStatus(name, "unavailable", ver, f"engine --load-format does not list {choice_name!r}")
        if packages_known and ver is None:
            return LoaderStatus(name, "unavailable", None, f"{pkg_key} is not installed in the engine's Python")
        if safetensors_only and ckpt_type is not None and ckpt_type not in ("safetensors", "unknown"):
            return LoaderStatus(name, "unavailable", ver, f"checkpoint type is {ckpt_type!r}, not safetensors")
        if load_choices is None or not packages_known:
            return LoaderStatus(name, "unknown", ver, "engine flags or installed loader packages were not probed")
        return LoaderStatus(name, "supported", ver, f"--load-format {choice_name} and {pkg_key}=={ver} available")

    loaders: Dict[str, LoaderStatus] = {
        "instanttensor": _pkg_loader("instanttensor", "instanttensor", "instanttensor", safetensors_only=True),
        "fastsafetensors": _pkg_loader("fastsafetensors", "fastsafetensors", "fastsafetensors", safetensors_only=True),
        "runai_streamer": _pkg_loader("runai_streamer", "runai_streamer", "runai-model-streamer"),
        "modelexpress": _pkg_loader("modelexpress", "modelexpress", "modelexpress"),
    }

    if engine == "sglang":
        if wcm_choices is not None:
            if "client" in wcm_choices:
                loaders["ipc_cache"] = LoaderStatus(
                    "ipc_cache",
                    "supported",
                    None,
                    "SGLang uses --weight-cache-mode client (rejects explicit --load-format ipc_cache)",
                )
            else:
                loaders["ipc_cache"] = LoaderStatus(
                    "ipc_cache", "unavailable", None, "SGLang --weight-cache-mode lacks 'client'"
                )
        else:
            loaders["ipc_cache"] = LoaderStatus("ipc_cache", "unknown", None, "SGLang flags were not probed")
    else:
        if load_choices is None:
            loaders["ipc_cache"] = LoaderStatus("ipc_cache", "unknown", None, "vLLM flags were not probed")
        elif "ipc_cache" in load_choices:
            loaders["ipc_cache"] = LoaderStatus(
                "ipc_cache", "supported", None, "vLLM lists --load-format ipc_cache (requires compatible dense checkpoint)"
            )
        else:
            loaders["ipc_cache"] = LoaderStatus(
                "ipc_cache", "unavailable", None, "vLLM --load-format does not list 'ipc_cache'"
            )

    return LoaderDiagnostics(
        engine=engine,
        different_interpreter=diff_interp,
        load_format_choices=load_choices,
        load_format_default=load_default,
        explicit_load_format=_extract_flag_value(launch_args, "--load-format"),
        weight_cache_mode_choices=wcm_choices,
        explicit_weight_cache_mode=_extract_flag_value(launch_args, "--weight-cache-mode"),
        installed_packages=installed,
        loaders=loaders,
        checkpoint_type=ckpt_type,
        mount_fs=mount_fs,
        remote_mount_hint=remote_hint,
    )


def _dir_state(path_str: Optional[str]) -> Tuple[Optional[bool], Optional[bool]]:
    """(exists, populated) without creating or modifying anything."""
    if not path_str:
        return None, None
    p = Path(path_str).expanduser()
    try:
        if not p.exists():
            return False, False
        if not p.is_dir():
            return True, False
        for _ in p.iterdir():
            return True, True
        return True, False
    except OSError:
        return None, None


def inspect_cache_roots(
    engine: str,
    *,
    env: Optional[Mapping[str, str]] = None,
    launch_runtime_env: Optional[Mapping[str, str]] = None,
) -> CacheDiagnostics:
    """Passively inspect effective cache roots for `engine` without creating directories."""
    cur_env = os.environ if env is None else env
    rt_env = launch_runtime_env or {}
    roots: List[CacheRootDiag] = []
    uncaptured: List[str] = []

    def _add(name: str, env_var: str, scope: str, path: Optional[str], note: str = "") -> None:
        exists, populated = _dir_state(path)
        roots.append(CacheRootDiag(name=name, env_var=env_var, scope=scope, path=path,
                                   exists=exists, populated=populated, note=note))
        if scope != "rigtune_managed":
            uncaptured.append(name)

    if engine == "vllm":
        # 1. Triton
        if cur_env.get("TRITON_CACHE_DIR"):
            _add("triton", "TRITON_CACHE_DIR", "user_override", cur_env["TRITON_CACHE_DIR"],
                 "caller override wins over rigtune kernel cache")
        elif rt_env.get("TRITON_CACHE_DIR"):
            _add("triton", "TRITON_CACHE_DIR", "rigtune_managed", rt_env["TRITON_CACHE_DIR"],
                 "shared across shapes via rigtune kernel cache")
        else:
            _add("triton", "TRITON_CACHE_DIR", "engine_default", None,
                 "vLLM places Triton per-config inside VLLM_CACHE_ROOT (not shared across shapes)")

        # 2. Inductor / AOT (under VLLM_CACHE_ROOT unless TORCHINDUCTOR_CACHE_DIR overrides)
        eff_vllm_root: Optional[str] = None
        vllm_scope = "engine_default"
        if cur_env.get("VLLM_CACHE_ROOT"):
            eff_vllm_root = cur_env["VLLM_CACHE_ROOT"]
            vllm_scope = "user_override"
        elif rt_env.get("VLLM_CACHE_ROOT"):
            eff_vllm_root = rt_env["VLLM_CACHE_ROOT"]
            vllm_scope = "rigtune_managed"
        else:
            xdg = cur_env.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
            eff_vllm_root = str(Path(xdg) / "vllm")
            vllm_scope = "engine_default"

        if cur_env.get("TORCHINDUCTOR_CACHE_DIR"):
            _add("inductor_aot", "TORCHINDUCTOR_CACHE_DIR", "user_override", cur_env["TORCHINDUCTOR_CACHE_DIR"],
                 "caller TORCHINDUCTOR_CACHE_DIR overrides VLLM_CACHE_ROOT")
        else:
            _add("inductor_aot", "VLLM_CACHE_ROOT", vllm_scope, eff_vllm_root,
                 "vLLM torch.compile and AOT cache root")

        # 3. FlashInfer JIT workspace
        if cur_env.get("FLASHINFER_WORKSPACE_BASE"):
            _add("flashinfer_jit", "FLASHINFER_WORKSPACE_BASE", "user_override", cur_env["FLASHINFER_WORKSPACE_BASE"],
                 "caller override wins over rigtune kernel cache")
        elif rt_env.get("FLASHINFER_WORKSPACE_BASE"):
            _add("flashinfer_jit", "FLASHINFER_WORKSPACE_BASE", "rigtune_managed", rt_env["FLASHINFER_WORKSPACE_BASE"],
                 "FlashInfer JIT kernels and cubins under rigtune kernel cache")
        else:
            _add("flashinfer_jit", "FLASHINFER_WORKSPACE_BASE", "engine_default", str(Path.home() / ".cache" / "flashinfer"),
                 "FlashInfer default home cache")

        # 4. FlashInfer autotune:
        #    - legacy per-rank v1 store sits under VLLM_CACHE_ROOT/flashinfer_autotune_cache
        #      (flashinfer_autotune_cache.py:41-54), inheriting VLLM_CACHE_ROOT's scope;
        #    - managed v2 store uses FlashInfer's default root unless VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR is set
        #      (flashinfer_autotune_cache.py:114-123).
        if cur_env.get("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"):
            _add("flashinfer_autotune", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "user_override",
                 cur_env["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"],
                 "explicit override covers legacy per-rank v1 store")
            _add("flashinfer_autotune_v2", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "user_override",
                 cur_env["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"],
                 "explicit override covers managed v2 store")
        else:
            v1_path = str(Path(eff_vllm_root) / "flashinfer_autotune_cache") if eff_vllm_root else None
            _add("flashinfer_autotune", "VLLM_CACHE_ROOT", vllm_scope, v1_path,
                 "legacy per-rank v1 store under VLLM_CACHE_ROOT/flashinfer_autotune_cache")
            _add("flashinfer_autotune_v2", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "external_uncaptured", None,
                 "managed v2 store uses FlashInfer's default root unless VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR is set")

        # 5. DeepGEMM (utils/deep_gemm.py:281-285 defaults under VLLM_CACHE_ROOT/deep_gemm)
        if cur_env.get("DG_JIT_CACHE_DIR"):
            _add("deep_gemm", "DG_JIT_CACHE_DIR", "user_override", cur_env["DG_JIT_CACHE_DIR"],
                 "caller DG_JIT_CACHE_DIR overrides VLLM_CACHE_ROOT/deep_gemm")
        else:
            dg_path = str(Path(eff_vllm_root) / "deep_gemm") if eff_vllm_root else None
            _add("deep_gemm", "DG_JIT_CACHE_DIR", vllm_scope, dg_path,
                 "defaults to VLLM_CACHE_ROOT/deep_gemm (vllm/utils/deep_gemm.py:281-285)")

        # 6. CuTeDSL (external unless explicitly set)
        if cur_env.get("CUTE_DSL_CACHE_DIR"):
            _add("cutedsl", "CUTE_DSL_CACHE_DIR", "user_override", cur_env["CUTE_DSL_CACHE_DIR"],
                 "caller CuTeDSL cache override")
        else:
            _add("cutedsl", "CUTE_DSL_CACHE_DIR", "external_uncaptured", None,
                 "not redirected by rigtune; uses library default root")

    elif engine == "sglang":
        # sglang/srt/environ.py:1373-1387, 2308-2336
        if cur_env.get("SGLANG_CACHE_DIR"):
            base = cur_env["SGLANG_CACHE_DIR"]
            base_scope = "user_override"
        else:
            base = str(Path.home() / ".cache" / "sglang")
            base_scope = "engine_default"

        def _sgl(name: str, var: str, subdir: Optional[str], note: str) -> None:
            if cur_env.get(var):
                _add(name, var, "user_override", cur_env[var], f"caller {var} override")
            else:
                path = str(Path(base) / subdir) if subdir else base
                _add(name, var, base_scope, path, note)

        _sgl("triton", "TRITON_CACHE_DIR", "triton", "grouped under SGLANG_CACHE_DIR/triton")
        _sgl("inductor_aot", "TORCHINDUCTOR_CACHE_DIR", "inductor", "grouped under SGLANG_CACHE_DIR/inductor")
        _sgl("flashinfer_jit", "FLASHINFER_WORKSPACE_BASE", None, "grouped under SGLANG_CACHE_DIR")
        _add("flashinfer_autotune", "FLASHINFER_AUTOTUNE_CACHE_DIR", "external_uncaptured", None,
             "SGLang does not redirect FlashInfer autotune separately")
        _sgl("deep_gemm", "SGLANG_DG_CACHE_DIR", "deep_gemm", "grouped under SGLANG_CACHE_DIR/deep_gemm")
        _sgl("cutedsl", "SGLANG_CUTE_AOT_CACHE_DIR", "cute_aot", "grouped under SGLANG_CACHE_DIR/cute_aot")
        _sgl("cuda_nv", "CUDA_CACHE_PATH", "nv", "grouped under SGLANG_CACHE_DIR/nv")
        _sgl("tilelang", "TILELANG_CACHE_DIR", "tilelang", "grouped under SGLANG_CACHE_DIR/tilelang")
    else:
        _add("default", "", "external_uncaptured", None, f"no passive cache-root map for {engine}")

    return CacheDiagnostics(engine=engine, roots=roots, uncaptured_external_roots=uncaptured)


def probe_engine_startup(
    engine: str,
    *,
    facts: Optional[EngineFacts] = None,
    python: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    launch_runtime_env: Optional[Mapping[str, str]] = None,
    launch_args: Optional[Sequence[str]] = None,
    model_path: Optional[Path] = None,
) -> EngineStartupProbe:
    """Build the full passive J0 startup diagnostic for one engine."""
    if python is None:
        if engine == "sglang":
            from rigtune.hardware import sglang_python

            python = sglang_python()
        elif engine == "vllm":
            from rigtune.backends import vllm as vl

            python = vl._vllm_python() if hasattr(vl, "_vllm_python") else sys.executable
    if launch_runtime_env is None and engine == "vllm":
        from rigtune.backends import vllm as vl

        launch_runtime_env = vl.kernel_cache_env()
    return EngineStartupProbe(
        engine=engine,
        loaders=inspect_loaders(engine, facts=facts, python=python, launch_args=launch_args, model_path=model_path),
        caches=inspect_cache_roots(engine, env=env, launch_runtime_env=launch_runtime_env),
    )


# --------------------------------------------------------------------------- passive log diagnostics (Part J0)

# vLLM 0.33 logs "Using FlashInfer [managed] autotune cache ..." on EVERY start, hit or miss
# (vllm/model_executor/warmup/kernel_warmup.py:486, 497), and _load_shared_autotune_cache is silent on hit.
# These hit/miss patterns match no vLLM 0.33 line, so flashinfer_autotune stays "unknown" on purpose until
# an engine release logs an actual cache hit or miss.
_FI_AUTOTUNE_HIT = re.compile(r"FlashInfer\s+autotune\s+cache\s+hit\b", re.IGNORECASE)
_FI_AUTOTUNE_MISS = re.compile(r"FlashInfer\s+autotune\s+cache\s+miss\b", re.IGNORECASE)

_LOADER_ERROR_LINE = re.compile(r"ImportError|ModuleNotFoundError|Please install|not installed", re.IGNORECASE)
_LF = r"\bload_format['\"]?\s*[:=]\s*['\"]?"

_LOADER_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "instanttensor",
        re.compile(
            rf"Loading safetensors using InstantTensor loader|InstantTensor\s+(?:backend|loader|safe_open|falling back)|{_LF}instanttensor\b",
            re.IGNORECASE,
        ),
    ),
    ("fastsafetensors", re.compile(rf"(?:Using|Loading.*)\bfastsafetensors\b|{_LF}fastsafetensors\b", re.IGNORECASE)),
    (
        "runai_streamer",
        re.compile(
            rf"(?:Using|Loading.*)\brunai[_ -](?:model[_ -])?streamer\b|{_LF}runai_streamer(?:_sharded)?\b",
            re.IGNORECASE,
        ),
    ),
    ("modelexpress", re.compile(rf"(?:Using|Loading.*)\bmodelexpress\b|{_LF}modelexpress\b", re.IGNORECASE)),
    ("ipc_cache", re.compile(rf"(?:Using|Loaded.*)\bipc_cache\b|{_LF}ipc_cache\b|weight_cache.*ipc", re.IGNORECASE)),
    ("safetensors", re.compile(rf"Loading safetensors checkpoint shards|{_LF}safetensors\b", re.IGNORECASE)),
)

_IO_BUFFERED = re.compile(r"\bbuffered(?:[\s_-]+io)?\b|fallback\s+to\s+buffered|os\s+page\s+cache", re.IGNORECASE)
_IO_DIRECT = re.compile(r"\b(?:O_DIRECT|DirectIO|direct[\s_-]+io|cuFile|GDS)\b", re.IGNORECASE)


@dataclass(frozen=True)
class StartupLogDiagnostics:
    """Passive cache-hit, loader, and time-to-first-answer diagnostics parsed from an engine log."""

    backend: str
    aot_compile: str  # "hit" | "partial" | "miss" | "unknown"
    flashinfer_autotune: str  # "hit" | "miss" | "unknown"
    weight_loader: str  # loader name or "unknown"
    io_backend: str  # "direct" | "buffered" | "unknown"
    weights_s: Optional[float] = None
    compile_s: Optional[float] = None
    warmup_profile_s: Optional[float] = None
    capture_s: Optional[float] = None
    engine_init_s: Optional[float] = None
    time_to_ready_s: Optional[float] = None
    time_to_first_useful_answer_s: Optional[float] = None
    confirmed_hits: List[str] = field(default_factory=list)
    confirmed_misses: List[str] = field(default_factory=list)
    unknowns: List[str] = field(default_factory=list)
    cache_scopes: Dict[str, str] = field(default_factory=dict)
    uncaptured_external_roots: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_portable_dict(self) -> Dict[str, Any]:
        from rigtune.bench.compare import scrub_text

        return {
            "backend": self.backend,
            "aot_compile": self.aot_compile,
            "flashinfer_autotune": self.flashinfer_autotune,
            "weight_loader": self.weight_loader,
            "io_backend": self.io_backend,
            "weights_s": self.weights_s,
            "compile_s": self.compile_s,
            "warmup_profile_s": self.warmup_profile_s,
            "capture_s": self.capture_s,
            "engine_init_s": self.engine_init_s,
            "time_to_ready_s": self.time_to_ready_s,
            "time_to_first_useful_answer_s": self.time_to_first_useful_answer_s,
            "confirmed_hits": list(self.confirmed_hits),
            "confirmed_misses": list(self.confirmed_misses),
            "unknowns": list(self.unknowns),
            "cache_scopes": dict(self.cache_scopes),
            "uncaptured_external_roots": list(self.uncaptured_external_roots),
            "notes": [scrub_text(n) for n in self.notes],
        }


def _detect_weight_loader(text: str) -> str:
    clean = "\n".join(ln for ln in text.splitlines() if not _LOADER_ERROR_LINE.search(ln))
    for name, pattern in _LOADER_PATTERNS:
        if pattern.search(clean):
            return name
    return "unknown"


def _detect_io_backend(text: str) -> str:
    """Only classify direct vs buffered I/O when the log states it; never guess from a loader name."""
    if _IO_BUFFERED.search(text):
        return "buffered"
    if _IO_DIRECT.search(text):
        return "direct"
    return "unknown"


def parse_startup_diagnostics(
    backend: str,
    log_text: str,
    *,
    cache_roots: Optional[CacheDiagnostics] = None,
    startup_s: Optional[float] = None,
    first_answer_s: Optional[float] = None,
    parsed: Optional[Dict[str, Any]] = None,
) -> StartupLogDiagnostics:
    """Parse passive startup cache-hit, miss, unknown, and loader diagnostics from an engine log.

    Never treats an existing or populated cache directory as proof of a hit without engine log
    confirmation, and never assumes direct I/O from a weight loader's name alone.
    """
    from rigtune.memlog import parse_startup

    text = log_text or ""
    # The same log's start-up phases, when the caller has them already (calibrate/search.py): read once per trial.
    parsed_startup = parsed if parsed is not None else parse_startup(backend, text)
    parsed_keys = set(parsed_startup.get("parsed", []))  # type: ignore[arg-type]

    compile_cached = parsed_startup.get("compile_cached")
    if compile_cached is True:
        aot_status = "hit"
    elif compile_cached is False:
        aot_status = "partial" if "compile_cache" in parsed_keys else "miss"
    else:
        aot_status = "unknown"

    if _FI_AUTOTUNE_HIT.search(text):
        fi_status = "hit"
    elif _FI_AUTOTUNE_MISS.search(text):
        fi_status = "miss"
    else:
        fi_status = "unknown"

    loader = _detect_weight_loader(text)
    io_backend = _detect_io_backend(text)

    confirmed_hits: List[str] = []
    confirmed_misses: List[str] = []
    unknowns: List[str] = []

    if aot_status == "hit":
        confirmed_hits.append("aot_compile")
    elif aot_status == "partial":
        confirmed_hits.append("aot_compile")
        confirmed_misses.append("aot_compile")
    elif aot_status == "miss":
        confirmed_misses.append("aot_compile")
    else:
        unknowns.append("aot_compile")

    if fi_status == "hit":
        confirmed_hits.append("flashinfer_autotune")
    elif fi_status == "miss":
        confirmed_misses.append("flashinfer_autotune")
    else:
        unknowns.append("flashinfer_autotune")

    if io_backend == "unknown":
        unknowns.append("io_backend")

    cache_scopes: Dict[str, str] = {}
    uncaptured: List[str] = []
    notes: List[str] = []
    if cache_roots is not None:
        cache_scopes = {r.name: r.scope for r in cache_roots.roots}
        uncaptured = list(cache_roots.uncaptured_external_roots)
        populated_names = [r.name for r in cache_roots.roots if r.populated]
        if populated_names and not confirmed_hits:
            notes.append(
                f"Populated cache directories ({', '.join(populated_names)}) exist, "
                "but a warm directory does not establish a cache hit without engine log evidence."
            )

    warmup_s = parsed_startup.get("warmup_s")
    if isinstance(warmup_s, (int, float)) and aot_status == "unknown":
        notes.append(
            f"Observed profiling/warm-up interval ({float(warmup_s):.2f} s) without compile-cache log events; "
            "attribute to kernel cache only after inspecting compile keys and kernel events."
        )

    def _opt_float(key: str) -> Optional[float]:
        val = parsed_startup.get(key)
        return float(val) if isinstance(val, (int, float)) else None

    return StartupLogDiagnostics(
        backend=backend,
        aot_compile=aot_status,
        flashinfer_autotune=fi_status,
        weight_loader=loader,
        io_backend=io_backend,
        weights_s=_opt_float("weights_s"),
        compile_s=_opt_float("compile_s"),
        warmup_profile_s=_opt_float("warmup_s"),
        capture_s=_opt_float("capture_s"),
        engine_init_s=_opt_float("engine_init_s"),
        time_to_ready_s=float(startup_s) if startup_s is not None else None,
        time_to_first_useful_answer_s=float(first_answer_s) if first_answer_s is not None else None,
        confirmed_hits=confirmed_hits,
        confirmed_misses=confirmed_misses,
        unknowns=unknowns,
        cache_scopes=cache_scopes,
        uncaptured_external_roots=uncaptured,
        notes=notes,
    )
