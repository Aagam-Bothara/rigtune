"""Step 1: probe. Produce a HardwareDescriptor and a stable hardware hash."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Mapping, Optional, Tuple

import psutil

from rigtune.models import BackendAvailability, CPUInfo, GPUInfo, HardwareDescriptor

logger = logging.getLogger(__name__)

BACKEND_NAMES = ("vllm", "sglang", "llamacpp-cuda", "llamacpp-cpu", "vllm-cpu")


# --------------------------------------------------------------------------- GPU


def _probe_gpus_pynvml() -> List[GPUInfo]:
    try:
        import pynvml  # type: ignore
    except ImportError:
        return []
    try:
        pynvml.nvmlInit()
    except Exception as exc:  # NVML present but no driver
        logger.debug("nvmlInit failed: %s", exc)
        return []
    gpus: List[GPUInfo] = []
    try:
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode()
        try:
            cuda_raw = pynvml.nvmlSystemGetCudaDriverVersion_v2()
            cuda_version: Optional[str] = f"{cuda_raw // 1000}.{(cuda_raw % 1000) // 10}"
        except Exception:
            cuda_version = None
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                total, free, unified = int(mem.total), int(mem.free), False
            except Exception as exc:
                if not _not_supported(pynvml, exc):  # a lost or failing card is not one with no memory of its own
                    raise
                total, free, unified = _system_memory()  # GB10: the device has no memory query, its memory is the system's
            try:
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(h)
                cc: Optional[Tuple[int, int]] = (int(major), int(minor))
            except Exception:
                cc = None
            try:
                uuid = pynvml.nvmlDeviceGetUUID(h)
                if isinstance(uuid, bytes):
                    uuid = uuid.decode()
            except Exception:
                uuid = None
            gpus.append(
                GPUInfo(
                    vendor="nvidia",
                    name=str(name),
                    index=i,
                    compute_capability=cc,
                    vram_total_bytes=total,
                    vram_free_bytes=free,
                    driver_version=str(driver),
                    cuda_version=cuda_version,
                    uuid=uuid,
                    unified_memory=unified,
                )
            )
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return gpus


def _system_memory() -> Tuple[int, int, bool]:
    """(total, available, True): a unified-memory GPU's memory, which is the system's. vLLM falls back the same way
    (platforms/cuda.py get_device_total_memory: "Integrated parts (e.g. GB10 / DGX Spark) do not implement the
    device-level NVML memory query"), to CUDA's total_memory, the system's memory as CUDA sees it."""
    vm = psutil.virtual_memory()
    return int(vm.total), int(vm.available), True


def _not_supported(pynvml, exc: BaseException) -> bool:
    """Whether an NVML error is NVML_ERROR_NOT_SUPPORTED (3), as a unified-memory GPU answers the memory query."""
    cls = getattr(pynvml, "NVMLError_NotSupported", None)
    if isinstance(cls, type) and isinstance(exc, cls):
        return True
    return getattr(exc, "value", None) == getattr(pynvml, "NVML_ERROR_NOT_SUPPORTED", 3)


def _smi_bytes(value: str) -> Optional[int]:
    """nvidia-smi's MiB, or None for "[N/A]" / "[Not Supported]" (a unified-memory GPU)."""
    try:
        return int(float(value)) * 1024 * 1024
    except ValueError:
        return None


def engine_gpu_indices(n: int, environ: Optional[Mapping[str, str]] = None) -> Optional[List[int]]:
    """The NVML indices of the first `n` GPUs an engine launched from this process uses: the first `n` entries of
    CUDA_VISIBLE_DEVICES, in its order (indices, or GPU UUIDs or their prefixes), else NVML's first `n`. None when
    that cannot be told: an entry that matches no single GPU NVML knows (a MIG instance, say), a GPU named twice,
    fewer than `n` entries, NVML failing, or an index on a machine of mixed GPU models without
    CUDA_DEVICE_ORDER=PCI_BUS_ID (CUDA then numbers the fastest first, NVML by PCI bus)."""
    env = os.environ if environ is None else environ
    try:
        known = _probe_gpus_pynvml()
    except Exception:  # a GPU lost since start-up, say: NVML cannot place any
        return None
    # CUDA numbers the fastest GPU first unless told to follow the PCI bus, as NVML does: on one model they agree.
    same_order = env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" or len({g.name for g in known}) <= 1
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return list(range(n)) if same_order else None
    wanted = [t.strip() for t in visible.split(",") if t.strip()][:n]
    if len(wanted) < n:
        return None
    out: List[int] = []
    for w in wanted:
        if w.isdecimal():
            if not same_order:
                return None
            out.append(int(w))
            continue
        match = [g.index for g in known if g.uuid and (g.uuid == w or g.uuid.startswith(w))]
        if len(match) != 1:
            return None
        out.append(match[0])
    return out if len(set(out)) == n else None


def nvlink_on_any_gpu() -> Optional[bool]:
    """Whether any GPU NVML sees has an active NVLink: False says every GPU here is on PCIe alone, whichever an
    engine runs on. None when NVML cannot tell."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
    except Exception:
        return None
    try:
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            for link in range(18):  # NVML_NVLINK_MAX_LINKS
                try:
                    if pynvml.nvmlDeviceGetNvLinkState(h, link) == pynvml.NVML_FEATURE_ENABLED:
                        return True
                except Exception:  # no such link, or no NVLink on this GPU
                    break
        return False
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def nvlink_between(indices: List[int]) -> Optional[bool]:
    """Whether NVLink joins every pair of GPUs in `indices`, from NVML's peer-to-peer NVLink status (an NVSwitch
    machine reports it for every pair); where NVML cannot say for a pair, whether each GPU has an active NVLink.
    None when NVML cannot tell at all.

    Tensor parallelism over PCIe alone can hang in NCCL's peer-to-peer path inside containers
    (measured on a pair of A40s), so a tensor-parallel launch needs to know its interconnect. Each GPU having
    a link is not enough: eight cards bridged in pairs have one each, and a group of four crosses PCIe.
    """
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in indices]
        pair_status = getattr(pynvml, "nvmlDeviceGetP2PStatus", None)
        if pair_status is not None and len(handles) > 1:
            nvlink = getattr(pynvml, "NVML_P2P_CAPS_INDEX_NVLINK", 2)
            ok = getattr(pynvml, "NVML_P2P_STATUS_OK", 0)
            try:
                return all(pair_status(a, b, nvlink) == ok
                           for k, a in enumerate(handles) for b in handles[k + 1:])
            except Exception:
                pass  # this NVML cannot say for a pair: judge each GPU alone
        for h in handles:
            active = False
            for link in range(18):  # NVML_NVLINK_MAX_LINKS
                try:
                    if pynvml.nvmlDeviceGetNvLinkState(h, link) == pynvml.NVML_FEATURE_ENABLED:
                        active = True
                        break
                except Exception:
                    break  # past this GPU's last link, or no NVLink at all
            if not active:
                return False
        return True
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _probe_gpus_torch() -> List[GPUInfo]:
    if importlib.util.find_spec("torch") is None:
        return []
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return []
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            gpus.append(
                GPUInfo(
                    vendor="nvidia" if not getattr(torch.version, "hip", None) else "amd",
                    name=props.name,
                    index=i,
                    compute_capability=(props.major, props.minor),
                    vram_total_bytes=int(total),
                    vram_free_bytes=int(free),
                    cuda_version=getattr(torch.version, "cuda", None),
                )
            )
        return gpus
    except Exception as exc:
        logger.debug("torch GPU probe failed: %s", exc)
        return []


def _probe_gpus_nvidia_smi() -> List[GPUInfo]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        idx, name, total, free, driver, cc = parts[:6]
        try:
            ccm = tuple(int(x) for x in cc.split("."))
            cct: Optional[Tuple[int, int]] = (ccm[0], ccm[1])
        except Exception:
            cct = None
        total_b, free_b = _smi_bytes(total), _smi_bytes(free)
        unified = total_b is None
        if unified:
            total_b, free_b, _ = _system_memory()
        gpus.append(
            GPUInfo(
                vendor="nvidia",
                name=name,
                index=int(idx),
                compute_capability=cct,
                vram_total_bytes=total_b,
                vram_free_bytes=free_b if free_b is not None else total_b,
                driver_version=driver,
                unified_memory=unified,
            )
        )
    return gpus


def visible_gpus(gpus: List[GPUInfo]) -> List[GPUInfo]:
    """Apply CUDA_VISIBLE_DEVICES, which NVML ignores but every backend obeys.

    Without this the probe reports a GPU that vLLM and llama.cpp cannot actually use, the
    selector picks a CUDA backend, and the launch fails. An empty or "-1" value means the
    machine is CPU-only as far as the backends are concerned.
    """
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is None:
        return gpus
    wanted = [t.strip() for t in env.split(",") if t.strip()]
    if not wanted or wanted == ["-1"]:
        return []
    out = []
    for g in gpus:
        if str(g.index) in wanted or (g.uuid and any(g.uuid == w or g.uuid.startswith(w) for w in wanted)):
            out.append(g)
    return out


def probe_gpus() -> List[GPUInfo]:
    for fn in (_probe_gpus_pynvml, _probe_gpus_torch, _probe_gpus_nvidia_smi):
        gpus = fn()
        if gpus:
            return visible_gpus(gpus)
    return []


# --------------------------------------------------------------------------- CPU


def _cpu_flags() -> Tuple[str, set]:
    """Return (model name, flag set) from /proc/cpuinfo, py-cpuinfo, or nothing."""
    name = platform.processor() or "unknown"
    flags: set = set()
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            m = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
            if m:
                name = m.group(1).strip()
            m = re.search(r"^flags\s*:\s*(.+)$", text, re.M)
            if m:
                flags = set(m.group(1).split())
            return name, flags
        except OSError:
            pass
    try:  # optional dependency, helps on macOS/Windows dev boxes
        import cpuinfo  # type: ignore

        info = cpuinfo.get_cpu_info()
        name = info.get("brand_raw", name)
        flags = set(info.get("flags", []))
    except Exception:
        pass
    return name, flags


def _cpu_quota(root: str = "/sys/fs/cgroup") -> Optional[float]:
    """CPUs this process may use under a cgroup quota (containers), or None when unlimited or unknown."""
    try:  # cgroup v2: "<quota|max> <period>"
        with open(os.path.join(root, "cpu.max"), encoding="utf-8") as fh:
            quota, period = fh.read().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        with open(os.path.join(root, "cpu", "cpu.cfs_quota_us"), encoding="utf-8") as fh:
            quota_us = int(fh.read())
        with open(os.path.join(root, "cpu", "cpu.cfs_period_us"), encoding="utf-8") as fh:
            period_us = int(fh.read())
        return None if quota_us <= 0 or period_us <= 0 else quota_us / period_us
    except (OSError, ValueError):
        return None


_CGROUP_UNLIMITED = 1 << 60  # cgroup v1 writes "no limit" as a page-rounded 2**63 - 1


def _memory_limit(root: str = "/sys/fs/cgroup") -> Optional[int]:
    """Bytes this process's cgroup may still use under its memory limit (containers), or None when unlimited
    or unknown.

    Usage leaves out the file cache, active and inactive, which the kernel reclaims before it enforces the
    limit: a container that has just downloaded a model's weights holds them as page cache, and counting that
    would report it as full and refuse plans that fit. psutil's available memory, which this is compared with,
    counts the host's file cache as available too."""
    v1 = os.path.join(root, "memory")
    for limit_file, usage_file, stat_file, file_keys in (
        (os.path.join(root, "memory.max"), os.path.join(root, "memory.current"),
         os.path.join(root, "memory.stat"), ("active_file", "inactive_file")),  # cgroup v2
        (os.path.join(v1, "memory.limit_in_bytes"), os.path.join(v1, "memory.usage_in_bytes"),
         os.path.join(v1, "memory.stat"), ("total_active_file", "total_inactive_file")),  # cgroup v1
    ):
        try:
            with open(limit_file, encoding="utf-8") as fh:
                raw = fh.read().strip()
        except OSError:
            continue
        if raw == "max":
            return None
        try:
            limit = int(raw)
        except ValueError:
            return None
        if limit <= 0 or limit >= _CGROUP_UNLIMITED:
            return None
        usage = 0
        try:
            with open(usage_file, encoding="utf-8") as fh:
                usage = int(fh.read().strip())
        except (OSError, ValueError):
            pass
        cache = 0
        try:
            with open(stat_file, encoding="utf-8") as fh:
                for line in fh:
                    key, _, value = line.partition(" ")
                    if key in file_keys:
                        cache += int(value)
        except (OSError, ValueError):
            pass
        return max(0, limit - max(0, usage - cache))
    return None


def _usable_cpus() -> Optional[int]:
    """Whole CPUs this process may run on: its affinity mask, capped by a cgroup quota."""
    limits: List[int] = []
    if hasattr(os, "sched_getaffinity"):
        try:
            limits.append(len(os.sched_getaffinity(0)))
        except OSError:
            pass
    quota = _cpu_quota()
    if quota is not None:
        limits.append(max(1, int(quota)))
    return min(limits) if limits else None


def probe_cpu() -> CPUInfo:
    name, flags = _cpu_flags()
    vm = psutil.virtual_memory()
    physical = psutil.cpu_count(logical=False) or 1
    logical = psutil.cpu_count(logical=True) or 1
    # A container sees the host's cores but may use only a quota of them: a RunPod pod showed 96 CPUs
    # under a 7.65-CPU quota, and llama.cpp given 48 threads ran throttled at 27 tok/s on a 0.5B model.
    usable = _usable_cpus()
    if usable is not None:
        physical, logical = min(physical, usable), min(logical, usable)
    # Likewise memory: psutil reads /proc/meminfo, which a container shares with its host, so a pod reports
    # the host's free RAM whatever its own limit, and the host-RAM check for llama.cpp's offloaded layers
    # could pass a config the limit then kills. Free RAM is capped by what the cgroup still allows. Total RAM
    # stays the host's: it is part of the hardware hash, and changing it would orphan every profile already
    # cached in a container.
    free = int(vm.available)
    room = _memory_limit()
    if room is not None:
        free = min(free, room)
    return CPUInfo(
        model_name=name,
        physical_cores=physical,
        logical_cores=logical,
        avx2="avx2" in flags,
        avx512=any(f.startswith("avx512") for f in flags),
        ram_total_bytes=int(vm.total),
        ram_free_bytes=free,
        arch=platform.machine() or "unknown",
    )


# --------------------------------------------------------------------------- backends


def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def llama_server_binary() -> Optional[str]:
    """Path to llama-server; honours $LLAMA_SERVER."""
    env = os.environ.get("LLAMA_SERVER")
    if env and os.path.exists(env):
        return env
    for cand in ("llama-server", "llama-server.exe"):
        p = shutil.which(cand)
        if p:
            return p
    return None


def _llama_server_info(binary: str) -> Tuple[Optional[str], bool]:
    """Return (version string, has_cuda) by invoking llama-server."""
    version: Optional[str] = None
    has_cuda = False
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=15)
        text = (out.stdout or "") + (out.stderr or "")
        m = re.search(r"version:\s*(\S+)", text)
        if m:
            version = m.group(1)
        if re.search(r"\bCUDA\b", text, re.I):
            has_cuda = True
    except Exception as exc:
        logger.debug("llama-server --version failed: %s", exc)
    if not has_cuda:
        try:
            out = subprocess.run([binary, "--list-devices"], capture_output=True, text=True, timeout=15)
            text = (out.stdout or "") + (out.stderr or "")
            if re.search(r"\bCUDA\d*\b", text):
                has_cuda = True
        except Exception:
            pass
    return version, has_cuda


def sglang_python() -> Optional[str]:
    """The Python that runs SGLang: $SGLANG_PYTHON when set, else this interpreter if sglang imports here.

    SGLang and vLLM pin shared dependencies (torch, FlashInfer, transformers) differently from release
    to release, so they are safest in separate environments; pointing $SGLANG_PYTHON at SGLang's lets
    one calibration choose between them."""
    env = os.environ.get("SGLANG_PYTHON")
    if env:
        return env if os.path.exists(env) else None
    return sys.executable if importlib.util.find_spec("sglang") is not None else None


# What each engine's environment has of the libraries its releases pin (name shown -> distribution name). vLLM
# 0.33.0 pins torch 2.14.0 and transformers >=5.16.1,<5.21.0, SGLang 0.5.23 torch 2.14.1 and transformers 5.19.0
# (vLLM requirements/cuda.txt and common.txt, SGLang python/pyproject.toml), so the two need separate
# environments, and each one's libraries are read there. arctic-inference holds vLLM's suffix decoding
# (speculative.suffix_refusal), so a profile records which one it was calibrated with; a library that is not
# installed is left out, as before. These are recorded and shown, not part of a profile's cache key (cache.invalid_reason
# compares the hardware and the engine's version), so a changed install takes `rigtune recalibrate`.
ENGINE_LIBS = {"torch": "torch", "transformers": "transformers", "flashinfer": "flashinfer-python",
               "tokenizers": "tokenizers", "arctic-inference": "arctic_inference"}
_VERSIONS_CODE = ("import importlib.metadata as m, json, sys\n"
                  "def v(n):\n"
                  "    try:\n"
                  "        return m.version(n)\n"
                  "    except Exception:\n"
                  "        return None\n"
                  "print(json.dumps({n: v(n) for n in sys.argv[1:]}))\n")
_SGLANG_LIBS: Dict[str, Dict[str, str]] = {}  # SGLang's python -> its libraries, read with its version


def _libs_here() -> Dict[str, str]:
    """ENGINE_LIBS as installed beside this interpreter."""
    found = {name: _pkg_version(dist) for name, dist in ENGINE_LIBS.items()}
    return {name: v for name, v in found.items() if v}


def _sglang_version(python: str) -> Optional[str]:
    """SGLang's version in `python`'s environment. Another interpreter is asked once for SGLang's version and its
    libraries together (kept for _sglang_libs)."""
    if python == sys.executable:
        return _pkg_version("sglang")
    try:
        out = subprocess.run([python, "-c", _VERSIONS_CODE, "sglang", *ENGINE_LIBS.values()],
                             capture_output=True, text=True, timeout=60)
        found = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else {}
    except Exception as exc:
        logger.debug("%s could not report an sglang version: %s", python, exc)
        return None
    _SGLANG_LIBS[python] = {name: found[dist] for name, dist in ENGINE_LIBS.items() if found.get(dist)}
    return found.get("sglang") or None


def _sglang_libs(python: str) -> Dict[str, str]:
    return _libs_here() if python == sys.executable else dict(_SGLANG_LIBS.get(python, {}))


def _torch_is_cuda_build() -> Optional[bool]:
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch  # type: ignore

        return bool(getattr(torch.version, "cuda", None))
    except Exception:
        return None


def probe_backends(gpus: List[GPUInfo]) -> Dict[str, BackendAvailability]:
    out: Dict[str, BackendAvailability] = {}
    has_nvidia = any(g.vendor == "nvidia" for g in gpus)

    vllm_ver = _pkg_version("vllm")
    vllm_importable = importlib.util.find_spec("vllm") is not None
    torch_cuda = _torch_is_cuda_build()
    if not vllm_importable:
        vllm_reason = "vllm not importable"
    elif not has_nvidia:
        vllm_reason = "no usable NVIDIA GPU (check CUDA_VISIBLE_DEVICES)"
    elif torch_cuda is False:
        vllm_reason = "torch is a CPU build"
    else:
        vllm_reason = None
    vllm_libs = _libs_here() if vllm_ver else {}
    out["vllm"] = BackendAvailability(
        name="vllm",
        available=bool(vllm_importable and has_nvidia and torch_cuda is not False),
        version=vllm_ver,
        reason=vllm_reason,
        libs=vllm_libs,
    )
    # vLLM-CPU: the same package built against a CPU-only torch.
    out["vllm-cpu"] = BackendAvailability(
        name="vllm-cpu",
        available=bool(vllm_importable and torch_cuda is False),
        version=vllm_ver,
        libs=dict(vllm_libs),
        reason=(
            "vllm not importable" if not vllm_importable
            else ("torch is a CUDA build; vLLM-CPU needs the CPU wheel" if torch_cuda else None)
        ),
    )

    sgl_python = sglang_python()
    sgl_ver = _sglang_version(sgl_python) if sgl_python else None
    sgl_found = sgl_python is not None and (sgl_python == sys.executable or sgl_ver is not None)
    out["sglang"] = BackendAvailability(
        name="sglang",
        available=bool(sgl_found and has_nvidia),
        version=sgl_ver,
        libs=_sglang_libs(sgl_python) if sgl_python and sgl_ver else {},
        reason=("sglang not found: install it here, or set $SGLANG_PYTHON to the python of an environment that has it"
                if not sgl_found
                else ("no usable NVIDIA GPU (check CUDA_VISIBLE_DEVICES)" if not has_nvidia else None)),
    )

    binary = llama_server_binary()
    if binary:
        ver, has_cuda = _llama_server_info(binary)
        out["llamacpp-cuda"] = BackendAvailability(
            name="llamacpp-cuda",
            available=bool(has_cuda and has_nvidia),
            version=ver,
            reason=None if has_cuda else "llama-server built without CUDA",
        )
        out["llamacpp-cpu"] = BackendAvailability(name="llamacpp-cpu", available=True, version=ver)
    else:
        for n in ("llamacpp-cuda", "llamacpp-cpu"):
            out[n] = BackendAvailability(
                name=n, available=False, reason="llama-server not on PATH (set $LLAMA_SERVER)"
            )
    return out


# --------------------------------------------------------------------------- entry


def probe() -> HardwareDescriptor:
    gpus = probe_gpus()
    cpu = probe_cpu()
    return HardwareDescriptor(
        os=f"{platform.system()} {platform.release()}",
        python=sys.version.split()[0],
        gpus=gpus,
        cpu=cpu,
        backends=probe_backends(gpus),
    )


def hardware_hash(hw: HardwareDescriptor) -> str:
    """Stable identity of the machine for cache keys.

    Uses the *shape* of the hardware (GPU model, CC, total VRAM, CPU model,
    cores, SIMD flags, total RAM), not volatile fields like free memory.
    """
    parts = []
    for g in hw.gpus:
        parts.append(f"gpu:{g.vendor}:{g.name}:{g.cc[0]}.{g.cc[1]}:{g.vram_total_bytes // (256 * 1024 * 1024)}")
    c = hw.cpu
    parts.append(f"cpu:{c.model_name}:{c.physical_cores}:{c.logical_cores}:{int(c.avx2)}{int(c.avx512)}")
    parts.append(f"ram:{c.ram_total_bytes // (1024 * 1024 * 1024)}")
    parts.append(f"arch:{c.arch}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def llmtrace_version() -> Optional[str]:
    return _pkg_version("llmtrace")
