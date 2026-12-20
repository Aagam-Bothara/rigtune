"""Experimental checkpoint prefetch on known network mounts, gated again at launch."""

from pathlib import Path

import psutil

from rigtune.backends.base import LaunchSpec
from rigtune.hardware import probe_cpu
from rigtune.models import Config, PreparedModel


def apply_prefetch(spec: LaunchSpec, cfg: Config, model: PreparedModel) -> None:
    """Use the file bytes, even if the engine will quantize them on load."""
    if (cfg.backend not in ("vllm", "sglang") or cfg.extra or cfg.fixed_parallel or cfg.tp != 1
            or cfg.spec_decode or cfg.kv_tier or model.engram or model.spec.trust_remote_code):
        return
    path = model.hf_paths.get(cfg.quant) or model.hf_path
    if not path or not Path(path).is_dir():
        return
    try:
        mounts = {Path(m.mountpoint): m.fstype for m in psutil.disk_partitions(all=True)}
        total = 0
        for shard in Path(path).glob("*.safetensors"):
            file = shard.resolve(strict=True)
            filesystem = next((mounts[p] for p in (file, *file.parents) if p in mounts), None)
            # vLLM 0.33 weight_utils.py:1137-1155 already auto-prefetches on NFS/Lustre.
            if filesystem not in ("ceph", "cifs", "smb3") and not (
                    cfg.backend == "sglang" and filesystem in ("nfs", "nfs4", "lustre")):
                return
            if not file.is_file() or not (size := file.stat().st_size):
                return
            total += size
        if not total or probe_cpu().ram_free_bytes < 2 * max(total, model.weights_for(cfg.quant)):
            return
    except (KeyError, OSError, RuntimeError, psutil.Error):
        return
    if cfg.backend == "vllm":
        spec.args.extend(["--safetensors-load-strategy", "prefetch"])
    else:
        spec.args.append("--weight-loader-prefetch-checkpoints")
