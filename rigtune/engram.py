"""Verified Qwen4-Exp PLE tables on one discrete CUDA device.

vLLM 0.33.0 config/{engram.py:14-38,vllm.py:1483-1490} defaults to CPU
offload. models/qwen4_exp/nvidia/ngram_embedding.py:191-238,427-501 and
common/ngram_embedding.py:185-242,645-694 pin the table, not projections,
prefetch buffers or the global scale. SGLang 0.5.23 srt/arg_groups/
model_overrides/qwen4_exp.py:20-48 requires CUDA and resolved BF16.
srt/models/qwen4_exp.py:620-654,955-978,2492-2523 requires sharded weights.
No inference from model names, total file sizes or other engine builds.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from rigtune.hfconfig import snapshot_dir
from rigtune.models import HardwareDescriptor, PreparedModel

logger = logging.getLogger(__name__)
_VERSIONS = {"vllm": "0.33.0", "sglang": "0.5.23"}
_VL = "Qwen4ExpForConditionalGeneration"
_LM = "Qwen4ExpForCausalLM"


def _tables(text, tensors, backend, prefix, dtype):
    # NVIDIA model.py:211-225, ngram_embedding.py:125-175,206-207.
    # SGLang models/qwen4_exp.py:676-695,1553-1568. Both order the unique
    # one-based layer ids, then take successive primes starting AT the base.
    ids = text["ple_layer_ids"]
    n, h, dim = text["ngram_size"], text["heads_per_ngram"], text["ple_embed_dim"]
    base, pad = text["ngram_vocab_size_base"], text["make_ngram_vocab_size_divisible_by"]
    parts, layers = text.get("split_ngram_parts", 512), text["num_hidden_layers"]
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 1 or i > layers for i in ids):
        return None
    if any(type(i) is not int or i <= 0 for i in (n, h, dim, base, pad, parts, layers)):
        return None
    heads = (n - 1) * h
    # Bound work on untrusted configs, including malformed shard counts.
    if not heads or heads * len(ids) > 1024 or base > 2**32 or parts * len(ids) > 65536 or dim % heads:
        return None
    width = dim // heads
    credit = host = 0
    for layer in sorted(set(ids)):
        rows = 0
        for _ in range(heads):
            while base < 2 or any(base % d == 0 for d in range(2, math.isqrt(base) + 1)):
                base += 1
            rows += base
            base += 1
        rows = -(-rows // pad) * pad
        name = f"{prefix}.layers.{layer - 1}.ple.ple_embedding.ngram_embedding."
        # vLLM common/ngram_embedding.py:332-377 requires the global
        # scale even though only the FP8 rows are allocated on the host.
        if dtype == "F8_E4M3" and tensors.get(name + "weight_scale") not in (("F32", [1]), ("F32", [])):
            return None
        if backend == "vllm" and name + "weight" in tensors:
            if tensors[name + "weight"] != (dtype, [rows, width]):
                return None
        else:
            step = -(-rows // parts)
            for i, start in enumerate(range(0, rows, step)):
                if tensors.get(f"{name}shard_{i}.weight") != (dtype, [min(step, rows - start), width]):
                    return None
        stride = width * (1 if dtype == "F8_E4M3" else 2)
        credit += rows * stride
        # SGLang layers/vocab_parallel_embedding.py:48,273-289 pads again.
        host += (-(-rows // 64) * 64 if backend == "sglang" else rows) * stride
    return credit, host


def account_engram(pm: PreparedModel, hw: HardwareDescriptor) -> PreparedModel:
    """Attach evidence to a prepared checkpoint. Keep the original weights for other launches."""
    arch, be = pm.arch, pm.backend
    if (arch.architecture not in (_LM, _VL) or be not in _VERSIONS or hw.backend_version(be) != _VERSIONS[be]
            or not hw.gpu or hw.gpu.vendor != "nvidia" or hw.gpu.unified_memory or not arch.checkpoint_bytes
            or pm.spec.trust_remote_code or (be == "sglang" and arch.architecture != _VL)):
        return pm
    from rigtune.pairing import _local_params

    try:
        root = Path(pm.spec.hf_id)
        if not root.is_dir():
            root = snapshot_dir(pm.spec)
            if root is None:
                return pm
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if cfg.get("architectures") != [arch.architecture]:
            return pm
        text = cfg.get("text_config", cfg)
        # SGLang models/qwen4_exp.py:2475-2482 falls back to the parent setting.
        if be == "sglang" and "split_ngram_parts" not in text:
            text = dict(text, split_ngram_parts=cfg.get("split_ngram_parts", 512))
        if not text.get("ple_layer_ids"):
            return pm
        declared = text.get("ple_embedding_dtype")
        quant = cfg.get("quantization_config") or text.get("quantization_config") or {}
        if arch.stored_as:
            # vLLM common/ngram_embedding.py:224-242. Per-module exclusions
            # can turn a nominal FP8 checkpoint into a BF16 table.
            if (be != "vllm" or arch.stored_as != "ckpt-fp8" or quant.get("quant_method") != "fp8"
                    or quant.get("ignored_layers") or quant.get("modules_to_not_convert")
                    or declared not in (None, "float8_e4m3fn")):
                return pm
            precision, dtype = arch.stored_as, "F8_E4M3"
        elif not quant and declared is None:
            precision, dtype = "bf16", "BF16"
        else:
            return pm
        if precision not in pm.weights_bytes:
            return pm
        # Count only what the original size included. Validate ownership, shapes,
        # offsets and every shard, even for stored quantizations sized by file.
        files = sorted(root.glob("*.safetensors"))
        tensors = {}
        count = _local_params(root, files, tensors)
        if not count or sum(path.stat().st_size for path in files) != arch.checkpoint_bytes:
            return pm
        if not arch.stored_as and count != arch.num_params:
            return pm
        prefix = "model.language_model" if arch.architecture == _VL else "model"
        sizes = _tables(text, tensors, be, prefix, dtype)
        if sizes and sizes[0] < pm.weights_for(precision):
            pm.engram[precision] = sizes
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        logger.debug("Cannot verify Engram tables: %s", exc)
    return pm
