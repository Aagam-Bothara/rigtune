"""Eligibility for an opt-in, child-only vLLM fork startup trial."""

from __future__ import annotations

import os
import platform
from pathlib import Path

from rigtune.backends.base import BaseBackend, LaunchSpec
from rigtune.hardware import _probe_gpus_pynvml
from rigtune.models import Config, PreparedModel

_METHOD = "VLLM_WORKER_MULTIPROC_METHOD"
# vLLM 0.33.0 model_executor/models/registry.py:155,202-203,427,617-620.
_TEXT = {"LlamaForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM"}
_TEXT_ONLY = {"Gemma4ForConditionalGeneration", "Qwen3_5ForConditionalGeneration",
              "Qwen3_5MoeForConditionalGeneration"}
# Accept only the ordinary generated serve command. In particular don't accept config files,
# aliases, NUMA binding, Ray, plugins, or IPC overrides we would have to interpret like vLLM.
_FLAGS = {
    "--served-model-name", "--host", "--port", "--max-model-len", "--max-num-seqs",
    "--gpu-memory-utilization", "--max-num-batched-tokens", "--quantization", "--dtype",
    "--kv-cache-dtype", "--revision", "--enable-prefix-caching", "--no-enable-prefix-caching",
    "--enable-prompt-tokens-details", "--language-model-only",
}
_UNSAFE_ENV = {
    _METHOD, "WSL_DISTRO_NAME", "WSL_INTEROP", "RAY_ADDRESS", "RAY_JOB_ID",
    "VLLM_PLUGINS", "VLLM_TARGET_DEVICE", "VLLM_ENABLE_V1_MULTIPROCESSING",
    "VLLM_USE_RAY_SPMD_WORKER", "VLLM_USE_RAY_COMPILED_DAG", "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES", "ZE_AFFINITY_MASK", "LD_PRELOAD",
}


def _one_gpu(visible: str | None) -> bool:
    # Inspect NVML metadata only. Never initialise CUDA in rigtune.
    try:
        cards = _probe_gpus_pynvml()
    except Exception:
        return False
    if len(cards) != 1:
        return False
    card = cards[0]
    return (card.vendor == "nvidia" and card.cc >= (8, 0) and not card.unified_memory
            and (visible is None or visible == "0" or bool(visible and visible == card.uuid)))


def apply_fork(spec: LaunchSpec, cfg: Config, model: PreparedModel, backend: BaseBackend) -> None:
    """Called only for a requested startup experiment. vLLM can still override fork to spawn."""
    if not (backend.name == cfg.backend == model.backend == "vllm" and cfg.tp == cfg.attn_dp == cfg.dcp == 1):
        return
    if (cfg.extra or cfg.fixed_parallel or cfg.kv_tier or cfg.spec_decode or cfg.kernels
            or model.spec.trust_remote_code or cfg.quant in model.hf_paths):
        return
    # CLI default is spawn (entrypoints/common/startup.py:147-149). Never replace a caller's
    # setting, nor rely on utils/system_utils.py:123-162 to handle every unsafe case.
    env = {**spec.runtime_env, **os.environ, **spec.env}
    if (platform.system() != "Linux" or "microsoft" in platform.release().lower()
            or _UNSAFE_ENV.intersection(env)):
        return
    args = spec.args
    if (len(args) < 3 or Path(args[0]).name != "vllm" or args[1] != "serve"
            or args[2] != (model.hf_path or model.spec.hf_id)
            or any(a.startswith("-") and a not in _FLAGS for a in args[2:])
            or cfg.text_only != ("--language-model-only" in args)):
        return
    arch = model.arch.architecture
    if model.arch.multimodal_arch:
        if arch not in _TEXT_ONLY or not cfg.text_only:
            return
    elif arch not in _TEXT:
        return

    try:
        facts = backend.facts()
    except (OSError, ValueError):
        return
    if (not facts or facts.engine != "vllm" or facts.version != "0.33.0"
            or arch not in (facts.archs or ())):
        return
    # --language-model-only does not waive the torch_shm check (config/vllm.py:1743-1752).
    if model.arch.multimodal_arch and (facts.flags or {}).get("--mm-tensor-ipc", {}).get("default") != "direct_rpc":
        return
    if _one_gpu(env.get("CUDA_VISIBLE_DEVICES")):
        spec.runtime_env[_METHOD] = "fork"
