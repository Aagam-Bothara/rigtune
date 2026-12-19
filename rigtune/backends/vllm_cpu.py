"""vLLM-CPU backend (x86 with AVX512). Same server module as vLLM, CPU build of the package."""

from __future__ import annotations

import math
from typing import List, Optional

from rigtune.backends.base import LaunchSpec, LlmtraceHooks, ctx_grid, remote_code_allowed, render_extra
from rigtune.backends.vllm import vllm_serve_head
from rigtune.backends.vllm import PAGED_KV_FRACTION, VllmBackend
from rigtune.hfconfig import load_arch
from rigtune.memory import MemoryModel, kv_cache_bytes
from rigtune.models import Config, GiB, HardwareDescriptor, ModelSpec, PreparedModel
from rigtune.quantized import stored_quant


class VllmCpuBackend(VllmBackend):
    name = "vllm-cpu"
    runtime_workspace_bytes = int(1.0 * GiB)

    def supports(self, hw: HardwareDescriptor, model: ModelSpec) -> bool:
        if not hw.cpu.avx512:
            return False
        try:
            load_arch(model)
        except Exception:
            return False
        return True

    def precisions(self, hw: HardwareDescriptor) -> List[str]:
        return ["bf16"]

    supports_tp = False

    def kv_dtypes(self, hw: HardwareDescriptor) -> List[str]:
        return []

    def spec_variants(self, cfg: Config, model: PreparedModel, hw: Optional[HardwareDescriptor] = None,
                      all_methods: bool = False, min_batch: Optional[int] = None) -> List[Config]:
        return []

    def spec_notes(self, cfg: Config, model: PreparedModel, hw: Optional[HardwareDescriptor] = None,
                   all_methods: bool = False, min_batch: Optional[int] = None) -> List[str]:
        return []  # offered no speculation, so nothing to say about any method (vLLM's suffix check included)

    def tier_refusal(self, cfg: Config, model: PreparedModel) -> Optional[str]:
        return "vLLM on CPU keeps its KV cache in host RAM already"

    def memory_model(self, hw: HardwareDescriptor) -> MemoryModel:
        return self.calibrated_memory(hw, lambda cfg: int(cfg.ctx * cfg.batch * PAGED_KV_FRACTION), "cpu")

    def candidate_configs(self, hw: HardwareDescriptor, model: PreparedModel, min_ctx: int = 0) -> List[Config]:
        ctxs = [c for c in ctx_grid(model.arch.max_position_embeddings, min_ctx) if c <= 8192] or ctx_grid(
            model.arch.max_position_embeddings, min_ctx
        )[:1]
        return [
            Config(backend=self.name, quant=stored_quant(model.weights_bytes) or "bf16", ctx=ctx, batch=batch)
            for ctx in ctxs
            for batch in (4, 16, 64)
        ]

    def default_config(self, hw: HardwareDescriptor, model: PreparedModel, min_ctx: int = 0) -> Config:
        return Config(
            backend=self.name, quant=stored_quant(model.weights_bytes) or "bf16",
            ctx=min(max(4096, min_ctx), model.arch.max_position_embeddings), batch=16,
        )

    def launch_spec(self, cfg: Config, model: PreparedModel, port: int) -> LaunchSpec:
        reason = self.config_refusal(cfg, model)
        if reason:
            raise ValueError(reason)
        args = [
            *vllm_serve_head(model.hf_path or model.spec.hf_id),
            "--served-model-name", model.spec.hf_id,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-model-len", str(cfg.ctx),
            "--max-num-seqs", str(cfg.batch),
            "--dtype", "bfloat16",
        ]
        if cfg.prefill_budget is not None:
            args += ["--max-num-batched-tokens", str(cfg.prefill_budget)]
        if model.spec.revision:
            args += ["--revision", model.spec.revision]
        if remote_code_allowed(cfg, model):
            args += ["--trust-remote-code"]
        args += render_extra(cfg.extra)
        kv_gib = max(4, math.ceil(kv_cache_bytes(model, cfg, int(cfg.ctx * cfg.batch * PAGED_KV_FRACTION)) / GiB))
        env = {
            "VLLM_CPU_KVCACHE_SPACE": str(kv_gib),
            "VLLM_CPU_OMP_THREADS_BIND": "auto",
            "VLLM_TARGET_DEVICE": "cpu",
        }
        return LaunchSpec(args=args, env=env)

    def workload_hooks(self, hw: HardwareDescriptor, model: PreparedModel) -> LlmtraceHooks:
        return LlmtraceHooks(
            health_path="/health", model_name=model.spec.hf_id, tokenizer_id=model.spec.hf_id,
            tokenizer_revision=model.spec.revision, gpu_ids=[],
            process_memory=True, trust_remote_code=model.spec.trust_remote_code,
        )
