"""Choose at most one already permitted variant of a fast-search leader."""

from __future__ import annotations

import math

from typing import Optional

from rigtune.calibrate.workload import Workload
from rigtune.models import ArchInfo, Config, TrialResult

# MLA's block in vLLM 0.33 depends on the kernel: FlashMLA 64 (v1/attention/backends/mla/flashmla.py:57-58),
# FlashInfer MLA 32 or 64 (flashinfer_mla.py:204-205), CUTLASS 128 (cutlass_mla.py:49-50), Triton a multiple of 16
# (triton_mla.py:114-115). FlashMLA's, the usual one on Hopper, stands for them.
VLLM_MLA_BLOCK = 64


def prefix_block_tokens(cfg: Config, arch: Optional[ArchInfo]) -> int:
    """The tokens one prefix-cache block of this engine and model holds, below which a shared prefix shares nothing
    an engine can cache. SGLang pages a token at a time by default (backends/sglang.py); vLLM's attention block is 16
    tokens (VLLM_BLOCK) but larger for hybrid layouts, whose linear-attention state raises it
    (backends/vllm.vllm_hybrid_kv, platforms/interface._align_hybrid_block_size), and for MLA. Anything not known
    falls back to 16."""
    from rigtune.backends.vllm import VLLM_BLOCK, vllm_hybrid_kv

    if cfg.backend == "sglang":
        return 1
    if cfg.backend != "vllm" or arch is None:
        return VLLM_BLOCK
    if arch.mla_head_dim:
        return VLLM_MLA_BLOCK
    if arch.linear_layers or (arch.sliding_layers and arch.full_attention_layers):
        try:
            return max(VLLM_BLOCK, int(vllm_hybrid_kv(cfg, arch).full_block))
        except Exception:
            return VLLM_BLOCK
    return VLLM_BLOCK


def propose(leader: TrialResult, users: int, workload: Workload,
            variants: dict[str, list[Config]], block_tokens: Optional[int] = None) -> tuple[str, Config, str] | None:
    """After a clear win, pick from the caller's legal, affordable variants at the selected load.

    The result is a comparison worth running, never a diagnosis or a prediction of a win.
    Each stage can vary just its own field. Config.key rounds the memory fraction, so compare
    the full configs too. No suitable comparison means the caller keeps ordinary order.
    """
    base = leader.config
    summary = leader.metrics
    level = summary.by_concurrency.get(str(users)) if summary.by_concurrency else summary
    observed = ((leader.timing.levels or {}).get(str(users)) if leader.timing else None) or {}
    windows = observed.get("windows", [])
    if (not leader.ok or summary.failed or summary.suspect or leader.replicas != 1 or leader.disagg
            or base.tp != 1 or base.fixed_parallel or base.backend not in ("vllm", "sglang")
            or (leader.startup and leader.startup.rewrites)
            or users < 1 or not level or not level.ok or level.concurrency != users
            or level.failed or level.suspect or level.sessions_cut or level.client_bound
            or (level.answers and level.answers.mostly_loops)
            or not windows or any(w.get("valid") is not True or w.get("requested") != users
                                  or w.get("failed") != 0 for w in windows)
            or sum(w.get("completed", 0) for w in windows) != level.requests):
        return None

    def choices(stage: str, field: str):
        for candidate in variants.get(stage, []):
            value = getattr(candidate, field)
            if value != getattr(base, field) and candidate == base.model_copy(update={field: value}):
                yield candidate

    # Only paired polls from this level, never the independent maxima in cache_pressure.
    pressure = observed.get("pressure", {})
    if pressure.get("samples", 0) > 0 and (pressure.get("high_and_waiting", 0) > 0
                                          or pressure.get("preempted", 0) > 0):
        why = ("preemptions" if pressure.get("preempted", 0) else "waiting with KV at least 90% full")
        # A smaller batch still above the offered load does not constrain active requests.
        smaller = [c for c in choices("batch", "batch") if 0 < c.batch < min(users, base.batch)]
        if smaller:
            return "batch", max(smaller, key=lambda c: c.batch), why
        # vLLM forces a different attention backend for fp8_e5m2 and int8_per_token_head.
        dtype = "fp8" if base.backend == "vllm" else "fp8_e5m2"
        for c in choices("kv", "kv_dtype"):
            if base.kv_dtype == "auto" and c.kv_dtype == dtype:
                return "kv", c, why
        return None

    if level.token_count_source not in ("usage", "tokenizer"):
        return None
    mean_output = level.output_tokens / level.requests
    tiny = mean_output <= 2
    # A shared prefix: a synthetic workload's, or the system prompt every line of a --workload-file starts with (by
    # the rough characters-per-token estimate), when it fills at least one prefix-cache block of this engine and
    # model (prefix_block_tokens): an engine caches whole blocks only.
    from rigtune.backends.vllm import VLLM_BLOCK
    from rigtune.calibrate.datasets import CHARS_PER_TOKEN

    block = block_tokens if block_tokens is not None else VLLM_BLOCK
    system = workload.shared_system or ""
    shared = workload.shared_prefix_tokens >= block or len(system) >= block * CHARS_PER_TOKEN
    if tiny and shared and base.prefix_cache is False:
        for c in choices("prefix", "prefix_cache"):
            if c.prefix_cache is True:
                return "prefix", c, "shared prompt, prefix caching disabled and short answers"

    # The workload's tokenizer average can cover different prompts. Require complete
    # engine usage over these exact windows before spending a launch on their length.
    inputs = [w.get("input_tokens") for w in windows]
    mean_input = sum(inputs) / level.requests if all(inputs) else None
    if mean_input is not None and mean_input >= max(2048, 16 * mean_output):
        larger = [c for c in choices("prefill", "prefill_budget")
                  if (c.prefill_budget or 0) > (base.prefill_budget or 0)]
        if larger:
            return ("prefill", max(larger, key=lambda c: c.prefill_budget),
                    f"mean input {mean_input:.1f} tokens, observed mean output {mean_output:.1f} tokens")
        return None
    if tiny or workload.decode_tokens <= 2:
        return None

    # The engine's draft counters cover the whole trial rather than one level. Restrict
    # shortening to a single load with measured zero acceptance, never a rounded log rate.
    acceptance = summary.spec_acceptance
    why = None
    if (base.spec_decode == "mtp:3" and len(summary.by_concurrency) <= 1
            and acceptance and acceptance.source == "vllm_metrics"
            and acceptance.rate == 0 and acceptance.mean_length == 1
            and acceptance.accepted_tokens == 0 and (acceptance.drafted_tokens or 0) >= level.requests):
        why = "no accepted draft tokens at this load"
    elif not base.spec_decode and len(level.ttft_samples_ms) == level.requests:
        # A lower bound on summed request time is users × seconds spent at exactly this
        # load. Require all TTFTs (rounded to 0.1 ms) to total less than half even that
        # bound. No averaging across loads, percentile subtraction or invented token times.
        seconds = [w.get("time_at_target_s") for w in windows]
        if (all(s is not None and math.isfinite(s) and s >= 0 for s in seconds)
                and all(t >= 0 for t in level.ttft_samples_ms)
                and 2 * sum(t + .05 for t in level.ttft_samples_ms) < 1000 * users * sum(seconds)):
            why = "most request time followed the first token"
    if why:
        for c in choices("spec", "spec_decode"):
            if c.spec_decode == "mtp:1":
                return "spec", c, why
    return None
