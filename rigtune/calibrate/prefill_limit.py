"""Adaptive long-prefill token threshold proposal and evaluation (Part H).

Proposes a single vLLM comparison with:
    --long-prefill-token-threshold T --long-prefill-token-threshold-adaptive
while holding the total step token budget (`Config.prefill_budget` / `--max-num-batched-tokens`) fixed.

Grounded in vLLM 0.33.0:
- `vllm/config/scheduler.py:79-90`: 0 disables the cap; adaptive mode floors the cap at
  `input_budget // num_eligible_reqs` and applies only when `long_prefill_token_threshold > 0`.
- `vllm/config/scheduler.py:296-300`: encoder-decoder models disable chunked prefill and reset the cap to 0.
- `vllm/config/scheduler.py:355-360`: raises `ValueError` when `long_prefill_token_threshold > max_model_len`.
- `vllm/v1/core/sched/scheduler.py:754-769`: bypasses the cap when `num_eligible_reqs <= 1`.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from rigtune.models import Config, HardwareDescriptor

DEFAULT_BLOCK_SIZE = 16
DEFAULT_VLLM_BATCHED_TOKENS = 2048
MIN_GROUP_SIZE = 3
MIN_GAP_RATIO = 2.0
MIN_MEDIAN_RATIO = 3.0
MIN_SHORT_IMPROVEMENT = 0.10
MAX_LONG_REGRESSION = 0.25
MAX_THROUGHPUT_DROP = 0.05


@dataclass(frozen=True)
class PrefillObservation:
    """One measured request used to check short/long prefill competition."""

    prompt_tokens: int
    cached_tokens: int = 0
    ttft_ms: Optional[float] = None
    output_tokens: int = 0
    queue_delay_ms: Optional[float] = None
    ok: bool = True
    error: Optional[str] = None

    @property
    def uncached_tokens(self) -> int:
        return max(0, int(self.prompt_tokens) - max(0, int(self.cached_tokens)))


@dataclass(frozen=True)
class PrefillGroupStats:
    """Summary of one uncached-length group (short or long)."""

    count: int
    ok: int
    errors: int
    median_uncached_tokens: Optional[float]
    ttft_p50_ms: Optional[float]
    ttft_p95_ms: Optional[float]
    queue_delay_p50_ms: Optional[float]
    queue_delay_p95_ms: Optional[float]
    output_tokens: int


@dataclass(frozen=True)
class PrefillGroupReport:
    """Short/long prefill comparison report for one trial."""

    split_tokens: int
    short: PrefillGroupStats
    long: PrefillGroupStats
    total_requests: int
    completed_requests: int
    errors: int
    output_tokens: int
    duration_s: Optional[float]
    req_s: Optional[float]
    output_tok_s: Optional[float]
    queue_delay_p50_ms: Optional[float]
    queue_delay_p95_ms: Optional[float]


@dataclass(frozen=True)
class PrefillLimitProposal:
    """Result of checking whether to run one adaptive long-prefill trial."""

    candidate: Optional[Config]
    reason: str
    threshold: Optional[int] = None
    split_tokens: Optional[int] = None
    effective_budget: Optional[int] = None
    baseline_report: Optional[PrefillGroupReport] = None


@dataclass(frozen=True)
class PrefillComparison:
    """Outcome of comparing a baseline trial against an adaptive long-prefill trial."""

    keep_candidate: bool
    verdict: str
    reason: str
    baseline: PrefillGroupReport
    candidate: PrefillGroupReport
    short_ttft_p95_ratio: Optional[float]
    long_ttft_p95_ratio: Optional[float]
    completed_ratio: Optional[float]


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def split_short_long_uncached(
    observations: Sequence[PrefillObservation],
    *,
    min_group_size: int = MIN_GROUP_SIZE,
) -> Tuple[Optional[int], str]:
    """Find an unambiguous uncached-token split between competing short and long prompts.

    Returns ``(split_tokens, reason)``. Returns ``(None, reason)`` for uniform, too-small,
    or ambiguous (e.g. trimodal / continuous ramp) prompt-length distributions.
    """
    lengths = sorted(o.uncached_tokens for o in observations if o.uncached_tokens > 0)
    if len(lengths) < 2 * min_group_size:
        return None, f"need at least {2 * min_group_size} requests with uncached prompts (got {len(lengths)})"

    best_idx = -1
    best_ratio = 0.0
    ratios: list[Tuple[int, float]] = []
    for idx in range(len(lengths) - 1):
        ratio = lengths[idx + 1] / lengths[idx]
        ratios.append((idx, ratio))
        if idx + 1 >= min_group_size and len(lengths) - (idx + 1) >= min_group_size:
            if ratio > best_ratio:
                best_ratio = ratio
                best_idx = idx

    if best_idx < 0 or best_ratio < MIN_GAP_RATIO:
        return None, f"prompt uncached lengths are uniform or continuous (largest valid gap ratio {best_ratio:.2f} < {MIN_GAP_RATIO:.1f})"

    short = lengths[: best_idx + 1]
    long = lengths[best_idx + 1 :]
    short_median = statistics.median(short)
    long_median = statistics.median(long)
    if long_median < MIN_MEDIAN_RATIO * short_median:
        return None, (
            f"short/long uncached medians too close ({short_median:.0f} vs {long_median:.0f}; "
            f"need >= {MIN_MEDIAN_RATIO:.1f}x separation)"
        )

    # Reject ambiguous multi-cluster distributions where another cluster boundary is nearly as large
    # as the chosen split or splits the short group itself.
    other_big_gaps = [r for i, r in ratios if i != best_idx and r >= MIN_GAP_RATIO]
    if other_big_gaps and best_ratio < 1.5 * max(other_big_gaps):
        return None, (
            f"ambiguous multi-cluster uncached length distribution "
            f"(primary gap {best_ratio:.2f}x vs secondary gap {max(other_big_gaps):.2f}x)"
        )
    if short[-1] / short[0] > 3.0:
        return None, f"short uncached group is too spread out ({short[0]}..{short[-1]} tokens)"

    split_tokens = (short[-1] + long[0]) // 2
    return split_tokens, f"bimodal uncached split at {split_tokens} tokens (short median {short_median:.0f}, long median {long_median:.0f})"


def _group_stats(items: Sequence[PrefillObservation]) -> PrefillGroupStats:
    ok_items = [o for o in items if o.ok and o.error is None]
    errors = len(items) - len(ok_items)
    uncached = [o.uncached_tokens for o in items if o.uncached_tokens > 0]
    ttfts = [o.ttft_ms for o in ok_items if o.ttft_ms is not None]
    queues = [o.queue_delay_ms for o in ok_items if o.queue_delay_ms is not None]
    return PrefillGroupStats(
        count=len(items),
        ok=len(ok_items),
        errors=errors,
        median_uncached_tokens=float(statistics.median(uncached)) if uncached else None,
        ttft_p50_ms=_percentile(ttfts, 0.50),
        ttft_p95_ms=_percentile(ttfts, 0.95),
        queue_delay_p50_ms=_percentile(queues, 0.50),
        queue_delay_p95_ms=_percentile(queues, 0.95),
        output_tokens=sum(max(0, int(o.output_tokens)) for o in ok_items),
    )


def summarize_prefill_groups(
    observations: Sequence[PrefillObservation],
    *,
    split_tokens: int,
    duration_s: Optional[float] = None,
) -> PrefillGroupReport:
    """Build the short/long prefill report for one trial."""
    # Exclude fully cached requests (0 uncached tokens) from the short uncached group, matching split_short_long_uncached.
    short_items = [o for o in observations if 0 < o.uncached_tokens <= split_tokens]
    long_items = [o for o in observations if o.uncached_tokens > split_tokens]
    short_stats = _group_stats(short_items)
    long_stats = _group_stats(long_items)
    ok_all = [o for o in observations if o.ok and o.error is None]
    total = len(observations)
    completed = len(ok_all)
    errors = total - completed
    output_tokens = sum(max(0, int(o.output_tokens)) for o in ok_all)
    all_queues = [o.queue_delay_ms for o in ok_all if o.queue_delay_ms is not None]
    req_s = (completed / duration_s) if (duration_s is not None and duration_s > 0) else None
    output_tok_s = (output_tokens / duration_s) if (duration_s is not None and duration_s > 0) else None
    return PrefillGroupReport(
        split_tokens=split_tokens,
        short=short_stats,
        long=long_stats,
        total_requests=total,
        completed_requests=completed,
        errors=errors,
        output_tokens=output_tokens,
        duration_s=duration_s,
        req_s=req_s,
        output_tok_s=output_tok_s,
        queue_delay_p50_ms=_percentile(all_queues, 0.50),
        queue_delay_p95_ms=_percentile(all_queues, 0.95),
    )


def _vllm_flags_supported() -> Tuple[bool, str]:
    from rigtune.backends import vllm as vl

    has_t, origin_t = vl.feature_answer("long_prefill_threshold")
    if not has_t:
        return False, f"vLLM lacks --long-prefill-token-threshold {origin_t}"
    has_a, origin_a = vl.feature_answer("long_prefill_threshold_adaptive")
    if not has_a:
        return False, f"vLLM lacks --long-prefill-token-threshold-adaptive {origin_a}"
    return True, "supported"


def _has_short_ttft_delay(short: PrefillGroupStats, ttft_limit_ms: Optional[float]) -> Tuple[bool, str]:
    if short.ok < MIN_GROUP_SIZE or short.ttft_p50_ms is None or short.ttft_p95_ms is None:
        return False, f"fewer than {MIN_GROUP_SIZE} completed short-prompt TTFT samples"
    if ttft_limit_ms is not None and short.ttft_p95_ms >= 0.75 * ttft_limit_ms:
        return True, f"short p95 TTFT ({short.ttft_p95_ms:.1f} ms) is near or above the {ttft_limit_ms:.1f} ms limit"
    if short.ttft_p95_ms >= 100.0 and short.ttft_p95_ms >= max(short.ttft_p50_ms * 1.5, short.ttft_p50_ms + 50.0):
        return True, (
            f"short prompts show head-of-line tailing "
            f"(p50 {short.ttft_p50_ms:.1f} ms, p95 {short.ttft_p95_ms:.1f} ms)"
        )
    return False, (
        f"no reliable short-request TTFT delay "
        f"(short p50 {short.ttft_p50_ms:.1f} ms, p95 {short.ttft_p95_ms:.1f} ms)"
    )


def propose_long_prefill_trial(
    base: Config,
    *,
    concurrency: int,
    observations: Sequence[PrefillObservation],
    objective: str,
    ttft_limit_ms: Optional[float] = None,
    goal_metrics: Sequence[str] = (),
    hw: Optional[HardwareDescriptor] = None,
    effective_budget: Optional[int] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    duration_s: Optional[float] = None,
    flags_supported: Optional[bool] = None,
    is_encoder_decoder: bool = False,
) -> PrefillLimitProposal:
    """Propose one adaptive long-prefill vLLM trial when competing mixed uncached traffic warrants it.

    Designed as a single small entry point for the fast proposer (Part C): returns a
    ``PrefillLimitProposal`` whose ``candidate`` is either a copy of ``base`` with
    ``long_prefill_token_threshold=T`` and ``long_prefill_token_threshold_adaptive=True``
    (holding ``prefill_budget`` fixed), or ``None`` with an explicit skip reason.
    """
    if base.backend != "vllm":
        return PrefillLimitProposal(None, f"adaptive long-prefill cap is vLLM-only (backend={base.backend})")
    if base.fixed_parallel:
        return PrefillLimitProposal(None, "skipped on fixed-parallel seed command")
    if is_encoder_decoder:
        return PrefillLimitProposal(None, "encoder-decoder models disable chunked prefill and long_prefill_token_threshold")
    if base.extra.get("enable_chunked_prefill") is False or base.extra.get("no_enable_chunked_prefill") is True:
        return PrefillLimitProposal(None, "chunked prefill is disabled in Config.extra")
    if (
        base.long_prefill_token_threshold is not None
        or base.long_prefill_token_threshold_adaptive
        or "long_prefill_token_threshold" in base.extra
        or "long_prefill_token_threshold_adaptive" in base.extra
    ):
        return PrefillLimitProposal(None, "long-prefill threshold is already set or locked by user flags")

    has_ttft_limit = (ttft_limit_ms is not None and ttft_limit_ms > 0) or any(
        str(m).startswith("ttft_") for m in goal_metrics
    )
    if not has_ttft_limit:
        return PrefillLimitProposal(
            None,
            f"objective={objective!r} has no explicit first-token limit (requires ttft_limit_ms or a ttft_* goal)",
        )
    if concurrency < 2:
        return PrefillLimitProposal(None, f"concurrency={concurrency} has no competing concurrent requests")

    if flags_supported is None:
        supported, why_flags = _vllm_flags_supported()
    else:
        supported, why_flags = bool(flags_supported), ("supported" if flags_supported else "vLLM flags not supported")
    if not supported:
        return PrefillLimitProposal(None, why_flags)

    split_tokens, split_reason = split_short_long_uncached(observations)
    if split_tokens is None:
        return PrefillLimitProposal(None, split_reason)

    report = summarize_prefill_groups(observations, split_tokens=split_tokens, duration_s=duration_s)
    delayed, delay_reason = _has_short_ttft_delay(report.short, ttft_limit_ms)
    if not delayed:
        return PrefillLimitProposal(None, delay_reason, split_tokens=split_tokens, baseline_report=report)

    assert report.short.median_uncached_tokens is not None
    assert report.long.median_uncached_tokens is not None
    block = max(1, int(block_size))
    threshold = int(math.ceil(report.short.median_uncached_tokens / block) * block)
    if effective_budget is not None:
        budget = effective_budget
    elif base.prefill_budget is not None:
        budget = base.prefill_budget
    elif hw is not None:
        from rigtune.backends.vllm import vllm_default_batched_tokens

        budget = vllm_default_batched_tokens(hw)
    else:
        budget = DEFAULT_VLLM_BATCHED_TOKENS

    if threshold <= 0:
        return PrefillLimitProposal(None, "computed long_prefill_token_threshold is <= 0", split_tokens=split_tokens, baseline_report=report)
    if threshold > base.ctx:
        return PrefillLimitProposal(
            None,
            f"computed threshold ({threshold}) exceeds ctx ({base.ctx})",
            threshold=threshold,
            split_tokens=split_tokens,
            effective_budget=budget,
            baseline_report=report,
        )
    if threshold >= budget:
        return PrefillLimitProposal(
            None,
            f"computed threshold ({threshold}) is not below effective step token budget ({budget})",
            threshold=threshold,
            split_tokens=split_tokens,
            effective_budget=budget,
            baseline_report=report,
        )
    if threshold >= report.long.median_uncached_tokens:
        return PrefillLimitProposal(
            None,
            f"computed threshold ({threshold}) does not split below long-group median ({report.long.median_uncached_tokens:.0f})",
            threshold=threshold,
            split_tokens=split_tokens,
            effective_budget=budget,
            baseline_report=report,
        )

    candidate = base.model_copy(
        update={
            "long_prefill_token_threshold": threshold,
            "long_prefill_token_threshold_adaptive": True,
        }
    )
    return PrefillLimitProposal(
        candidate=candidate,
        reason=f"propose adaptive long-prefill threshold {threshold} (budget {budget} fixed): {delay_reason}",
        threshold=threshold,
        split_tokens=split_tokens,
        effective_budget=budget,
        baseline_report=report,
    )


def compare_prefill_trial(
    baseline: PrefillGroupReport,
    candidate: PrefillGroupReport,
    *,
    ttft_limit_ms: Optional[float] = None,
    min_short_improvement: float = MIN_SHORT_IMPROVEMENT,
    max_long_regression: float = MAX_LONG_REGRESSION,
    max_throughput_drop: float = MAX_THROUGHPUT_DROP,
) -> PrefillComparison:
    """Compare baseline vs adaptive long-prefill candidate on short/long p95 TTFT, work, queue delay, and errors."""
    short_ratio = (
        candidate.short.ttft_p95_ms / baseline.short.ttft_p95_ms
        if baseline.short.ttft_p95_ms and candidate.short.ttft_p95_ms is not None
        else None
    )
    long_ratio = (
        candidate.long.ttft_p95_ms / baseline.long.ttft_p95_ms
        if baseline.long.ttft_p95_ms and candidate.long.ttft_p95_ms is not None
        else None
    )
    completed_ratio = (
        candidate.completed_requests / baseline.completed_requests
        if baseline.completed_requests > 0
        else None
    )

    def _result(keep: bool, verdict: str, reason: str) -> PrefillComparison:
        return PrefillComparison(
            keep_candidate=keep,
            verdict=verdict,
            reason=reason,
            baseline=baseline,
            candidate=candidate,
            short_ttft_p95_ratio=short_ratio,
            long_ttft_p95_ratio=long_ratio,
            completed_ratio=completed_ratio,
        )

    if candidate.errors > baseline.errors:
        return _result(False, "reject_errors", f"candidate increased errors ({candidate.errors} vs {baseline.errors})")
    if (
        baseline.short.ttft_p95_ms is None
        or baseline.short.ttft_p95_ms <= 0
        or candidate.short.ttft_p95_ms is None
        or short_ratio is None
    ):
        return _result(False, "reject_errors", "missing or non-positive short-group p95 TTFT measurement")
    if baseline.long.ok > 0 and candidate.long.ok < math.ceil(baseline.long.ok * (1.0 - max_throughput_drop)):
        return _result(
            False,
            "reject_starvation",
            f"long-prompt completions dropped ({candidate.long.ok} vs {baseline.long.ok})",
        )
    if long_ratio is not None and long_ratio > 1.0 + max_long_regression:
        return _result(
            False,
            "reject_starvation",
            f"long-prompt p95 TTFT regressed by {(long_ratio - 1.0) * 100:.1f}% "
            f"({candidate.long.ttft_p95_ms:.1f} vs {baseline.long.ttft_p95_ms:.1f} ms)",
        )
    if ttft_limit_ms is not None and candidate.short.ttft_p95_ms > ttft_limit_ms:
        return _result(
            False,
            "reject_limit",
            f"candidate short p95 TTFT ({candidate.short.ttft_p95_ms:.1f} ms) still misses limit ({ttft_limit_ms:.1f} ms)",
        )
    if baseline.req_s and candidate.req_s is not None and candidate.req_s < baseline.req_s * (1.0 - max_throughput_drop):
        return _result(
            False,
            "reject_throughput",
            f"completed request rate dropped ({candidate.req_s:.2f} vs {baseline.req_s:.2f} req/s)",
        )
    if completed_ratio is not None and completed_ratio < 1.0 - max_throughput_drop:
        return _result(
            False,
            "reject_throughput",
            f"completed requests dropped ({candidate.completed_requests} vs {baseline.completed_requests})",
        )
    if short_ratio >= 1.0:
        return _result(
            False,
            "reject_regression",
            f"short p95 TTFT did not improve ({candidate.short.ttft_p95_ms:.1f} vs {baseline.short.ttft_p95_ms:.1f} ms)",
        )
    if short_ratio > 1.0 - min_short_improvement:
        return _result(
            False,
            "reject_tie",
            f"short p95 TTFT gain ({(1.0 - short_ratio) * 100:.1f}%) is within noise (< {min_short_improvement * 100:.0f}%)",
        )
    return _result(
        True,
        "accept",
        f"short p95 TTFT improved by {(1.0 - short_ratio) * 100:.1f}% "
        f"({baseline.short.ttft_p95_ms:.1f} -> {candidate.short.ttft_p95_ms:.1f} ms) without starving long prompts",
    )
