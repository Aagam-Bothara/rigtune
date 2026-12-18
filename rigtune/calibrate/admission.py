"""Judge one manual admission experiment on fixed arrivals. Never used to generate search variants."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Sequence

from rigtune.models import Config

if TYPE_CHECKING:
    from rigtune.calibrate.admission_trace import Prompt
    from rigtune.calibrate.measure import RequestOutcome


@dataclass(frozen=True)
class Observation:
    latency_ms: float
    ttft_ms: float
    tpot_ms: float
    tok_s: float
    active: int
    peak: int
    waiting_peak: int
    growing: bool
    queued_at_peak: int
    samples: int


def _p95(values: list[float]) -> float:
    return 1000 * sorted(values)[math.ceil(.95 * len(values)) - 1]


def observe(trace: Sequence[Prompt], origin: float, outcomes: Sequence[RequestOutcome],
            polls: Sequence[tuple[float, int, int]]) -> Observation:
    """Latency starts at the scheduled arrival. TPOT measures only time after the first token."""
    if not trace or len(trace) != len(outcomes) or trace[-1].at_s <= 0:
        raise ValueError("need every arrival from a nonempty sustained trace")
    span = trace[-1].at_s
    latency, first, per_token = [], [], []
    for prompt, row in zip(trace, outcomes):
        if (not row.ok or row.started_s is None or row.token_source != "usage" or row.tokens < 2
                or row.tokens != prompt.max_tokens or not 0 < row.ttft_s < row.duration_s
                or not math.isfinite(row.duration_s)):
            raise ValueError("failed request, missing timing or output length mismatch")
        lag = row.started_s - origin - prompt.at_s
        if not -1e-6 <= lag <= .05:
            raise ValueError("client missed the arrival schedule by more than 50 ms")
        latency.append(prompt.at_s + lag + row.duration_s)
        first.append(lag + row.ttft_s)
        per_token.append((row.duration_s - row.ttft_s) / (row.tokens - 1))
    duration = max(latency)
    elapsed = [end - p.at_s for end, p in zip(latency, trace)]
    if 2 * sum(first) >= sum(elapsed):
        raise ValueError("the trace is not decode-heavy")

    # Ignore warm-up and drain for contention, never for throughput or latency.
    middle = [(t, n, q) for t, n, q in polls if .1 * span <= t <= .9 * span]
    times = [.1 * span] + [t for t, _, _ in middle] + [.9 * span]
    if (len(middle) < 4 or any(not 0 <= b - a <= 1 for a, b in zip(times, times[1:]))
            or any(n < 0 or q < 0 for _, n, q in polls)):
        raise ValueError("insufficient running and waiting observations")
    waiting = [q for _, _, q in middle]
    half = len(waiting) // 2
    # Equal half medians can hide a queue building at the very end of arrivals.
    # Two increases without a drop count even if one poll repeats each update.
    # Two consecutive repeats mean the queue has settled. Exclude later drain.
    rises = repeats = 0
    for before, after in pairwise(q for t, _, q in polls if 0 <= t <= span):
        repeats = repeats + 1 if before == after else 0
        if after < before or repeats > 1:
            rises = 0
        elif after > before:
            rises += 1
    growing = rises >= 2 or statistics.median(waiting[-half:]) > statistics.median(waiting[:half])
    peak = max(n for _, n, _ in polls)
    return Observation(_p95(elapsed), _p95(first), _p95(per_token), sum(o.tokens for o in outcomes) / duration,
                       statistics.median_low(n for _, n, _ in middle), peak, max(q for _, _, q in polls),
                       growing,
                       sum(n == peak and q > 0 for _, n, q in middle), len(middle))


def candidate(cfg: Config, control: Observation, tpot_ms: float | None) -> Config | None:
    """Test 75% of the observed middle-window median, rounded down. Never override a manual setting."""
    if (not tpot_ms or not math.isfinite(tpot_ms) or not 0 < tpot_ms < control.tpot_ms
            or cfg.backend != "vllm" or cfg.tp != 1 or cfg.extra or cfg.fixed_parallel or cfg.spec_decode
            or cfg.kv_tier or control.peak > cfg.batch or control.active < 2):
        return None
    return cfg.model_copy(update={"extra": {"max_num_active_seqs": 3 * control.active // 4}})


def improves(control: Observation, capped: Observation, cap: int, tpot_ms: float, ttft_ms: float) -> bool:
    """Reject an unobserved cap, queue growth or a latency win bought with lost work."""
    return (1 <= cap < control.active and capped.peak == cap and capped.queued_at_peak >= 2
            and not capped.growing and capped.ttft_ms <= ttft_ms and capped.tpot_ms <= tpot_ms
            and capped.tpot_ms * 1.03 < control.tpot_ms and capped.tok_s >= control.tok_s
            and capped.latency_ms <= control.latency_ms)
