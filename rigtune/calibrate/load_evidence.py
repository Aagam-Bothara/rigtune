"""Describe client overlap for a single measured window, independently of engine-side batching."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from rigtune.calibrate.measure import RequestOutcome


def evidence(users: int, outcomes: Sequence[RequestOutcome], start: float | None, end: float | None) -> dict:
    """Count all sent work, including traffic that maintains load. Sweep only successful intervals.

    Use perf_counter seconds throughout. Missing successful intervals make the load unknown. A known
    load still needs separate error and quality checks before the trial can qualify.
    """
    sent = [o for o in outcomes if o.skipped is None]
    ok = [o for o in sent if o.ok]
    result = dict(requested=users, attempted=len(sent), completed=len(ok), failed=len(sent) - len(ok),
                  peak_overlap=None, mean_overlap=None, time_at_target_s=None, middle_fraction=None, valid=None)
    if ok and all(o.prompt_tokens is not None and o.prompt_tokens > 0 for o in ok):
        result["input_tokens"] = sum(o.prompt_tokens for o in ok)
    if (not sent or users < 1 or start is None or end is None
            or not math.isfinite(start) or not math.isfinite(end) or end <= start):
        return result

    events = []
    for o in ok:
        if o.started_s is None or o.duration_s is None or not math.isfinite(o.duration_s):
            return result
        finish = o.started_s + o.duration_s
        if not start <= o.started_s < finish <= end:
            return result
        events.extend(((o.started_s - start, 1), (finish - start, -1)))

    span = end - start
    active = peak = 0
    previous = area = at_target = middle = 0.0
    for now, delta in sorted(events):  # At a handoff, -1 precedes +1.
        area += active * (now - previous)
        if active >= users:
            at_target += now - previous
        if 10 * active >= 9 * users:
            middle += max(0.0, min(now, .9 * span) - max(previous, .1 * span))
        previous = now
        active += delta
        peak = max(peak, active)

    fraction = min(1.0, middle / (.8 * span))  # Roundoff in a full window can put it just over 1.
    result.update(peak_overlap=peak, mean_overlap=area / span, time_at_target_s=at_target,
                  middle_fraction=fraction, valid=len(ok) >= 2 * users and peak == users and fraction >= .5)
    return result
