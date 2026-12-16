"""Measure a burst of simultaneously arriving tasks. Each policy sees the same full waves."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from typing import Awaitable, Callable, Iterator, List, Optional, Sequence, Tuple

from rigtune.calibrate.datasets import Session, Step
from rigtune.serve.limits import ServingLimits

MIN_TASKS = 20  # one miss is five percentage points
Trial = Callable[[Sequence[Session], int, ServingLimits], Awaitable[List[Optional[float]]]]


def levels(available: int, ceiling: int) -> Iterator[Tuple[int, int]]:
    """Descend by halves. Never let an under-filled final wave help a load pass."""
    if available < MIN_TASKS:
        raise ValueError("too few tasks to judge 95%: supply at least 20 recorded sessions")
    users = min(ceiling, available)
    while users:
        count = -(-MIN_TASKS // users) * users
        if count > available:
            users -= 1
            continue
        yield users, count
        users //= 2


@dataclass(frozen=True)
class Run:
    users: int
    slots: Optional[int]  # None is the actual serve default, no admission middleware
    stage: str
    planned: int
    started: int
    on_time: int
    complete: bool

    @property
    def passed(self) -> bool:
        return self.complete and self.started >= MIN_TASKS and 20 * self.on_time >= 19 * self.started


def score(users: int, slots: Optional[int], stage: str, planned: int, durations: Sequence[Optional[float]],
          within: float, *, expired: bool = False) -> Run:
    """Every started task counts. A refusal, error or unfinished task has no completion time."""
    on_time = sum(t is not None and t <= within for t in durations)
    # Even a full final wave can be cancelled. Do not credit a rival for beating a shortened trial.
    complete = len(durations) == planned and not expired
    return Run(users, slots, stage, planned, len(durations), on_time, complete)


@dataclass
class Result:
    runs: List[Run] = field(default_factory=list)
    default: Optional[int] = None
    chosen: Optional[Run] = None
    timed_out: bool = False


async def search(sessions: Sequence[Session], ceiling: int, within: float, deadline: float, trial: Trial) -> Result:
    """Confirm each possible win in reverse order. Keep searching for a passing default after a tuned win."""
    result = Result()
    top, _ = next(levels(len(sessions), ceiling))
    if monotonic() >= deadline:
        result.timed_out = True
        return result
    # Compile the first batch on synthetic prompts, outside all scored trials and their cache namespaces.
    warm = [Session(f"warm{i}", "", (Step(user=f"Write the number {i} in words.", max_tokens=8, primer=True),))
            for i in range(top)]
    await trial(warm, top, ServingLimits())
    used = 0
    for users, count in levels(len(sessions), ceiling):
        used = max(used, count)
        fresh = len(sessions) >= used + count
        check = ("holdout", sessions[-count:]) if fresh else ("repeat", sessions[:count])
        policies = [None, users // 2] if users > 1 else [None]
        pair: List[Run] = []
        for stage, tasks in [("search", sessions[:count]), check]:
            for slots in policies:
                if monotonic() >= deadline:
                    result.timed_out = True
                    return result
                limits = ServingLimits(max_in_flight=slots, queue=users if slots else None)
                durations = await trial(tasks, users, limits)
                row = score(users, slots, stage, count, durations, within, expired=monotonic() >= deadline)
                result.runs.append(row)
                if not row.complete:
                    result.timed_out = True
                    return result
                pair.append(row)
            if not any(r.passed for r in pair):
                break
            policies.reverse()
        if len(pair) != 2 * len(policies):
            continue
        base = [r for r in pair if r.slots is None]
        if all(r.passed for r in base):
            result.default = users
            result.chosen = result.chosen or base[-1]
            break
        tuned = [r for r in pair if r.slots is not None]
        if tuned and result.chosen is None and all(r.passed for r in tuned):
            # Even the weaker tuned run must beat the better default by more than one task and 2% of starts.
            gain = min(r.on_time for r in tuned) - max(r.on_time for r in base)
            if gain > max(1, count * 0.02):
                result.chosen = tuned[-1]
    return result
