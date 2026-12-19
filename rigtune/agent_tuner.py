"""Measure sustained task concurrency on a fixed list of recorded sessions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from time import monotonic
from typing import Awaitable, Callable, Iterator, List, Optional, Sequence, Tuple

from rigtune.agent_replay import Outcome, Timings
from rigtune.calibrate.datasets import Session, Step
from rigtune.serve.limits import ServingLimits

MIN_TASKS = 20  # one miss is five percentage points
Trial = Callable[[Sequence[Session], int, ServingLimits], Awaitable[Sequence[Outcome]]]


def levels(available: int, ceiling: int) -> Iterator[Tuple[int, int]]:
    """Each load needs enough starts for 95% and at least one task per agent."""
    if available < MIN_TASKS:
        raise ValueError("too few tasks to judge 95%: supply at least 20 recorded sessions")
    users = min(ceiling, available)
    while users:
        yield users, max(MIN_TASKS, users)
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
    misses: dict[str, int]
    filler_error: Optional[str]

    @property
    def passed(self) -> bool:
        return (self.complete and not self.filler_error and self.started >= MIN_TASKS
                and 20 * self.on_time >= 19 * self.started)


def score(users: int, slots: Optional[int], stage: str, planned: int, durations: Sequence[Outcome],
          within: float, *, expired: bool = False) -> Run:
    """Every started task counts. A refusal, error or unfinished task has no completion time."""
    misses: Counter[str] = Counter()
    for t in durations:
        if isinstance(t, str):
            misses[t] += 1
        elif t is None:
            misses["unfinished"] += 1
        elif t > within:
            misses["too slow"] += 1
    on_time = len(durations) - sum(misses.values())
    filler_error = durations.filler_error if isinstance(durations, Timings) else None
    # Even the last task can be cancelled. Do not credit a rival for beating a shortened trial.
    complete = len(durations) == planned and not expired
    return Run(users, slots, stage, planned, len(durations), on_time, complete, dict(misses), filler_error)


@dataclass
class Result:
    runs: List[Run] = field(default_factory=list)
    default: Optional[int] = None
    chosen: Optional[Run] = None
    timed_out: bool = False
    rejected: dict[int, str] = field(default_factory=dict)

    @property
    def next_load(self) -> Optional[int]:
        if self.chosen is None:
            return None
        return min((n for n in self.rejected if n > self.chosen.users), default=None)


async def search(sessions: Sequence[Session], ceiling: int, within: float, deadline: float, trial: Trial,
                 *, measured: Optional[int] = None) -> Result:
    """Confirm each possible win in reverse order. Keep searching for a passing default after a tuned win."""
    result = Result()
    top, _ = next(levels(len(sessions), ceiling))
    if monotonic() >= deadline:
        result.timed_out = True
        return result
    # Compile the first batch on synthetic prompts, outside all scored trials and their cache namespaces. They are
    # about 500 tokens long, as calibration's are: kernels that first run on a long prompt would otherwise be
    # compiled inside the first scored trial. Each starts with its own number, so none reuses another's prefix.
    warm = [Session(f"warm{i}", "", (Step(user=f"{i}: " + f"Write the number {i} in words. " * 64, max_tokens=16,
                                          primer=True),)) for i in range(top)]
    await trial(warm, top, ServingLimits())
    tested = set()
    holdout_end = len(sessions)

    async def compare(users: int) -> None:
        """Only a completed comparison can establish a passing load or an upper bound."""
        nonlocal holdout_end
        count = max(MIN_TASKS, users)
        start = holdout_end - count
        if start >= max(MIN_TASKS, top):
            check = ("holdout", sessions[start:holdout_end])
        else:
            check = ("repeat", sessions[:count])
        policies = [None, users // 2] if users > 1 else [None]
        pair: List[Run] = []
        for stage, tasks in [("search", sessions[:count]), check]:
            if stage == "holdout":
                holdout_end = start  # even a failed confirmation spent this panel
            for slots in policies:
                if monotonic() >= deadline:
                    result.timed_out = True
                    return
                limits = ServingLimits(max_in_flight=slots, queue=users if slots else None)
                durations = await trial(tasks, users, limits)
                row = score(users, slots, stage, count, durations, within, expired=monotonic() >= deadline)
                result.runs.append(row)
                if not row.complete:
                    result.timed_out = True
                    return
                pair.append(row)
                if stage == "search" and len(pair) == 2:
                    near = not row.passed and 20 * (row.on_time + 1) >= 19 * count
                    if not pair[0].passed or near:
                        # Expand this search in place. Confirm exactly these settings in reverse.
                        for extra in (3 * users // 4, measured):
                            if extra and extra < users and extra not in policies:
                                policies.append(extra)
            if not any(r.passed for r in pair):
                break
            policies.reverse()

        tested.add(users)
        if any(r.filler_error and r.slots is None for r in pair):
            result.rejected[users] = "could not sustain the default load"
            return
        if len(pair) != 2 * len(policies):
            result.rejected[users] = "missed"
            return
        base = [r for r in pair if r.slots is None]
        if all(r.passed for r in base):
            result.default = max(users, result.default or 0)
            winner = base[-1]
        else:
            # Keep search and confirmation paired by slot count. Compare the weakest tuned score
            # against the strongest default, preferring the first policy on an exact tie.
            candidates = []
            for slots in policies:
                if slots is None:
                    continue
                rows = [r for r in pair if r.slots == slots]
                if all(r.passed for r in rows):
                    candidates.append((min(r.on_time for r in rows), rows[-1]))
            if not candidates:
                result.rejected[users] = "missed"
                return
            worst, winner = max(candidates, key=lambda item: item[0])
            if worst - max(r.on_time for r in base) <= max(1, count * 0.02):
                result.rejected[users] = "passed without a clear win over defaults"
                return
        if result.chosen is None or users > result.chosen.users:
            result.chosen = winner

    # Refine the recommendation first. Then use the same comparisons to find the default's own boundary.
    for defaults in (False, True):
        while not result.timed_out:
            low = result.default if defaults else result.chosen and result.chosen.users
            if low is None:
                level = next((n for n, _ in levels(len(sessions), ceiling) if n not in tested), None)
                if level is None:
                    break
            else:
                high = min((n for n in tested if n > low), default=top + 1)
                if high - low <= 1:
                    break
                level = (high + low) // 2
            await compare(level)
    return result
