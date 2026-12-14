"""Simulate rigtune's admission queue under open-loop agent traffic: does serving follow-ups first finish agent tasks
sooner than serving requests in arrival order, and at what cost to new tasks? Free to run; no GPU.

The queue is the real one (rigtune.serve.limits._Admission) on a simulated clock. Agent tasks arrive at random
(Poisson), each a chain of steps; a step is one request, and the next is sent after a think time (the tool running).
A task's first step queues as `interactive`, the rest as `followup`. The engine serves every admitted request at
once, each slowing as more share it: a request of work w (seconds alone) progresses at 1 / (1 + beta (n - 1)) with
n in flight, so throughput grows with the batch and saturates, as a decode-bound GPU does. Load is the arrival rate
over what --slots requests at once can serve.

  python benchmarks/sim_admission.py --loads 0.9,0.97,1.05 --steps fixed,uniform,heavy --bonus 0,10,30 \
      --out sim_admission.json

Closed-loop calibration levels cannot show this: with every user sending its next step at once, a task's mean time
is its steps times the live sessions over the throughput (Little's law), whatever the order; with arrivals that do
not wait for answers, the order decides who waits.
A refused request (429: queue full, timed out, or evicted) is sent again a second later, as a client honouring
Retry-After would, and its task's time includes the wait.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--slots", type=int, default=64, help="--max-in-flight")
    p.add_argument("--beta", type=float, default=0.05, help="slow-down per extra request in flight")
    p.add_argument("--work", type=float, default=1.0, help="a step's mean work, in seconds alone on the engine")
    p.add_argument("--work-dist", default="exp", choices=("fixed", "exp"), help="how a step's work varies")
    p.add_argument("--mean-steps", type=float, default=23.0, help="steps in an agent task, on average")
    p.add_argument("--steps", default="fixed,uniform,heavy",
                   help="task lengths: fixed, uniform (half to 1.5x the mean), heavy (Pareto, alpha 1.5)")
    p.add_argument("--think", type=float, default=1.0, help="mean seconds between a step's answer and the next")
    p.add_argument("--loads", default="0.9,0.97,1.05",
                   help="arrival rate over the slots' capacity (a batching engine queues little below about 0.95: "
                        "at 0.9, about 43 of 64 slots are in flight on average)")
    p.add_argument("--bonus", default="0,10,30", help="follow-up bonuses to try, seconds (the default is 10)")
    p.add_argument("--queue-timeout", type=float, default=30.0,
                   help="seconds before a waiting request gets 429 (as rigtune serve's default)")
    p.add_argument("--room", type=int, help="waiting room (--queue; default twice --slots, as rigtune serve's)")
    p.add_argument("--tasks", type=int, default=3000, help="tasks per run (the first and last 10%% not counted)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


def _steps(kind: str, mean: float, rng: random.Random) -> int:
    if kind == "fixed":
        return max(1, round(mean))
    if kind == "uniform":
        return rng.randint(max(1, round(mean / 2)), max(1, round(1.5 * mean)))
    if kind == "heavy":  # Pareto with alpha 1.5 (mean x_m * 3), floored at one step
        return max(1, round(mean / 3 * rng.paretovariate(1.5)))
    raise ValueError(kind)


def _rank(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 2)


def simulate(order: str, bonus: float, load: float, steps_kind: str, a: argparse.Namespace) -> Dict[str, Any]:
    """One run: `order` (fifo | priority) with the follow-up bonus at `bonus` seconds."""
    import anyio

    from rigtune.serve import limits as L

    async def run() -> Dict[str, Any]:
        saved = L.FOLLOWUP_BONUS_S
        L.FOLLOWUP_BONUS_S = bonus
        try:
            return _run(order, bonus, load, steps_kind, a, L)
        finally:
            L.FOLLOWUP_BONUS_S = saved

    return anyio.run(run)  # the queue's waiters hold anyio events, which need a running loop


def _run(order: str, bonus: float, load: float, steps_kind: str, a: argparse.Namespace, L: Any) -> Dict[str, Any]:
    rng = random.Random(a.seed)  # the same tasks for every policy at a load
    now = [0.0]
    room = a.room if a.room is not None else 2 * a.slots
    adm = L._Admission(L.ServingLimits(max_in_flight=a.slots, queue=room, queue_timeout=a.queue_timeout,
                                       order=order), lambda: now[0])
    capacity = a.slots / (1 + a.beta * (a.slots - 1)) / a.work  # requests a second with every slot busy
    lengths = [_steps(steps_kind, a.mean_steps, rng) for _ in range(a.tasks)]
    task_rate = load * capacity / statistics.fmean(lengths)
    events: List[Tuple[float, int, str, Any]] = []  # (time, seq, kind, payload)
    seq = itertools.count()
    t = 0.0
    for i in range(a.tasks):
        t += rng.expovariate(task_rate)
        heapq.heappush(events, (t, next(seq), "task", i))

    def work() -> float:
        return a.work if a.work_dist == "fixed" else rng.expovariate(1 / a.work)

    # The engine: processor sharing with slow-down, in virtual time V (the work each request in flight has done).
    v, finishing = 0.0, []  # heap of (V at which it finishes, seq, task)
    waiting: Dict[Any, int] = {}  # waiter -> task
    started: Dict[int, float] = {}
    step_of: Dict[int, int] = {}
    sent_at: Dict[int, float] = {}
    task_times: Dict[int, float] = {}
    waits: Dict[str, List[float]] = {"interactive": [], "followup": []}
    refused = 0

    def rate() -> float:
        n = len(finishing)
        return 1 / (1 + a.beta * (n - 1)) if n else 0.0

    def start(task: int, cls: str) -> None:
        waits[cls].append(now[0] - sent_at[task])
        heapq.heappush(finishing, (v + work(), next(seq), task))

    def send(task: int) -> None:
        nonlocal refused
        cls = "interactive" if step_of[task] == 0 else "followup"
        sent_at[task] = now[0]
        got = adm.arrive(cls, now[0])
        if got == L._ADMITTED:
            start(task, cls)
        elif got == L._FULL:
            refused += 1
            heapq.heappush(events, (now[0] + 1.0, next(seq), "send", task))  # Retry-After: 1
        else:
            waiting[got] = task
            heapq.heappush(events, (now[0] + a.queue_timeout, next(seq), "timeout", got))

    def admitted_since() -> None:
        for w in [w for w in waiting if w.state != "waiting"]:
            task = waiting.pop(w)
            if w.state == "admitted":
                start(task, w.cls)
            else:  # evicted: sent again after Retry-After
                heapq.heappush(events, (now[0] + 1.0, next(seq), "send", task))

    while events or finishing:
        r = rate()
        t_done = now[0] + (finishing[0][0] - v) / r if finishing else math.inf
        t_next = events[0][0] if events else math.inf
        t = min(t_done, t_next)
        v += (t - now[0]) * r
        now[0] = t
        if t_done <= t_next:
            _, _, task = heapq.heappop(finishing)
            cls = "interactive" if step_of[task] == 0 else "followup"
            adm.release(cls)
            admitted_since()
            step_of[task] += 1
            if step_of[task] >= lengths[task]:
                task_times[task] = now[0] - started[task]
            else:
                heapq.heappush(events, (now[0] + rng.expovariate(1 / a.think) if a.think > 0 else now[0],
                                        next(seq), "send", task))
            continue
        _, _, kind, payload = heapq.heappop(events)
        if kind == "task":
            started[payload], step_of[payload] = now[0], 0
            send(payload)
        elif kind == "send":
            send(payload)
        elif kind == "timeout" and payload.state == "waiting":
            adm.give_up(payload, "timed_out")
            task = waiting.pop(payload)
            refused += 1
            heapq.heappush(events, (now[0] + 1.0, next(seq), "send", task))
    lo, hi = a.tasks // 10, a.tasks - a.tasks // 10  # warm-up and wind-down left out
    counted = [task_times[i] for i in range(lo, hi)]
    slowdown = [task_times[i] / lengths[i] for i in range(lo, hi)]
    return {"order": order, "bonus_s": bonus if order == "priority" else None, "load": load, "steps": steps_kind,
            "task_p50_s": _rank(counted, 0.5), "task_p95_s": _rank(counted, 0.95),
            "task_mean_s": round(statistics.fmean(counted), 2), "per_step_p95_s": _rank(slowdown, 0.95),
            "new_task_wait_p95_s": _rank(waits["interactive"], 0.95),
            "followup_wait_p95_s": _rank(waits["followup"], 0.95), "refused": refused}


def main(argv: Optional[List[str]] = None) -> int:
    a = parse(argv)
    loads = [float(x) for x in a.loads.split(",")]
    kinds = [x.strip() for x in a.steps.split(",")]
    bonuses = [float(x) for x in a.bonus.split(",")]
    rows = []
    print(f"{'steps':8} {'load':>5} {'policy':>14} {'task p50':>9} {'p95':>8} {'mean':>8} {'new-task wait p95':>18}")
    for kind in kinds:
        for load in loads:
            for order, bonus in [("fifo", 0.0)] + [("priority", b) for b in bonuses]:
                row = simulate(order, bonus, load, kind, a)
                rows.append(row)
                name = "fifo" if order == "fifo" else f"bonus {bonus:g} s"
                print(f"{kind:8} {load:5.2f} {name:>14} {row['task_p50_s']:9.1f} {row['task_p95_s']:8.1f} "
                      f"{row['task_mean_s']:8.1f} {row['new_task_wait_p95_s']:18.2f}", flush=True)
    if a.out:
        a.out.write_text(json.dumps({"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                                     "runs": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
