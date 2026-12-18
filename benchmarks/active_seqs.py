"""Manual vLLM admission comparison. No automatic proposals or writes to the profile cache."""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path
from typing import Callable, Sequence

from rigtune.backends.base import LlmtraceHooks, free_port
from rigtune.backends.vllm import VllmBackend
from rigtune.calibrate import doctor
from rigtune.calibrate.admission import Observation, candidate, improves, observe
from rigtune.calibrate.admission_trace import Prompt, drive
from rigtune.calibrate.admission_watch import AdmissionWatch, active_override
from rigtune.calibrate.deadline import CLEANUP_S, TrialExpired, trial_deadline
from rigtune.models import Config, PreparedModel


def measure(backend: VllmBackend, cfg: Config, model: PreparedModel, hooks: LlmtraceHooks,
            trace: Sequence[Prompt], end: float) -> Observation:
    with tempfile.TemporaryDirectory() as folder, trial_deadline(end):
        floor = doctor.per_gpu_used_mb(hooks.gpu_ids)
        if not floor or set(floor) != set(hooks.gpu_ids):
            raise RuntimeError("cannot verify GPU memory")
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        proc = backend.launch(cfg, model, port, log_path=Path(folder) / "engine.log")
        try:
            if not proc.wait_ready(timeout=900):
                raise RuntimeError("engine did not become ready")
            watch = AdmissionWatch(url, hooks)
            watch.start()
            try:
                origin, outcomes = drive(url, hooks, trace, timeout=180)
            finally:
                watch.stop()
        finally:
            proc.stop()
            released = doctor.wait_for_release(floor, time.sleep)
        if not released or not proc.gone():
            raise RuntimeError("unverified release")
        log = proc.launch_log()
        if not log or active_override(log):
            raise RuntimeError("unknown or changed engine settings")
        polls = watch.samples(origin, origin + trace[-1].at_s)
        return observe(trace, origin, outcomes, polls)


def compare(cfg: Config, run: Callable[[Config, float], Observation], tpot_ms: float, ttft_ms: float,
            end: float, clock: Callable[[], float] = time.monotonic) -> Config | None:
    """Fresh processes in AB then BA order. The second pair can veto but never rescue the first."""
    if any(not math.isfinite(x) or x <= 0 for x in (ttft_ms, tpot_ms, end)):
        raise ValueError("invalid time limits")
    cost = 0.

    def trial(label: str, config: Config, held: int) -> Observation:
        nonlocal cost
        start = clock()
        result = run(config, end - held * cost)
        cost = max(cost, 1.2 * (clock() - start))
        if clock() >= end:
            raise TrialExpired()
        print(f"{label}   p95 ms from arrival to first token {result.ttft_ms:.2f}, "
              f"per output token after first {result.tpot_ms:.2f}, completion {result.latency_ms:.2f}, "
              f"output tok/s {result.tok_s:.2f}, median running {result.active}, "
              f"peak waiting {result.waiting_peak}, middle polls {result.samples}, "
              f"polls queued at peak running {result.queued_at_peak}", flush=True)
        return result

    control = trial("control", cfg, 0)
    test = candidate(cfg, control, tpot_ms)
    if test is None or end - clock() < 3 * cost + CLEANUP_S:
        return None
    cap = test.extra["max_num_active_seqs"]
    limited = trial(f"cap {cap}", test, 2)
    if not improves(control, limited, cap, tpot_ms, ttft_ms) or end - clock() < 2 * cost + CLEANUP_S:
        return None
    fresh = trial(f"fresh cap {cap}", test, 1)
    again = trial("fresh control", cfg, 0)
    return test if improves(again, fresh, cap, tpot_ms, ttft_ms) else None
