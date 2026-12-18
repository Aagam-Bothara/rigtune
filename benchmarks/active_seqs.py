"""Manual vLLM admission comparison. No automatic proposals or writes to the profile cache."""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from pathlib import Path
from typing import Callable, Sequence

from rigtune import cache, hardware
from rigtune.backends.base import LlmtraceHooks, free_port
from rigtune.backends.vllm import VllmBackend, active_seqs_refusal
from rigtune.calibrate import doctor
from rigtune.calibrate.admission import Observation, candidate, improves, observe
from rigtune.calibrate.admission_trace import Prompt, drive, read_trace
from rigtune.calibrate.admission_watch import AdmissionWatch, active_override
from rigtune.calibrate.deadline import CLEANUP_S, TrialExpired, deadline_supported, trial_deadline
from rigtune.memory import estimate
from rigtune.models import Config, HardwareDescriptor, PreparedModel, Profile
from rigtune.pairing import immutable_revision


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


def _control(profile: Profile, hw: HardwareDescriptor, backend: VllmBackend) -> PreparedModel:
    cfg, model = profile.config, profile.prepared
    if (profile.backend != "vllm" or profile.backend_version != "0.33.0" or cfg.backend != "vllm"
            or not model or model.backend != "vllm" or not hw.gpu or hw.gpu.vendor != "nvidia"
            or profile.layout != "single" or profile.disagg or profile.replicas != 1 or profile.eval_set
            or cfg.tp != 1 or cfg.extra or cfg.fixed_parallel or cfg.spec_decode or cfg.kv_tier
            or cfg.power_limit_w or cfg.sm_clock_mhz or cfg.quant in model.hf_paths
            or cache.invalid_reason(profile, hw) or cache.portable_problems(profile, hw)[0]):
        raise ValueError("unsupported control")
    if active_seqs_refusal(cfg) or (cfg.text_only and backend.text_only_refusal()):
        raise ValueError("missing engine support")
    if (not estimate(hw, model, cfg, backend.memory_model(hw)).feasible
            or backend.config_refusal(cfg, model)):
        raise ValueError("control no longer fits")
    original = backend.launch_spec(cfg, model, 0)
    if original.args != profile.launch_args or original.env != profile.launch_env:
        raise ValueError("saved launch differs")
    if not Path(model.spec.hf_id).is_dir():
        revision = model.spec.revision or profile.model_revision
        if (not immutable_revision(revision) or (profile.model_revision and profile.model_revision != revision)
                or model.hf_path != model.spec.hf_id):
            raise ValueError("unverified checkpoint")
        model = model.model_copy(update={"spec": model.spec.model_copy(update={"revision": revision})})
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--tpot-ms", type=float, required=True, help="p95 per-output-token limit after first token")
    parser.add_argument("--ttft-ms", type=float, required=True, help="p95 first-token limit from scheduled arrival")
    parser.add_argument("--budget", type=float, required=True, help="total seconds including checks and cleanup")
    args = parser.parse_args(argv)
    end = time.monotonic() + args.budget
    step = "limits or deadline support"
    try:
        if (not deadline_supported() or not math.isfinite(args.budget) or args.budget <= CLEANUP_S
                or not all(math.isfinite(x) and x > 0 for x in (args.tpot_ms, args.ttft_ms))):
            raise ValueError
        step = "profile or trace"
        profile = Profile.model_validate_json(args.profile.read_bytes())
        trace = read_trace(args.trace)
        if trace[-1].at_s < 2 or any(p.max_tokens < 2 or p.max_tokens >= profile.config.ctx for p in trace):
            raise ValueError
        step = "checkpoint, hardware, flags or saved launch"
        hw = hardware.probe()
        backend = VllmBackend()
        model = _control(profile, hw, backend)
        hooks = backend.workload_hooks(hw, model)

        def run(cfg, deadline):
            if active_seqs_refusal(cfg) or not estimate(hw, model, cfg, backend.memory_model(hw)).feasible:
                raise ValueError
            return measure(backend, cfg, model, hooks, trace, deadline)

        step = "launch, trace, telemetry or shutdown"
        choice = compare(profile.config, run, args.tpot_ms, args.ttft_ms, end)
    except (Exception, TrialExpired):
        # Validation exceptions can include serialized credentials or prompt text.
        print(f"Admission comparison incomplete ({step}). No recommendation.")
        return 2
    if choice is None:
        print("No verified admission improvement. Keep the original command.")
        return 1
    cap = choice.extra["max_num_active_seqs"]
    print(f"Both pairs passed. Add --max-num-active-seqs {cap} to the same command. The profile is unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
