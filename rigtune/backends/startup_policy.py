"""One explicit startup experiment on a private calibration process, never on a saved launch."""

import os
import sys
from typing import Optional

from rigtune.backends.base import BaseBackend, LaunchSpec
from rigtune.backends.drained import stop_drained as stop_drained
from rigtune.backends.fork_policy import apply_fork
from rigtune.backends.offline_policy import apply_offline
from rigtune.backends.prefetch import apply_prefetch
from rigtune.models import Config, HardwareDescriptor, PreparedModel, TrialTiming


def linux() -> bool:
    return sys.platform == "linux"


def requested(cfg: Config, model: PreparedModel, hw: HardwareDescriptor) -> Optional[str]:
    trial = os.getenv("RIGTUNE_STARTUP_TRIAL")
    engines = {"vllm": ("0.33.0", "fork"), "sglang": ("0.5.23", "drain")}
    if not trial or not linux() or cfg.backend not in engines or not model or not hw:
        return None
    version, specific = engines[cfg.backend]
    if (trial not in ("prefetch", "offline", specific) or hw.backend_version(cfg.backend) != version
            or cfg.tp != 1 or cfg.fixed_parallel or cfg.extra or cfg.kv_tier or cfg.spec_decode
            or model.spec.trust_remote_code or not hw.gpu or hw.gpu.vendor != "nvidia"):
        return None
    return trial


def prepare(spec: LaunchSpec, trial: str, timing: TrialTiming, cfg: Config, model: PreparedModel,
            backend: BaseBackend, warm: bool) -> None:
    before = (spec.args.copy(), spec.runtime_env.copy())
    if trial == "fork":
        apply_fork(spec, cfg, model, backend)
    elif trial == "offline" and warm:
        apply_offline(spec, cfg, model, backend)
    elif trial == "prefetch":
        apply_prefetch(spec, cfg, model)
    if before != (spec.args, spec.runtime_env):
        timing.startup_trial = trial
