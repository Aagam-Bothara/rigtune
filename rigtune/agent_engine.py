"""Run one saved engine for every admission policy, without calibrating or restarting."""

from contextlib import contextmanager
import logging
import re
from pathlib import Path
from time import monotonic
from typing import Iterator, Tuple

from rigtune import cache, seed
from rigtune.backends import Process, free_port, get_backend
from rigtune.backends.base import LaunchPrepError
from rigtune.hardware import probe
from rigtune.models import PreparedModel, Profile, flag_name

logger = logging.getLogger(__name__)


# Both parsers accept abbreviations. Check normalized names before rendering or printing any of them.
_COMMON = """
host port served-model-name model tool-server grpc-port nnodes node-rank data-parallel-size
ssl-keyfile ssl-certfile ssl-ca-certs enable-ssl-refresh
""".split()
_BLOCKED = {
    "vllm": """
    kv-transfer-config ec-transfer-config kv-offloading-size kv-offloading-backend speculative-config spec-method
    uds grpc root-path middleware headless api-server-count distributed-executor-backend master-addr master-port
    device-ids data-parallel-rank data-parallel-size-local data-parallel-address data-parallel-external-lb
    """.split(),
    "sglang": """
    enable-hierarchical-cache enable-hicache hicache-storage-backend enable-lmcache lmcache-config-file
    enable-flexkv flexkv-config-file enable-unified-cache-external-linker unified-cache-external-linker-backend
    radix-cache-backend speculative-algorithm model-path fastapi-root-path smg-grpc-mode grpc-mode
    smg-http-sidecar-port grpc-http-sidecar-port disaggregation-mode decoupled-spec-role encoder-only
    use-ray dist-init-addr nccl-init-addr gated-launch-port dp-size
    """.split(),
}


def extra_flags(profile: Profile) -> list[str]:
    """Keep ordinary agent flags. Never display their values, even when rejecting one."""
    backend = profile.backend
    banned = _COMMON + _BLOCKED[backend] + list(seed.SECRET[backend])
    active = {k: v for k, v in profile.config.extra.items() if v is not None and v is not False}
    for key in active:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key):
            raise ValueError("choose a profile with valid extra flag names")
        name = flag_name(key).replace("_", "-")
        if seed.is_tls(name) or any(option.startswith(name) for option in banned):
            raise ValueError(f"remove extra flag --{name} to keep one isolated local server")
    return seed.passed_through(active)


def _checked_model(profile: Profile, model: str) -> PreparedModel:
    """Keep the same portability checks as serve and require isolation between measurements."""
    cfg, prepared = profile.config, profile.prepared
    if profile.model_id.lower() != model.lower():
        raise ValueError("choose a profile for the requested model")
    if prepared is None:
        raise ValueError("profile has no prepared model, run rigtune recalibrate first")
    if cfg.backend != profile.backend or prepared.backend != profile.backend:
        raise ValueError("the profile's backend must match its configuration and prepared model")
    if (profile.backend, profile.backend_version) not in (("vllm", "0.33.0"), ("sglang", "0.5.23")):
        raise ValueError("chat cache isolation has only been checked on vLLM 0.33.0 and SGLang 0.5.23")
    if profile.replicas != 1 or profile.disagg is not None:
        raise ValueError("choose a profile with one engine, optionally using tensor parallelism")
    if cfg.kv_tier is not None:
        raise ValueError("choose a profile without a KV tier")
    extra_flags(profile)
    if cfg.power_limit_w is not None or cfg.sm_clock_mhz is not None:
        raise ValueError("choose a profile without a power or clock setting")
    # These proposers keep their own cross-request history, beyond the prefix cache salt.
    method = (cfg.spec_decode or "").partition(":")[0]
    if (profile.backend, method) in (("vllm", "suffix"), ("sglang", "ngram")):
        raise ValueError(f"choose a profile without {method} speculation, which reuses text from earlier trials")
    from rigtune.layout import apply_replay_fraction

    hw = probe()
    refuse, warn = cache.portable_problems(profile, hw)
    for message in warn:
        logger.warning("--profile: %s", message)
    if refuse:
        raise ValueError("cannot serve this profile because " + " and ".join(refuse))
    apply_replay_fraction(profile, hw)
    return prepared


def _remaining(deadline: float) -> float:
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError("the engine startup deadline expired")
    return left


@contextmanager
def agent_engine(model: str, profile_path: Path, deadline: float) -> Iterator[Tuple[str, Profile]]:
    """Yield the upstream URL and checked profile. Only startup uses this deadline."""
    _remaining(deadline)
    try:
        profile = Profile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("cannot read the profile, choose a saved rigtune profile JSON file") from None
    prepared = _checked_model(profile, model)
    reuse = bool(profile.workload_spec.get("sessions")) or profile.options.get("reuse") == "on"
    backend = get_backend(profile.backend, report_reuse=reuse)
    backend.materialize(prepared, [profile.config.quant])
    try:
        port = free_port()
    except OSError:
        raise ValueError("could not reserve a local port for the engine") from None
    url = f"http://127.0.0.1:{port}"
    spec = backend.launch_spec(profile.config, prepared, port)
    log = cache.logs_dir() / prepared.spec.safe_id / "tune-agents.log"
    # Own the handle before start so Ctrl+C during startup cannot strand the process.
    proc = Process(spec, port, url + backend.health_path, log_path=log)
    _remaining(deadline)
    try:
        try:
            proc.start()
            ready = proc.wait_ready(timeout=_remaining(deadline))
        except TimeoutError:
            raise
        except LaunchPrepError as exc:  # before the engine: its installation is not the problem
            raise ValueError(f"could not start {profile.backend}: {exc}; see rigtune's MoE table store and {log}"
                             ) from None
        except OSError:
            raise ValueError(f"could not start {profile.backend}, check the engine installation and {log}") from None
        _remaining(deadline)
        if not ready:
            raise ValueError(f"{profile.backend} stopped before becoming ready, see {log}")
        yield url, profile
    finally:
        # A second Ctrl+C can interrupt the wait before the worker group is reaped.
        interrupted = None
        for _ in range(5):
            try:
                proc.stop()
                break
            except KeyboardInterrupt as exc:
                interrupted = exc
        if interrupted is not None:
            raise interrupted
