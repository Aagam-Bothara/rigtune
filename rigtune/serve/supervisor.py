"""Keep the winning backend alive: launch, health-check, restart with backoff."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from pathlib import Path
from typing import Optional, Sequence, Set, Union

import httpx

from rigtune.backends.base import BaseBackend, Process, free_port
from rigtune.models import Config, PreparedModel, Profile, StartupCost, flag_name

logger = logging.getLogger(__name__)


def check_text_only_profile(profile: Profile) -> None:
    """Recheck an explicit text-only pick on this install before replaying it."""
    if profile.options.get("text_only") != "on":
        return  # This includes the older automatic retry after multimodal profiling failed.
    from rigtune.backends.vllm import VllmBackend
    from rigtune.parallel import explicit_parallel

    cfg, model = profile.config, profile.prepared
    if (not cfg.text_only or profile.backend != "vllm" or cfg.backend != "vllm"
            or not model or model.backend != "vllm" or not model.arch.multimodal_arch
            or cfg.tp != 1 or cfg.fixed_parallel or explicit_parallel(cfg) or profile.replicas != 1
            or profile.layout != "single" or profile.phases != "unified" or profile.disagg is not None):
        raise ValueError("--text-only needs a single-GPU vLLM profile for a multimodal model")
    names = {"language_model_only", "no_language_model_only"}
    flags = [arg for arg in profile.launch_args if arg.startswith("--") and flag_name(arg) in names]
    if flags != ["--language-model-only"] or any(flag_name(key) in names for key in cfg.extra):
        raise ValueError("--text-only profile disagrees with the recorded --language-model-only setting")
    if reason := VllmBackend().text_only_refusal():
        raise ValueError(f"cannot restore --text-only: {reason}")


def startup_summary(backend: str, s: StartupCost) -> str:
    """One line on how a start went: seconds to ready and, for vLLM, whether its caches held."""
    parts = []
    if s.weights_s is not None:
        parts.append(f"weights {s.weights_s:.0f} s")
    if s.compile_cached is True:
        parts.append("compile cache hit")
    elif s.compile_cached is False:
        parts.append(f"compiled ({s.compile_s:.0f} s)" if s.compile_s is not None else "compiled")
    if s.warmup_s is not None:
        parts.append(f"kernel warm-up {s.warmup_s:.1f} s")
    if s.capture_s is not None:
        parts.append(f"CUDA graphs {s.capture_s:.0f} s")
    head = f"{backend} ready in {s.seconds:.0f} s" if s.seconds is not None else f"{backend} ready"
    return head + (": " + ", ".join(parts) if parts else "")

# Failed health polls in a row before a live backend is restarted, and before /health reports it not ready: one
# slow poll under load is not an outage, and readiness should not flap where the restart logic would wait.
MISSES_TOLERATED = 3

# How long an engine that restarts waits at most for room for its KV-cache tier before it goes without: the kernel can
# take "tens of seconds" to give back a killed engine's pinned pool (SGLang 0.5.23 srt/mem_cache/pool_host/base.py
# lines 285-288). vLLM 0.33.0 pins its region in /dev/shm for the GPU too (v1/kv_offload/cpu/gpu_worker.py lines
# 203-262, 816), so that comes back no sooner; its file goes with its process however that ends, unlinked once the
# worker has mapped it and filled only after (shared_offload_region.py lines 191-206, 243-249).
TIER_RELEASE_WAIT_S = 60.0
TIER_RELEASE_POLL_S = 1.0
# Once nothing of the old process is left (Process.gone), its memory is the kernel's again, and what is still missing
# is not its to give back: the host is looked at for this long more, then no longer.
TIER_SETTLE_S = 3.0


class TierRoom:
    """The replicas whose KV-cache tier was found to fit and that are not ready yet. What is free on the host still
    holds their tiers' memory, so a replica that looks for room of its own leaves it to them."""

    def __init__(self) -> None:
        self.lock = threading.Lock()  # held from a look at the host to the claim made on it
        self.changed = threading.Condition(self.lock)
        self.starting: Set["Supervisor"] = set()
        self.launching: Set["Supervisor"] = set()  # claimed replicas whose child process is already starting up

    def begin_launch(self, replica: "Supervisor") -> None:
        """`replica`'s child process has started and may already hold its host tier while finishing startup."""
        with self.lock:
            if replica in self.starting:
                self.launching.add(replica)

    def settled(self, replica: "Supervisor") -> None:
        """`replica` is ready, so its tier is no longer part of what is free; or it did not start, and takes none."""
        with self.lock:
            self.starting.discard(replica)
            self.launching.discard(replica)
            self.changed.notify_all()

    def wake(self) -> None:
        """Wake any replica waiting on a launching sibling (for example on shutdown)."""
        with self.lock:
            self.changed.notify_all()


def _is_gone(process: object) -> bool:
    """Whether nothing of a stopped engine is left (Process.gone); for a stand-in without that, whether it is dead."""
    gone = getattr(process, "gone", None)
    return bool(gone()) if gone is not None else not process.alive()  # type: ignore[attr-defined]


def _tier_refused(backend: BaseBackend, model: PreparedModel, cfg: Config, engines: int) -> Optional[str]:
    """Why `engines` engines cannot be launched with `cfg`'s KV-cache tier in what is free on this host now."""
    from rigtune.hardware import probe_cpu
    from rigtune.models import HardwareDescriptor
    from rigtune.pipeline import tier_refusal

    try:
        return tier_refusal(HardwareDescriptor(os="", python="", cpu=probe_cpu()), backend, model, cfg, engines)
    except Exception as exc:
        return f"its host memory could not be checked ({exc})"


def tier_warning(backend: BaseBackend, model: PreparedModel, cfg: Config, engines: int = 1) -> Optional[str]:
    """Why `cfg` is served without its KV-cache tier, or None when it can be launched with it on `engines` engines.

    A tier was sized for this host when it was calibrated. It is checked again before serving, by the same rules
    calibration used (pipeline.tier_refusal: the engine's own, host RAM and /dev/shm, the disk tier's engine,
    filesystem and space). When it no longer fits, the same configuration is served without the tier, with a
    warning, rather than launched into a failure the check already predicts (or swapping the host). That covers a
    profile with a vLLM disk tier, which is no longer offered, and one whose disk tier would now land on a network
    filesystem: neither is launched, nor launched host-only."""
    reason = _tier_refused(backend, model, cfg, engines)
    if not reason:
        return None
    warning = _without_tier(cfg, reason)
    logger.warning(warning)
    return warning


def _without_tier(cfg: Config, reason: str) -> str:
    return f"serving without the {cfg.kv_tier} KV-cache tier calibrated: {reason}"


class Supervisor:
    def __init__(
        self,
        backend: BaseBackend,
        cfg: Config,
        model: PreparedModel,
        port: Optional[int] = None,
        log_path: Optional[Path] = None,
        startup_timeout: float = 900.0,
        health_interval: float = 5.0,
        max_restarts: int = 5,
        power: Optional[object] = None,
        gpu_index: Optional[Union[int, Sequence[int]]] = None,
        tier_room: Optional[TierRoom] = None,
    ):
        self.gpu_index = gpu_index  # set for one replica of the replicas layout: its GPU, or its group of tp GPUs
        self.tier_room = tier_room  # shared by replicas that each have a KV-cache tier (layout.ReplicaSupervisor)
        self.backend = backend
        self.cfg = cfg
        self.model = model
        self.port = port or free_port()
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self.health_interval = health_interval
        self.max_restarts = max_restarts
        self.process: Optional[Process] = None
        self.restarts = 0
        self.last_error: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Held while a child is created or stopped, never while it starts up, so stop() can always reach it.
        self._lock = threading.Lock()
        self._ready = False  # started, and not MISSES_TOLERATED health polls in a row failed since
        self.power = power  # rigtune.power.PowerController when the profile carries a power setting
        self.power_error: Optional[str] = None
        self.tier_warning: Optional[str] = None  # set when a KV-cache tier pick no longer fits this host
        self.startup: Optional[StartupCost] = None  # how the latest start went, as calibration records each trial's

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def health_url(self) -> str:
        return self.base_url + self.backend.health_path

    @property
    def _tiered(self) -> bool:
        return self.cfg.kv_tier is not None

    def drop_tier(self, warning: str) -> None:
        """Serve this configuration without its KV-cache tier (tier_warning says why)."""
        self.tier_warning = warning
        self.cfg = self.cfg.model_copy(update={"kv_tier": None})

    def check_engram(self, engines: int = 1) -> None:
        """Pinned weights cannot be dropped like a KV tier if available RAM shrank since calibration."""
        if not isinstance(self.model, PreparedModel) or not self.model.engram:
            return
        pinned = self.model.engram_for(self.cfg)[1]
        if not pinned:
            return
        from rigtune.hardware import probe_cpu
        from rigtune.memory import host_tier_budget
        from rigtune.models import HardwareDescriptor

        hw = HardwareDescriptor(os="", python="", cpu=probe_cpu())
        if pinned * engines > host_tier_budget(hw, self.backend.tier_host_reserve() * engines):
            raise RuntimeError("Insufficient host RAM for the calibrated Engram tables. Free RAM or recalibrate.")

    def _check_tier(self) -> None:
        """Check the tier again before serving. A replica's is checked for all of them together, before any starts
        (layout.ReplicaSupervisor), and again for itself before it restarts (_claim_tier)."""
        if not self._tiered or self.gpu_index is not None:
            return
        warning = tier_warning(self.backend, self.model, self.cfg)
        if warning:
            self.drop_tier(warning)

    def _claim_tier(self) -> None:
        """Before an engine restarts, its old process stopped: is there room now for its own tier and its own share of
        the reserve? Where there is not, this engine alone is served without its tier.

        What no wait changes is asked once, and ends it at once: the engine's own refusal, a second model's size
        (which can mean reading its config from the Hub, so before the room is locked), a host that cannot be read.
        Host memory is looked at again while it can still come back: until the old process and its children are gone
        and TIER_SETTLE_S more, TIER_RELEASE_WAIT_S at most.

        Replicas: the pools of siblings that run are not part of what is free, so they are not counted. The tiers of
        siblings still starting are (TierRoom.starting): they have yet to take theirs, or have and are not ready. Which
        of the two cannot be told from here, so where this tier would fit only if a launched sibling holds its pool
        already, this replica waits for that sibling to be ready or to fail, as long as an engine is given to start,
        and looks again. It never takes RAM a sibling claimed, and never gives up its tier for RAM counted twice."""
        if not self._tiered:
            return
        from rigtune import kvtier
        from rigtune.hardware import probe_cpu
        from rigtune.models import HardwareDescriptor
        from rigtune.pipeline import tier_fixed_refusal, tier_room_refusal

        room, old = self.tier_room, self.process
        # The engine that stopped may have filled its disk tier. A restart empties it (_launch_and_wait): before the
        # disk is looked at, or the tier's own old files would count against it.
        kvtier.clear(self.port)
        try:
            reason, need = tier_fixed_refusal(self.backend, self.model, self.cfg, replicas=room is not None)
        except Exception as exc:
            reason, need = f"its host memory could not be checked ({exc})", 0
        began = time.monotonic()
        gone_at: Optional[float] = None
        lock = room.lock if room is not None else contextlib.nullcontext()
        while not reason:
            if self._stop.is_set():
                return  # the server is stopping: nothing is launched
            if gone_at is None and (old is None or _is_gone(old)):
                gone_at = time.monotonic()  # found gone before this look, so the look sees its memory back
            with lock:
                starting = len(room.starting) if room is not None else 0
                launched = len(room.launching) if room is not None else 0
                try:
                    hw = HardwareDescriptor(os="", python="", cpu=probe_cpu())
                    short = tier_room_refusal(hw, self.backend, self.cfg, need, 1 + starting, self.model)
                    for_sibling = bool(short and launched) and tier_room_refusal(
                        hw, self.backend, self.cfg, need, 1 + starting - launched, self.model) is None
                except Exception as exc:
                    reason = f"its host memory could not be checked ({exc})"
                    break
                if short is None:
                    if room is not None:
                        room.starting.add(self)
                    return
                if for_sibling and time.monotonic() < began + self.startup_timeout:
                    room.changed.wait(TIER_RELEASE_POLL_S)  # lets go of the lock; a sibling that settles notifies
                    continue
            now = time.monotonic()
            if now >= began + TIER_RELEASE_WAIT_S or (gone_at is not None and now >= gone_at + TIER_SETTLE_S):
                reason = short
            elif self._stop.wait(TIER_RELEASE_POLL_S):
                return
        self._drop_tier_on_restart(reason)

    def _drop_tier_on_restart(self, reason: str) -> None:
        self.drop_tier(_without_tier(self.cfg, reason))
        if self.gpu_index is not None:
            logger.warning("the replica on GPU %s restarts: %s", self.gpu_index, self.tier_warning)
        else:
            logger.warning("%s restarts: %s", self.backend.name, self.tier_warning)

    def start(self) -> None:
        from rigtune import kvtier

        kvtier.sweep()  # disk tiers a killed rigtune left behind
        try:
            if self.gpu_index is None:
                self.check_engram()
            self._check_tier()
            if not self._launch():
                return  # stopped while starting
        except BaseException:  # Ctrl+C while the engine loads, which takes minutes: it must not keep the GPU
            self.stop()
            raise
        with self._lock:
            if self._stop.is_set():
                return
            self._apply_power()
            self._thread = threading.Thread(target=self._watch, name="rigtune-supervisor", daemon=True)
            self._thread.start()

    def _apply_power(self) -> None:
        """Serve at the calibrated power setting. Failure is not fatal: the server runs uncapped."""
        if self.cfg.power_limit_w is None and self.cfg.sm_clock_mhz is None:
            return
        from rigtune.power import setting_of

        if self.power is None:
            self.power_error = "profile has a power setting but no power controller was provided"
            logger.warning(self.power_error)
            return
        try:
            self.power.apply(setting_of(self.cfg))  # type: ignore[attr-defined]
        except Exception as exc:
            self.power_error = str(exc)
            logger.warning("serving without the calibrated power setting: %s", exc)

    def _launch(self) -> bool:
        """Start the backend and wait until it is ready. False when stop() came first: no child is left running."""
        try:
            return self._launch_and_wait()
        finally:
            if self.tier_room is not None:
                self.tier_room.settled(self)

    def _launch_and_wait(self) -> bool:
        with self._lock:
            if self._stop.is_set():
                return False
            self._ready = False
            if self._tiered:
                from rigtune import kvtier

                kvtier.clear(self.port)  # a restarted engine starts with an empty disk tier
                if self.cfg.tier_gib[1]:
                    kvtier.prepare(self.port)
            if self.gpu_index is not None:
                spec = self.backend.replica_launch_spec(self.cfg, self.model, self.port, self.gpu_index)
                self.process = Process(spec, self.port, self.health_url, log_path=self.log_path).start()
            else:
                self.process = self.backend.launch(self.cfg, self.model, self.port, log_path=self.log_path)
            process = self.process
        if self.tier_room is not None:
            self.tier_room.begin_launch(self)
        # Startup takes minutes; stop() must be able to end it, so the lock is not held while waiting.
        ready = process.wait_ready(timeout=self.startup_timeout)
        with self._lock:
            if self._stop.is_set():
                process.stop()
                return False
            if not ready:
                tail = process.tail_log(30)
                process.stop()
                raise RuntimeError(f"{self.backend.name} failed to start on port {self.port}\n{tail}")
            self._ready = True
            self.last_error = None
            logger.info("%s ready on %s (pid %s)", self.backend.name, self.base_url, process.pid)
        self.startup = self._startup_record(process)
        logger.info(startup_summary(self.backend.name, self.startup))
        self._check_moe_table()
        return True

    def _check_moe_table(self) -> None:
        """Warn when the served config stages an MoE table set (kernels `moecfg`) that the engine's log does not say
        it loaded: the server runs on vLLM's default kernel config then, which is not what calibration measured."""
        from rigtune import kernels, moe_tables

        dig = kernels.parse(self.cfg.kernels).get("moecfg") if self.cfg.kernels else None
        if dig is None or self.startup is None:
            return
        try:
            record = moe_tables.load(dig)
        except ValueError:
            record = None
        if not moe_tables.loaded(dig, list(record["files"]) if record else [], self.startup.moe_loaded):
            logger.warning("vLLM did not log loading MoE table set %s from its staged folder: it is serving with its "
                           "default MoE kernel config, which is not the configuration that was measured", dig)

    def _startup_record(self, process: Process) -> StartupCost:
        """The start-up record calibration keeps for a trial, read from this start's lines of the log, which every
        restart and every later serve of the model appends to."""
        from rigtune.memlog import STARTUP_LOGS, parse_startup

        started, ready = getattr(process, "started_at", None), getattr(process, "ready_at", None)
        fields = {}
        if self.cfg.backend in STARTUP_LOGS:  # the engines whose start-up lines are known
            try:  # a log that cannot be read costs the report, never the server
                fields = parse_startup(self.cfg.backend, process.launch_log())
            except Exception as exc:
                logger.warning("start-up log not read: %s", type(exc).__name__)
        seconds = round(ready - started, 3) if started is not None and ready is not None else None
        return StartupCost(seconds=seconds, **fields)

    def healthy(self) -> bool:
        """One health poll: the process is alive and its health endpoint answers 2xx."""
        if self._stop.is_set() or self.process is None or not self.process.alive():
            return False
        try:
            with httpx.Client(timeout=5.0) as c:
                return 200 <= c.get(self.health_url).status_code < 300
        except httpx.HTTPError:
            return False

    def _watch(self) -> None:
        misses = 0
        while not self._stop.wait(self.health_interval):
            if self.healthy():
                misses = 0
                self._ready = True
                continue
            misses += 1
            alive = self.process is not None and self.process.alive()
            if misses >= MISSES_TOLERATED or not alive:
                self._ready = False
            if misses < MISSES_TOLERATED and alive:
                continue  # transient; give it a couple of intervals
            if self.restarts >= self.max_restarts:
                self.last_error = f"backend died and restart budget ({self.max_restarts}) exhausted"
                logger.error(self.last_error)
                return
            self.restarts += 1
            delay = min(60.0, 2.0 ** self.restarts)
            logger.warning("backend unhealthy; restart %d/%d in %.0fs", self.restarts, self.max_restarts, delay)
            with self._lock:
                if self.process is not None:
                    self.process.stop()
            if self._stop.wait(delay):  # a shutdown during the backoff ends it, and launches nothing
                return
            try:
                self._claim_tier()
                if not self._launch():
                    return
                misses = 0
            except Exception as exc:
                self.last_error = str(exc)
                logger.error("restart failed: %s", exc)

    def stop(self) -> None:
        self._stop.set()
        if self.tier_room is not None:
            self.tier_room.wake()
        with self._lock:  # a child created before this point is stopped here; _launch creates none after it
            self._ready = False
            if self.process is not None:
                self.process.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._tiered:
            from rigtune import kvtier

            kvtier.clear(self.port)  # the disk tier holds served prompts' KV cache: never left behind
        if self.power is not None and getattr(self.power, "applied", None) is not None:
            try:
                self.power.restore()  # type: ignore[attr-defined]
            except Exception as exc:
                logger.error("power restore failed: %s (run `rigtune power reset`)", exc)

    def status(self) -> dict:
        return {
            "backend": self.backend.name,
            "gpu": self.gpu_index,
            "port": self.port,
            "pid": self.process.pid if self.process else None,
            "alive": bool(self.process and self.process.alive()),
            # Liveness says the process exists; readiness that it has started and still answers its health checks.
            "ready": bool(self._ready and not self._stop.is_set() and self.process and self.process.alive()),
            "restarts": self.restarts,
            "last_error": self.last_error,
            "startup": self.startup.model_dump(mode="json", exclude_defaults=True) if self.startup else None,
            **({"kv_tier": {"tier": self.cfg.kv_tier, "warning": self.tier_warning}}
               if self._tiered or self.tier_warning else {}),
            "power": {
                "applied": (self.power.applied.label()  # type: ignore[attr-defined]
                            if self.power is not None and getattr(self.power, "applied", None) else None),
                "error": self.power_error,
            },
        }
