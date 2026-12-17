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
from rigtune.models import Config, GiB, PreparedModel, StartupCost

logger = logging.getLogger(__name__)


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

# How long a replica that restarts waits for room for its KV-cache tier before it goes without: the kernel can take
# "tens of seconds" to give back a killed engine's pinned pool (SGLang 0.5.23 srt/mem_cache/pool_host/base.py lines
# 285-288). vLLM 0.33.0's file in /dev/shm goes with its process, however that ends: it is unlinked once the worker has
# mapped it, and filled only after (v1/kv_offload/cpu/shared_offload_region.py lines 191-206, 243-249).
TIER_RELEASE_WAIT_S = 60.0
TIER_RELEASE_POLL_S = 1.0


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


def _host_refusal(need: int, room: int, binding: str, engines: int) -> str:
    if engines > 1:
        return (f"the tiers of {engines} engines take {need / GiB:.0f} GiB of host RAM together and "
                f"{room / GiB:.0f} GiB of {binding} is free")
    return f"the tier takes {need / GiB:.0f} GiB of host RAM and {room / GiB:.0f} GiB of {binding} is free"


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
        the reserve? For replicas, running siblings' pools are not part of what is free, while starting siblings' tiers
        are accounted for; if a launching sibling may have already allocated its pool, wait for it to settle before
        giving up. Where there is no room within TIER_RELEASE_WAIT_S, this engine is served without its tier."""
        if not self._tiered:
            return
        from rigtune import kvtier
        from rigtune.hardware import probe_cpu
        from rigtune.memory import disk_tier_budget
        from rigtune.models import HardwareDescriptor
        from rigtune.pipeline import _host_room

        room = self.tier_room
        host_gib, disk_gib = self.cfg.tier_gib
        # Static / engine / disk checks run once outside room.lock and never wait 60 s.
        reason = self.backend.tier_refusal(self.cfg, self.model)
        if not reason and room is not None and disk_gib:
            reason = "replicas get a tier in host RAM only"
        per_engine = 0
        if not reason:
            try:
                per_engine = self.backend.tier_host_need(self.cfg, self.model, host_gib * GiB)
            except Exception as exc:
                reason = f"its host memory could not be checked ({exc})"
        if not reason and disk_gib:
            # The engine that stopped may have filled its directory. A restart empties it (_launch_and_wait): before
            # the space is looked at, or the tier's own old files would count against it.
            kvtier.clear(self.port)
            root = kvtier.tier_root()
            reason = self.backend.tier_disk_refusal() or kvtier.refusal(root)
            if not reason and disk_gib * GiB > disk_tier_budget(root):
                reason = f"{disk_gib} GiB of disk is not free under {root}"
        if reason:
            self._drop_tier_on_restart(reason)
            return

        started = time.monotonic()
        deadline = started + TIER_RELEASE_WAIT_S
        launch_deadline = started + self.startup_timeout
        lock = room.lock if room is not None else contextlib.nullcontext()
        while True:
            wait_for_launch = False
            with lock:
                engines = 1 + len(room.starting) if room is not None else 1
                try:
                    hw = HardwareDescriptor(os="", python="", cpu=probe_cpu())
                    room_bytes, binding = _host_room(hw, self.backend, engines)
                except Exception as exc:
                    reason = f"its host memory could not be checked ({exc})"
                    break
                need = per_engine * engines
                if need <= room_bytes:
                    if room is not None:
                        room.starting.add(self)
                    return
                reason = _host_refusal(need, room_bytes, binding, engines)
                if room is not None and room.launching:
                    unlaunched = 1 + len(room.starting - room.launching)
                    alt_room, _ = _host_room(hw, self.backend, unlaunched)
                    if per_engine * unlaunched <= alt_room:
                        wait_for_launch = True
                elif binding != "host RAM" and engines == 1:
                    break  # /dev/shm unlinks on process exit; waiting 60 s will not free it
                if wait_for_launch and room is not None:
                    if self._stop.is_set():
                        return
                    now = time.monotonic()
                    if now >= launch_deadline:
                        break
                    room.changed.wait(timeout=min(TIER_RELEASE_POLL_S, launch_deadline - now))
                    if self._stop.is_set():
                        return
                    continue
            if time.monotonic() >= deadline:
                break
            if self._stop.wait(TIER_RELEASE_POLL_S):
                return  # the server is stopping: nothing is launched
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
        self._check_tier()
        if not self._launch():
            return  # stopped while starting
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
        return True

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
