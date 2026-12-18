"""The doctor: whether the machine was healthy while a trial's numbers were measured.

A level measured while the hardware slowed the GPU down, or while the host ran short, reads a configuration's speed
lower than it is, and the search would act on that. Each check here turns a reading the trial already takes into a
reason to doubt a level (`TrialMetrics.suspect`); what the search then does about it is decided elsewhere.

GPU slowdowns are NVML's clock-event reasons, read on every telemetry tick (llmtrace's samples, or the pynvml
fallback). Only the hardware's own slowdowns count: HW slowdown, HW thermal slowdown and HW power brake are never
the normal operating point, so a sustained one marks the level. SW thermal slowdown is recorded and not counted: it is
the steady state of passively cooled cards (A40, L40S) and of consumer cards under load, and measuring again would not
cool the card. SW power cap and application clocks are not slowdowns at all here: a card at its power limit under
load is how it normally runs, and the power stage sets caps and clocks on purpose.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# NVML's clock-event reason bits (nvmlClocksEventReason*, formerly nvmlClocksThrottleReason*), as nvidia-ml-py has them.
HW_SLOWDOWN_BIT = 0x8
SW_THERMAL_BIT = 0x20
HW_THERMAL_BIT = 0x40
HW_POWER_BRAKE_BIT = 0x80

# llmtrace's names for them (llmtrace.data_plane.gpu_sampler.ThrottleReason values), which the pynvml fallback uses too.
HW_SLOWDOWN, SW_THERMAL, HW_THERMAL, HW_POWER_BRAKE = "hw_slowdown", "sw_thermal", "hw_thermal", "hw_power_brake"
HARDWARE = frozenset({HW_SLOWDOWN, HW_THERMAL, HW_POWER_BRAKE})
_BITS = ((HW_SLOWDOWN_BIT, HW_SLOWDOWN), (SW_THERMAL_BIT, SW_THERMAL), (HW_THERMAL_BIT, HW_THERMAL),
         (HW_POWER_BRAKE_BIT, HW_POWER_BRAKE))

# A hardware slowdown in this many telemetry ticks in a row (100 ms each) marks a level: NVML can report HW slowdown
# for a moment during a P-state or clock change, and a long level has room for a few such blips; 300 ms without a
# break is a card that slowed down while it was measured.
HW_SLOWDOWN_TICKS = 3


def reasons_from_bits(bits: Optional[int]) -> Optional[frozenset]:
    """The reasons NVML's bitmask holds, by name; None when it was not read."""
    if bits is None:
        return None
    return frozenset(name for bit, name in _BITS if bits & bit)


def reasons_from_llmtrace(reasons: Optional[Iterable]) -> Optional[frozenset]:
    """One llmtrace sample's reasons by name; None when the sample has none or says it could not read them."""
    if reasons is None:
        return None
    names = frozenset(getattr(r, "value", r) for r in reasons)
    return None if "unknown" in names else names


def slowdown_suspect(reasons: Sequence[Optional[frozenset]]) -> Optional[str]:
    """Why a level's numbers are in doubt from its ticks' reasons in order (None for a tick that read none, which
    breaks a run), or None: a hardware slowdown in HW_SLOWDOWN_TICKS ticks in a row."""
    longest = run = 0
    for r in reasons:
        run = run + 1 if (r is not None and r & HARDWARE) else 0
        longest = max(longest, run)
    if longest < HW_SLOWDOWN_TICKS:
        return None
    hit = sum(1 for r in reasons if r is not None and r & HARDWARE)
    read = sum(1 for r in reasons if r is not None)
    named = sorted({n for r in reasons if r is not None for n in r & HARDWARE})
    return (f"the GPU was slowed down by its hardware ({', '.join(named)}) in {hit} of {read} telemetry samples, "
            f"{longest} in a row")


def shares(reasons: Sequence[Optional[frozenset]]) -> tuple:
    """(share of read ticks with a hardware slowdown, share with SW thermal slowdown); None, None when none read."""
    read = [r for r in reasons if r is not None]
    if not read:
        return None, None
    return (sum(1 for r in read if r & HARDWARE) / len(read), sum(1 for r in read if SW_THERMAL in r) / len(read))


def union(per_gpu: Sequence[Optional[frozenset]]) -> Optional[frozenset]:
    """One tick's reasons over the engine's GPUs: any GPU's slowdown is the engine's. None if any GPU read none."""
    if not per_gpu or any(r is None for r in per_gpu):
        return None
    out: frozenset = frozenset()
    for r in per_gpu:
        out |= r  # type: ignore[operator]
    return out


def merge_suspects(levels: List[List[str]]) -> List[str]:
    """Reasons across levels, each once, in the order first seen."""
    return list(dict.fromkeys(s for level in levels for s in level))


# ---------------------------------------------------------------------------------------------- the host
# Counters read at a level's start and end, never by a thread beside the measurement. Inside a container, its own
# cgroup's (cgroup v2: cpu.pressure, memory.pressure, cpu.stat, memory.events; cgroup v1: memory.oom_control's
# oom_kill), never the machine's: /proc and psutil there count every tenant, and another tenant's out-of-memory kill
# is not ours. Outside a container, the machine's (/proc/pressure, /proc/vmstat). Windows reads nothing.

# A level is in doubt when, over its window:
MEMORY_STALL_SHARE = 0.05  # every runnable task stalled on memory (reclaim, swap) this share of the time
CPU_STALL_SHARE = 0.10  # every runnable task waited for a CPU this share of the time (a cgroup's own reading only)
SWAP_IN_MB = 64.0  # the machine swapped in this much (outside a container)
# Recorded and never counted: a container's CPU quota throttling it. A busy-polling engine on a small quota is
# throttled in most periods, so it would mark every level, and measuring again does not lift a quota.


@dataclass
class HostCounters:
    """Cumulative counters at one moment, and where they came from ("cgroup" or "system"); None where not read."""

    t: float
    source: Optional[str] = None
    cpu_some_us: Optional[float] = None  # PSI: time at least one task waited for a CPU
    cpu_full_us: Optional[float] = None  # PSI: time every non-idle task waited (a non-root cgroup only)
    mem_full_us: Optional[float] = None  # PSI: time every non-idle task stalled on memory
    periods: Optional[int] = None  # cgroup cpu.stat nr_periods: CFS quota periods
    throttled_periods: Optional[int] = None  # cgroup cpu.stat nr_throttled: periods the quota ran out in
    oom_kills: Optional[int] = None
    swap_in_pages: Optional[int] = None  # /proc/vmstat pswpin (outside a container)
    page_size: int = 4096


def _psi(text: str) -> Dict[str, float]:
    """{'some': total µs, 'full': total µs} from a PSI file."""
    out: Dict[str, float] = {}
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        for item in rest.split():
            if item.startswith("total="):
                out[kind] = float(item[len("total="):])
    return out


def _keyed(text: Optional[str], key: str) -> Optional[str]:
    for line in (text or "").splitlines():
        k, _, v = line.partition(" ")
        if k == key:
            return v.strip()
    return None


def _text(path: Path) -> Optional[str]:
    try:
        return path.read_text()
    except OSError:
        return None


def _cgroup_dirs(root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """(this process's cgroup v2 directory, its cgroup v1 memory directory), each where it is mounted as usual."""
    v2 = v1 = None
    for line in (_text(root / "proc/self/cgroup") or "").splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hier, controllers, path = parts
        rel = path.strip().lstrip("/")
        if hier == "0" and not controllers:
            d = root / "sys/fs/cgroup" / rel
            v2 = d if (d / "cgroup.controllers").exists() or (d / "cpu.pressure").exists() else None
        elif "memory" in controllers.split(","):
            for d in (root / "sys/fs/cgroup/memory" / rel, root / "sys/fs/cgroup/memory"):
                if (d / "memory.oom_control").exists():
                    v1 = d
                    break
    return v2, v1


def _in_container(root: Path) -> bool:
    return ((root / ".dockerenv").exists() or (root / "run/.containerenv").exists()
            or bool(os.environ.get("container")) or bool(os.environ.get("KUBERNETES_SERVICE_HOST")))


def read_host(root: Path = Path("/"), clock: Callable[[], float] = time.monotonic,
              windows: Optional[bool] = None, container: Optional[bool] = None) -> HostCounters:
    """The counters now. Never raises: each that cannot be read stays None."""
    c = HostCounters(t=clock())
    if os.name == "nt" if windows is None else windows:
        return c
    boxed = _in_container(root) if container is None else container
    try:
        v2, v1 = _cgroup_dirs(root)
    except Exception:
        v2 = v1 = None
    if v2 is not None and (v2 / "cpu.pressure").exists():
        c.source = "cgroup"
        cpu = _psi(_text(v2 / "cpu.pressure") or "")
        c.cpu_some_us, c.cpu_full_us = cpu.get("some"), cpu.get("full")
        c.mem_full_us = _psi(_text(v2 / "memory.pressure") or "").get("full")
        stat = _text(v2 / "cpu.stat")
        for name, key in (("periods", "nr_periods"), ("throttled_periods", "nr_throttled")):
            try:
                v = _keyed(stat, key)
                setattr(c, name, int(v) if v is not None else None)
            except ValueError:
                pass
        kills = _keyed(_text(v2 / "memory.events"), "oom_kill")
    elif v1 is not None and boxed:
        c.source = "cgroup"
        kills = _keyed(_text(v1 / "memory.oom_control"), "oom_kill")
    elif not boxed:
        c.source = "system"
        c.cpu_some_us = _psi(_text(root / "proc/pressure/cpu") or "").get("some")  # "full" is undefined here
        c.mem_full_us = _psi(_text(root / "proc/pressure/memory") or "").get("full")
        vmstat = _text(root / "proc/vmstat")
        kills = _keyed(vmstat, "oom_kill")
        try:
            pages = _keyed(vmstat, "pswpin")
            c.swap_in_pages = int(pages) if pages is not None else None
            c.page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        except (ValueError, OSError):
            pass
    else:
        return c  # a container whose own counters are not exposed: the machine's are not ours
    try:
        c.oom_kills = int(kills) if kills is not None else None
    except ValueError:
        pass
    return c


def host_pressure(before: HostCounters, after: HostCounters) -> Tuple[Dict[str, Any], List[str]]:
    """(what the machine or container went through between two readings, why that puts a level in doubt). Only
    counters read on both sides from the same source are compared."""
    if before.source is None or before.source != after.source:
        return {}, []
    window_us = max(after.t - before.t, 1e-6) * 1e6

    def grew(name: str) -> Optional[float]:
        a, b = getattr(before, name), getattr(after, name)
        return max(0, b - a) if a is not None and b is not None else None

    out: Dict[str, Any] = {}
    for key, name in (("cpu_some_share", "cpu_some_us"), ("cpu_full_share", "cpu_full_us"),
                      ("memory_stall_share", "mem_full_us")):
        v = grew(name)
        if v is not None:
            out[key] = round(v / window_us, 4)
    periods, throttled = grew("periods"), grew("throttled_periods")
    if periods and throttled is not None:
        out["cpu_quota_share"] = round(throttled / periods, 4)
    kills = grew("oom_kills")
    if kills is not None:
        out["oom_kills"] = int(kills)
    pages = grew("swap_in_pages")
    if pages is not None:
        out["swap_in_mb"] = round(pages * after.page_size / 2**20, 1)
    where = "the container" if after.source == "cgroup" else "the machine"
    why = []
    if out.get("oom_kills"):
        why.append(f"the kernel killed {out['oom_kills']} process(es) in {where} for memory")
    if out.get("memory_stall_share", 0) > MEMORY_STALL_SHARE:
        why.append(f"every task in {where} stalled on memory {out['memory_stall_share']:.0%} of the time")
    if out.get("swap_in_mb", 0) > SWAP_IN_MB:
        why.append(f"{where} swapped in {out['swap_in_mb']:.0f} MB")
    if out.get("cpu_full_share", 0) > CPU_STALL_SHARE:
        why.append(f"every task in {where} waited for a CPU {out['cpu_full_share']:.0%} of the time")
    return out, why


# ---------------------------------------------------------------------------------------------- the load generator
# Every load generator (the in-process one, each client process, the open-loop driver) measures itself while it sends
# a level's requests: how busy its event loop's thread was (CPU seconds over wall seconds), and how late a task beside
# the requests woke from LAG_PERIOD_S sleeps. One Python client tops out near 3000 streamed tokens/s; a client at its
# ceiling spends nearly all its time on the CPU, which its thread's CPU time shows directly, whatever the platform's
# timer does (Windows wakes a sleeping task 12-25 ms late on an idle loop). Such a level is client-bound: its tok/s is
# a floor set by the client, not the engine. Never measured again for it, which would hit the same ceiling: more
# client processes are the remedy. The lag is recorded beside it, not judged on.
LAG_PERIOD_S = 0.05
CLIENT_BUSY_SHARE = 0.9  # a generator's loop on the CPU this share of the level: at its ceiling
LAG_P99_SAMPLES = 100  # fewer wake-ups than this make a p99 the max: not read


@dataclass
class ClientLoad:
    """What a level's load generators measured of themselves: every late wake-up, in ms, and each generator's busy
    share (its loop thread's CPU seconds over the wall seconds it drove requests)."""

    lags_ms: List[float] = field(default_factory=list)
    busy_shares: List[float] = field(default_factory=list)


def lag_stats(samples_ms: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    """(p99, max) of how late the generators' tasks woke, in ms; the p99 only from LAG_P99_SAMPLES or more."""
    if not samples_ms:
        return None, None
    ordered = sorted(samples_ms)
    p99 = (round(ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))], 1)
           if len(ordered) >= LAG_P99_SAMPLES else None)
    return p99, round(ordered[-1], 1)


def busiest(load: ClientLoad) -> Optional[float]:
    """The busiest generator's share: the level is as client-bound as its most loaded client."""
    return round(max(load.busy_shares), 3) if load.busy_shares else None


def client_bound(busy_share: Optional[float]) -> bool:
    return busy_share is not None and busy_share >= CLIENT_BUSY_SHARE


# ---------------------------------------------------------------------------------------------- measuring again
# A level in doubt is measured once more on the same warm engine, on prompts of its own, after the GPU's own slowdown
# has passed (or a few seconds, for the host), and the healthier of the two runs is kept: seconds, not a relaunch. A
# calibration measures again at most REDOS times, so a machine that stays unhealthy is reported, not measured forever.
REDOS = 3
SETTLE_S = 5.0  # what a level in doubt for the host waits before it is measured again
CALM_WAIT_S = 30.0  # the most a level in doubt for a GPU slowdown waits for the slowdown to end
CALM_READS = 3  # reads in a row, CALM_PERIOD_S apart, without a hardware slowdown: the slowdown has ended
CALM_PERIOD_S = 0.5
CALM_MIN_S = 10.0  # an idle card clears its slowdown flags within seconds while it is still hot: wait this long first


@dataclass
class Redos:
    """How many levels a calibration may still measure again (shared by its runners' trials)."""

    left: int = REDOS

    def take(self) -> bool:
        if self.left <= 0:
            return False
        self.left -= 1
        return True


def slowdown_now(gpu_ids: Sequence[int]) -> Optional[bool]:
    """Whether any of these GPUs reports a hardware slowdown right now; None when NVML cannot say."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        ask = (getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
               or getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None))
        if ask is None:
            return None
        reasons = [reasons_from_bits(ask(pynvml.nvmlDeviceGetHandleByIndex(i))) for i in gpu_ids]
        merged = union(reasons)
        return None if merged is None else bool(merged & HARDWARE)
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def settle(gpu_ids: Sequence[int], gpu_slowed: bool, sleep: Callable[[float], None],
           slowing: Optional[Callable[[Sequence[int]], Optional[bool]]] = None) -> None:
    """Wait before a level in doubt is measured again: where its GPU slowed down, CALM_MIN_S and then until CALM_READS
    reads in a row show no slowdown (at most CALM_WAIT_S in all); otherwise, or where NVML cannot say, SETTLE_S."""
    if not gpu_slowed or not gpu_ids:
        sleep(SETTLE_S)
        return
    read = slowing or slowdown_now
    sleep(CALM_MIN_S)
    calm, waited = 0, CALM_MIN_S
    while waited < CALM_WAIT_S and calm < CALM_READS:
        now = read(gpu_ids)
        if now is None:
            sleep(SETTLE_S)
            return
        calm = calm + 1 if not now else 0
        sleep(CALM_PERIOD_S)
        waited += CALM_PERIOD_S


# ---------------------------------------------------------------------------------------------- what it found
def findings(trials: Sequence[Any], where: Optional[str] = None) -> List[str]:
    """What the doctor found over a calibration's (or a stage's, or a comparison row's: `where`, said in each line)
    measured trials (their TrialMetrics), for the notes: levels measured again, levels still in doubt, levels whose
    load generator set the pace. Nothing when it found nothing. An open-loop rate check is a check, not a trial: not
    counted."""
    remeasured, doubtful, bound = [], [], []
    for m in trials:
        if m.open_loop:
            continue
        for level in (list(m.by_concurrency.values()) or [m]):
            if level.remeasured is not None:
                remeasured.append(level.remeasured)
            if level.suspect:
                doubtful.append(level.suspect[0])
            if level.client_bound:
                bound.append(level.concurrency)
    head = f"doctor ({where}):" if where else "doctor:"
    notes = []
    if remeasured:
        again = sum(1 for x in remeasured if x.kept == "again")
        notes.append(f"{head} {len(remeasured)} level(s) measured again on the same engine, {again} of them keeping "
                     f"the second run; for one, {remeasured[0].because[0]}")
    if doubtful:
        notes.append(f"{head} {len(doubtful)} level(s) left in doubt, their numbers possibly low; for one, "
                     f"{doubtful[0]}")
    if bound:
        notes.append(f"{head} {len(bound)} level(s) paced by the load generator rather than the engine (at "
                     f"{', '.join(str(c) for c in sorted(set(bound)))} users): their tok/s is a floor")
    return notes


# ---------------------------------------------------------------------------------------------- before a launch
# An engine launched while the previous one's processes still hold the GPU (its EngineCore exits after the API server
# that rigtune stops) starts short of memory and fails, and the search would learn the wrong lesson (less memory
# reserved for that configuration). Before each launch the GPUs' memory is read and the launch waits, a second at a
# time and at most MEMORY_WAIT_S, until each GPU is back within MEMORY_SLACK_MB of the lowest it has read in the
# calibration: the desktop and the driver's reservation are part of that floor, so they never hold a launch back.
MEMORY_SLACK_MB = 512.0
MEMORY_WAIT_S = 60.0


def per_gpu_used_mb(gpu_ids: Sequence[int]) -> Optional[Dict[int, float]]:
    """Each GPU's memory in use now, in MiB; None where NVML cannot say."""
    if not gpu_ids:
        return None
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        return {i: pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i)).used / 2**20 for i in gpu_ids}
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


@dataclass
class MemoryFloor:
    """The lowest memory in use each GPU has read in a calibration, and the wait for it before a launch. One for the
    whole process (shared_floor): a stage's new runner launching right after another's engine must wait for it too."""

    floors: Dict[int, float] = field(default_factory=dict)

    def wait(self, gpu_ids: Sequence[int], sleep: Callable[[float], None],
             read: Optional[Callable[[Sequence[int]], Optional[Dict[int, float]]]] = None,
             *, release_floor: Optional[Dict[int, float]] = None) -> float:
        """Wait until every GPU is back near its floor; the seconds waited (0 where NVML cannot say)."""
        ask = read or per_gpu_used_mb
        waited = 0.0
        while True:
            now = ask(gpu_ids)
            if not now:
                return waited
            for g, mb in now.items():
                self.floors[g] = min(self.floors.get(g, mb), mb)
            if all(mb <= self.floors[g] + MEMORY_SLACK_MB for g, mb in now.items()):
                # A missing reading or a forced launch at a higher floor can't verify release.
                if release_floor is not None and all(g in now for g in gpu_ids):
                    release_floor.update({g: self.floors[g] for g in gpu_ids})
                return waited
            if waited >= MEMORY_WAIT_S:
                # Held for good (another tenant, a desktop app, an orphaned engine): the new floor, so one lasting
                # rise costs one wait, not one on every launch after it.
                logger.warning("GPU memory stayed above its floor for %.0f s; launching anyway, and taking %s MiB "
                               "as the floor from here", waited, {g: round(mb) for g, mb in now.items()})
                self.floors.update(now)
                return waited
            sleep(1.0)
            waited += 1.0


def wait_for_release(floor: Dict[int, float], sleep: Callable[[float], None],
                     memory_floor: MemoryFloor) -> Optional[bool]:
    """Observe release against the original floor. Charge a persistent rise just one bounded wait."""
    deadline = time.monotonic() + MEMORY_WAIT_S
    while floor:
        now = per_gpu_used_mb(list(floor))
        if not now or not floor.keys() <= now.keys():
            return None
        if all(now[g] <= mb + MEMORY_SLACK_MB for g, mb in floor.items()):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            # The next launch still checks a fresh reading. Preserve a lower baseline
            # for any GPU that did return, and never advance one on missing telemetry.
            held = {g: now[g] for g, mb in floor.items() if now[g] > mb + MEMORY_SLACK_MB}
            memory_floor.floors.update(held)
            logger.warning("GPU memory did not return within %.0f s. Using %s MiB as the next launch floor",
                           MEMORY_WAIT_S, {g: round(mb) for g, mb in held.items()})
            return False
        sleep(min(1.0, remaining))
    return None


_SHARED_FLOOR = MemoryFloor()


def shared_floor() -> MemoryFloor:
    """The process's one MemoryFloor, shared by every runner it builds."""
    return _SHARED_FLOOR


# Settings with which an engine holds host memory of its own beyond loading its weights: an out-of-memory kill during
# such a start-up may be the configuration's doing (a host tier over the container's limit), so it is never put on
# the machine.
OWN_HOST_MEMORY = ("cpu_offload_gb", "swap_space")


def holds_host_memory(cfg: Any) -> bool:
    return cfg.kv_tier is not None or any(k in cfg.extra for k in OWN_HOST_MEMORY)


def oom_kills_between(before: HostCounters, after: HostCounters) -> int:
    """Processes the kernel killed for memory between two readings (0 where not read alike)."""
    if before.source is None or before.source != after.source or before.oom_kills is None or after.oom_kills is None:
        return 0
    return max(0, after.oom_kills - before.oom_kills)
