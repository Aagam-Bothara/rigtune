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

from typing import Iterable, List, Optional, Sequence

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
