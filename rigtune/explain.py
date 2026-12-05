"""What a calibration did with the command it was seeded with: the pick against the command, each setting it changed
and what that change measured, what it left as written, what it never touched.

Read from a saved profile alone (its trials and notes), so `rigtune explain` reprints it for any cached profile and
nothing here can disagree with what was measured: a number is shown only when a trial recorded it.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from rigtune.models import Config, Profile, TrialResult

# Config field -> what it is, and the flag that sets it on each engine (None: no one flag).
FIELDS = (
    ("quant", "weights", {}),
    ("ctx", "context", {"vllm": "--max-model-len", "sglang": "--context-length"}),
    ("batch", "requests at once", {"vllm": "--max-num-seqs", "sglang": "--max-running-requests"}),
    ("gpu_memory_utilization", "GPU memory fraction", {"vllm": "--gpu-memory-utilization",
                                                       "sglang": "--mem-fraction-static"}),
    ("prefill_budget", "tokens per step", {"vllm": "--max-num-batched-tokens", "sglang": "--chunked-prefill-size"}),
    ("kv_dtype", "KV-cache type", {"vllm": "--kv-cache-dtype", "sglang": "--kv-cache-dtype"}),
    ("prefix_cache", "prefix caching", {}),
    ("spec_decode", "speculative decoding", {"vllm": "--speculative-config", "sglang": "--speculative-algorithm"}),
    ("spec_head_quant", "drafter head precision", {}),
    ("tp", "tensor parallel", {"vllm": "--tensor-parallel-size", "sglang": "--tp-size"}),
    ("kv_tier", "KV-cache tier", {}),
    ("kernels", "kernel settings", {}),
    ("text_only", "text only", {"vllm": "--language-model-only"}),
    ("power_limit_w", "GPU power cap, W", {}),
    ("sm_clock_mhz", "GPU clock cap, MHz", {}),
)
# A change to one of these can change the model's answers, not only its speed.
ANSWERS = {"quant": "--quant", "kv_dtype": "--kv-quant off"}


def seed_trial(profile: Profile) -> Optional[TrialResult]:
    """The trial of the command the calibration was seeded with, as it ran; None for a profile without one. The
    precision stage's own trial stands for a seed whose settings it had already measured (the search's note names
    which)."""
    for r in profile.calibration_table:
        if r.stage == "seed":
            return r
    key = next((n[len("seed measured as "):] for n in profile.notes if n.startswith("seed measured as ")), None)
    return next((r for r in profile.calibration_table if key is not None and r.config.key() == key), None)


def _value(v: Any) -> str:
    if v is None:
        return "the engine's own"
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _label(field: str, words: str, flags: dict, engine: str) -> str:
    return f"{words} ({flags[engine]})" if engine in flags else words


def changes(seed: Config, pick: Config) -> List[Tuple[str, str, Any, Any]]:
    """(field, label, the command's value, the pick's) for each setting the pick has otherwise than the command.
    A pass-through flag is a field of its own, `extra.<name>`."""
    out = [(f, _label(f, words, flags, pick.backend), getattr(seed, f), getattr(pick, f))
           for f, words, flags in FIELDS if getattr(seed, f) != getattr(pick, f)]
    for k in sorted(set(seed.extra) | set(pick.extra)):
        if seed.extra.get(k) != pick.extra.get(k):
            out.append((f"extra.{k}", "--" + k.replace("_", "-"), seed.extra.get(k), pick.extra.get(k)))
    return out


def _without(pick: Config, seed: Config, field: str) -> Config:
    if field.startswith("extra."):
        k = field[len("extra."):]
        extra = {kk: v for kk, v in pick.extra.items() if kk != k}
        if k in seed.extra:
            extra[k] = seed.extra[k]
        return pick.model_copy(update={"extra": extra})
    return pick.model_copy(update={field: getattr(seed, field)})


def _best(profile: Profile, key: str) -> Optional[float]:
    runs = [r.metrics.tok_s for r in profile.calibration_table if r.ok and r.config.key() == key]
    return max(runs) if runs else None


def explain(profile: Profile) -> List[str]:
    """The explanation's lines; empty for a profile that was not calibrated from a command."""
    seeded = seed_trial(profile)
    if seeded is None:
        return []
    seed, pick = seeded.config, profile.config
    lines = [n for n in profile.notes if n.startswith("seed ") and not n.startswith("seed measured as ")]
    lines += [n for n in profile.notes if n.startswith("the seed ")]  # it started only after a retry: as what
    if pick.backend != seed.backend:
        lines.append(f"the pick runs {pick.backend}, not the command's {seed.backend}: its settings are that engine's")
    else:
        changed = changes(seed, pick)
        lines.append("changed from your command:" if changed else "changed from your command: nothing")
        mine = _best(profile, pick.key())
        for field, label, was, now in changed:
            line = f"  {label}: {_value(was)} -> {_value(now)}"
            other = _best(profile, _without(pick, seed, field).key()) if len(changed) > 1 else None
            if other and mine:  # a trial of the pick with this one setting as the command has it
                line += f"  (without this change: {other:.0f} tok/s, {mine / other - 1:+.0%} with it)"
            if field in ANSWERS:
                line += (f"  [can change answers: certify it with --eval-set, or keep yours with "
                         f"{ANSWERS[field]}{' ' + str(was) if field == 'quant' else ''}]")
            lines.append(line)
        kept = [f"{_label(f, words, flags, pick.backend)} {_value(getattr(pick, f))}" for f, words, flags in FIELDS[:5]
                if getattr(seed, f) == getattr(pick, f) and getattr(pick, f) is not None]
        if kept and changed:
            lines.append("kept as your command has it: " + ", ".join(kept))
    lines += [n[len("seed: "):] for n in profile.notes if n.startswith("seed: ")]
    lines += [n for n in profile.notes if n.startswith("rule ")]
    return lines
