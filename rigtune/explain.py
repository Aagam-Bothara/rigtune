"""What a calibration did with the command it was seeded with: the pick against the command, each setting it changed
and what that change measured, what it left as written, what it never touched.

Read from a saved profile alone (its trials and notes), so `rigtune explain` reprints it for any cached profile and
nothing here can disagree with what was measured: a number is shown only when a trial recorded it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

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
    ("dcp", "decode context parallel", {"vllm": "--decode-context-parallel-size", "sglang": "--dcp-size"}),
    ("attn_dp", "attention groups", {"vllm": "--data-parallel-size", "sglang": "--attn-dp-size"}),
    ("kv_tier", "KV-cache tier", {}),
    ("kernels", "kernel settings", {}),
    ("text_only", "text only", {"vllm": "--language-model-only"}),
    ("power_limit_w", "GPU power cap, W", {}),
    ("sm_clock_mhz", "GPU clock cap, MHz", {}),
)

def seed_trial(profile: Profile) -> Optional[TrialResult]:
    """The trial of the command the calibration was seeded with, as it ran; None for a profile without one. The
    precision stage's own trial stands for a seed whose settings it had already measured (the search's note names
    which)."""
    seeded = [r for r in profile.calibration_table if r.stage == "seed"]
    if seeded:
        return next((r for r in seeded if r.ok), seeded[0])
    key = next((n[len("seed measured as "):] for n in profile.notes if n.startswith("seed measured as ")), None)
    named = [r for r in profile.calibration_table if key is not None and r.config.key() == key]
    return next((r for r in named if r.ok), named[0] if named else None)  # a launch the machine killed, run again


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
    def value(cfg: Config, field: str):
        if field == "tp" and cfg.backend == "vllm":
            from rigtune.parallel import attention_groups

            return cfg.tp // attention_groups(cfg)  # the launch flag is per group
        return getattr(cfg, field)

    out = [(f, _label(f, words, flags, pick.backend), value(seed, f), value(pick, f))
           for f, words, flags in FIELDS if value(seed, f) != value(pick, f)]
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
    update: Dict[str, Any] = {field: getattr(seed, field)}
    if field == "spec_decode" and getattr(seed, field) is None:
        update["spec_head_quant"] = None
        if pick.gmu_before_spec is not None:
            update["gpu_memory_utilization"] = pick.gmu_before_spec
            update["gmu_before_spec"] = None
    return pick.model_copy(update=update)


def _pair(profile: Profile, a: str, b: str) -> Optional[Tuple[float, float]]:
    """The tok/s of two configurations on the same footing: both from the confirm round when it re-measured both,
    else both from the search's own runs; None when they never ran on the same footing. One engine's closed-loop
    trials only (a replica set or a prefill/decode pair has the same key and another speed)."""
    rows = [r for r in profile.calibration_table
            if r.ok and r.replicas == 1 and r.disagg is None and not r.metrics.open_loop and r.stage != "power"]
    for confirm in (True, False):
        runs = [[r.metrics.tok_s for r in rows if r.config.key() == k and (r.stage == "confirm") == confirm]
                for k in (a, b)]
        if all(runs):
            return max(runs[0]), max(runs[1])
    return None


def _warning(field: str, was: Any, now: Any) -> str:
    """What a change means for the command's clients, beyond speed; '' when nothing."""
    if field == "quant":
        return f"can change answers: certify it with --eval-set, or keep yours with --quant {was}"
    if field == "kv_dtype":
        return "can change answers: certify it with --eval-set" + (", or keep yours with --kv-quant off"
                                                                    if was == "auto" else "")
    if field == "ctx" and isinstance(was, int) and isinstance(now, int) and now < was:
        return f"requests longer than {now:,} tokens are refused, where your command took up to {was:,}"
    if field == "spec_decode" and now is not None:
        return "drafted tokens are checked by the model, yet sampled answers can differ: --speculative off keeps yours"
    return ""


def explain(profile: Profile) -> List[str]:
    """The explanation's lines; empty for a profile that was not calibrated from a command."""
    said = [n for n in profile.notes if n.startswith(("seed ", "the seed ")) and not n.startswith("seed measured as ")]
    tail = [n[len("seed: "):] for n in profile.notes if n.startswith("seed: ")]
    tail += [n for n in profile.notes if n.startswith("rule ")]
    seeded = seed_trial(profile)
    if seeded is None:  # no trial of it was recorded (it was blocked before it launched): the notes say why
        return said + tail if any(n.startswith("seed measured as ") for n in profile.notes) else []
    seed, pick = seeded.config, profile.config
    lines = list(said)
    if profile.objective != "throughput":
        lines.append(f"chosen for the goal ({profile.objective}), which is not tok/s alone: the pick can measure "
                     "fewer tok/s than your command and be the better under it")
    one_engine = profile.replicas == 1 and profile.disagg is None
    if profile.replicas > 1:
        each = "one per GPU" if profile.config.tp <= 1 else f"each on {profile.config.tp} GPUs (tensor parallel)"
        lines.append(f"served as {profile.replicas} replicas of the configuration below, {each}")
    if profile.disagg is not None:
        pools = (f" ({len(profile.disagg.prefill_pool)} prefill and {len(profile.disagg.decode_pool)} decode engines)"
                 if len(profile.disagg.prefill_pool) + len(profile.disagg.decode_pool) > 2 else "")
        lines.append(f"served as separate prefill and decode engines{pools}; the settings below are the decode "
                     "engine's")
    if pick.backend != seed.backend:
        lines.append(f"the pick runs {pick.backend}, not the command's {seed.backend}: its settings are that engine's")
        return lines + tail
    changed = changes(seed, pick)
    lines.append("changed from your command:" if changed else "changed from your command: nothing")
    for field, label, was, now in changed:
        line = f"  {label}: {_value(was)} -> {_value(now)}"
        # A number only where it means what it says: tok/s was the goal, one engine, and a trial ran the pick with
        # this one setting as the command has it, on the same footing as the pick.
        # A vLLM group change at the same physical width also changes the TP flag.
        coupled = pick.backend == "vllm" and field in ("tp", "attn_dp") and pick.attn_dp != seed.attn_dp
        pair = (_pair(profile, pick.key(), _without(pick, seed, field).key())
                if not coupled and len(changed) > 1 and one_engine and profile.objective == "throughput" else None)
        if pair and pair[1]:
            line += f"  (without this change: {pair[1]:.0f} tok/s, {pair[0] / pair[1] - 1:+.0%} with it)"
        warning = _warning(field, was, now)
        lines.append(line + (f"  [{warning}]" if warning else ""))
    kept = [f"{_label(f, words, flags, pick.backend)} {_value(getattr(pick, f))}" for f, words, flags in FIELDS[:5]
            if getattr(seed, f) == getattr(pick, f) and getattr(pick, f) is not None]
    if kept and changed:
        lines.append("kept as your command has it: " + ", ".join(kept))
    return lines + tail


def explain_layout(profile: Profile, mix: Optional[Dict[int, float]] = None) -> List[str]:
    """What a --layout calibration measured: each layout's tok/s at each level of users beside the single-GPU pick
    it was compared with, the one served marked, then where another beat it by a level's own measurement (the notes
    calibrate_layout wrote). With `mix` (--traffic-mix), how each layout scores over it and which it would serve.
    Empty for a profile that measured no layout."""
    from rigtune.calibrate.objectives import _levels
    from rigtune.layout import layout_label, layout_trials

    rows = layout_trials(profile)
    if not rows:
        return []
    served = next((r for r in rows if r.config.key() == profile.config.key() and r.replicas == profile.replicas),
                  None)
    levels = sorted({m.concurrency for r in rows for m in _levels(r) if m.concurrency})
    labels = [layout_label(r, rows) + ("  <- served" if r is served else "") for r in rows]
    width = max(len(x) for x in labels + ["users"])
    lines = ["layouts measured, tok/s at each level of users:",
             "  " + "users".ljust(width) + "".join(f"{c:>8}" for c in levels)]
    for r, label in zip(rows, labels):
        at = {m.concurrency: m.tok_s for m in _levels(r)}
        lines.append("  " + label.ljust(width) + "".join(f"{at[c]:>8.0f}" if c in at else f"{'-':>8}"
                                                          for c in levels))
    if not any(r.stage != "layout" for r in rows):
        lines.append("  (the single-GPU pick they were compared with is not recorded in this profile)")
    lines += [n for n in profile.notes if n.startswith(("best multi-GPU layout", "layout at ", "layout by load",
                                                         "auto: serving on ", "traffic mix ", "layout pick"))]
    if mix:
        from rigtune.layout import choose_for_mix

        mix_text = ",".join(f"{n}={w:.2g}" for n, w in mix.items())
        try:
            choice = choose_for_mix(profile, mix)
        except ValueError as exc:
            return lines + [f"traffic mix {mix_text}: {exc}"]
        lines.append(f"for the traffic mix {mix_text}, each layout's share of the best at each level, weighted "
                     "(only those within the goal's limits at every level of it can be served):")
        for s in choice.scores:
            levels_text = ", ".join(f"{n}: {v:.0%}" for n, v in s.by_level.items())
            lines.append(f"  {layout_label(s.result, choice.rows)}: {s.total:.0%} ({levels_text})"
                         + ("" if s.feasible else f", missed the limits at {', '.join(map(str, s.missed))}")
                         + ("  <- served for this mix" if s is choice.served else ""))
        lines += choice.notes
    return lines
