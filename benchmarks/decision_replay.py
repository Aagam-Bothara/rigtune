"""Explain the first changed historical admission at each runner-time cutoff.

No engine, model, command parsing, proposal generation or score imputation.
The five-call calculation is a separate, explicitly retrospective diagnostic.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

from benchmarks.timed_replay import Clock, Missing, audit, result
from rigtune import ledger
from rigtune.calibrate.search import StagedSearch, failure_kind
from rigtune.models import Config


@dataclass(frozen=True)
class Call:
    stage: str
    draft: str
    elapsed_s: float
    mean_s: float | None
    held_s: float | None
    reason: str
    skip: bool


@dataclass(frozen=True)
class Report:
    calls: tuple[Call, ...]
    changed: int | None

    @property
    def matched(self):
        return len(self.calls) if self.changed is None else self.changed


def _decision(gate, elapsed, stage, config):
    """The gate sees only the candidate, immutable settings and earlier runner durations."""
    gate._confirming = stage == "confirm"
    times = gate._trial_seconds
    mean = sum(times) / len(times) if times else None
    rounds = 0 if gate._confirming or gate.confirm_top <= 0 else max(1, gate.confirm_rounds)
    held = mean * rounds if mean is not None else None
    reason = "seed" if stage == "seed" else "first" if not times else "budget"
    skip = stage != "seed" and gate._over_budget()
    # Neither stage nor a draft parsed from a private path is safe to print verbatim.
    draft = (config.spec_decode or "off").partition(":")[0]
    if draft not in {"off", "mtp", "ngram_gpu", "ngram", "eagle3", "dflash", "suffix", "draft"}:
        draft = "other"
    if stage not in {"seed", "quant", "rule", "prefill", "batch", "spec", "confirm", "kv", "context"}:
        stage = "other"
    return Call(stage, draft, elapsed, mean, held, reason, skip)


def replay(cal, budget):
    """Keep the original proposals fixed. Stop BEFORE consuming the first changed outcome."""
    if not cal.record or not cal.trials or not math.isfinite(budget) or budget <= 0:
        raise Missing("missing settings or invalid cutoff")
    p = cal.record["profile"]
    # The objective and admission options were stamped before launch. An edited
    # post-run profile must never influence where the reconstructed gate forks.
    objective = cal.trials[0]["objective"]
    opts = objective["options"]
    if (p["layout"] != "single" or p["phases"] != "unified" or p["power_mode"] != "off"
            or p["eval_set"] or "budget" not in opts or p["calibration_constraints"].get("arrival_rate")):
        raise Missing("unsupported settings")
    clock = Clock(cal.trials)
    gate = StagedSearch(objective["name"], clock, clock=lambda: clock.seconds, budget_s=budget,
                        confirm_top=0 if opts.get("confirm") == "off" else 3,
                        confirm_rounds=int(opts.get("rounds", 1)))
    gate._started = 0.0
    calls = []
    for i, row in enumerate(cal.trials):
        stage = row["stage"]
        cfg = Config.model_validate(row["trial"]["config"])
        if (row["seq"] != i or row["calibration_id"] != cal.calibration_id or cfg.tp != 1
                or cfg.key() != row["config_key"] or row["trial"]["stage"] != stage
                or row["hardware_hash"] != p["hardware_hash"] or row["objective"]["name"] != p["objective"]
                or any(row[k] != cal.trials[0][k] for k in ("workload", "engine", "model", "rigtune", "objective"))
                or stage in ("rate-check", "power")):
            raise Missing("inconsistent context or unsupported stage")
        call = _decision(gate, clock.seconds, stage, cfg)
        calls.append(call)
        kind = row["outcome"]["kind"]
        if kind == "skipped_budget" and call.reason != "budget":
            raise Missing("impossible budget skip")
        if call.skip != (kind == "skipped_budget"):
            if kind.startswith("skipped_") and kind != "skipped_budget":
                raise Missing("cannot infer the effect of another skip reason")
            return Report(tuple(calls), i)
        t = result(row)
        if kind != (failure_kind(t) or "ok") or kind == "env_killed" or (kind == "ok") != t.ok:
            raise Missing("inconsistent outcome or unknown retry time")
        if kind.startswith("skipped_"):
            clock.skip(t)
        else:
            clock.run(cfg, stage)
            gate._trial_seconds.append(row["duration_s"])
    if (cal.scan.problems() or cal.record["seq"] != len(calls) or opts != p["options"]
            or p["calibration_id"] != cal.calibration_id or cal.record["calibration_id"] != cal.calibration_id):
        raise Missing("incomplete history")
    return Report(tuple(calls), None)


@dataclass(frozen=True)
class Retained:
    events: tuple[int, ...]
    seconds: float
    without_compile_s: float | None


def retained(cal):
    """Sum five observed calls by role. Never use this hindsight to choose a trial."""
    if not cal.record or audit(cal).problem:
        raise Missing("need a complete historical audit")
    p = ledger.rebuild(cal)
    if (cal.record["profile"]["calibration_constraints"].get("strict")
            or "seed" not in p.options or int(p.options.get("rounds", 1)) != 1
            or replay(cal, float(p.options["budget"].removesuffix("s"))).changed is not None):
        raise Missing("need a verified one-round seed comparison")
    rows = [(r, result(r)) for r in cal.trials if r["duration_s"] is not None]

    def one(stage, config=None):
        hits = [(r, t) for r, t in rows if t.stage == stage and (config is None or t.config == config)]
        if len(hits) != 1 or not hits[0][1].ok or not hits[0][1].launched:
            raise Missing("missing, failed or ambiguous role")
        return hits[0]

    base, precision = one("quant")
    seed, user = one("seed")
    discoveries = [r for r, t in rows if t.config == p.config and t.ok and t.launched
                   and t.stage not in ("confirm", "quant", "seed")]
    if not discoveries or len({precision.config.key(), user.config.key(), p.config.key()}) != 3:
        raise Missing("no distinct challenger")
    winner, _ = one("confirm", p.config)
    control, _ = one("confirm", user.config)
    if discoveries[0]["seq"] >= min(winner["seq"], control["seq"]) or seed["seq"] >= control["seq"]:
        raise Missing("need fresh confirmation")
    chosen = [base, seed, discoveries[0], winner, control]
    if len({r["id"] for r in chosen}) != 5:
        raise Missing("duplicate attempt")
    seconds = sum(r["duration_s"] for r in chosen)
    compile_times = [(r.get("startup") or {}).get("compile_s") for r in chosen]

    def plausible(c, row):
        startup = (row.get("startup") or {}).get("seconds")
        return (type(c) in (float, int) and type(startup) in (float, int)
                and 0 <= c <= startup <= row["duration_s"])

    valid = all(plausible(c, r) for c, r in zip(compile_times, chosen))
    return Retained(tuple(r["seq"] for r in chosen), seconds, seconds - sum(compile_times) if valid else None)


def _show(report, budget):
    label = f"  {budget:g}s runner budget"
    if report.changed is None:
        print(f"{label} matched all {report.matched} admissions")
        return
    call = report.calls[-1]
    need = ("skip instead of run, measure the revised continuation" if call.skip
            else "budget allows a previously skipped proposal, check eligibility and measure it")
    print(f"{label} first change at event {report.changed} ({call.stage}/{call.draft})")
    print(f"    {call.elapsed_s:.3f}s elapsed, {budget - call.elapsed_s:.3f}s left, "
          f"{call.mean_s:.3f}s prior mean, {call.held_s:.3f}s held for confirmation")
    print(f"    {need}, then remeasure finalists and seed. Revised outcome unknown.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--budget", type=float, action="append", help="repeatable, in runner seconds")
    args = parser.parse_args(argv)
    root = Path(__file__).parent / "sessions" / "2026-12"
    paths = args.paths or sorted(root.glob("dropin-*/ledger.jsonl"))
    print("Recorded proposals only, zero-based events, no new winner.")
    failed = not paths
    for index, path in enumerate(paths, 1):
        try:
            runs = ledger.calibrations(path)
            if not runs:
                raise Missing("empty ledger")
            for number, cal in enumerate(runs, 1):
                print(f"Input {index}, calibration {number}")
                for limit in args.budget or (600, 900, 1200, 1500):
                    _show(replay(cal, limit), limit)
                costs = retained(cal)
                without = "unknown" if costs.without_compile_s is None else f"{costs.without_compile_s:.3f}s"
                print(f"  retrospective only, events {costs.events} total {costs.seconds:.3f}s runner time")
                print(f"    subtracting logged compile timers gives {without} (arithmetic only)")
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            print(f"Input {index} incomplete, inconsistent or unsupported. Missing evidence stays unknown.")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
