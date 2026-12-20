"""Offline audit of budgeted single-GPU ledgers. See also benchmarks/replay_search.py.

Two checks deliberately differ. audit() fixes the recorded order and checks
the budget gate and final pick. search() runs today's whole staged search,
stopping at its first different request. Neither turns a missing launch into
a bad score. Only runner durations are on the virtual clock. Use calibration
wall time, including overhead, for retrospective slack.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

from benchmarks import replay_search as rs
from rigtune import kvtier, ledger, pipeline
from rigtune.calibrate.objectives import rank_by_level
from rigtune.calibrate.pressure import polling_note
from rigtune.calibrate.search import StagedSearch
from rigtune.models import TrialResult
from rigtune.tradeoff import profile_constraints


class Missing(ValueError):
    """No evidence for this decision or anything after it."""


def result(row):
    return TrialResult.model_validate(row["trial"])


@dataclass
class Trace:
    consumed: int = 0
    launches: int = 0
    skips: int = 0
    duration: float = 0
    slack: float | None = None
    pick: str | None = None
    problem: str | None = None


class Clock:
    """One runner call per measurement, including failures and fresh repeats."""

    def __init__(self, rows):
        self.rows = rows
        self.trace = Trace()

    @property
    def seconds(self):
        return self.trace.duration

    def _take(self, cfg, stage, skip=None):
        i = self.trace.consumed
        if i >= len(self.rows):
            raise Missing(f"no more records for {stage}")
        row = self.rows[i]
        t = result(row)
        if (row["seq"] != i or row["config_key"] != cfg.key() or t.config.key() != cfg.key()
                or stage != row["stage"] or stage != t.stage):
            # Compare draft kinds without printing arbitrary engine flags or private model paths.
            requested = (cfg.spec_decode or "off").split(":")[0]
            recorded = (t.config.spec_decode or "off").split(":")[0]
            raise Missing(f"event {i}: stage/config mismatch ({stage}/{requested} vs recorded {t.stage}/{recorded})")
        kind = row["outcome"]["kind"]
        if kind == "env_killed":
            raise Missing("retry grouping and wait time are not recorded")
        elapsed = row["duration_s"]
        if t.launched != row["outcome"]["launched"]:
            raise Missing(f"event {i}: inconsistent launch record")
        if skip is not None:
            if t.launched or elapsed is not None or kind != skip or not kind.startswith("skipped_"):
                raise Missing(f"event {i}: different skip ({skip} vs {kind})")
            self.trace.skips += 1
        else:
            if elapsed is None or not math.isfinite(elapsed) or elapsed < 0:
                raise Missing(f"event {i}: missing/invalid duration for {stage} ({kind})")
            self.trace.duration += elapsed
            self.trace.launches += 1  # a failed start is a timed runner call too
        self.trace.consumed += 1
        return t

    def run(self, cfg, stage):
        return self._take(cfg, stage)

    def skip(self, trial):
        self._take(trial.config, trial.stage, trial.failure_kind or "skipped")

    def finish(self, key, profile):
        if self.trace.consumed != len(self.rows):
            raise Missing("unused events")
        if key != profile.config.key():
            raise Missing("winner differs")
        self.trace.pick = key


def _inputs(cal, clock, budget):
    if not cal.record or cal.scan.problems() or cal.record["seq"] != len(cal.trials):
        raise Missing("incomplete or interrupted ledger")
    p = ledger.rebuild(cal)
    if (p.eval_set or p.layout != "single" or p.phases != "unified" or p.power_mode != "off"
            or not p.prepared_all or "budget" not in p.options):
        raise Missing("need a budgeted, ungated, single-engine profile")
    original = float(p.options["budget"].removesuffix("s"))
    if math.isfinite(p.calibration_seconds) and p.calibration_seconds > 0:
        clock.trace.slack = original - p.calibration_seconds
    limit = original if budget is None else budget
    if not math.isfinite(original) or original <= 0 or not math.isfinite(limit) or limit <= 0:
        raise Missing("invalid budget")
    return p, limit


def audit(cal, budget=None):
    """Check each recorded admission against the production gate, including confirm reserves.

    Refuse retries with unrecorded sleeps or partial tables. A shorter/longer
    budget tests only how far the historical decisions still hold.
    """
    clock = Clock(cal.trials)
    try:
        p, limit = _inputs(cal, clock, budget)
        gate = StagedSearch(p.objective, clock, clock=lambda: clock.seconds, budget_s=limit,
                            confirm_top=0 if p.options.get("confirm") == "off" else 3,
                            confirm_rounds=int(p.options.get("rounds", 1)))
        gate._started = 0.0
        for r in cal.trials:
            t = result(r)
            kind = r["outcome"]["kind"]
            if kind == "env_killed" or t.stage in ("power", "rate-check"):
                raise Missing("cannot reconstruct retry or extra-stage timing")
            gate._confirming = t.stage == "confirm"
            skip = t.stage != "seed" and gate._over_budget()
            if skip != (kind == "skipped_budget"):
                raise Missing(f"budget decision differs at event {r['seq']} ({t.stage})")
            if not t.launched and r["duration_s"] is None:
                clock.skip(t)
            else:
                clock.run(t.config, t.stage)
                gate._trial_seconds.append(r["duration_s"])
        if [r["id"] for r in cal.trials if r["duration_s"] is not None] != cal.record["trials"]:
            raise Missing("profile table does not match the timed attempts")
        winner, _, why = ledger.rederive_pick(p)
        if winner is None:
            raise Missing(why)
        clock.finish(winner.config.key(), p)
    except (KeyError, TypeError, ValueError) as exc:
        clock.trace.problem = str(exc)
    return clock.trace


def search(cal, budget=None):
    """Run the current pipeline with a strict ordered runner and its injectable clock."""
    clock = Clock(cal.trials)
    try:
        p, limit = _inputs(cal, clock, budget)
        opts, unsupported = rs.options_of(p)
        opts.budget_s = limit
        opts.speculative_all = p.options.get("spec") == "all"
        opts.keep = tuple(p.options["keep"].split("+")) if "keep" in p.options else ()
        opts.confirm_rounds = int(p.options.get("rounds", 1))
        if (p.options.get("spec") not in (None, "all", "off")
                or any(k.split("=")[0] not in ("keep", "seed", "rounds", "spec") for k in unsupported)):
            raise Missing("unreplayable options")
        seed = next((t.config for t in p.calibration_table if t.stage == "seed"), None)
        if bool(seed) != ("seed" in p.options):
            raise Missing("cannot recover seed")
        workload = rs.workload_of(p)

        def staged(**kwargs):
            kwargs.update(clock=lambda: clock.seconds, on_skip=clock.skip,
                          sleep=lambda _: None)
            return StagedSearch(**kwargs)

        # Use the measured seed Config. Never parse a command from the log,
        # resolve a Hub revision or execute an engine.
        with (rs.recorded_environment(p), patch.object(kvtier, "sweep"), patch.object(pipeline, "StagedSearch", staged),
              patch.object(pipeline, "seed_for", return_value=(seed, [])),
              patch.object(pipeline, "resolve_revision", return_value=p.model_revision)):
            reg = rs.registry()
            plan = rs.plan_of(p, reg, workload)
            out = pipeline.calibrate(p.hardware, plan.spec, p.objective, plan, reg, workload=workload,
                                     constraints=profile_constraints(p), runner=clock, options=opts)
        clock.finish(out.config.key(), p)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        clock.trace.problem = str(exc)
    return clock.trace


@dataclass
class Stage:
    launches: int = 0
    failures: int = 0
    skips: int = 0
    duration: float | None = 0
    best: dict = field(default_factory=dict)
    gain: dict = field(default_factory=dict)


def _credit(stage, incumbent, levels, confirm):
    for users, speed in levels.items():
        stage.best[users] = max(stage.best.get(users, 0), speed)
        if confirm:
            continue
        if users in incumbent:
            gain = max(0, speed - incumbent[users])
            stage.gain[users] = stage.gain.get(users, 0) + gain
        incumbent[users] = max(incumbent.get(users, 0), speed)


def stages(cal):
    """Peak eligible output tok/s and incremental improvements at *each* load.

    Evaluate the same per-level limits across the whole run (including relative
    limits). This is a throughput diagnostic, independent of the objective pick.
    """
    p = ledger.rebuild(cal)
    if p.eval_set:
        raise Missing("a gated trial's eligibility is unknown")
    refused = {(a.backend, a.quant) for a in p.accuracy if a.admitted is False}
    trials = [result(r) for r in cal.trials]
    active = [t for t in trials if t.launched and (t.config.backend, t.config.quant) not in refused]
    levels = {}
    for users, ranking in rank_by_level(active, p.objective, profile_constraints(p)).items():
        for item in ranking:
            if item.feasible:
                levels.setdefault(id(item.result), {})[users] = item.metrics.tok_s
    out, incumbent = {}, {}
    for t, row in zip(trials, cal.trials):
        stage = out.setdefault(t.stage, Stage())
        if row["duration_s"] is not None and stage.duration is not None:
            stage.duration += row["duration_s"]
        if row["duration_s"] is None and not t.launched:
            stage.skips += 1
            continue
        if row["duration_s"] is None:
            stage.duration = None
        stage.launches += 1
        stage.failures += int(not t.ok)
        _credit(stage, incumbent, levels.get(id(t), {}), t.stage == "confirm")
    return out


def printed(path):
    """Legacy HC log summaries lack launch durations and unprinted levels."""
    text = path.read_text(encoding="utf-8")
    budgets = re.findall(r"^options: .*?\bbudget=(\d+)s\b", text, re.M)
    ends = re.findall(r"^note: calibration took (\d+)s over (\d+) trials", text, re.M)
    if len(budgets) != 1 or len(ends) != 1:
        raise Missing("expected one timed calibration summary")
    out, incumbent = {}, {}
    pattern = r"^\s*(\w+) (?:vllm|sglang)/\S+ +([.\d,]+) tok/s at (\d+) users(.*)$"
    for name, speed, users, rest in re.findall(pattern, text, re.M):
        stage = out.setdefault(name, Stage(duration=None))
        stage.launches += 1
        if "breaks the limits" not in rest:
            levels = {int(users): float(speed.replace(",", ""))}
            _credit(stage, incumbent, levels, name == "confirm")
    elapsed, count = map(int, ends[0])
    if count != sum(x.launches for x in out.values()):
        raise Missing("incomplete printed results")
    return int(budgets[0]) - elapsed, out


def startups(cal):
    return [dict(r.get("startup") or {}, key=r["config_key"]) for r in cal.trials if r["duration_s"] is not None]


def startup_totals(starts):
    """engine_init_s overlaps the subphases. stop_s belongs to teardown."""
    def total(key):
        values = [s.get(key) for s in starts]
        if values and all(x is not None and math.isfinite(x) and x >= 0 for x in values):
            return sum(values)
        return None

    parts = {k: total(k + "_s") for k in ("weights", "compile", "warmup", "capture")}
    seconds, rest = total("seconds"), None
    if seconds is not None and None not in parts.values():
        residues = [s["seconds"] - sum(s[k + "_s"] for k in parts) for s in starts]
        if min(residues) >= 0:
            rest = sum(residues)
    return dict(seconds=seconds, **parts, rest=rest)


def matched(starts):
    """Pair within a calibration and consume each earlier miss at most once."""
    misses = {}
    for s in starts:
        key = s["key"]
        if s.get("seconds") is None:
            continue
        if s.get("compile_cached") is False:
            misses[key] = s
        elif s.get("compile_cached") is True and key in misses:
            yield misses.pop(key), s


DIAGNOSED = ("aot_compile", "flashinfer_autotune", "weight_loader", "io_backend")


def diagnostics(cal):
    """Part J's start-up diagnostics of each timed attempt, as recorded beside its timing; none before part J."""
    return [d for r in cal.trials if (d := (r.get("timing") or {}).get("startup_diagnostics"))]


def diagnostic_totals(found):
    """How many attempts reported each status (an engine-confirmed hit or miss, a loader, or unknown)."""
    totals = {}
    for name in DIAGNOSED:
        counts = {}
        for d in found:
            value = d.get(name) or "unknown"
            counts[value] = counts.get(value, 0) + 1
        totals[name] = dict(sorted(counts.items()))
    return totals


def _diagnose(groups):
    """groups: (a calibration's diagnostics, whether its recorded order verified)."""
    found = [d for g, _ in groups for d in g]
    if not found:
        return
    unsure = sum(len(g) for g, conclusive in groups if not conclusive)
    marked = f"; {unsure} from calibrations whose recorded order is inconclusive" if unsure else ""
    print(f"Start-up diagnostics ({len(found)} timed attempts{marked})")
    for name, counts in diagnostic_totals(found).items():
        print(f"  {name} " + " ".join(f"{k}={v}" for k, v in counts.items()))


def _seconds(value):
    return "?" if value is None else f"{value:.3f}"


def _show(stages, log=False):
    print("  stage     attempts  failed  skips  runner_s  eligible peak output tok/s by users (gain)")
    for name, s in stages.items():
        scores = []
        for level, speed in sorted(s.best.items()):
            delta = f" (+{s.gain[level]:.1f})" if level in s.gain else ""
            scores.append(f"{level} users {speed:.1f}{delta}")
        print(f"  {name:<12} {s.launches:5} {('?' if log else s.failures):>7} {('?' if log else s.skips):>6} "
              f"{_seconds(s.duration):>9}  {', '.join(scores)}")


def _starts(groups):
    starts = [s for g in groups for s in g]
    if not starts:
        return
    print(f"Startup seconds ({len(starts)} attempts)", " ".join(
        f"{k}={_seconds(v)}" for k, v in startup_totals(starts).items()))
    first = [g[0] for g in groups if g]
    if (total := startup_totals(first)["seconds"]) is not None:
        print(f"First in each run (n={len(first)}) mean {total / len(first):.2f}s")
    pairs = [pair for g in groups for pair in matched(g)]
    if pairs:
        a, b = (sum(x[i]["seconds"] for x in pairs) / len(pairs) for i in (0, 1))
        print(f"Same config, compile miss then hit (n={len(pairs)} pairs) mean {a:.2f}s -> {b:.2f}s")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="ledger.jsonl or HC calibrate.log")
    parser.add_argument("--budget", type=float, help="test a different budget in seconds against recorded events")
    args = parser.parse_args(argv)
    sessions = Path(__file__).parent / "sessions" / "2026-12"
    paths = args.paths or sorted([*sessions.glob("dropin-*/ledger.jsonl"), *sessions.glob("hc-*/calibrate.log")])
    groups, diagnosed, failed = [], [], False
    for path in paths:
        try:
            if path.suffix == ".log":
                slack, rows = printed(path)
                print(f"{path.parent.name}  printed levels only, original slack ~{slack}s")
                _show(rows, log=True)
                continue
            calibrations = ledger.calibrations(path)
            if not calibrations:
                raise Missing("no ledger records")
            for cal in calibrations:
                trace = audit(cal, args.budget)
                # What each attempt's engine log said, kept whatever the order shows, marked where it is inconclusive.
                diagnosed.append((diagnostics(cal), not trace.problem))
                print(f"{path.parent.name} {cal.calibration_id[:8]}  original slack {_seconds(trace.slack)}s")
                levels = ((row.get("timing") or {}).get("levels") or {} for row in cal.trials)
                if polled := polling_note(level for group in levels for level in group.values()):
                    print(f"  {polled}")
                if trace.problem:
                    print(f"  recorded order inconclusive after {trace.consumed} events: {trace.problem}")
                    failed = True
                    continue
                print(f"  recorded order and pick verified ({trace.consumed} events, {trace.duration:.3f}s runner)")
                current = search(cal, args.budget)
                if current.problem:
                    print(f"  current search inconclusive after {current.consumed} events: {current.problem}")
                else:
                    print("  current search matched every event and pick")
                groups.append(startups(cal))
                _show(stages(cal))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"{path.name}: incomplete report ({exc})")
            failed = True
    _starts(groups)
    _diagnose(diagnosed)
    return int(failed or not paths)


if __name__ == "__main__":
    raise SystemExit(main())
