"""The 0.8 base pilot (PLAN-0.8.md, "Paid pilot proposal", items 1 and 2). Not yet run on a GPU.

One RTX PRO 6000 Blackwell Server Edition serves RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic (pinned) as a classifier:
a 10k-token shared system prompt, 2.5k tokens of a US government report, one topic letter capped at 2 tokens, 64
users (benchmarks/pilot08_labels.py). Within a 135-minute cap:

1. Setup and startup controls (10 min): check the card and engine, pin the model, cache its weights, build the
   report lines, and time the stock command's start to healthy with spawn and, where rigtune's fork policy calls
   it safe, with fork, in a random order. An effect that cannot be isolated is reported unknown.
2. Two searches from the same command (`SEED`), in a random order, each from an empty rigtune home: the default
   search for 30 minutes and `--fast` for 15, both `--text-only --optimise req_s` on the search lines. Kernel
   tables, tuning, long-prefill and admission work (parts G to I) stay off. Each pick is frozen (hashed) before the
   held-out lines are written.
3. Validation (70 min): stock, then three fresh pairs of the default and fast picks in alternating order, each a
   fresh launch on the held-out lines at 64 users. On its warm engine each launch answers every held-out line once
   for label agreement, and stock and each pick's first launch answer GSM8K (stock twice, for its own noise).

The pass rules (verdict): the fast search's actual wall time at most 55% of the default's; the median, over the
three pairs, of the fast pick's valid labels/s over the default pick's at least 0.97 (valid labels/s, so invalid,
missing or late answers cannot raise it); each pick's labels agree with stock's valid labels on at least 97% of the
held-out lines; and neither pick's GSM8K score is worse than stock's by more than 3 points (calibrate/paired.py:
certified passes, a point estimate past -3 fails, a bound this many items cannot settle is INCONCLUSIVE). A missing
or incomplete measurement is INCONCLUSIVE, never a pass or a loss. Agreement is not accuracy; one model on one card
cannot make --fast the default.

    python -m benchmarks.modal_pilot08 --dry-run [--fault telemetry|timeout|start]
    python -m benchmarks.modal_pilot08 --execute      # paid, needs approval; see benchmarks/GPU-0.8.md
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from typing import Any, Dict, List, Optional

from benchmarks import pilot08_labels as pl

MODEL = "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic"
REVISION = "24225d6fc3613bb4367d1b48953d2c35722c9135"  # resolved from the Hub on 17 December 2026
GPU = "RTX PRO 6000 Blackwell Server Edition"
SEED = f"vllm serve {MODEL} --language-model-only --max-model-len 16384"
SEED_CTX = 16384
# The prompts are about 12,451 Gemma tokens (system and excerpt); sized at 4 characters a token, rigtune would plan
# 16,960 and look past the seed's 16,384 for room. Told the real bound, it plans 13,376, inside the seed's context.
MAX_PROMPT = 12800
USERS, HOLDOUT = 64, 300
BUDGETS = {"default": "30m", "fast": "15m"}
CAPS = {"setup": 600, "default": 1800, "fast": 900, "validate": 4200}  # seconds, as the plan reserves them
# What `rigtune bench` spends outside its --budget (probe, model preparation, tokenizing about 700 reports, the
# confirmation it finishes, saving): a search stopped at its budget alone would end with no pick.
OVERHEAD_S = 240
LAUNCH_S = 480  # a validation launch needs about this long: start, its requests, agreement, cleanup
GSM8K_S = 180  # and this much more for each GSM8K pass (stock twice, each pick's first launch once)
# What validation needs, exactly as its launch loop counts it: 7 launches and 4 GSM8K passes (68 min of the 70 the
# plan reserves). Every search's hard stop leaves this, so validation is never squeezed by a search.
VALIDATE_NEED = 7 * LAUNCH_S + 4 * GSM8K_S
WALL_RATIO, MATCHED, AGREE, TOLERANCE = .55, .97, .97, .03


class Failed(Exception):
    """A fixed, safe message for the report."""


class Stuck(Exception):
    """The card could not be freed for the next step: INCONCLUSIVE, never a loss."""


FREE_MIB = 2048  # the card counts as free below this much memory in use
FREE_WAIT_S = 180


def _freed(job, lab, after: str) -> None:
    """After every engine this run started: stop whatever is left of it and wait for the card to be free, or stop
    the run. A search stopped at its timeout leaves vLLM running in its own session, holding the GPU."""
    record = lab.reap() | {"after": after}
    job.reaps.append(record)  # a reap that failed is kept too: it is the evidence for the stop
    if not record.get("free"):
        raise Stuck(f"the GPU was not free after {after} ({record.get('used_mib')} MiB still in use)")


# ------------------------------------------------------------------------------------------------ the pass rules
def pair_ratio(default: Dict[str, Any], fast: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Fast over default for one pair, on valid labels/s (the claim) and requests/s (shown beside it)."""

    def ratio(key):
        a, b = default.get(key), fast.get(key)
        return b / a if a and b is not None and a > 0 else None

    return {"valid_labels_ratio": ratio("valid_labels_s"), "req_s_ratio": ratio("req_s")}


def agreement(stock: List[Optional[str]], pick: List[Optional[str]]) -> Dict[str, Any]:
    """The share of held-out lines stock answered with a valid label on which the pick gave the same label."""
    judged = [(s, p) for s, p in zip(stock, pick) if s is not None]
    agreed = sum(1 for s, p in judged if p == s)
    return {"share": agreed / len(judged) if judged else None, "agreed": agreed, "judged": len(judged)}


def verdict(report: Dict[str, Any]) -> Dict[str, Any]:
    """PASS only when every rule is met on complete measurements; FAIL when one is missed on complete ones;
    INCONCLUSIVE when anything is missing."""
    s, v = report.get("searches", {}), report.get("validation", {})
    missing = []
    if not report.get("pin", {}).get("same"):
        missing.append("the model revision the searches used is not the pinned one")
    for arm in ("default", "fast"):
        if not s.get(arm, {}).get("pick") or not s.get(arm, {}).get("wall_s"):
            missing.append(f"no {arm} pick")
    launches = v.get("launches", [])
    if len(launches) != 7 or not all(x.get("ok") for x in launches):
        missing.append("not every validation launch completed")
    pairs = [p.get("valid_labels_ratio") for p in v.get("pairs", [])]
    if len(pairs) != 3 or any(r is None for r in pairs):
        missing.append("not three complete pairs")
    agree = {arm: v.get("agreement", {}).get(arm, {}).get("share") for arm in ("default", "fast")}
    gsm = {arm: v.get("gsm8k", {}).get(arm, {}).get("verdict") for arm in ("default", "fast")}
    if None in agree.values():
        missing.append("label agreement not measured")
    if None in gsm.values():
        missing.append("GSM8K not graded")
    elif "unsure" in gsm.values() and "worse" not in gsm.values():
        missing.append("GSM8K neither certified within 3 points nor shown worse at this many items")
    if missing:
        return {"status": "INCONCLUSIVE", "reasons": missing}
    wall = s["fast"]["wall_s"] / s["default"]["wall_s"]
    search_only = search_only_ratio(s)
    median = statistics.median(pairs)
    rules = {"fast wall at most 55% of default": wall <= WALL_RATIO + 1e-9,
             "median matched valid labels/s at least 0.97": median >= MATCHED,
             "label agreement at least 97% for both picks": all(a >= AGREE for a in agree.values()),
             "GSM8K no worse than 3 points below stock for both picks": "worse" not in gsm.values()}
    failed = [name for name, ok in rules.items() if not ok]
    out = {"status": "FAIL" if failed else "PASS", "wall_ratio": wall, "median_ratio": median, "rules": rules,
           "reasons": failed, "search_only_ratio": search_only}  # a diagnostic, never part of the verdict
    if "fast wall at most 55% of default" in failed and search_only is not None and search_only <= WALL_RATIO + 1e-9:
        out["overhead_note"] = (f"the wall-time miss comes from fixed overhead outside the search budgets: the "
                                f"search-only ratio is {search_only:.0%}")
    return out


def search_only_ratio(searches: Dict[str, Any]) -> Optional[float]:
    """Fast over default with each search's overhead (time outside its budget) taken out: a diagnostic beside the
    end-to-end rule, which is what a user waits for and stays the verdict."""
    d, f = searches.get("default", {}), searches.get("fast", {})
    if not all(x.get("wall_s") and x.get("overhead_s") is not None for x in (d, f)):
        return None
    return (f["wall_s"] - f["overhead_s"]) / (d["wall_s"] - d["overhead_s"])


# ------------------------------------------------------------------------------------------------ the flow
def _left(job, reserve: float = 0.0) -> float:
    left = job.left() - reserve
    if left <= 0:
        raise TimeoutError
    return left


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _search_argv(arm: str, search_file: Path) -> List[str]:
    argv = ["rigtune", "bench", MODEL, "--seed", SEED, "--text-only", "--optimise", "req_s",
            "--workload", "classify-shared", "--workload-file", str(search_file), "--max-prompt-tokens", str(MAX_PROMPT),
            "--budget", BUDGETS[arm], "--save"]
    return argv + ["--fast"] if arm == "fast" else argv


def _launch_row(label: str, result) -> Dict[str, Any]:
    """What one validation launch measured, at 64 users. Diagnostics the engine did not give stay None."""
    m = result.metrics
    level = m.by_concurrency.get(str(USERS), m) if m.by_concurrency else m
    done = level.requests - level.failed
    timing = getattr(result, "timing", None)
    return {"label": label, "ok": bool(result.ok and level.concurrency == USERS and done > 0),
            "error": result.error, "users": level.concurrency, "requests": level.requests,
            "failed": level.failed, "req_s": done / level.duration_s if level.duration_s > 0 else None,
            "valid_labels_s": level.valid_labels_s, "valid_labels": level.valid_labels,
            "ttft_p95_ms": level.ttft_p95_ms, "prefix_reuse": level.prefix_reuse,
            "reuse_source": level.reuse_source, "cold_pass": dict(m.cold_pass or {}),
            "overlap": (timing.levels if timing is not None and timing.levels else None)}


def validation_workload(path: Path):
    """The held-out lines as every validation launch and MoE trial sends them: one level of 64 users that takes every
    line (a session each). workload_from_file deals each level and its re-measure sessions of their own, which would
    leave the level half the lines; validation runs with no re-measure (SubprocessTrialRunner(remeasure=False)), so
    the level takes them all. The prompt bound is the one the searches were given."""
    from rigtune.calibrate.workload import get_workload, workload_from_file

    lines = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    template = replace(get_workload("classify-shared"), concurrencies=(USERS,))
    return replace(workload_from_file(path, template=template, max_prompt_tokens=MAX_PROMPT), n_prompts=lines)


def level_requests(workload) -> int:
    """How many requests one level of `workload` sends: its sessions, up to its turn budget."""
    from rigtune.calibrate.workload import turn_budget

    return min(workload.n_prompts, turn_budget(USERS, workload.turns_per_slot))


@contextmanager
def _home(path: Path):
    """rigtune's home, and with it every kernel and compile cache it gives an engine, for the duration."""
    path.mkdir(parents=True, exist_ok=True)
    with patch.dict(os.environ, RIGTUNE_HOME=str(path)):
        yield


def g_to_i(cfg) -> Optional[str]:
    """Why a pick is not a base-pilot pick: part G's MoE tables, part H's long-prefill threshold or part I's
    admission limit in it. The base pilot runs with all three off, so a pick carrying one is refused."""
    if cfg.kernels:
        return f"it carries kernel settings ({cfg.kernels})"
    if cfg.long_prefill_token_threshold is not None or cfg.long_prefill_token_threshold_adaptive:
        return "it carries a long-prefill threshold"
    if (cfg.extra or {}).get("max_num_active_seqs") is not None:  # calibrate/admission.py's key
        return "it carries an admission limit"
    return None


def find_pick(home: Path) -> List[Path]:
    """Every profile a search saved: rigtune saves one at profiles/<hardware>/<model>/<name>.json under its home
    (cache.profile_path), so the whole tree is searched. A search counts only when it saved exactly one."""
    return sorted((home / "profiles").rglob("*.json"))


def search_timeout(arm: str, later: List[str], left: float) -> float:
    """The hard stop for one search: its --budget plus OVERHEAD_S, the time `rigtune bench` spends outside its budget
    (probing the card, preparing the model, tokenizing the reports, saving the pick). Raises TimeoutError when that
    and the later searches' stops and validation's need do not all fit in what is left."""
    stop = CAPS[arm] + OVERHEAD_S
    if left - sum(CAPS[a] + OVERHEAD_S for a in later) - VALIDATE_NEED < stop:
        raise TimeoutError
    return stop


def _pairs_order(rng: random.Random) -> List[str]:
    order = []
    first = rng.choice(("default", "fast"))
    for i in (1, 2, 3):
        a, b = (first, "fast" if first == "default" else "default")
        if i == 2:
            a, b = b, a
        order += [f"{a}-{i}", f"{b}-{i}"]
    return order


def _run(job, lab, report: Dict[str, Any]) -> None:
    rng = random.Random(lab.seed())
    say = report.setdefault("events", []).append
    folder = Path(job.out) / "prompts"  # never snapshotted to the volume (gpu08.snapshot skips "prompts")
    folder.mkdir(parents=True, exist_ok=True)

    # 1. setup and startup controls
    report["stage"] = "setup"
    job.save(report)
    setup_end = time.monotonic() + min(CAPS["setup"], _left(job))  # a hard cap, downloads included
    hw = lab.hardware()
    report["pin"] = {"revision": REVISION, "hub_now": lab.hub_revision()}
    if moved(report["pin"]["hub_now"]):
        raise Stuck(moved(report["pin"]["hub_now"]))  # before the searches, which would tune another checkpoint
    docs, tokenizer = lab.reports()
    system = pl.SYSTEM_FILE.read_text(encoding="utf-8")
    search, holdout = pl.build_lines(docs, tokenizer, system, holdout=HOLDOUT)
    report["workload"] = {"search_lines": len(search), "holdout_lines": len(holdout),
                          "system_tokens": len(tokenizer.encode(system, add_special_tokens=False).ids),
                          "excerpt_tokens": pl.EXCERPT_TOKENS, "labels": pl.LABELS, "users": USERS}
    search_file = folder / "search.jsonl"
    pl.write_lines(search_file, search)
    be, pm, stock = lab.prepare(hw)
    if time.monotonic() >= setup_end:
        raise TimeoutError  # the downloads and preparation alone took the whole setup allowance
    controls = {"order": rng.sample(["spawn", "fork"], 2),
                # Read once before both, so neither control reads the 26 GB of weights from the volume while the
                # other finds them in the page cache: both start warm, and fork against spawn is all they differ in.
                "page_cache": lab.warm_page_cache(setup_end),
                "note": "both controls start with the weights already in the page cache"}
    for method in controls["order"]:
        if setup_end - time.monotonic() < 60:
            controls[method] = {"seconds": None, "note": "not run: the setup allowance was spent"}
            continue
        # Each control from its own empty rigtune home, so neither finds the other's compiled kernels.
        home = Path(job.out) / f"home-startup-{method}"
        with _home(home):
            controls[method] = lab.startup(method, be, pm, stock, setup_end)
        controls[method]["home"] = home.name
        _freed(job, lab, f"the {method} startup control")
    report["startup"] = controls
    job.save(report)

    # 2. the two searches, random order, each from an empty home, then frozen
    report["searches"] = searches = {"order": rng.sample(["default", "fast"], 2)}
    for i, arm in enumerate(searches["order"]):
        report["stage"] = f"{arm} search"
        job.save(report)
        timeout = search_timeout(arm, searches["order"][i + 1:], _left(job))
        home = Path(job.out) / f"home-{arm}"
        argv = _search_argv(arm, search_file)
        row = {"argv": argv, "budget": BUDGETS[arm], "home": str(home), "pick": None, "timeout_s": timeout}
        searches[arm] = row
        row.update(lab.search(arm, argv, home, timeout))
        _freed(job, lab, f"the {arm} search")
        found = find_pick(home) if row.get("rc") == 0 else []
        row["profiles_saved"] = len(found)
        if len(found) == 1:
            row["profile"] = str(found[0])
        elif row.get("rc") == 0:
            row["wall_s"] = None
            row["error"] = f"the search saved {len(found)} profiles, not one"
        job.save(report)
    for arm in ("default", "fast"):
        path = searches[arm].pop("profile", None)
        if path:
            frozen = Path(job.out) / f"pick-{arm}.json"
            shutil.copyfile(path, frozen)
            searches[arm]["profile_sha256"] = _sha(frozen)
            searches[arm]["frozen"] = str(frozen.name)
    say("picks frozen")
    picks = {arm: lab.load_pick(Path(job.out) / f"pick-{arm}.json") for arm in ("default", "fast")
             if searches[arm].get("profile_sha256")}
    revisions = {p.model_revision for p in picks.values()}
    report["pin"]["same"] = bool(picks) and revisions <= {REVISION}
    for arm, p in list(picks.items()):
        why = g_to_i(p.config)
        if why:  # parts G to I stay off in the base pilot
            searches[arm]["error"] = f"the {arm} pick is refused: {why}"
            del picks[arm]
            continue
        searches[arm]["pick"] = p.config.key()
        # The overhead: the search's wall time outside the calibration rigtune timed (calibration_seconds), before its
        # budget clock starts and after it ends. Shown beside the verdict, never in it.
        calibration = getattr(p, "calibration_seconds", None) or None
        searches[arm]["calibration_s"] = calibration
        wall = searches[arm].get("wall_s")
        searches[arm]["overhead_s"] = round(wall - calibration, 1) if wall and calibration else None

    # 3. validation on the held-out lines, written only now
    holdout_file = folder / "holdout.jsonl"
    pl.write_lines(holdout_file, holdout)
    say("held-out file written")
    report["stage"] = "validation"
    v = report["validation"] = {"launches": [], "order": ["stock"] + _pairs_order(rng)}
    job.save(report)
    labels: Dict[str, List[Optional[str]]] = {}
    grades: Dict[str, str] = {}
    for label in v["order"]:
        arm = label.split("-")[0]
        cfg, model = (stock, pm) if arm == "stock" else (picks[arm].config, picks[arm].prepared or pm) \
            if arm in picks else (None, None)
        graded = arm == "stock" or label.endswith("-1")
        need = LAUNCH_S + (GSM8K_S * (2 if arm == "stock" else 1) if graded else 0)
        if cfg is None:
            v["launches"].append({"label": label, "ok": False, "error": "no pick to launch"})
            continue
        if job.left() < need:
            v["launches"].append({"label": label, "ok": False, "error": "not run: too little time left"})
            continue
        result, said, outcomes, again = lab.validate(label, be, hw, cfg, model, holdout_file, graded)
        _freed(job, lab, f"validation launch {label}")
        row = _launch_row(label, result)
        v["launches"].append(row)
        if label in ("stock", "default-1", "fast-1") and said is not None:
            labels[arm] = said
        if outcomes is not None:
            grades[arm] = outcomes
        if again is not None:
            grades["stock-again"] = again
        job.save(report)
    rows = {x["label"]: x for x in v["launches"]}
    v["pairs"] = [pair_ratio(rows.get(f"default-{i}", {}), rows.get(f"fast-{i}", {}))
                  for i in (1, 2, 3) if rows.get(f"default-{i}", {}).get("ok") and rows.get(f"fast-{i}", {}).get("ok")]
    v["agreement"] = {arm: agreement(labels["stock"], labels[arm]) for arm in ("default", "fast")
                      if "stock" in labels and arm in labels}
    v["gsm8k"] = {arm: _gsm8k(grades.get("stock"), grades.get(arm), grades.get("stock-again"))
                  for arm in ("default", "fast")}


def _gsm8k(ref: Optional[str], pick: Optional[str], again: Optional[str]) -> Dict[str, Any]:
    """The existing paired gate (bench/answers.py's rule): the 95% lower bound of pick minus stock above -3 points
    certifies it. Not certified is a loss only when the point estimate itself is past -3 points ("worse"); a bound
    that this many items cannot lift above -3 is "unsure", which is INCONCLUSIVE, not a loss."""
    from rigtune.accuracy_gate import _counts
    from rigtune.calibrate.paired import certifies, score_bounds

    if not ref or not pick:
        return {"certified": None, "verdict": None}
    lost, gained, n = _counts(ref, pick)
    certified = certifies(lost, gained, n, TOLERANCE)
    worse = n > 0 and (gained - lost) / n < -TOLERANCE
    out = {"certified": certified, "verdict": "certified" if certified else "worse" if worse else "unsure",
           "lost": lost, "gained": gained, "n": n,
           "lower_bound": round(score_bounds(lost, gained, n)[0], 4),
           "stock_correct": ref.count("1"), "pick_correct": pick.count("1")}
    if again:
        flips = _counts(ref, again)
        out["stock_noise_flips"] = flips[0] + flips[1]
    return out


def _summary(report: Dict[str, Any]) -> str:
    verdict_ = report.get("verdict", {})
    parts = []
    s = report.get("searches", {})
    if s.get("default", {}).get("wall_s") and s.get("fast", {}).get("wall_s"):
        parts.append(f"fast wall {s['fast']['wall_s'] / 60:.1f} min vs default {s['default']['wall_s'] / 60:.1f} "
                     f"({s['fast']['wall_s'] / s['default']['wall_s']:.0%}, needs <=55%)")
        only = search_only_ratio(s)
        if only is not None:
            parts.append(f"diagnostic, not the verdict: search-only ratio {only:.0%} with the overhead outside the "
                         f"budgets taken out ({s['default']['overhead_s']:.0f} s default, {s['fast']['overhead_s']:.0f} s "
                         f"fast)")
    if verdict_.get("overhead_note"):
        parts.append(verdict_["overhead_note"])
    v = report.get("validation", {})
    ratios = [p["valid_labels_ratio"] for p in v.get("pairs", []) if p.get("valid_labels_ratio") is not None]
    if ratios:
        parts.append(f"fast/default valid labels/s {'/'.join(f'{r:.3f}' for r in ratios)} "
                     f"(median {statistics.median(ratios):.3f}, needs >=0.97)")
    for arm, a in v.get("agreement", {}).items():
        if a.get("share") is not None:
            parts.append(f"{arm} label agreement with stock {a['share']:.1%} of {a['judged']}")
    for arm, g in v.get("gsm8k", {}).items():
        if g.get("certified") is not None:
            parts.append(f"{arm} GSM8K {g['pick_correct']} vs stock {g['stock_correct']} of {g['n']} "
                         f"(bound {g['lower_bound'] * 100:+.1f} pts, {g['verdict']})")
    gaps = [x["label"] for x in v.get("launches", []) if x.get("ok") and
            (x.get("prefix_reuse") is None or x.get("overlap") is None or not x.get("cold_pass"))]
    if gaps:
        parts.append(f"prefix hits, overlap or cold pass unknown on {len(gaps)} launch(es)")
    bad = [f"{x['label']} {x['error']}" for x in v.get("launches", []) if not x.get("ok")]
    if bad:
        parts.append("failed launches: " + "; ".join(bad))
    if report.get("error"):
        parts.append(f"{report.get('stage')} stopped: {report['error']}")
    reasons = verdict_.get("reasons") or []
    if reasons:
        parts.insert(0, ("Missed: " if verdict_.get("status") == "FAIL" else "Not decided: ") + "; ".join(reasons))
    return ". ".join(parts) + "."


def run(job) -> Dict[str, Any]:
    report: Dict[str, Any] = {"stage": "start", "status": "INCONCLUSIVE"}
    lab = StandIn(job) if job.dry else Real(job)
    job.reaps = []
    try:
        _left(job)
        _run(job, lab, report)
        report["verdict"] = verdict(report)
        report["status"] = report["verdict"]["status"]
    except TimeoutError:
        report["error"] = "too little time left"
    except Failed as exc:
        report.update(status="FAIL", error=str(exc))
    except Stuck as exc:
        report.update(status="INCONCLUSIVE", error=str(exc))
    except Exception as exc:  # never echo an exception's text: it can carry a command or a path
        report.update(status="INCONCLUSIVE", error=type(exc).__name__)
    report["reaps"] = list(getattr(job, "reaps", []))
    report["summary"] = _summary(report)
    job.save(report)
    return report


# ------------------------------------------------------------------------------------------------ the pin
def moved(now: Optional[str]) -> Optional[str]:
    """Why the run must not go on when the model's Hub revision is not the pinned one: `rigtune bench` resolves the
    model by name, so its picks would be another checkpoint's."""
    if now != REVISION:
        return f"the model's Hub revision is {str(now)[:12]}, not the pinned {REVISION[:12]}: update the pin first"
    return None


def precheck() -> Optional[str]:
    """Before anything paid starts, on this machine (gpu08.main): the pin still matches the Hub."""
    from huggingface_hub import HfApi

    return moved(HfApi(token=False).model_info(MODEL).sha)


# ------------------------------------------------------------------------------------------------ the fetch
def prefetch(cache_dir: str, token=None) -> Dict[str, Any]:
    """In the CPU-only function before the GPU starts (gpu08.fetch): the pinned weights (the files vLLM loads),
    the tokenizer and the reports, into the volume's Hub cache, so no GPU minute is spent downloading."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    from rigtune import pulled

    now = HfApi(token=token).model_info(MODEL).sha
    if moved(now):
        return {"status": "INCONCLUSIVE", "hub_now": now, "summary": moved(now)}  # the GPU is never started
    files = pulled._wanted_files(MODEL, REVISION, ["vllm"])
    snapshot_download(MODEL, revision=REVISION, cache_dir=cache_dir, token=token, allow_patterns=files)
    hf_hub_download(MODEL, "tokenizer.json", revision=REVISION, cache_dir=cache_dir, token=token)
    hf_hub_download(pl.DATASET[0], pl.DATASET[1], repo_type="dataset", revision=pl.DATASET_REVISION,
                    cache_dir=cache_dir, token=token)
    return {"status": "READY", "hub_now": now, "files": len(files),
            "summary": f"fetched {MODEL} at {REVISION[:12]} and the reports at {pl.DATASET_REVISION[:12]}"}


# ------------------------------------------------------------------------------------------------ the real lab
class Real:
    """What runs on the card: rigtune's own CLI and trial runner, vLLM 0.33.0 and the pinned checkpoint."""

    def __init__(self, job):
        self.job = job
        self.token = job.env.get("HF_TOKEN") or None
        for key in ("HF_TOKEN", "HF_ACCOUNT"):  # downloads only: rigtune and the engines never see it
            os.environ.pop(key, None)

    def seed(self) -> int:
        return int.from_bytes(os.urandom(4), "big")

    def hardware(self):
        from rigtune import hardware

        hw = hardware.probe()
        if not (len(hw.gpus) == 1 and GPU in hw.gpu.name and hw.backend_version("vllm") == "0.33.0"):
            raise Failed("expected one RTX PRO 6000 Blackwell Server Edition and vLLM 0.33.0")
        return hw

    def hub_revision(self) -> Optional[str]:
        from huggingface_hub import HfApi, snapshot_download

        from rigtune import pulled

        now = HfApi(token=self.token).model_info(MODEL).sha
        # The weights, outside every clock: the files vLLM loads, not every file in the repository.
        snapshot_download(MODEL, revision=REVISION, token=self.token,
                          allow_patterns=pulled._wanted_files(MODEL, REVISION, ["vllm"]))
        return now

    def reports(self):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION, token=self.token))
        return pl.load_documents(os.environ.get("HF_HUB_CACHE", ""), token=self.token), tok

    def prepare(self, hw):
        from rigtune import pulled, seed
        from rigtune.backends import get_backend
        from rigtune.models import ModelSpec

        be = get_backend("vllm")
        pm = pulled._prepare(be, ModelSpec(hf_id=MODEL, revision=REVISION), hw, "ckpt-fp8")
        cfg, _ = seed.seed_config(seed.parse_command(SEED), hw, pm, be.precisions(hw))
        return be, pm, cfg

    def warm_page_cache(self, until: float) -> Dict[str, Any]:
        """Read every file of the pinned snapshot once, so the startup controls both find it in the page cache."""
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
        started, total = time.monotonic(), 0
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            with open(path, "rb") as f:
                while chunk := f.read(64 << 20):
                    total += len(chunk)
                    if time.monotonic() >= until:
                        return {"bytes": total, "seconds": time.monotonic() - started, "complete": False}
        return {"bytes": total, "seconds": time.monotonic() - started, "complete": True}

    def startup(self, method, be, pm, cfg, until: float) -> Dict[str, Any]:
        from rigtune.backends import Process, free_port
        from rigtune.backends.fork_policy import apply_fork

        port = free_port()
        spec = be.launch_spec(cfg, pm, port)
        if method == "fork":
            apply_fork(spec, cfg, pm, be)
            if spec.runtime_env.get("VLLM_WORKER_MULTIPROC_METHOD") != "fork":
                return {"seconds": None, "note": "unknown: rigtune's fork policy does not call fork safe here"}
        log = self.job.out / "engine-logs" / f"startup-{method}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        proc = Process(spec, port, f"http://127.0.0.1:{port}/health", log_path=log)
        started = time.monotonic()
        try:
            proc.start()
            ok = proc.wait_ready(timeout=max(1.0, until - time.monotonic()))
            seconds = time.monotonic() - started if ok else None
        finally:
            proc.stop()
        overridden = "Overriding VLLM_WORKER_MULTIPROC_METHOD" in log.read_text(encoding="utf-8", errors="replace")
        note = "vLLM switched fork back to spawn: not a fork observation" if method == "fork" and overridden else ""
        return {"seconds": None if overridden and method == "fork" else seconds, "note": note or None}

    def reap(self) -> Dict[str, Any]:
        """Kill every engine or rigtune process this single-use container still runs (never this worker or its
        parents), then wait for the card's memory to drop. Safe here: nothing else runs in the container."""
        import psutil

        mine = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
        killed = 0
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            if proc.info["pid"] in mine:
                continue
            words = " ".join([proc.info.get("name") or "", *(proc.info.get("cmdline") or [])]).lower()
            if "vllm" in words or "rigtune" in words:
                try:
                    proc.kill()
                    killed += 1
                except psutil.Error:
                    pass
        until = time.monotonic() + min(FREE_WAIT_S, max(0.0, self.job.left()))
        used = None
        while True:
            used = _gpu_used_mib()
            if used is not None and used < FREE_MIB or time.monotonic() >= until:
                break
            time.sleep(2)
        return {"killed": killed, "used_mib": used, "free": used is not None and used < FREE_MIB}

    def search(self, arm, argv, home, timeout) -> Dict[str, Any]:
        home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, RIGTUNE_HOME=str(home))
        env.pop("RIGTUNE_STARTUP_TRIAL", None)  # part B's experiments stay off: both arms start the same way
        started = time.monotonic()
        with (self.job.out / f"search-{arm}.log").open("w", encoding="utf-8") as log:
            try:
                rc = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = None
        wall = time.monotonic() - started
        return {"rc": rc, "wall_s": wall if rc == 0 else None, "timed_out": rc is None}

    def load_pick(self, path):
        from rigtune.models import Profile

        return Profile.model_validate_json(path.read_text(encoding="utf-8"))

    def validate(self, label, be, hw, cfg, model, holdout_file, graded):
        from rigtune.calibrate.search import SubprocessTrialRunner

        workload = validation_workload(holdout_file)
        gate = _Gate(self, holdout_file, graded, twice=label == "stock")
        os.environ["RIGTUNE_TRIAL_TIMING"] = "1"  # overlap and valid-load evidence on every launch alike
        runner = SubprocessTrialRunner(backends={"vllm": be}, models={"vllm": model}, hw=hw, workload=workload,
                                       log_dir=self.job.out / "engine-logs", gate=gate, remeasure=False)
        result = runner.run(cfg, f"validate {label}")
        return result, gate.labels, gate.outcomes, gate.again


def _gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


class _Gate:
    """Runs on each validation launch's warm engine, after its measurement: every held-out line once for its label,
    and GSM8K for stock and each pick's first launch."""

    def __init__(self, real, holdout_file: Path, graded: bool, twice: bool):
        self.real, self.file, self.graded, self.twice = real, holdout_file, graded, twice
        self.labels: Optional[List[Optional[str]]] = None
        self.outcomes: Optional[str] = None
        self.again: Optional[str] = None

    def record(self, base_url: str, model: Optional[str], cfg) -> None:
        lines = [json.loads(x) for x in self.file.read_text(encoding="utf-8").splitlines()]
        self.labels = asyncio.run(_answer_labels(base_url, model, lines))
        if self.graded:
            from rigtune.bench.answers import RowGrader
            from rigtune.evalset import load_eval_set

            asked = load_eval_set("gsm8k", 300)
            grader = RowGrader(items=asked.items, set_name=asked.name, sha256=asked.sha256)
            if self.twice:
                grader.twice.add("row")
            grader.record(base_url, model, cfg, key="row")
            self.outcomes, self.again = grader.grades.get("row"), grader.again.get("row")


async def _answer_labels(base_url: str, model: Optional[str], lines: List[dict]) -> List[Optional[str]]:
    """Each line's answer, judged as rigtune judges labels: the label it matched, or None."""
    import httpx

    from rigtune.calibrate.measure import label_matches

    sem = asyncio.Semaphore(USERS)

    async def one(client, line):
        async with sem:
            try:
                r = await client.post("/v1/chat/completions", json={
                    "model": model or MODEL, "messages": line["messages"], "max_tokens": line["max_tokens"],
                    "temperature": 0})
                text = r.json()["choices"][0]["message"]["content"] or ""
            except Exception:
                return None
        return next((label for label in line["labels"] if label_matches(text, [label])), None)

    async with httpx.AsyncClient(base_url=base_url, timeout=120, trust_env=False) as client:
        return list(await asyncio.gather(*(one(client, line) for line in lines)))


# ------------------------------------------------------------------------------------------------ stand-ins
class StandIn:
    """Offline: synthetic reports, a character tokenizer and stand-in engines and searches. Everything else is the
    flow above and rigtune's own parsing of the files it writes. `job.fault` rehearses one failure."""

    def __init__(self, job):
        self.job = job
        self.held = False  # like the real card: an engine a step started is still there until reap()
        self.page_warm = False  # like the host: weights read once stay in the page cache

    overhead = 150  # seconds each stand-in search spends outside its budget, as `rigtune bench` does

    def _start(self) -> None:
        if self.held:
            raise RuntimeError("the GPU is still held by an earlier engine")
        self.held = True

    def reap(self) -> Dict[str, Any]:
        killed, self.held = int(self.held), False
        return {"killed": killed, "used_mib": 300, "free": True}

    def seed(self) -> int:
        return 8

    def hardware(self):
        return "stand-in card"

    def hub_revision(self):
        return REVISION

    def reports(self):
        class Tok:
            class Enc:
                def __init__(self, text):  # 6 characters a token: long enough to overflow, as the reports do
                    self.ids = range(len(text) // 6)
                    self.offsets = [(6 * i, 6 * i + 6) for i in range(len(text) // 6)]

            def encode(self, text, add_special_tokens=False):
                return Tok.Enc(text)

        docs = [f"Stand-in report {i}. " + "Words about a program and its findings. " * 400 for i in range(700)]
        return docs, Tok()

    def prepare(self, hw):
        from rigtune.models import Config

        return "vllm", None, Config(backend="vllm", quant="ckpt-fp8", ctx=16384, text_only=True)

    def warm_page_cache(self, until):
        self.page_warm = True
        return {"bytes": 26 << 30, "seconds": 70.0, "complete": True}

    def startup(self, method, be, pm, cfg, until):
        self._start()
        page = "warm" if self.page_warm else "cold"
        self.page_warm = True  # whichever control goes first leaves the weights cached for the other
        # Like vLLM's compile caches under rigtune's home: the first start in a home compiles, a later one is warm.
        marker = Path(os.environ["RIGTUNE_HOME"]) / "kernels" / "compiled"
        cold = not marker.exists()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        out = {"seconds": ({"spawn": 95.0, "fork": 66.0}[method] if cold else 30.0) + (60.0 if page == "cold" else 0),
               "cold": cold, "page_cache": page, "note": None}
        return out

    def search(self, arm, argv, home, timeout):
        from rigtune.calibrate.workload import get_workload, workload_from_file
        from rigtune.models import Config

        self._start()
        home.mkdir(parents=True, exist_ok=True)
        cap = int(argv[argv.index("--max-prompt-tokens") + 1]) if "--max-prompt-tokens" in argv else None
        workload = workload_from_file(Path(argv[argv.index("--workload-file") + 1]),
                                      template=get_workload("classify-shared"), max_prompt_tokens=cap)
        # As rigtune plans: a workload needing more context than the seed's makes it try a larger one.
        ctx = SEED_CTX if workload.min_ctx <= SEED_CTX else 2 * SEED_CTX
        batch = 128 if arm == "default" else 96
        cfg = Config(backend="vllm", quant="ckpt-fp8", ctx=ctx, text_only=True, batch=batch)
        # Like `rigtune bench`: its budget plus what it spends outside it, more when the overrun fault is on.
        wall = CAPS[arm] + (OVERHEAD_S + 120 if self.job.fault == "overrun" and arm == "fast" else self.overhead)
        if wall > timeout:  # stopped at its hard stop, as subprocess.run(timeout=) stops the real one: no pick saved
            return {"rc": None, "wall_s": None, "timed_out": True}
        # Where `rigtune bench --save` puts it: the nested path cache.profile_path gives under that search's home.
        from unittest.mock import patch

        from rigtune import cache
        from rigtune.models import ModelSpec

        with patch.dict(os.environ, RIGTUNE_HOME=str(home)):
            path = cache.profile_path("standin-hw", ModelSpec(hf_id=MODEL), "custom", workload="classify-shared",
                                      options={"text_only": "on", **({"fast": "on"} if arm == "fast" else {})})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model_revision": REVISION, "config": cfg.model_dump(mode="json"),
                                    "calibration_seconds": float(CAPS[arm])}), encoding="utf-8")
        return {"rc": 0, "wall_s": float(wall), "timed_out": False}

    def load_pick(self, path):
        from types import SimpleNamespace

        from rigtune.models import Config

        data = json.loads(path.read_text(encoding="utf-8"))
        return SimpleNamespace(model_revision=data["model_revision"], prepared=None,
                               config=Config.model_validate(data["config"]),
                               calibration_seconds=data.get("calibration_seconds", 0.0))

    def validate(self, label, be, hw, cfg, model, holdout_file, graded):
        from types import SimpleNamespace

        from rigtune.models import TrialMetrics

        self._start()
        workload = validation_workload(holdout_file)
        if workload.min_ctx > cfg.ctx:
            raise RuntimeError("the held-out prompts do not fit the pick's context")
        sent = level_requests(workload)  # what rigtune would send, not a number of our own
        lines = holdout_file.read_text(encoding="utf-8").splitlines()
        fault = self.job.fault
        if fault == "timeout" and label == "fast-2":
            return SimpleNamespace(ok=False, error="the trial's deadline expired: timed out mid-level",
                                   metrics=TrialMetrics(concurrency=USERS), timing=None), None, None, None
        if fault == "start" and label == "default-2":
            return SimpleNamespace(ok=False, error="engine did not start", metrics=TrialMetrics(concurrency=USERS),
                                   timing=None), None, None, None
        speed = {"stock": 5.0, "default": 9.0, "fast": 8.9}[label.split("-")[0]]
        telemetry = fault != "telemetry"
        metrics = TrialMetrics(concurrency=USERS, requests=sent, failed=0, duration_s=sent / speed,
                               ttft_p95_ms=4100.0, valid_labels=sent - 6, valid_labels_s=(sent - 6) / (sent / speed),
                               prefix_reuse=.8 if telemetry else None, reuse_source="metrics" if telemetry else "none",
                               cold_pass={"requests": 64, "seconds": 30.0} if telemetry else {})
        timing = SimpleNamespace(levels={"64": {"overlap": 64}} if telemetry else None)
        said = [pl.LABELS[i % 8] for i in range(len(lines))]
        outcomes = ("1" * 270 + "0" * 30) if graded else None
        again = ("1" * 269 + "0" * 31) if graded and label == "stock" else None
        return SimpleNamespace(ok=True, error=None, metrics=metrics, timing=timing), said, outcomes, again


if __name__ == "__main__":
    from benchmarks import gpu08

    raise SystemExit(gpu08.main("pilot", run))
