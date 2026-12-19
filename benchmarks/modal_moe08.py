"""The 0.8 pilot's MoE block (PLAN-0.8.md, "Paid pilot proposal", item 3), a separate 47-minute run. Not yet run on a
GPU.

All 22 starts of Gemma 4 26B FP8 on the RTX PRO 6000 Server Edition in December ran vLLM's default fused-MoE kernel
config: vLLM 0.33 ships a table for this shape on the Workstation Edition only. This block measures, on one locked
configuration (the pilot's `SEED`, text-only, at 64 users on the held-out classifier lines), whether a table helps:

1. the control: the locked config as vLLM runs it, which must log the fallback (else there is nothing to compare);
2. the sibling card's shipped table, staged for this card (part G1, rigtune.pipeline.moe_table_variant);
3. a table tuned here for the missing shapes, within 10 minutes (part G2, moe_tuned_variant);
4. the faster of the two that vLLM is shown to have loaded (calibrate/search.moe_table_unloaded) and that beat the
   control by more than the 2% tie band, then a fresh control and finalist pair in a random order.

PASS: the finalist beat the control beyond the tie band in both its own trial and the fresh pair. FAIL: the tables
were measured and none helped, or the fresh pair did not hold. INCONCLUSIVE: the card, the engine, the fallback, the
load evidence or the time did not allow the comparison, each skip with its reason. Nothing here feeds the --fast
timing claim of the base pilot.

    python -m benchmarks.modal_moe08 --dry-run [--fault table|timeout|start]
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from benchmarks import modal_pilot08 as mp
from benchmarks import pilot08_labels as pl

TIE = 0.02  # rigtune's tie band (recipes.TIE, as calibration counts one)
TUNE_MINUTES = 10
# One trial: a cold start from the volume's weights (the block starts from an empty rigtune home, so every trial
# compiles), warm-up, 300 requests at 64 users, stop and reap. The block's 47 minutes: setup within SETUP_S, five
# trials (control, sibling, tuned, and a fresh control and finalist pair) and 10 minutes of tuning, so tuning still
# gets its whole 10 minutes after the control and the sibling, and the watchdog's grace.
TRIAL_S = 400
SETUP_S = 150


def room_for(job) -> Callable[[int], float]:
    """Seconds left for tuning before `n` trials still to come and the fresh pair."""
    return lambda n=1: job.left() - TRIAL_S * (n + 2)


prefetch = mp.prefetch  # the same pinned files as the base pilot (gpu08.fetch)
precheck = mp.precheck


def _row(label: str, cfg, result) -> Dict[str, Any]:
    m = result.metrics
    level = m.by_concurrency.get(str(mp.USERS), m) if m.by_concurrency else m
    done = level.requests - level.failed
    startup = result.startup
    return {"label": label, "config": cfg.key(), "ok": bool(result.ok and done > 0), "error": result.error,
            "requests": level.requests,
            "req_s": done / level.duration_s if result.ok and level.duration_s > 0 else None,
            "valid_labels_s": level.valid_labels_s, "ttft_p95_ms": level.ttft_p95_ms,
            "moe_default": list(startup.moe_default or []) if startup else None,
            "moe_loaded": list(startup.moe_loaded or []) if startup else None,
            "loaded": bool(cfg.kernels and result.ok)}


def _beats(row: Dict[str, Any], control: Dict[str, Any]) -> bool:
    """On valid labels/s, the base pilot's useful throughput: a table that answers faster but worse cannot win."""
    a, b = control.get("valid_labels_s"), row.get("valid_labels_s")
    return bool(row.get("ok") and control.get("ok") and a and b is not None and b > a * (1 + TIE))


def _run(job, lab, report: Dict[str, Any]) -> None:
    from rigtune.calibrate.search import moe_table_unloaded

    rng = random.Random(lab.seed())
    report["stage"] = "setup"
    job.save(report)
    setup_end = time.monotonic() + SETUP_S  # the block's arithmetic counts on it: tuning's 10 minutes come after it
    hw = lab.hardware()
    now = lab.hub_revision()  # in the container too: a moved revision stops the block before any trial
    if mp.moved(now):
        raise mp.Stuck(mp.moved(now))
    be, pm, locked = lab.prepare(hw)
    report["locked"] = locked.key()
    holdout = lab.lines(Path(job.out) / "prompts")
    if time.monotonic() > setup_end:
        report["reason"] = f"setup took longer than its {SETUP_S} s, which the trials and tuning are counted after"
        raise TimeoutError
    trials: List[Dict[str, Any]] = report.setdefault("trials", [])
    skipped: List[str] = report.setdefault("skipped", [])

    def trial(label, cfg):
        mp._left(job, TRIAL_S)
        report["stage"] = f"trial {label}"
        job.save(report)
        result = moe_table_unloaded(cfg, lab.trial(label, be, hw, cfg, pm, holdout))
        mp._freed(job, lab, f"trial {label}")
        row = _row(label, cfg, result)
        trials.append(row)
        job.save(report)
        return result, row

    leader, control = trial("control", locked)
    if not control["ok"]:
        report["reason"] = "the control did not run"
        return
    if not control["moe_default"]:
        report["reason"] = "no fallback: vLLM loaded a tuned MoE table for this card, so there is nothing to compare"
        return
    candidates = {}
    cfg, note = lab.sibling(leader, be, pm)
    if cfg is not None:
        candidates["sibling"] = trial("sibling", cfg)[1]
    else:
        skipped.append(f"sibling table: {note}")
    cfg, note = lab.tuned(leader, be, pm, room_for(job))
    if cfg is not None:
        candidates["tuned"] = trial("tuned", cfg)[1]
    else:
        skipped.append(f"tuned table: {note}")
    if not candidates:
        report["reason"] = "neither table could be tried"
        return
    winners = {k: r for k, r in candidates.items() if _beats(r, control)}
    report["finalist"] = max(winners, key=lambda k: winners[k]["valid_labels_s"]) if winners else None
    if report["finalist"] is None:
        report["measured_no"] = True
        return
    finalist_cfg = next(c for c in lab.configs if c.key() == winners[report["finalist"]]["config"])
    pair = [("fresh-control", locked), (f"fresh-{report['finalist']}", finalist_cfg)]
    rng.shuffle(pair)
    fresh = {label: trial(label, cfg)[1] for label, cfg in pair}
    report["confirmed"] = _beats(fresh[f"fresh-{report['finalist']}"], fresh["fresh-control"])


def _status(report: Dict[str, Any]) -> str:
    if report.get("confirmed"):
        return "PASS"
    if report.get("measured_no") or report.get("confirmed") is False:
        return "FAIL"
    return "INCONCLUSIVE"


def _summary(report: Dict[str, Any]) -> str:
    rows = {t["label"]: t for t in report.get("trials", [])}
    parts = []
    c = rows.get("control", {})
    if c.get("valid_labels_s"):
        parts.append(f"control (vLLM's default MoE config) {c['valid_labels_s']:.2f} valid labels/s")
    for label in ("sibling", "tuned"):
        r = rows.get(label)
        if r:
            parts.append(f"{label} table {r['valid_labels_s']:.2f} valid labels/s "
                         f"({r['valid_labels_s'] / c['valid_labels_s']:.3f}x)" if r.get("ok") and c.get("valid_labels_s")
                         else f"{label} table not credited: {r.get('error')}")
    if report.get("finalist"):
        parts.append(f"fresh pair {'held' if report.get('confirmed') else 'did not hold'} for the {report['finalist']}"
                     " table")
    elif report.get("measured_no"):
        parts.append("no MoE table beat the fallback by more than 2%")
    parts += report.get("skipped", [])
    if report.get("reason"):
        parts.append(report["reason"])
    if report.get("error"):
        parts.append(f"{report.get('stage')} stopped: {report['error']}")
    return ". ".join(parts) + "."


def run(job) -> Dict[str, Any]:
    report: Dict[str, Any] = {"stage": "start", "status": "INCONCLUSIVE", "finalist": None, "confirmed": None,
                              "trials": [], "skipped": []}
    lab = StandIn(job) if job.dry else Real(job)
    job.reaps = []
    try:
        mp._left(job)
        _run(job, lab, report)
        report["status"] = _status(report)
    except TimeoutError:
        report["error"] = "too little time left"
    except mp.Failed as exc:
        report.update(status="FAIL", error=str(exc))
    except mp.Stuck as exc:
        report.update(status="INCONCLUSIVE", error=str(exc))
    except Exception as exc:  # never echo an exception's text
        report.update(status="INCONCLUSIVE", error=type(exc).__name__)
    report["reaps"] = list(job.reaps)
    report["summary"] = _summary(report)
    job.save(report)
    return report


class Real(mp.Real):
    """The card: the pilot's setup, rigtune's trial runner and its own G1 and G2 code."""

    def lines(self, folder: Path) -> Path:
        docs, tokenizer = self.reports()
        _, holdout = pl.build_lines(docs, tokenizer, pl.SYSTEM_FILE.read_text(encoding="utf-8"), holdout=mp.HOLDOUT)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "holdout.jsonl"
        pl.write_lines(path, holdout)
        return path

    def prepare(self, hw):
        be, pm, cfg = super().prepare(hw)
        self.configs = [cfg]
        return be, pm, cfg

    def trial(self, label, be, hw, cfg, pm, holdout):
        from rigtune.calibrate.search import SubprocessTrialRunner

        runner = SubprocessTrialRunner(backends={"vllm": be}, models={"vllm": pm}, hw=hw,
                                       workload=mp.validation_workload(holdout), log_dir=self.job.out / "engine-logs",
                                       remeasure=False)
        return runner.run(cfg, f"moe {label}")

    def sibling(self, leader, be, pm):
        from rigtune import pipeline

        cfg, note = pipeline.moe_table_variant(leader, be, pm)
        if cfg is not None:
            self.configs.append(cfg)
        return cfg, note

    def tuned(self, leader, be, pm, room):
        from rigtune import pipeline

        cfg, note = pipeline.moe_tuned_variant(leader, be, pm, TUNE_MINUTES, room=room, engine_version="0.33.0",
                                               trials_after=1)
        if cfg is not None:
            self.configs.append(cfg)
        return cfg, note


class StandIn:
    """Offline: stand-in trials with the engine's MoE log lines, tables saved in rigtune's real store, and rigtune's
    real load-evidence check. `job.fault`: table (the sibling's table not loaded), timeout (no time to tune), start
    (the control does not start)."""

    fallback = True
    gains = {"sibling": 1.06, "tuned": 1.09}
    fresh_gain = 1.08
    invalid: Dict[str, int] = {}  # a table's invalid answers, which valid labels/s must not reward
    NAME = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"

    def __init__(self, job):
        self.job = job
        self.configs: List[Any] = []
        self.held = False  # like the real card: a trial's engine is still there until reap()

    def reap(self) -> Dict[str, Any]:
        killed, self.held = int(self.held), False
        return {"killed": killed, "used_mib": 300, "free": True}

    def seed(self) -> int:
        return 8

    def hardware(self):
        return "stand-in card"

    def hub_revision(self):
        return mp.REVISION

    def prepare(self, hw):
        from rigtune.models import Config

        cfg = Config(backend="vllm", quant="ckpt-fp8", ctx=16384, text_only=True)
        self.configs = [cfg]
        return "vllm", None, cfg

    def lines(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        return folder / "holdout.jsonl"

    def _table(self, block_m: int) -> str:
        from rigtune import moe_tables

        row = {"BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
               "num_stages": 3}
        return moe_tables.save({self.NAME: {"1": row, "64": row}}, {self.NAME: "tuned"})

    def _variant(self, leader, block_m):
        from rigtune import kernels

        dig = self._table(block_m)
        cfg = leader.config.model_copy(update={"kernels": kernels.format_settings({"moecfg": dig})})
        self.configs.append(cfg)
        return cfg

    def sibling(self, leader, be, pm):
        return self._variant(leader, 16), "sibling table staged"

    def tuned(self, leader, be, pm, room):
        if self.job.fault == "timeout":
            return None, "not tuned: the tuning allowance was spent before any row finished"
        assert room(1) > 0
        return self._variant(leader, 32), "tuned here"

    def trial(self, label, be, hw, cfg, pm, holdout):
        from rigtune import kernels, moe_tables
        from rigtune.models import StartupCost, TrialMetrics, TrialResult

        if self.held:
            raise RuntimeError("the GPU is still held by an earlier engine")
        self.held = True
        if self.job.fault == "start" and label == "control":
            return TrialResult(config=cfg, stage=label, error="engine did not start", metrics=TrialMetrics())
        dig = kernels.parse(cfg.kernels).get("moecfg") if cfg.kernels else None
        loaded = None
        if dig and not (self.job.fault == "table" and label == "sibling"):
            loaded = [(moe_tables.store_dir() / "staged" / dig / self.NAME).as_posix()]
        kind = label.removeprefix("fresh-")
        gain = 1.0 if kind == "control" else (self.fresh_gain if label.startswith("fresh-") else self.gains[kind])
        speed = 8.0 * gain
        sent = mp.level_requests(mp.validation_workload(holdout)) if holdout.exists() else 300
        valid = sent - 6 - self.invalid.get(kind, 0)
        metrics = TrialMetrics(concurrency=mp.USERS, requests=sent, output_tokens=sent, duration_s=sent / speed,
                               valid_labels=valid, valid_labels_s=valid / (sent / speed), ttft_p95_ms=4000.0)
        startup = StartupCost(moe_default=[f"/vllm/configs/{self.NAME}"] if self.fallback and not dig else None,
                              moe_loaded=loaded)
        return TrialResult(config=cfg, stage=label, metrics=metrics, startup=startup, launched=True)


if __name__ == "__main__":
    from benchmarks import gpu08

    raise SystemExit(gpu08.main("moe", run))
