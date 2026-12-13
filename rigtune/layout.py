"""Multi-GPU layouts: independent replicas behind a load balancer, or one tensor-parallel engine.

With more than one GPU there are three ways to spend them, and which wins depends on the model:

  * replicas - one full engine per GPU (or, on 4+ GPUs, per group of tensor-parallel GPUs: TP x DP) behind a balancer that sends a request where its prompt prefix is
               already cached unless that replica is busier (rigtune.serve.affinity). No inter-GPU traffic
               at all, so for a model that fits on one card this is usually the throughput winner; it does
               nothing for a single request's latency.
  * tp       - one engine sharded across the GPUs (tensor parallel). Every layer all-reduces
               between cards, which costs bandwidth, but it frees memory per card for more KV
               cache and cuts per-token latency on models that are bandwidth bound per GPU.
  * disaggregated prefill/decode - see rigtune.disagg (`--phases`).

`--layout auto` measures replicas and tensor parallelism against the single-GPU winner and keeps
the best under the objective; on 4 or more GPUs it also measures replicas of tensor-parallel engines
(2 x tp=2 on 4 GPUs; 4 x tp=2 and 2 x tp=4 on 8).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from fastapi import FastAPI

from rigtune.backends.base import BaseBackend, Process
from rigtune.calibrate.measure import run_trial
from rigtune.calibrate.objectives import (METRICS, Constraints, Ranked, capacity_level, pick, rank_by_level,
                                          ranked_level, resolve_goal, strict_refusal)
from rigtune.calibrate.workload import Workload, with_minimum_requests
from rigtune.disagg import ProcessServer, _free_ports, nvidia_gpus
from rigtune.models import Config, HardwareDescriptor, PreparedModel, Profile, TrialMetrics, TrialResult
from rigtune.serve.affinity import POLL_S
from rigtune.serve.hybrid import SpilloverTarget
from rigtune.serve.proxy import create_app

logger = logging.getLogger(__name__)

LAYOUTS = ("single", "replicas", "tp", "auto")


def _strip(cfg: Config) -> Config:
    # No KV-cache tier either: its host RAM was budgeted for one engine on one GPU (pipeline.tier_variants_fn)
    return cfg.model_copy(update={"power_limit_w": None, "sm_clock_mhz": None, "tp": 1, "kv_tier": None})


def _replica_cfg(cfg: Config) -> Config:
    """What each replica runs: the configuration stripped of what one GPU's budget set, at its own tp (1 for one
    engine per GPU; more for replicas of tensor-parallel engines, with their memory fraction capped)."""
    tp = max(1, cfg.tp or 1)
    out = _strip(cfg).model_copy(update={"tp": tp})
    if tp > 1 and out.gpu_memory_utilization is not None:
        out = out.model_copy(update={"gpu_memory_utilization": min(out.gpu_memory_utilization,
                                                                   TP_MAX_GPU_MEMORY_UTILIZATION)})
    return out


def gpu_groups(gpus: Sequence[int], tp: int) -> List[List[int]]:
    """`gpus` cut into consecutive groups of `tp`, one per replica; GPUs left over are not used."""
    tp = max(1, tp)
    if len(gpus) < tp:
        raise ValueError(f"a tp={tp} replica needs {tp} GPUs; {len(gpus)} given")
    return [list(gpus[i * tp:(i + 1) * tp]) for i in range(len(gpus) // tp)]


# --------------------------------------------------------------------------- load balancer


def create_lb_app(upstreams: List[str], profile: Optional[Profile] = None,
                  status_fn: Optional[Callable[[], Dict[str, Any]]] = None,
                  request_timeout: Optional[float] = None, spillover: Optional[SpilloverTarget] = None,
                  max_local_in_flight: Optional[int] = None, gpu_hourly_usd: Optional[float] = None,
                  poll_s: Optional[float] = POLL_S) -> FastAPI:
    """OpenAI-compatible front end over N identical engines: the single-engine proxy with `replicas`, which sends
    each request to the replica where it costs least (rigtune.serve.affinity.Balancer). With `spillover`, the
    requests past `max_local_in_flight` over all the replicas go to it, as for one engine."""
    if not upstreams:
        raise ValueError("load balancer needs at least one upstream")
    return create_app(upstreams[0], profile=profile, status_fn=status_fn, request_timeout=request_timeout,
                      replicas=upstreams, spillover=spillover, max_local_in_flight=max_local_in_flight,
                      gpu_hourly_usd=gpu_hourly_usd, poll_s=poll_s)


# --------------------------------------------------------------------------- replicas


@dataclasses.dataclass
class ReplicaSet:
    processes: List[Process]

    @property
    def urls(self) -> List[str]:
        return [f"http://127.0.0.1:{p.port}" for p in self.processes]

    def alive(self) -> bool:
        return all(p.alive() for p in self.processes)

    def stop(self) -> None:
        for p in self.processes:
            try:
                p.stop()
            except Exception as exc:  # pragma: no cover
                logger.error("stop failed: %s", exc)


def launch_replicas(backend: BaseBackend, cfg: Config, model: PreparedModel, gpus: List[int],
                    log_dir: Optional[Path] = None, startup_timeout: float = 900.0):
    """One engine per GPU, or per group of cfg.tp GPUs. Returns (replica set, error message or None)."""
    cfg = _replica_cfg(cfg)
    groups = gpu_groups(gpus, cfg.tp)
    ports = _free_ports(len(groups))
    stamp = int(time.time())
    procs = []
    for group, port in zip(groups, ports):
        spec = backend.replica_launch_spec(cfg, model, port, group)
        log = log_dir / f"{stamp}_replica{'-'.join(map(str, group))}.log" if log_dir else None
        procs.append(Process(spec, port, f"http://127.0.0.1:{port}{backend.health_path}", log_path=log).start())
    rs = ReplicaSet(procs)
    if not all(p.wait_ready(timeout=startup_timeout) for p in procs):
        err = "replicas failed to start: " + ", ".join(f"GPU {','.join(map(str, g))} rc={p.returncode()}"
                                                       for g, p in zip(groups, procs))
        tail = next((p.tail_log(10) for p in procs if p.tail_log(10)), "")
        rs.stop()
        return rs, f"{err}\n{tail}"
    return rs, None


class LayoutTrialRunner:
    """Measure N replicas end to end through the load balancer."""

    def __init__(self, backend: BaseBackend, model: PreparedModel, hw: HardwareDescriptor, workload: Workload,
                 log_dir: Optional[Path] = None, startup_timeout: float = 900.0,
                 request_timeout: float = 180.0, answers: bool = False, gate: Optional[Any] = None,
                 on_level: Optional[Callable[[int, list], None]] = None):
        self.backend = backend
        self.model = model
        self.hw = hw
        self.workload = workload
        self.log_dir = log_dir
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.answers = answers  # record each level's AnswerStats (compare --verdict)
        self.gate = gate  # grades the replicas' answers through the balancer (compare --check-answers)
        self.on_level = on_level  # given each level's requests as measured (compare --verdict)

    def run_replicas(self, cfg: Config, gpus: List[int], stage: str) -> TrialResult:
        """Replicas of `cfg` on `gpus`: one per GPU, or one per group of cfg.tp GPUs (TP x DP)."""
        cfg = _replica_cfg(cfg)
        groups = gpu_groups(gpus, cfg.tp)
        used = [g for group in groups for g in group]
        rs, err = launch_replicas(self.backend, cfg, self.model, used, self.log_dir, self.startup_timeout)
        if err:
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), launched=False, error=err,
                               replicas=len(groups))
        lb = None
        try:
            lb = ProcessServer("lb", rs.urls, request_timeout=self.request_timeout,
                               log_path=(self.log_dir / f"{int(time.time())}_router.log") if self.log_dir else None
                               ).start()
            hooks = self.backend.workload_hooks(self.hw, self.model)
            if hooks.gpu_ids:
                hooks = dataclasses.replace(hooks, gpu_ids=used)
            # Two load-generator processes per replica: one Python client cannot drive several engines.
            more: Dict[str, Any] = {"answers": True} if self.answers else {}  # unchanged unless asked
            if self.on_level is not None:
                more["on_level"] = self.on_level
            m = run_trial(lb.url, hooks, self.workload, pid=None, request_timeout=self.request_timeout,
                          clients=2 * len(groups), **more)
            if self.gate is not None and m.ok:  # the replicas are up and warm: grade them here
                self.gate.record(lb.url, hooks.model_name, cfg)
            return TrialResult(config=cfg, stage=stage, metrics=m, replicas=len(groups),
                               error=None if m.ok else m.failure_summary())
        except Exception as exc:
            logger.exception("replica trial crashed")
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), error=str(exc),
                               replicas=len(groups))
        finally:
            if lb is not None:
                lb.stop()
            rs.stop()


class ReplicaSupervisor:
    """Serve N replicas, each kept alive by its own Supervisor pinned to one GPU, or to a group of cfg.tp GPUs."""

    def __init__(self, backend: BaseBackend, cfg: Config, model: PreparedModel, gpus: List[int],
                 log_dir: Optional[Path] = None, startup_timeout: float = 900.0, health_interval: float = 5.0):
        from rigtune.serve.supervisor import Supervisor

        cfg = _replica_cfg(cfg)
        self.groups = gpu_groups(gpus, cfg.tp)
        self.gpus = [g for group in self.groups for g in group]
        self.supervisors = [
            Supervisor(backend, cfg, model,
                       log_path=(log_dir / f"serve-replica{'-'.join(map(str, group))}.log") if log_dir else None,
                       startup_timeout=startup_timeout, health_interval=health_interval,
                       gpu_index=group[0] if len(group) == 1 else group)
            for group in self.groups
        ]

    @property
    def urls(self) -> List[str]:
        return [s.base_url for s in self.supervisors]

    def start(self) -> None:
        started = []
        try:
            for s in self.supervisors:
                s.start()
                started.append(s)
        except Exception:
            for s in started:
                s.stop()
            raise

    def healthy(self) -> bool:
        return all(s.healthy() for s in self.supervisors)

    def stop(self) -> None:
        for s in self.supervisors:
            s.stop()

    def status(self) -> Dict[str, Any]:
        per = [s.status() for s in self.supervisors]
        return {"layout": "replicas", "alive": all(p["alive"] for p in per),
                "ready": all(p.get("ready", p["alive"]) for p in per), "replicas": per}


# --------------------------------------------------------------------------- calibration


# Memory fraction for tensor-parallel engines. NCCL's buffers and the sharded engine's extra graphs
# live outside the planner's model: at 0.95, a 2-way engine ran out of memory on each of two A40s.
TP_MAX_GPU_MEMORY_UTILIZATION = 0.90


def tp_candidates(cfg: Config, n: int) -> List[Config]:
    """Tensor-parallel shapes: the winner sharded n ways, and with the freed memory spent on batch."""
    base = _strip(cfg).model_copy(update={"tp": n})
    if base.gpu_memory_utilization is not None:
        base = base.model_copy(update={"gpu_memory_utilization": min(base.gpu_memory_utilization,
                                                                     TP_MAX_GPU_MEMORY_UTILIZATION)})
    out = [base]
    doubled = base.model_copy(update={"batch": base.batch * 2})
    if doubled.prefill_budget is not None and doubled.prefill_budget < doubled.batch:
        doubled = doubled.model_copy(update={"prefill_budget": None})  # vLLM: budget must cover the batch
    out.append(doubled)
    return out


def tp_replica_candidates(cfg: Config, n: int) -> List[Config]:
    """TP x DP on n GPUs: replicas of tp-way engines for every tp from 2 that leaves at least two replicas (n >= 4),
    each shard both at the winner's batch and with the freed memory spent on batch, as tp_candidates."""
    out: List[Config] = []
    tp = 2
    while tp * 2 <= n:
        out += tp_candidates(cfg, tp)
        tp *= 2
    return out


def _shape(r: TrialResult) -> str:
    """How a trial is laid out, in words."""
    if r.replicas <= 1 and (r.config.tp or 1) <= 1:
        return "one GPU"
    if r.replicas > 1 and r.config.tp > 1:
        return f"{r.replicas} replicas of tp={r.config.tp}"
    return f"{r.replicas} replicas" if r.replicas > 1 else f"tp={r.config.tp}"


def _fallback(base: Profile, layout: str, reason: str) -> Profile:
    if layout != "auto":
        raise RuntimeError(f"--layout {layout} is not possible here: {reason}")
    out = base.model_copy(deep=True)
    out.layout = "auto"
    out.options = {**base.options, "layout": "auto"}
    out.notes = list(base.notes) + [f"--layout auto: {reason}; serving on one GPU"]
    return out


def _single_reference(profile: Profile, key: Optional[str] = None) -> Optional[TrialResult]:
    """The single-GPU trial of `key` (the profile's own configuration by default) at its best."""
    key = key or profile.config.key()
    matches = [r for r in profile.calibration_table  # not the open-loop rate check, which shares the key
               if r.ok and r.config.key() == key and r.disagg is None and r.replicas == 1 and not r.metrics.open_loop
               and r.stage != "layout"]  # nor a one-engine tensor-parallel layout of a seed's own tp
    return max(matches, key=lambda r: r.metrics.tok_s) if matches else None


def layout_trials(profile: Profile) -> List[TrialResult]:
    """What --layout measured against what: the single-GPU pick the layouts were compared with (when the profile
    recorded which it was), then each multi-GPU trial that ran. Empty for a profile that measured no layout."""
    measured = [r for r in profile.calibration_table if r.ok and r.stage == "layout"]
    if not measured:
        return []
    ref = _single_reference(profile, profile.layout_reference) if profile.layout_reference else None
    return ([ref] if ref is not None else []) + measured


# Settings that tell apart two trials of one shape (the batch tp_candidates doubles, or what tuning changed).
_LABEL_FIELDS = (("batch", "batch"), ("kv_dtype", "KV"), ("prefill_budget", "token budget"), ("kernels", "kernels"),
                 ("gpu_memory_utilization", "memory"), ("spec_decode", "drafting"))


def layout_label(r: TrialResult, rows: Sequence[TrialResult]) -> str:
    """How a trial is laid out, told apart from the trials of `rows` with the same shape by the settings in which
    they differ."""
    shape = _shape(r)
    twins = [x for x in rows if _shape(x) == shape]
    parts = [shape]
    for field, words in _LABEL_FIELDS:
        if len({repr(getattr(x.config, field)) for x in twins}) > 1:
            v = getattr(r.config, field)
            parts.append(f"{words} " + ("default" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)))
    return ", ".join(parts)


# Another layout is named at a level only where it beats the pick there by this much under the goal: closer than
# that, the measurements cannot tell them apart well enough to act on.
LEVEL_MARGIN = 0.10


def _level_notes(chosen: TrialResult, pool: Sequence[TrialResult], objective: str,
                 cons: Optional[Constraints]) -> List[str]:
    """Where, judged one level of users at a time, another measured layout beat the pick, and by how much. A level
    counts as compared only where another layout was measured with a number to set against the pick's."""
    by_level = rank_by_level(pool, objective, cons)
    goal = resolve_goal(objective, cons or Constraints())

    def label(x: Ranked) -> str:
        return layout_label(x.result, pool)

    def tok(x: Ranked, mine: Ranked) -> str:
        return f"{x.metrics.tok_s:.0f} tok/s against the pick's {mine.metrics.tok_s:.0f}"

    def gain(x: Ranked, mine: Ranked) -> Tuple[Optional[float], str]:
        """How much better x is than the pick at this level, on the goal's metric, or on tok/s where the goal
        orders two levels that both lack energy readings by tok/s; (None, ...) when they cannot be set side by side
        (one with a reading and one without is ordered by the reading alone, not by an amount)."""
        theirs = goal.for_trial(x.result).reader(goal.optimise)(x.metrics)
        ours = goal.for_trial(chosen).reader(goal.optimise)(mine.metrics)
        on = goal.optimise
        if theirs is None and ours is None and goal.energy_fallback:
            theirs, ours, on = x.metrics.tok_s, mine.metrics.tok_s, "tok_s"
        if theirs is None or ours is None or not (math.isfinite(theirs) and math.isfinite(ours)) or ours <= 0:
            return None, on
        return (theirs / ours - 1 if METRICS[on].sense == "max" else 1 - theirs / ours), on

    notes: List[str] = []
    compared: List[int] = []
    for level, ranked in by_level.items():
        mine: Optional[Ranked] = next((x for x in ranked if x.result is chosen), None)
        others = [x for x in ranked if x.result is not chosen and x.feasible]
        if mine is None or not others:  # nothing measured here to set against the pick, or nothing within limits
            continue
        if not mine.feasible:
            compared.append(level)
            notes.append(f"layout at {level} users: {label(others[0])} met the {objective} limits there and the "
                         f"pick did not ({tok(others[0], mine)})")
            continue
        scored = [(g, on, x) for x in others for g, on in [gain(x, mine)] if g is not None]
        if not scored:
            continue
        compared.append(level)
        g, on, best = max(scored, key=lambda t: t[0])
        if g < LEVEL_MARGIN:
            continue
        if on == "tok_s":
            what = tok(best, mine) + ("" if goal.optimise == "tok_s" else "; no energy reading: compared on tok/s")
        else:
            theirs = goal.for_trial(best.result).reader(on)(best.metrics)
            ours = goal.for_trial(chosen).reader(on)(mine.metrics)
            what = f"{on} {theirs:,.4g} against {ours:,.4g}; {tok(best, mine)}"
        notes.append(f"layout at {level} users: {label(best)} beat the pick by {g:.0%} under {objective} ({what})")
    if compared and not notes:
        notes.append(f"layout by load: no other layout beat the pick by {LEVEL_MARGIN:.0%} or more at any level "
                     f"compared ({', '.join(str(c) for c in compared)} users)")
    if compared and objective == "efficiency" and cons is not None and cons.arrival_rate is not None:
        notes.append(f"layout by load: each level is judged as measured, closed loop; the pick was made on joules per "
                     f"request at {cons.arrival_rate:g} req/s")
    return notes


def calibrate_layout(
    hw: HardwareDescriptor,
    objective: str,
    base: Profile,
    reg: Dict[str, BaseBackend],
    layout: str,
    workload: Optional[Workload] = None,
    constraints: Optional[Constraints] = None,
    progress: Optional[Callable] = None,
    replica_runner: Optional[Any] = None,
    tp_runner: Optional[Any] = None,
    log_dir: Optional[Path] = None,
) -> Profile:
    """Measure multi-GPU layouts around the single-GPU winner and decide."""
    from rigtune.calibrate.search import SubprocessTrialRunner
    from rigtune.calibrate.workload import get_workload
    from rigtune.memory import estimate

    if layout not in ("replicas", "tp", "auto"):
        raise ValueError("calibrate_layout needs layout 'replicas', 'tp' or 'auto'")
    # The single-GPU search's --min-requests holds for the layouts' measurements too.
    workload = with_minimum_requests(workload or get_workload(base.workload),
                                     int(base.options["samples"]) if "samples" in base.options else None)
    constraints = constraints or Constraints(ttft_ceiling_ms=workload.ttft_ceiling_ms,
                                             tpot_ceiling_ms=workload.tpot_ceiling_ms)
    gpus = [g.index for g in nvidia_gpus(hw)]
    if len(gpus) < 2:
        return _fallback(base, layout, f"multi-GPU layouts need two NVIDIA GPUs; {len(gpus)} visible")
    backend = reg[base.backend]
    model = base.prepared_all.get(base.backend) or base.prepared
    if model is None:
        return _fallback(base, layout, "the single-GPU profile has no prepared model")
    if layout == "tp" and not backend.supports_tp:
        return _fallback(base, layout, f"{backend.name} has no tensor parallelism")
    # Refused only now, when a multi-GPU arrangement will really be measured: each fallback above serves the single-GPU
    # profile, which carried out what was asked. resolve_profile refuses it before calibrating where it can tell.
    if base.eval_set is not None:
        raise RuntimeError("final accuracy certification is not supported for multi-GPU layouts; use --layout single")
    if int(base.options.get("rounds", "1")) != 1:
        raise RuntimeError("repeated confirmation rounds are supported for --layout single only")

    results: List[TrialResult] = []
    t0 = time.monotonic()
    tier_note = ([f"multi-GPU layouts are measured without the single-GPU pick's KV-cache tier "
                  f"({base.config.kv_tier}): its host RAM was budgeted for one engine"]
                 if base.config.kv_tier is not None else [])

    def _record(res: TrialResult) -> None:
        from rigtune.pairing import redact_trial
        res = redact_trial(res, model.spec_paths)  # before progress, the table or a note can show its error
        results.append(res)
        if progress:
            progress("layout", res.config, res)

    if layout in ("replicas", "auto"):
        runner = replica_runner or LayoutTrialRunner(backend, model, hw, workload, log_dir=log_dir)
        if progress:
            progress("layout", base.config, None)
        # One engine per GPU, whatever tp the single-GPU pick carries (a seed command can set one).
        _record(runner.run_replicas(base.config.model_copy(update={"tp": 1}), gpus, "layout"))
        if layout == "auto" and backend.supports_tp:  # replicas of tensor-parallel engines (TP x DP), 4+ GPUs
            mm = backend.memory_model(hw)
            for cfg in tp_replica_candidates(base.config, len(gpus)):
                if not estimate(hw, model, cfg, mm).feasible:
                    continue
                if progress:
                    progress("layout", cfg, None)
                _record(runner.run_replicas(cfg, gpus[:len(gpus) // cfg.tp * cfg.tp], "layout"))
    if layout in ("tp", "auto") and backend.supports_tp:
        runner = tp_runner or SubprocessTrialRunner(backends={backend.name: backend}, models={backend.name: model},
                                                    hw=hw, workload=workload, log_dir=log_dir)
        mm = backend.memory_model(hw)
        for cfg in tp_candidates(base.config, len(gpus)):
            if not estimate(hw, model, cfg, mm).feasible:
                continue
            if progress:
                progress("layout", cfg, None)
            _record(runner.run(cfg, "layout"))
    elapsed = time.monotonic() - t0

    ok = [r for r in results if r.ok]
    if not ok:
        errors = "; ".join(sorted({(r.error or "failed").splitlines()[0] for r in results})) or "nothing to try"
        return _fallback(base, layout, f"every multi-GPU trial failed ({errors})")
    best, _ = pick(ok, objective, constraints)
    ref = _single_reference(base)
    chosen = best
    notes: List[str] = []
    pool = ok
    if ref is not None:
        winner, _ = pick([ref] + ok, objective, constraints)
        if layout == "auto":
            chosen, pool = winner, [ref] + ok
    refusal = strict_refusal(chosen, pool, objective, constraints, "layout")
    if refusal:  # under auto a single GPU that meets them is served instead; a requested layout is not swapped
        raise RuntimeError(refusal)
    if ref is not None:
        gain = (best.metrics.tok_s - ref.metrics.tok_s) / ref.metrics.tok_s * 100 if ref.metrics.tok_s else 0.0
        shape = _shape(best)
        verdict = "one GPU wins" if winner is ref else f"{shape} wins"
        notes.append(f"best multi-GPU layout {shape}: {best.metrics.tok_s:.0f} tok/s ({gain:+.1f}% vs one GPU "
                     f"{ref.metrics.tok_s:.0f}); {verdict} under {objective}")

    out = base.model_copy(deep=True)
    out.layout = layout
    out.options = {**base.options, "layout": layout}
    out.calibration_table = list(base.calibration_table) + results
    out.calibration_trials = base.calibration_trials + len(results)
    out.calibration_seconds = base.calibration_seconds + elapsed
    if chosen is not ref and chosen is not None:
        out.config = chosen.config
        out.replicas = chosen.replicas
        from rigtune.pairing import redact_paths
        # Shown and saved: a local draft directory appears under its alias, as in the single-GPU profile.
        out.launch_args = [redact_paths(arg, model.spec_paths)
                           for arg in backend.launch_spec(chosen.config, model, 0).args]
        # Measured through the balancer, for every engine of the layout together.
        out.served_concurrency = capacity_level(chosen, objective, constraints) or ranked_level(chosen, pool,
                                                                                               objective, constraints)
    else:
        notes.append("auto: serving on one GPU, which measured better")
    if chosen is not None:  # against everything measured, one GPU too, whichever layout was asked for
        notes += _level_notes(chosen, ([ref] if ref is not None else []) + ok, objective, constraints)
    out.layout_reference = ref.config.key() if ref is not None else None
    if chosen is not ref and chosen is not None and constraints is not None and constraints.arrival_rate is not None:
        notes.append(f"the rate check measured the single-GPU pick at {constraints.arrival_rate:g} req/s; the "
                     f"{'replicas' if chosen.replicas > 1 else 'tensor-parallel'} layout served was not re-measured "
                     f"at that rate, and records no idle tail")
    out.notes = list(base.notes) + tier_note + notes
    return out
