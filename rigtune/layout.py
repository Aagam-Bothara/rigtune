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
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from fastapi import FastAPI

from rigtune.backends.base import BaseBackend, Process
from rigtune.calibrate import doctor
from rigtune.calibrate.measure import run_trial
from rigtune.calibrate.objectives import (METRICS, Constraints, MixScore, Ranked, _levels, _ok_results,
                                          _strategies, capacity_level, mix_scores, pick, rank_by_level,
                                          ranked_level, resolve_goal, strict_refusal, variant_key)
from rigtune.calibrate.workload import Workload, with_minimum_requests
from rigtune.disagg import ProcessServer, _free_ports, nvidia_gpus
from rigtune.memlog import MeasuredMemory, parse_log
from rigtune.models import (ArchInfo, Config, GPUInfo, HardwareDescriptor, MemoryEstimate, MemoryObservation,
                            PreparedModel, Profile, TrialMetrics, TrialResult)
from rigtune.quantized import is_stored
from rigtune.serve.affinity import POLL_S
from rigtune.serve.hybrid import SpilloverTarget
from rigtune.serve.proxy import create_app

logger = logging.getLogger(__name__)

LAYOUTS = ("single", "replicas", "tp", "auto")


def _strip(cfg: Config) -> Config:
    # No KV-cache tier either: the single-GPU pick's was budgeted for one engine (pipeline.tier_variants_fn)
    return cfg.model_copy(update={"power_limit_w": None, "sm_clock_mhz": None, "tp": 1, "kv_tier": None})


def _replica_cfg(cfg: Config) -> Config:
    """What each replica runs: the configuration stripped of what one GPU's budget set, at its own tp (1 for one
    engine per GPU; more for replicas of tensor-parallel engines, with their memory fraction capped). A KV-cache tier
    stays on one-GPU engines: it was sized for all of them (pipeline.tier_variants_fn), since calibrate_layout starts
    the replicas from the single-GPU pick without its own. Each engine's is separate: vLLM names its file in /dev/shm
    by a random engine id (0.33.0 v1/kv_offload/cpu/shared_offload_region.py line 128, config/kv_transfer.py line
    112), and SGLang's pool is the process's own memory."""
    if cfg.dcp > 1 or cfg.attn_dp > 1:
        raise ValueError("DCP and attention DP are not supported in a replica group")
    tp = max(1, cfg.tp or 1)
    out = _strip(cfg).model_copy(update={"tp": tp, "kv_tier": cfg.kv_tier if tp == 1 else None})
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
                  poll_s: Optional[float] = POLL_S, routing: str = "balanced") -> FastAPI:
    """OpenAI-compatible front end over N identical engines: the single-engine proxy with `replicas`, which sends
    each request to the replica where it costs least (rigtune.serve.affinity.Balancer). With `spillover`, the
    requests past `max_local_in_flight` over all the replicas go to it, as for one engine."""
    if not upstreams:
        raise ValueError("load balancer needs at least one upstream")
    return create_app(upstreams[0], profile=profile, status_fn=status_fn, request_timeout=request_timeout,
                      replicas=upstreams, spillover=spillover, max_local_in_flight=max_local_in_flight,
                      gpu_hourly_usd=gpu_hourly_usd, poll_s=poll_s, routing=routing)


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
    rs = ReplicaSet([])
    procs = rs.processes
    try:
        for group, port in zip(groups, ports):
            spec = backend.replica_launch_spec(cfg, model, port, group)
            log = log_dir / f"{stamp}_replica{'-'.join(map(str, group))}.log" if log_dir else None
            proc = Process(spec, port, f"http://127.0.0.1:{port}{backend.health_path}", log_path=log)
            procs.append(proc)  # before it starts: an interrupt during the start must find it
            proc.start()
        ready = all(p.wait_ready(timeout=startup_timeout) for p in procs)
    except BaseException:  # Ctrl+C included: the caller never gets the set, so nobody else could stop them
        rs.stop()
        raise
    if not ready:
        err = "replicas failed to start: " + ", ".join(f"GPU {','.join(map(str, g))} rc={p.returncode()}"
                                                       for g, p in zip(groups, procs))
        tail = next((p.tail_log(10) for p in procs if p.tail_log(10)), "")
        rs.stop()
        return rs, f"{err}\n{tail}"
    return rs, None


# One Python client cannot drive several engines: a replicas trial's load comes from this many processes per engine.
GENERATORS_PER_REPLICA = 2


def all_generators(workload: Workload, users: int, replicas: int) -> float:
    """What to multiply a replicas trial's `working_set_tokens` and `working_set_sessions` by at a level of `users`, for
    all the level's sessions. Its load generators each replay sessions of their own (calibrate/measure.py _drive_clients),
    and the level records the largest working set any one of them saw and the sessions behind it: all the sessions live
    over the most in one. The peaks of the processes need not fall together, so it can overstate."""
    from rigtune.calibrate.measure import _apportion, _split_level

    dealt = _split_level(list(range(workload.level_requests(users))), GENERATORS_PER_REPLICA * replicas, users,
                         sessions=True)
    pools = _apportion(workload.session_pool, [u for _, u in dealt])
    live = [min(len(sessions), max(u, dataclasses.replace(workload, session_pool=pool).pool_at(u)))
            for (sessions, u), pool in zip(dealt, pools)]
    return sum(live) / max(live) if live else 1.0


class LayoutTrialRunner:
    """Measure N replicas end to end through the load balancer."""

    def __init__(self, backend: BaseBackend, model: PreparedModel, hw: HardwareDescriptor, workload: Workload,
                 log_dir: Optional[Path] = None, startup_timeout: float = 900.0,
                 request_timeout: float = 180.0, answers: bool = False, gate: Optional[Any] = None,
                 on_level: Optional[Callable[[int, list], None]] = None, remeasure: bool = True,
                 read_pools: bool = False):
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
        self.read_pools = read_pools  # record the GPU cache pool an engine logged (--kv-tier auto)
        # Levels the doctor may still measure again over the layout stage's trials; None (compare): never.
        self.redos: Optional[doctor.Redos] = doctor.Redos() if remeasure else None
        self.memory_floor = doctor.shared_floor()  # each GPU's lowest memory in use: a launch waits for it
        self.sleep: Callable[[float], None] = time.sleep

    def _pool(self, rs: ReplicaSet) -> Optional[MemoryObservation]:
        """The GPU cache pool of the engine that logged the smallest, over those whose log gives one; None when none
        does. Without a prediction, so it is no observation of the memory planner's (memcal.observations_from_trials)."""
        known: List[float] = []
        for p in rs.processes:
            try:
                mb = parse_log(self.backend.name, p.tail_log(1_000_000)).kv_mb
            except Exception as exc:  # a log that cannot be read costs the figure, never the trial
                logger.warning("an engine's cache pool was not read from its log: %s", type(exc).__name__)
                continue
            if mb:
                known.append(mb)
        return MemoryObservation(measured=MeasuredMemory(kv_mb=min(known))) if known else None

    def run_replicas(self, cfg: Config, gpus: List[int], stage: str) -> TrialResult:
        """Replicas of `cfg` on `gpus`: one per GPU, or one per group of cfg.tp GPUs (TP x DP)."""
        cfg = _replica_cfg(cfg)
        groups = gpu_groups(gpus, cfg.tp)
        used = [g for group in groups for g in group]
        self.memory_floor.wait(used, self.sleep)  # the last layout's engines gone from every GPU first
        rs, err = launch_replicas(self.backend, cfg, self.model, used, self.log_dir, self.startup_timeout)
        if err:
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), launched=False, error=err,
                               replicas=len(groups))
        lb = None
        try:
            memory = self._pool(rs) if self.read_pools else None  # now, before requests fill the logs
            lb = ProcessServer("lb", rs.urls, request_timeout=self.request_timeout,
                               log_path=(self.log_dir / f"{int(time.time())}_router.log") if self.log_dir else None
                               ).start()
            hooks = self.backend.workload_hooks(self.hw, self.model)
            if hooks.gpu_ids:
                hooks = dataclasses.replace(hooks, gpu_ids=used)
            if cfg.kv_tier is not None:  # where its cached tokens came from, as on a one-engine tier trial
                hooks = dataclasses.replace(hooks, tier_report=True,
                                            tier_details_field=self.backend.tier_details_field())
            more: Dict[str, Any] = {"answers": True} if self.answers else {}  # unchanged unless asked
            if self.on_level is not None:
                more["on_level"] = self.on_level
            if stage == "layout" or self.workload.overload:  # compare: as its other rows, only under --overload
                more["watch"] = rs.urls  # each engine's KV cache, which the balancer does not report
            m = run_trial(lb.url, hooks, self.workload, pid=None, request_timeout=self.request_timeout, redo=self.redos,
                          clients=GENERATORS_PER_REPLICA * len(groups), first_start=True, **more)
            if self.gate is not None and m.ok:  # the replicas are up and warm: grade them here
                self.gate.record(lb.url, hooks.model_name, cfg)
            return TrialResult(config=cfg, stage=stage, metrics=m, replicas=len(groups), memory=memory,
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
        from rigtune.serve.supervisor import Supervisor, TierRoom

        cfg = _replica_cfg(cfg)
        self.tier_room = TierRoom() if cfg.kv_tier is not None else None
        self.groups = gpu_groups(gpus, cfg.tp)
        self.gpus = [g for group in self.groups for g in group]
        self.supervisors = [
            Supervisor(backend, cfg, model,
                       log_path=(log_dir / f"serve-replica{'-'.join(map(str, group))}.log") if log_dir else None,
                       startup_timeout=startup_timeout, health_interval=health_interval,
                       gpu_index=group[0] if len(group) == 1 else group, tier_room=self.tier_room)
            for group in self.groups
        ]

    @property
    def urls(self) -> List[str]:
        return [s.base_url for s in self.supervisors]

    def start(self) -> None:
        one = self.supervisors[0]
        one.check_engram(len(self.supervisors))
        if one.cfg.kv_tier is not None:  # every engine's tier together, before any engine takes its own
            from rigtune.serve.supervisor import tier_warning

            warning = tier_warning(one.backend, one.model, one.cfg, engines=len(self.supervisors))
            if warning:
                for s in self.supervisors:
                    s.drop_tier(warning)
            else:  # none has taken its own yet
                self.tier_room.starting.update(self.supervisors)
        try:
            for s in self.supervisors:
                s.start()
        except BaseException:  # Ctrl+C too: it mostly comes while an engine loads, inside that one's start()
            for s in self.supervisors:  # the one that was starting has a process as well; the rest have none
                s.stop()
                if self.tier_room is not None:
                    self.tier_room.settled(s)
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


def _tp_devices(hw: HardwareDescriptor) -> List[GPUInfo]:
    """Restore CUDA's requested order after hardware.visible_gpus filtered the probe in NVML order."""
    gpus = nvidia_gpus(hw)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return gpus
    ordered: List[GPUInfo] = []
    for token in visible.split(","):
        token = token.strip()
        if not token:
            continue
        matches = [g for g in gpus if str(g.index) == token or (g.uuid and g.uuid.startswith(token))]
        if len(matches) != 1 or matches[0] in ordered:
            return []  # an ambiguous UUID or repeated device cannot establish a fit
        ordered.append(matches[0])
    return ordered


def _fp8_split_reason(a: ArchInfo, tp: int) -> Optional[str]:
    """Check ordinary block FP8 shards without relying on backend-specific scale refinement or padding."""
    if a.tp_fp8_block is None:
        return None
    if not a.tp_fp8_block:
        return "unknown FP8 block shape"
    block_n, block_k = a.tp_fp8_block
    # Merged gate/up outputs and expert weights must align even on one GPU. Row-parallel
    # input alignment applies only when split (vLLM fp8_utils.py:1318-1373, SGLang fp8.py:592-610,1584-1601).
    for width in a.tp_intermediate_sizes:
        shard = width // tp
        if shard % block_n or (tp > 1 and shard % block_k):
            return f"cannot verify FP8 gate/up and down projections with intermediate shard {shard}"

    heads = a.num_attention_heads // tp
    if a.mla_head_dim is not None:
        if tp == 1:  # MLA's Q and KV expansion projections are separate, unsharded matrices here.
            return None
        nope, rope, value = a.tp_mla_dims
        if not (nope and rope and value):
            return "unknown FP8 MLA projection dimensions"
        # deepseek_v2.py (vLLM:1031-1112, SGLang:2051-2162) shards the B and output projections.
        if heads * (nope + rope) % block_n or heads * (nope + value) % block_n or heads * value % block_k:
            return "cannot verify FP8 MLA Q, KV and output projection alignment"
    else:
        # A copied K or V head is still a full output partition of the merged QKV matrix.
        for kv, dim in ((a.num_kv_heads, a.head_dim), (a.full_kv_heads, a.full_head_dim or a.head_dim)):
            if kv is None:
                continue
            q, k = heads * dim, max(1, kv // tp) * dim
            if q % block_n or k % block_n or (tp > 1 and q % block_k):
                return "cannot verify FP8 QKV and output projection alignment"
    return None


def _tp_width_reason(model: PreparedModel, tp: int) -> Optional[str]:
    """Return the first split we cannot establish before considering memory savings."""
    a = model.arch
    if a.num_attention_heads <= 0 or a.num_attention_heads % tp:
        return "query heads do not split evenly"
    if a.mla_head_dim is None:
        for heads in (a.num_kv_heads, a.full_kv_heads):
            if heads is not None and (heads <= 0 or (heads % tp and tp % heads)):
                return "KV heads cannot split or replicate evenly"
    if tp > 1 and any(n <= 0 or n % tp for n in a.tp_linear_heads):
        return "linear attention key or value heads are missing or do not split evenly"
    # SGLang deepseek_v2.py:714-718, deepseek.py:119-124 and qwen3_moe.py:243-250 check MoE TP.
    if model.backend == "sglang" and a.routed_experts and tp > a.routed_experts:
        return "more ranks than routed experts"
    if any(width % tp for width in a.tp_intermediate_sizes):
        return "an MLP or expert intermediate width does not split evenly"
    return _fp8_split_reason(a, tp)


def smallest_tp_plan(
    hw: HardwareDescriptor,
    model: PreparedModel,
    grid: Sequence[Config],
    backend: BaseBackend,
) -> List[Tuple[Config, MemoryEstimate]]:
    """Give an unseeded search its first fitting grid, at one width only. Never launch or widen a user command.

    Use the engine's visible card order. Keep the estimate with least room to spare for each
    survivor. A model that leaves a card idle can still be the smallest fitting split.
    """
    from rigtune.memory import mla_size_note, plan

    gpus = _tp_devices(hw)
    if not gpus or not backend.supports_tp or backend.name != model.backend:
        return []
    # Ordinary plans retain the legacy K/V approximation. Never use it to pick a GPU count.
    if reason := mla_size_note(model):
        logger.info("Skipping automatic TP for %s: %s", backend.name, reason)
        return []
    verified = []
    for c in grid:
        if reason := mla_size_note(model, c):
            logger.info("Skipping automatic TP for %s: %s", c.key(), reason)
        else:
            verified.append(c)
    if not verified:
        return []
    # Device defaults (e.g. prefill budget and sliding window pool) depend on the selected card.
    # Workspace and margin overrides are calibrated against the complete machine's hardware hash.
    machine = backend.memory_model(hw)
    ranks = []
    for tp in range(1, len(gpus) + 1):
        reason = _tp_width_reason(model, tp)
        if reason:
            logger.info("Skipping %s TP%d: %s", backend.name, tp, reason)
            continue
        candidates: Dict[str, Config] = {}
        for c in verified:
            if c.tp != 1 or c.backend != backend.name or c.quant not in model.weights_bytes:
                continue
            cfg = c if tp == 1 else _replica_cfg(c.model_copy(update={"tp": tp}))
            if not backend.known_failure(cfg) and not backend.config_refusal(cfg, model):
                candidates.setdefault(cfg.key(), cfg)  # different fractions can meet at the TP cap

        remaining = list(candidates.values())
        limiting: Dict[str, MemoryEstimate] = {}
        for i, gpu in enumerate(gpus[:tp]):
            if not remaining:
                break
            if i == len(ranks):
                rank = hw.model_copy(update={"gpus": [gpu]})
                mm = backend.memory_model(rank)
                if machine.calibrated:
                    mm.runtime_workspace = machine.runtime_workspace
                    mm.margin_fraction = machine.margin_fraction
                    mm.calibrated = True
                ranks.append((rank, mm, backend.supported_quants(rank), backend.kv_dtypes(rank)))
            rank, mm, supported, kv = ranks[i]
            remaining = [c for c in remaining if (is_stored(c.quant) or c.quant in supported)
                         and (c.kv_dtype == "auto" or c.kv_dtype in kv)]
            rows = plan(rank, model, remaining, mm)
            remaining = [c for c, _ in rows]
            for _, est in rows:
                prior = limiting.get(est.config_key)
                if prior is None or est.budget - est.total < prior.budget - prior.total:
                    limiting[est.config_key] = est
        if remaining:
            return [(c, limiting[c.key()]) for c in remaining]
    return []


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


def _wider(model: PreparedModel, start: int, n: int) -> Tuple[List[int], Optional[int]]:
    """For a model that needs `start` GPUs: (the widths to run replicas of, the width to spread one engine over), on n
    GPUs. Only widths the engines can split the model into, as the search for `start` judged them."""
    legal = [tp for tp in range(start, n + 1) if tp == start or _tp_width_reason(model, tp) is None]
    doubled = [tp for tp in legal if n // tp >= 2]
    widest = legal[-1]
    return doubled, widest if widest > start else None


def _shape(r: Any) -> str:
    """How a trial is laid out, in words."""
    if r.replicas <= 1 and (r.config.tp or 1) <= 1:
        return "one GPU"
    if r.replicas > 1 and r.config.tp > 1:
        return f"{r.replicas} replicas of tp={r.config.tp}"
    if r.config.attn_dp > 1:
        from rigtune.parallel import attention_label

        return attention_label(r.config)
    if r.config.dcp > 1:
        return f"tp={r.config.tp}, dcp={r.config.dcp}"
    return f"{r.replicas} replicas" if r.replicas > 1 else f"tp={r.config.tp}"


def _fallback(base: Profile, layout: str, reason: str) -> Profile:
    if layout != "auto":
        raise RuntimeError(f"--layout {layout} is not possible here: {reason}")
    out = base.model_copy(deep=True)
    out.layout = "auto"
    out.options = {**base.options, "layout": "auto"}
    out.notes = list(base.notes) + [f"--layout auto: {reason}; serving on {_shape(base)}"]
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


@dataclasses.dataclass
class MixChoice:
    """What `--traffic-mix` would serve (layout.choose_for_mix): the trial, every candidate's score over the mix,
    calibration's pick among them, and notes for the profile."""
    served: MixScore
    scores: List[MixScore]
    calibrated: MixScore
    rows: List[TrialResult]
    notes: List[str]


def _mix_ties(fine: Sequence[MixScore], band: float) -> List[MixScore]:
    """An automatic split must beat every feasible ordinary layout outside the noise band."""
    tied = [s for s in fine if s.feasible and s.total >= fine[0].total * band]
    ordinary = [s for s in tied if s.result.config.dcp == s.result.config.attn_dp == 1]
    return ordinary or tied


def _layout_pick(results: Sequence[TrialResult], objective: str, cons: Optional[Constraints],
                 prefer: Optional[str] = None,
                 pool: Optional[Sequence[TrialResult]] = None) -> Tuple[Optional[TrialResult], List[str]]:
    """Which of `results` a layout pick serves, held to the limits `pool` (default: `results`) sets. First the pick
    without weighing (objectives.pick, each trial on the level it scores at: for throughput and balanced its busiest
    within the limits; `prefer` wins its ties); then, over every level of users that trial measured weighed alike
    (objectives.mix_scores, as `--traffic-mix` weighs a mix), the best of those that measured them all and met the
    goal's limits at each. On 4x A100 (14 Dec) a tuned tp=4 was 23% faster than the busiest level's winner, two
    replicas of tp=2, at 8 users and 4% slower at 64. The pick without weighing stays where it is within the
    noise band of that best, where it measured one level only, where efficiency is judged at an arrival rate
    (closed-loop levels cannot judge it so), where nothing met the limits at every level, and where a trial of
    `pool` measured at too few levels to be weighed (one GPU, whose search stops at its busiest level within the
    limits) beats that best at a level it measured by more than the noise band; a tie among the best weighed goes
    as the pick without weighing breaks it. (the trial; notes saying why, where the weighing decided or was
    overruled)"""
    held = cons if pool is None else _floored(cons, pool)
    pool = results if pool is None else pool
    first, _ = pick(results, objective, held, prefer=prefer)
    if first is None or (objective == "efficiency" and cons is not None and cons.arrival_rate is not None):
        return first, []
    levels = sorted({m.concurrency for m in _levels(first) if m.concurrency})
    if len(levels) < 2:
        return first, []
    try:
        every = mix_scores(pool, objective, cons, {n: 1 / len(levels) for n in levels})
    except ValueError:  # no trial in `pool` measured every level (`first` is not in it)
        return first, []
    mine = {id(r) for r in results}
    scores = [s for s in every if id(s.result) in mine]
    was = next((s for s in scores if s.result is first), None)
    fine = [s for s in scores if s.feasible]
    users = ", ".join(map(str, levels))
    if was is None:  # `first` is not in `pool`: nothing to weigh it against
        return first, []
    if not fine:
        return first, [f"layout pick: no layout met the {objective} limits at every level of users measured "
                       f"({users}); the pick without weighing is served"]
    band = 1 - max((cons or Constraints()).noise_tolerance, 0.0)
    tied = _mix_ties(fine, band)
    if any(s is was for s in tied):
        return first, []
    chosen, _ = pick([s.result for s in tied], objective, held, prefer=prefer)
    top = next(s for s in fine if s.result is chosen)
    # A trial of `pool` measured at too few levels to be weighed (one GPU, whose search stops at its busiest level
    # within the limits) that measurably beats that best at a level it measured, within the limits there: the best
    # weighed is not known to be the best, so the pick without weighing stays. Judged on the score, not the order
    # rank_by_level gives within its tie band, which its tie-breaks set.
    weighed = {id(s.result) for s in every}
    by_level = rank_by_level(pool, objective, cons)
    for other in (r for r in _ok_results(pool) if id(r) not in weighed):
        for m in _levels(other):
            here = {id(x.result): x for x in by_level.get(m.concurrency, [])}
            mine_there, theirs = here.get(id(chosen)), here.get(id(other))
            if (mine_there is not None and theirs is not None and theirs.feasible
                    and theirs.score < mine_there.score - abs(mine_there.score) * (1 - band)):
                return first, [f"layout pick: weighed alike over every level of users measured ({users}), "
                               f"{layout_label(chosen, pool)} does best, but {layout_label(other, pool)}, "
                               f"measured at {m.concurrency} users and not at every level, beat it there by more "
                               f"than the noise band; the pick without weighing, {layout_label(first, pool)}, is "
                               "served"]
    return chosen, [f"layout pick: weighed alike over every level of users measured ({users}), "
                    f"{layout_label(chosen, results)} does best ({top.total:.0%} of each level's best, on average) "
                    f"and is served; the pick without weighing, {layout_label(first, results)}, scores "
                    f"{was.total:.0%}"
                    + ("" if was.feasible else f" and missed the limits at {', '.join(map(str, was.missed))} users")
                    + f" (`rigtune serve --traffic-mix {levels[-1]}=1` weighs the busiest level alone)"]


def choose_for_mix(profile: Profile, mix: Dict[int, float]) -> MixChoice:
    """Which measured layout a traffic mix (`--traffic-mix`) serves, measuring nothing: among what --layout measured
    (the single-GPU pick too under --layout auto, as calibration weighs it there; a layout asked for by name is
    never swapped for one GPU), the best over the mix (objectives.mix_scores) of those that met the goal's limits
    at every level of it, under the goal the profile was calibrated for. Calibration's pick stays if it met the
    limits at every level of the mix, unless that best beats it by more than the noise band ties are judged within.
    ValueError, saying why, for a profile without layouts, a disaggregated one, one picked at an arrival rate (its
    latency was judged at that rate, which closed-loop levels cannot), a mix whose levels calibration's pick did not
    all measure (it could not be weighed against the others), or one at which no layout met the limits at every
    level."""
    from rigtune.goals import recorded_constraints

    if profile.disagg is not None:
        raise ValueError("--traffic-mix picks among multi-GPU layouts; this profile serves disaggregated engines")
    rows = layout_trials(profile)
    if profile.layout != "auto":  # a layout asked for by name is served as asked, as calibrate_layout serves it
        rows = [r for r in rows if r.stage == "layout"]
    if not rows:
        raise ValueError("--traffic-mix picks among the layouts a --layout calibration measured; this profile "
                         "measured none")
    cons = recorded_constraints(profile.calibration_constraints)
    if cons.arrival_rate is not None:
        raise ValueError(f"this profile was picked on joules per request at {cons.arrival_rate:g} req/s, with "
                         "latency judged at that rate; a mix weighs closed-loop levels, which cannot judge it so")
    scores = mix_scores(rows, profile.objective, cons, mix)
    levels = ", ".join(str(n) for n in mix)
    was = next((s for s in scores if s.result.config.key() == profile.config.key()
                and s.result.replicas == profile.replicas), None)
    if was is None:
        served_row = next((r for r in rows if r.config.key() == profile.config.key()
                           and r.replicas == profile.replicas), None)
        if served_row is None:  # one GPU served, in a profile written before its reference was recorded
            raise ValueError("calibration's pick (one GPU) is not in this profile's table of layouts (it was written "
                             "before the single-GPU pick was recorded there), so it cannot be weighed against them; "
                             "calibrate again with --layout auto")
        raise ValueError(f"calibration's pick ({layout_label(served_row, rows)}) was not measured at every level of "
                         f"the mix ({levels} users), so it cannot be weighed against the layouts over it; give levels "
                         "it measured (`rigtune explain` shows them)")
    top = scores[0]
    if not top.feasible:
        within = sorted({lv for lv, ranked in rank_by_level(rows, profile.objective, cons).items()
                         if any(x.feasible for x in ranked)})
        raise ValueError(f"no measured layout met the {profile.objective} limits at every level of the mix "
                         f"({levels} users): " + "; ".join(f"{layout_label(s.result, rows)} missed them at "
                                                          f"{', '.join(map(str, s.missed))}" for s in scores[:3])
                         + (f"; some layout met them at {', '.join(map(str, within))} users" if within else ""))
    tied = _mix_ties(scores, 1 - max(cons.noise_tolerance, 0.0))
    served = was if any(s is was for s in tied) else tied[0]
    mix_text = ",".join(f"{n}={w:.2g}" for n, w in mix.items())
    note = (f"traffic mix {mix_text}: serving {layout_label(served.result, rows)}, {served.total:.0%} of the best "
            "at each level of the mix, weighted")
    if served is not was:
        note += f"; calibration's pick, {layout_label(was.result, rows)}, scores {was.total:.0%}"
        if not was.feasible:
            note += f" and missed the limits at {', '.join(map(str, was.missed))} users"
    return MixChoice(served, scores, was, rows, [note])


def repick_for_mix(profile: Profile, mix: Dict[int, float], launch_args: Callable[[Config], List[str]]) -> Profile:
    """The profile with the layout served re-picked for a traffic mix (choose_for_mix): a mostly quiet deployment
    may want the layout that is fastest for few users, where calibration weighs every level it measured alike. The
    pick's config, engines, launch arguments (from `launch_args`) and served concurrency change together; a note
    says when the served concurrency, which --max-in-flight measured and spillover's local limit follow, falls."""
    from rigtune.goals import recorded_constraints

    choice = choose_for_mix(profile, mix)
    chosen = choice.served.result
    out = profile.model_copy(deep=True)
    notes = list(choice.notes)
    if choice.served is not choice.calibrated:
        cons = recorded_constraints(profile.calibration_constraints)
        out.config = chosen.config
        out.replicas = chosen.replicas
        # The original pick's cache checks did not cover the rest of the table.
        from rigtune.cache import parallel_error

        if why := parallel_error(out, out.hardware):
            raise ValueError(why)
        out.launch_args = launch_args(chosen.config)
        out.served_concurrency = (capacity_level(chosen, profile.objective, cons)
                                  or ranked_level(chosen, choice.rows, profile.objective, cons))
        if out.served_concurrency is not None and profile.served_concurrency is not None \
                and out.served_concurrency < profile.served_concurrency:
            notes.append(f"traffic mix: {layout_label(chosen, choice.rows)} met the goal's limits up to "
                         f"{out.served_concurrency} users, calibration's pick up to {profile.served_concurrency}; "
                         "--max-in-flight measured and spillover's local limit follow the layout served")
    out.traffic_mix = {str(n): round(w, 4) for n, w in mix.items()}
    out.notes = list(profile.notes) + notes
    return out


# Settings that tell apart two trials of one shape (the batch tp_candidates doubles, or what tuning changed).
_LABEL_FIELDS = (("batch", "batch"), ("kv_dtype", "KV"), ("prefill_budget", "token budget"), ("kernels", "kernels"),
                 ("gpu_memory_utilization", "memory"), ("spec_decode", "drafting"), ("kv_tier", "KV-cache tier"))


def layout_label(r: TrialResult, rows: Sequence[TrialResult]) -> str:
    """How a trial is laid out, told apart from the trials of `rows` with the same shape by the settings in which
    they differ."""
    shape = _shape(r)
    twins = [x for x in rows if _shape(x) == shape]
    parts = [shape]
    for field, words in _LABEL_FIELDS:
        if len({repr(getattr(x.config, field)) for x in twins}) > 1:
            v = getattr(r.config, field)
            unset = "none" if field == "kv_tier" else "default"
            parts.append(f"{words} " + (unset if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)))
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


# --layout measures each layout at the single-GPU pick's settings, chosen for one GPU's memory and compute: on 4x
# A100 one tensor-parallel engine at them (batch 64, an fp8 KV cache through FlashInfer) answered its first token in
# 912 ms at 64 users where stock vLLM took 244. Each layout best at some level of users is then tuned for itself from
# its best trial, one setting at a time, within this many trials in all (about 4 minutes each on 4 GPUs).
LAYOUT_TUNE_TRIALS = 4


_Shape = Tuple[int, ...]


def _shape_of(r: TrialResult) -> _Shape:
    """Group only trials with the same replica count, GPU width and cache split."""
    ordinary = (max(1, r.replicas), max(1, r.config.tp or 1))
    return ordinary if r.config.dcp == r.config.attn_dp == 1 else ordinary + (r.config.dcp, r.config.attn_dp)


def _tuning_steps(backend: BaseBackend) -> List[Tuple[str, Callable[[Config], Optional[Config]]]]:
    """(what it changes, the change: None where it does not apply), in the order tried."""

    def kv(c: Config) -> Optional[Config]:  # more GPUs, more memory for the cache: its unquantized speed may pay
        return c.model_copy(update={"kv_dtype": "auto"}) if c.kv_dtype != "auto" else None

    def kernels(c: Config) -> Optional[Config]:  # chosen on one GPU: the engine's own may suit a sharded model
        return c.model_copy(update={"kernels": None}) if c.kernels is not None else None

    def batch(c: Config) -> Optional[Config]:
        bigger = [b for b in backend.batch_ladder() if b > c.batch]
        if not bigger:
            return None
        v = c.model_copy(update={"batch": bigger[0]})
        if v.prefill_budget is not None and v.prefill_budget < v.batch:
            v = v.model_copy(update={"prefill_budget": None})  # vLLM: the budget must cover the batch
        return v

    def budget(c: Config) -> Optional[Config]:  # more compute per step: long prompts in fewer steps
        larger = [v for v in backend.prefill_variants(c)
                  if v.prefill_budget is not None and v.prefill_budget > (c.prefill_budget or 0)]
        return max(larger, key=lambda v: v.prefill_budget or 0) if larger else None

    return [("the unquantized KV cache", kv), ("the engine's own kernels", kernels), ("the next batch", batch),
            ("a larger token budget per step", budget)]


def _floored(cons: Optional[Constraints], pool: Sequence[TrialResult], level: Optional[int] = None) -> Constraints:
    """`cons` with its throughput floor (a fraction of the best tok/s) made absolute over `pool`, at `level` if given:
    two trials compared on their own are then held to the floor the whole pool sets, as the pick holds them. The
    presets' floor only: a custom goal is refused for --layout (pipeline.check_goal_measurable)."""
    from rigtune.calibrate.objectives import _levels

    cons = cons or Constraints()
    if cons.tok_s_floor_abs is not None:
        return cons
    ok = [r for r in pool if r.ok and not r.metrics.open_loop]
    best = max((r.metrics.tok_s for r in ok) if level is None else
               (m.tok_s for r in ok for m in _levels(r) if m.concurrency == level), default=0.0)
    return dataclasses.replace(cons, tok_s_floor_abs=cons.tok_s_floor_frac * best)


def _ahead(a: TrialResult, b: TrialResult, home: Optional[Sequence[int]], objective: str,
           cons: Optional[Constraints], pool: Sequence[TrialResult]) -> bool:
    """Whether `a` measurably beats `b` (a tie, within the noise band, goes to `b`), held to the limits `pool` (every
    trial the pick chooses among) sets. With `home`, at most of the levels a layout is best at (a level only one of
    them measured counts for the one that did, and a failed trial measured none); without, as the pick judges."""
    keep = variant_key(b)
    if home is None:
        winner, _ = _layout_pick([b, a], objective, cons, prefer=keep, pool=pool)
        return winner is a
    wins = 0
    for level in home:
        ranked = rank_by_level([b, a], objective, _floored(cons, pool, level), prefer=keep).get(level)
        wins += bool(ranked) and ranked[0].result is a
    return wins * 2 > len(home)


def _beats(new: TrialResult, old: TrialResult, start: TrialResult, home: Optional[Sequence[int]], objective: str,
           cons: Optional[Constraints], pool: Sequence[TrialResult]) -> bool:
    """Whether a layout's tuning keeps `new` over `old`: where `new` measurably beats it, or ties with it and is the
    simpler (fewer optional strategies: an unquantized KV cache, the engine's own kernels), as a simpler setting
    wins a tie everywhere in rigtune; any other tie keeps `old`, as a seed command is kept. A tie is also held to
    `start`, where the layout's tuning began: a chain of ties may simplify a layout, never take it measurably below
    where it started."""
    if _ahead(new, old, home, objective, cons, pool):
        return True
    if _strategies(new) >= _strategies(old):
        return False
    return not any(_ahead(x, new, home, objective, cons, pool) for x in (old, start))


def _tune_layouts(results: List[TrialResult], ref: Optional[TrialResult], objective: str,
                  cons: Optional[Constraints], backend: BaseBackend, hw: HardwareDescriptor, model: PreparedModel,
                  run: Callable[[Config, int], TrialResult], trials: int,
                  auto: bool) -> Tuple[List[str], Dict[_Shape, TrialResult]]:
    """Tune layouts for themselves, from each one's best trial, one setting at a time: the layout the pick would
    serve (else, when one GPU would be served, the best layout) judged as the pick is, and each other layout best
    at some level of users judged at those levels. `run(cfg, replicas)` measures and records one trial; at most
    `trials` ordinary changes run in all. The optional split is separate. Returns what each did, for the
    notes, and the trial each layout's tuning ended at, which the pick then prefers in a tie as the tuning did
    (_pick_tuned)."""
    from types import SimpleNamespace

    from rigtune.pipeline import combination_fits

    ok = [r for r in results if r.ok]
    if not ok or trials <= 0:
        return [], {}
    pool = ([ref] if ref is not None else []) + ok
    served, _ = _layout_pick(pool if auto else ok, objective, cons)
    lead = served if served is not ref else _layout_pick(ok, objective, cons)[0]  # else the best layout
    home: Dict[_Shape, Optional[List[int]]] = {_shape_of(lead): None}  # None: judged as the pick is
    for level, ranked in rank_by_level(pool, objective, cons).items():
        shape = _shape_of(ranked[0].result)
        if ranked[0].result is not ref and home.get(shape, []) is not None:
            home.setdefault(shape, []).append(level)
    order = list(home)  # the lead first, then the others in level order
    judged = pool if auto else ok  # what the pick chooses among, and so what sets its limits; grows with each trial
    current: Dict[_Shape, TrialResult] = {}
    for shape in order:
        mine = [r for r in ok if _shape_of(r) == shape]
        current[shape] = lead if shape == _shape_of(lead) else mine[0]
        for r in mine:
            if r is not current[shape] and _ahead(r, current[shape], home[shape], objective, cons, judged):
                current[shape] = r
    start = dict(current)  # where each layout's tuning begins: no chain of ties may end measurably below it
    steps = {shape: _tuning_steps(backend) for shape in order}
    tried: Dict[_Shape, List[str]] = {shape: [] for shape in order}
    measured = {(_shape_of(r), r.config.key()) for r in results}
    fits = combination_fits(hw, {backend.name: backend}, SimpleNamespace(prepared={backend.name: model}))
    left = trials
    while left > 0 and any(steps.values()):
        for shape in order:
            while left > 0 and steps[shape]:
                what, change = steps[shape].pop(0)
                cfg = change(current[shape].config)
                if cfg is None or (shape, cfg.key()) in measured or not fits(cfg):
                    continue
                res = run(cfg, shape[0])
                measured.add((shape, cfg.key()))
                left -= 1
                if res.ok:
                    judged.append(res)
                kept = _beats(res, current[shape], start[shape], home[shape], objective, cons, judged)
                tried[shape].append(f"{what} {'kept' if kept else 'not kept' if res.ok else 'failed'}")
                if kept:
                    current[shape] = res
                break  # one setting per layout per round, so every layout gets its turn
    notes = []
    for shape in order:
        levels = home[shape]
        why = (f"best at {', '.join(str(c) for c in levels)} users, judged there" if levels is not None
               else "the layout the pick would serve, judged as the pick is" if served is not ref
               else f"the best layout, {_shape(ref)} measuring best, judged as the pick is")
        said = list(tried[shape])
        left_out = [w for w, change in steps[shape] if (c := change(current[shape].config)) is not None
                    and (shape, c.key()) not in measured and fits(c)]
        if left_out:
            said.append("not reached within the tuning's trials: " + ", ".join(left_out))
        notes.append(f"layout tuning of {_shape(current[shape])} ({why}): "
                     + ("; ".join(said) or "no setting left to change (each did not apply, was measured already, or "
                                            "cannot run here)"))
    return notes, dict(current)


def _pick_tuned(results: Sequence[TrialResult], objective: str, cons: Optional[Constraints],
                ends: Dict[_Shape, TrialResult]) -> Tuple[Optional[TrialResult], List[str]]:
    """The layout pick (_layout_pick), where a tie within the winning layout goes to where its tuning ended: a tuning
    keeps a change only where it measurably helps, so the setting it kept is the one served when the two measure
    alike. (the trial; the pick's notes)"""
    first, said = _layout_pick(results, objective, cons)
    end = ends.get(_shape_of(first)) if first is not None else None
    if end is not None:
        first, said = _layout_pick(results, objective, cons, prefer=variant_key(end))
    # Even a losing split sets the relative throughput floor for latency and efficiency.
    # Otherwise keep a losing split from rescaling the ordinary layouts' per-level scores.
    relative = objective in ("latency", "efficiency") and (cons is None or cons.tok_s_floor_abs is None)
    if not relative and first is not None and first.config.dcp == first.config.attn_dp == 1:
        ordinary = [r for r in results if r.config.dcp == r.config.attn_dp == 1]
        if len(ordinary) < len(results):
            return _pick_tuned(ordinary, objective, cons, ends)
    return first, said


def split_devices(hw: HardwareDescriptor, width: int) -> List[GPUInfo]:
    """CUDA visibility can reorder the cards without changing the hardware hash. Check again on replay."""
    devices = _tp_devices(hw)[:width]
    return devices if len(devices) == width and all(g.cc >= (8, 0) for g in devices) else []


def _split_fraction(hw: HardwareDescriptor, model: PreparedModel, cfg: Config) -> Config:
    if cfg.backend != "sglang" or not model.arch.mla_head_dim:
        return cfg
    from rigtune.backends.sglang import early_pool_fraction

    cap = cfg.gpu_memory_utilization if cfg.gpu_memory_utilization is not None else 1.0
    for g in split_devices(hw, cfg.tp):
        cap = min(cap, early_pool_fraction(cfg, g.vram_total_bytes, g.vram_free_bytes, hw.backend_version("sglang")))
    return cfg.model_copy(update={"gpu_memory_utilization": cap})


def apply_replay_fraction(profile: Profile, hw: Optional[HardwareDescriptor] = None) -> None:
    """Cap the active launch after traffic selection. Historical rows keep their measured settings."""
    cfg, model = profile.config, profile.prepared
    if (cfg.backend != "sglang" or cfg.fixed_parallel or cfg.dcp == cfg.attn_dp == 1
            or not model or not model.arch.mla_head_dim):
        return
    from rigtune.cache import parallel_error
    from rigtune.hardware import probe

    hw = hw or probe()
    if why := parallel_error(profile, hw):
        raise ValueError(why)
    adjusted = _split_fraction(hw, model, cfg)
    cap = adjusted.gpu_memory_utilization
    if not cap or cap < .01:
        raise ValueError("no space for the SGLang static pool after graph and activation reserves")
    if cap == cfg.gpu_memory_utilization:
        return
    # Preserve the redacted command. Do not edit a config shared with a calibration row.
    args = list(profile.launch_args)
    flag = "--mem-fraction-static"
    if flag in args:
        i = args.index(flag) + 1
        args[i:i + 1] = [f"{cap:.2f}"]
    else:
        args.extend([flag, f"{cap:.2f}"])
    profile.config, profile.launch_args = adjusted, args
    old = f"{cfg.gpu_memory_utilization:.2f}" if cfg.gpu_memory_utilization is not None else "engine default"
    profile.notes = [*profile.notes, f"SGLang replay changed {flag} from {old} to {cap:.2f} "
                     "to leave room for graphs and activations on every visible rank."]


def _split_fit(hw: HardwareDescriptor, model: PreparedModel, backend: BaseBackend, cfg: Config) -> Optional[str]:
    """A smaller KV pool alone does not prove every shard fits its actual GPU."""
    from rigtune.memory import estimate
    from rigtune.parallel import validate_parallel

    try:
        validate_parallel(cfg, model.arch)
    except ValueError as exc:
        return str(exc)
    if reason := _tp_width_reason(model, cfg.tp):
        return reason
    if cfg.attn_dp > 1 and (reason := _tp_width_reason(model, cfg.tp // cfg.attn_dp)):
        return reason
    if why := backend.known_failure(cfg) or backend.config_refusal(cfg, model):
        return str(why)
    devices = split_devices(hw, cfg.tp)
    if not devices:
        return "requires a known group of Ampere or newer NVIDIA GPUs"
    for g in devices:
        rank = hw.model_copy(update={"gpus": [g]})
        mm = backend.memory_model(rank)
        precision = "fp8" if cfg.quant == "ckpt-fp8" else cfg.quant
        if (precision == "fp8" and g.cc < (8, 9)) or precision not in backend.supported_quants(rank):
            return f"cannot verify precision on GPU {g.index}"
        sizing = estimate(rank, model, cfg, mm)
        # SGLang 0.5.23 model_loader/loader.py:1010-1030 constructs 16-bit weights
        # on device before converting them. Stored FP8 avoids this startup cost.
        if (cfg.backend == "sglang" and cfg.quant == "fp8"
                and 2 * sizing.weights + sizing.safety_margin > min(g.vram_total_bytes, g.vram_free_bytes)):
            return f"cannot fit weights before FP8 conversion on GPU {g.index}"
        if not sizing.feasible:
            return f"cannot verify fit on GPU {g.index}"
    return None


def _dcp_trial(row: TrialResult, degrees: Sequence[int]) -> Tuple[Optional[Config], str]:
    """Use evidence from a single successful level, never an average or a queue alone."""
    levels = _levels(row)
    if not any(m.cache_pressure for m in levels):
        return None, "cache pressure unknown"
    for m in sorted(levels, key=lambda level: level.concurrency, reverse=True):
        p = m.cache_pressure
        if p.get("preempted", 0) > 0:
            why = "preemptions"
        elif 0.90 <= p.get("cache_peak", 0) <= 1 and p.get("waiting_peak", 0) > 0:
            why = "at least 90% KV use and waiting requests"
        else:
            continue
        # Peaks do not measure how many more tokens were wanted. Start with the least communication.
        return row.config.model_copy(update={"dcp": degrees[0]}), f"{why} at {m.concurrency} users"
    return None, "no measured KV pressure with contention"


def _split_trials(hw: HardwareDescriptor, model: PreparedModel, backend: BaseBackend, base: Profile,
                  rows: Sequence[TrialResult], run: Optional[Callable[[Config, int], TrialResult]],
                  objective: str, constraints: Constraints,
                  tuned: Optional[Dict[_Shape, TrialResult]] = None) -> Tuple[List[str], bool]:
    """One extra trial on a measured TP control. With run=None just check whether a split is viable."""
    from rigtune.parallel import choices, control_error

    singles = [r for r in rows if r.ok and r.replicas == 1 and r.config.tp > 1 and r.disagg is None]
    reason = None
    if not singles:
        reason = "no successful single-engine TP measurement"
    elif hw.backend_version(backend.name) != base.backend_version:
        reason = "engine version changed"
    elif base.config.kv_tier or base.disagg is not None:
        reason = "KV tiers and disaggregation are excluded"
    if reason:
        return [f"DCP and attention DP skipped: {reason}"], False
    best, _ = _layout_pick(singles, objective, constraints)
    eligible = [r for r in singles if not control_error(r.config)]
    # A large checkpoint can start at the widest TP, with no layout-stage
    # controls at all. Its ordinary calibration still measured alternatives.
    if not eligible and base.config.tp > 1 and best is not None:
        eligible = [r for r in base.calibration_table
                    if r.ok and r.replicas == 1 and not r.disagg and not r.metrics.open_loop
                    and r.config.backend == backend.name and r.config.tp == best.config.tp
                    and r.config.quant == best.config.quant and r.config.ctx == best.config.ctx
                    and r.config.text_only == best.config.text_only and not control_error(r.config)
                    and r.config.attn_dp == r.config.dcp == 1 and r.config.power_limit_w is None
                    and r.config.sm_clock_mhz is None and r.stage != "layout"]
    row, _ = _pick_tuned(eligible, objective, constraints, tuned or {}) if eligible else (None, [])
    if row is None:
        why = control_error(best.config) if best else None
        return [f"DCP and attention DP skipped: {why or 'no usable TP control'}"], False
    options = choices(backend.name, base.backend_version, model.arch, row.config.tp)
    notes = []
    if best and control_error(best.config):
        notes.append(f"using the best eligible TP control {row.config.key()} for splits because "
                     f"{control_error(best.config)}")
    spent = False

    def attempt(name: str, cfg: Config, why: str) -> None:
        nonlocal spent
        spent = True  # a failed launch also consumes the only split trial
        if run is None:
            return
        before, after = row.config.gpu_memory_utilization, cfg.gpu_memory_utilization
        if cfg.backend == "sglang" and after is not None and after != before:
            if before is None:
                why += f", set --mem-fraction-static to {after:.2f}"
            else:
                why += f", lowered --mem-fraction-static from {before:.2f} to {after:.2f}"
        result = run(cfg, 1)
        notes.append(f"{name} tried on {_shape(result)}: {why}" + ("" if result.ok else " (trial failed)"))

    if not options.dcp:
        notes.append("DCP skipped: " + options.reason_for("DCP"))
    else:
        proposed, why = _dcp_trial(row, options.dcp)
        if proposed is not None:
            proposed = _split_fraction(hw, model, proposed)
        if proposed is None:
            notes.append(f"DCP skipped: {why}")
        elif problem := _split_fit(hw, model, backend, proposed):
            notes.append(f"DCP skipped: {problem}")
        else:
            if proposed.backend == "sglang":
                why += ", FlashInfer MLA, prefill graphs off, KV pool sized before graph capture"
            attempt("DCP", proposed, why)

    if spent:
        notes.append("attention DP skipped: DCP used the single extra trial")
    elif not options.attn_dp:
        notes.append("attention DP skipped: " + options.reason_for("attention DP"))
    elif model.arch.mla_head_dim and not model.arch.routed_experts:
        notes.append("attention DP skipped: cannot verify routed experts from this profile or checkpoint. "
                     "Recalibrate if the profile predates saved expert counts.")
    else:
        # Two active requests per group at the busiest successful level. Prefer using the
        # copies already present. With no copies, try just one extra group. Fit before launch.
        level = max(_levels(row), key=lambda m: min(m.concurrency, m.requests))
        users = min(level.concurrency, level.requests)
        heads = 1 if model.arch.mla_head_dim else model.arch.num_kv_heads
        target = max(options.attn_dp[0], row.config.tp // heads)
        reason = "too few concurrent requests to keep the groups busy"
        for a in reversed(options.attn_dp):
            if a > target or users < 2 * a:
                continue
            candidate = _split_fraction(hw, model, row.config.model_copy(update={"attn_dp": a}))
            if problem := _split_fit(hw, model, backend, candidate):
                reason = problem
                if "fit" in problem:
                    from rigtune.memory import routed_bytes

                    if not routed_bytes(model, candidate):
                        reason += " (unknown expert sizes, conservative estimate at attention width)"
                continue
            attempt("attention DP", candidate, f"MoE at the {level.concurrency}-user setting "
                    f"({level.requests} requests)")
            break
        else:
            notes.append(f"attention DP skipped: {reason}")
    return notes, spent


def _replica_tier(chosen: TrialResult, objective: str, cons: Constraints, backend: BaseBackend,
                  hw: HardwareDescriptor, model: PreparedModel, workload: Workload) -> Tuple[Optional[Config], str]:
    """--kv-tier auto under a layout: (the trial that would be served with a KV-cache tier on each engine, or None
    where none is worth a trial, a note saying why). The engines offer none with tensor parallelism."""
    from types import SimpleNamespace

    from rigtune.pipeline import tier_variants_fn

    if chosen.replicas <= 1 or chosen.config.tp > 1:
        return None, (f"no KV-cache tier tried: {_shape(chosen)} would be served, and under --layout a tier is tried "
                      "on replicas of one-GPU engines only")
    variants, note = tier_variants_fn(hw, {backend.name: backend}, SimpleNamespace(prepared={backend.name: model}),
                                      objective, cons, workload)(chosen)
    return (variants[0] if variants else None), note or ""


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
    tune_trials: int = LAYOUT_TUNE_TRIALS,
    kv_tier: str = "off",
) -> Profile:
    """Measure multi-GPU layouts around the single-GPU winner, tune the best of them for themselves (up to
    `tune_trials` ordinary changes and at most one extra split). With `kv_tier` "auto", replicas that would be served
    get one more trial, with a host-RAM KV-cache tier on each engine, where their own trial says it can help
    (_replica_tier); it is served if the pick then chooses it. Layout "tp" never tries one."""
    from rigtune.calibrate.search import SubprocessTrialRunner
    from rigtune.calibrate.workload import get_workload
    from rigtune.memory import estimate

    if layout not in ("replicas", "tp", "auto"):
        raise ValueError("calibrate_layout needs layout 'replicas', 'tp' or 'auto'")
    from rigtune.parallel import explicit_parallel

    if explicit_parallel(base.config):
        out = base.model_copy(deep=True)
        out.layout, out.options = layout, {**base.options, "layout": layout}
        if layout != "replicas" and len(nvidia_gpus(hw)) >= 2:
            out.notes.append("DCP and attention DP skipped: keeping the explicitly requested parallel layout")
        return out
    # The single-GPU search's --min-requests holds for the layouts' measurements too.
    workload = with_minimum_requests(workload or get_workload(base.workload),
                                     int(base.options["samples"]) if "samples" in base.options else None)
    constraints = constraints or Constraints(ttft_ceiling_ms=workload.ttft_ceiling_ms,
                                             tpot_ceiling_ms=workload.tpot_ceiling_ms)
    gpus = [g.index for g in nvidia_gpus(hw)]
    if len(gpus) < 2:
        why = f"multi-GPU layouts need two NVIDIA GPUs; {len(gpus)} visible"
        return _fallback(base, layout, why)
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

    # A model one GPU cannot hold was searched on the fewest that can (pipeline._plan_grid): nothing here is measured
    # on fewer. A pick split for another reason (a seed command's own tp) is treated as it always was.
    start = base.config.tp
    if start > 1 and estimate(hw, model, base.config.model_copy(update={"tp": 1}), backend.memory_model(hw)).feasible:
        start = 1
    if start > 1 and layout == "replicas":
        return _fallback(base, layout, f"the model needs {start} GPUs, and replicas run one engine on each")
    doubled, widest = _wider(model, start, len(gpus)) if start > 1 else ([], len(gpus))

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

    if layout == "tp":
        kv_tier = "off"
    replica_runner = replica_runner or LayoutTrialRunner(backend, model, hw, workload, log_dir=log_dir,
                                                         **({"read_pools": True} if kv_tier != "off" else {}))
    tp_runner = tp_runner or SubprocessTrialRunner(backends={backend.name: backend}, models={backend.name: model},
                                                   hw=hw, workload=workload, log_dir=log_dir)
    if layout in ("replicas", "auto"):
        from rigtune.memory import host_tier_budget

        pinned = model.engram_for(base.config)[1]
        if pinned and pinned * len(gpus) > host_tier_budget(hw, backend.tier_host_reserve() * len(gpus)):
            reason = f"insufficient host RAM for {len(gpus)} copies of the Engram tables"
            if layout == "replicas":
                return _fallback(base, layout, reason)
            tier_note.append(reason)
        elif start == 1:
            if progress:
                progress("layout", base.config, None)
            # One engine per GPU, whatever tp the single-GPU pick carries (a seed command can set one).
            # Without that pick's KV-cache tier: it was budgeted for one engine.
            _record(replica_runner.run_replicas(base.config.model_copy(update={"tp": 1, "kv_tier": None}), gpus,
                                                "layout"))
        if layout == "auto" and backend.supports_tp:  # replicas of tensor-parallel engines (TP x DP), 4+ GPUs
            mm = backend.memory_model(hw)
            for cfg in (tp_replica_candidates(base.config, len(gpus)) if start == 1
                        else [c for tp in doubled for c in tp_candidates(base.config, tp)]):
                if not estimate(hw, model, cfg, mm).feasible:
                    continue
                if progress:
                    progress("layout", cfg, None)
                _record(replica_runner.run_replicas(cfg, gpus[:len(gpus) // cfg.tp * cfg.tp], "layout"))
    if layout in ("tp", "auto") and backend.supports_tp and widest is not None:
        mm = backend.memory_model(hw)
        for cfg in tp_candidates(base.config, widest):
            if not estimate(hw, model, cfg, mm).feasible:
                continue
            if progress:
                progress("layout", cfg, None)
            _record(tp_runner.run(cfg, "layout"))

    def _run_tuned(cfg: Config, replicas: int) -> TrialResult:
        if progress:
            progress("layout", cfg, None)
        if replicas > 1:
            _record(replica_runner.run_replicas(cfg, gpus[:replicas * max(1, cfg.tp or 1)], "layout"))
        else:
            _record(tp_runner.run(cfg, "layout"))
        return results[-1]

    ref = _single_reference(base)
    against = layout == "auto" or start > 1

    def splits(run=None, ends=None):
        if layout == "replicas" or not backend.supports_tp:
            return [], False
        if tune_trials <= 0:
            return ["DCP and attention DP skipped: layout tuning disabled"], False
        # Newly measured ordinary controls can open a split or remove its pressure signal.
        controls = results + ([ref] if ref is not None and start > 1 else [])
        return _split_trials(hw, model, backend, base, controls, run, objective, constraints, ends)

    tuning, tuned = _tune_layouts(list(results), ref, objective, constraints, backend, hw, model, _run_tuned,
                                  tune_trials, auto=against)
    split_notes, _ = splits(_run_tuned, tuned)
    tier_note.extend(split_notes)
    if start > 1 and not results:  # it takes every GPU here, and no other split of them holds it
        out = base.model_copy(deep=True)
        out.layout, out.options = layout, {**base.options, "layout": layout}
        out.notes = list(base.notes) + tier_note + [f"no other arrangement of these {len(gpus)} GPUs holds the model: "
                                                    f"serving on {_shape(base)}"]
        return out

    ok = [r for r in results if r.ok]
    if not ok:
        errors = "; ".join(sorted({(r.error or "failed").splitlines()[0] for r in results})) or "nothing to try"
        out = _fallback(base, "auto" if start > 1 else layout, f"every multi-GPU trial failed ({errors})")
        out.notes.extend(split_notes)
        return out

    def _decide() -> Tuple[Optional[TrialResult], Optional[TrialResult], Optional[TrialResult], List[str]]:
        """Over every trial so far: (the best layout, the best with one GPU beside them, the trial served, why)."""
        best, said = _pick_tuned(ok, objective, constraints, tuned)
        if ref is None:
            return best, None, best, said
        winner, said_auto = _pick_tuned([ref] + ok, objective, constraints, tuned)
        return (best, winner, winner, said_auto) if against else (best, winner, best, said)

    best, winner, chosen, said = _decide()
    if kv_tier != "off" and chosen is not None:
        tiered, note = _replica_tier(chosen, objective, constraints, backend, hw, model, workload)
        if tiered is not None:
            res = _run_tuned(tiered, chosen.replicas)
            if res.ok:
                ok.append(res)
                best, winner, chosen, said = _decide()
                note += ("; it measured better and is served" if chosen is res else
                         "; it did not win (a tier must measure better by more than the noise), so none is served")
            else:
                note += f"; it failed ({(res.error or 'failed').splitlines()[0]}), so none is served"
        tier_note.append(note)
    elapsed = time.monotonic() - t0
    pool = [ref] + ok if ref is not None and against else ok
    notes: List[str] = list(tuning) + said
    refusal = strict_refusal(chosen, pool, objective, constraints, "layout")
    if refusal:  # under auto a single GPU that meets them is served instead; a requested layout is not swapped
        raise RuntimeError(refusal)
    if ref is not None:
        gain = (best.metrics.tok_s - ref.metrics.tok_s) / ref.metrics.tok_s * 100 if ref.metrics.tok_s else 0.0
        shape = _shape(best)
        verdict = f"{_shape(ref)} wins" if winner is ref else f"{shape} wins"
        notes.append(f"best {'other' if start > 1 else 'multi-GPU'} layout {shape}: {best.metrics.tok_s:.0f} tok/s "
                     f"({gain:+.1f}% vs {_shape(ref)} "
                     f"{ref.metrics.tok_s:.0f}); {verdict} under {objective}")

    out = base.model_copy(deep=True)
    out.layout = layout
    out.options = {**base.options, "layout": layout}
    if any(r.config.dcp > 1 or r.config.attn_dp > 1 for r in results):
        out.split_vram_bytes = [g.vram_total_bytes for g in _tp_devices(hw)]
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
        notes.append(f"auto: serving on {_shape(base)}, which measured better")
    end = tuned.get(_shape_of(chosen)) if chosen is not None and chosen is not ref else None
    if end is not None and end is not chosen:  # a layout tuned at its own levels, which then won as the pick judges
        notes.append(f"layout served: {layout_label(chosen, ok)}, the best of its layout's trials as the pick judges "
                     f"them; that layout's tuning (its own note says how it was judged) ended at "
                     f"{layout_label(end, ok)}")
    if chosen is not None:  # against everything measured, one GPU too, whichever layout was asked for
        notes += _level_notes(chosen, ([ref] if ref is not None else []) + ok, objective, constraints)
    out.layout_reference = ref.config.key() if ref is not None else None
    if chosen is not ref and chosen is not None and constraints is not None and constraints.arrival_rate is not None:
        notes.append(f"the rate check measured the single-GPU pick at {constraints.arrival_rate:g} req/s; the "
                     f"{'replicas' if chosen.replicas > 1 else 'tensor-parallel'} layout served was not re-measured "
                     f"at that rate, and records no idle tail")
    out.notes = list(base.notes) + tier_note + notes + doctor.findings([r.metrics for r in results], "layout stage")
    return out
