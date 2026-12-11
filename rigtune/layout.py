"""Multi-GPU layouts: independent replicas behind a load balancer, or one tensor-parallel engine.

With more than one GPU there are three ways to spend them, and which wins depends on the model:

  * replicas - one full engine per GPU behind a balancer that sends a request where its prompt prefix is
               already cached unless that replica is busier (rigtune.serve.affinity). No inter-GPU traffic
               at all, so for a model that fits on one card this is usually the throughput winner; it does
               nothing for a single request's latency.
  * tp       - one engine sharded across the GPUs (tensor parallel). Every layer all-reduces
               between cards, which costs bandwidth, but it frees memory per card for more KV
               cache and cuts per-token latency on models that are bandwidth bound per GPU.
  * disaggregated prefill/decode - see rigtune.disagg (`--phases`).

`--layout auto` measures replicas and tensor parallelism against the single-GPU winner and keeps
the best under the objective.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import anyio
import httpx
# Module level: with postponed annotations FastAPI resolves `request: Request` from module globals.
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask

from rigtune.backends.base import BaseBackend, Process
from rigtune.calibrate.measure import run_trial
from rigtune.calibrate.objectives import Constraints, capacity_level, pick, ranked_level, strict_refusal
from rigtune.calibrate.workload import Workload, with_minimum_requests
from rigtune.disagg import ProcessServer, _free_ports, nvidia_gpus
from rigtune.models import Config, HardwareDescriptor, PreparedModel, Profile, TrialMetrics, TrialResult
from rigtune.serve.affinity import Balancer, Prompt, read_prompt
from rigtune.serve.proxy import HOP_BY_HOP, media_refusal, normalize_v1_path
from rigtune.serve.streaming import ClosingStreamingResponse, ManagedResponse

logger = logging.getLogger(__name__)

LAYOUTS = ("single", "replicas", "tp", "auto")
BIG_BODY = 256 * 1024  # bytes


def _strip(cfg: Config) -> Config:
    # No KV-cache tier either: its host RAM was budgeted for one engine on one GPU (pipeline.tier_variants_fn)
    return cfg.model_copy(update={"power_limit_w": None, "sm_clock_mhz": None, "tp": 1, "kv_tier": None})


# --------------------------------------------------------------------------- load balancer


def create_lb_app(upstreams: List[str], profile: Optional[Profile] = None,
                  status_fn: Optional[Callable[[], Dict[str, Any]]] = None,
                  request_timeout: Optional[float] = None) -> FastAPI:
    """OpenAI-compatible front end over N identical engines. Each request goes to the replica where it costs least:
    the prompt tokens that replica would compute plus a fixed cost per request in flight there (Balancer)."""
    if not upstreams:
        raise ValueError("load balancer needs at least one upstream")
    bal = Balancer(len(upstreams))
    state: Dict[str, Any] = {"inflight": bal.inflight, "chosen": bal.chosen, "balancer": bal}

    @asynccontextmanager
    async def lifespan(_: Any):
        limits = httpx.Limits(max_connections=1024, max_keepalive_connections=128)
        state["client"] = httpx.AsyncClient(timeout=request_timeout, limits=limits)
        try:
            yield
        finally:
            await state["client"].aclose()

    app = FastAPI(title="rigtune (replicas)", lifespan=lifespan)
    app.state.lb = state

    @app.get("/health")
    async def health() -> JSONResponse:
        body: Dict[str, Any] = {"status": "ok", "replicas": upstreams}
        if status_fn is not None:
            body["backend"] = status_fn()
            if not body["backend"].get("ready", body["backend"].get("alive", True)):
                body["status"] = "degraded"
        return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)

    @app.get("/rigtune/profile")
    async def get_profile() -> JSONResponse:
        if profile is None:
            return JSONResponse({"error": "no profile"}, status_code=404)
        data = profile.model_dump(mode="json", exclude={"calibration_table", "hardware", "prepared", "prepared_all"})
        data["calibration_trials"] = len(profile.calibration_table)
        if status_fn is not None:
            data["runtime"] = status_fn()
        return JSONResponse(data)

    @app.get("/rigtune/cluster")
    async def cluster() -> JSONResponse:
        snap = bal.snapshot()
        for url, rep in zip(upstreams, snap["replicas"]):
            rep["url"] = url
        return JSONResponse(snap)

    @app.api_route("/v1/{path:path}", methods=["GET", "POST"])
    async def forward(path: str, request: Request) -> Response:
        norm = normalize_v1_path(path)
        if norm is None:
            return JSONResponse({"error": {"message": "invalid request path", "type": "invalid_request_error"}},
                                status_code=400)
        client: httpx.AsyncClient = state["client"]
        body = await request.body()
        refused = media_refusal(profile, request.method, norm, body)  # a text-only pick's replicas take no media
        if refused is not None:
            return refused
        prompt = Prompt()
        if request.method == "POST":  # a large body (images) is digested off the event loop
            prompt = read_prompt(body) if len(body) < BIG_BODY else await anyio.to_thread.run_sync(read_prompt, body)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        tried: List[int] = []
        while True:
            i = bal.choose(prompt, exclude=tried)
            epoch = bal.epoch(i)
            try:
                req = client.build_request(request.method, f"{upstreams[i]}/v1/{norm}", content=body,
                                           headers=headers, params=request.query_params)
                up = await client.send(req, stream=True)
                break
            except httpx.HTTPError as exc:
                bal.release(i)
                if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                    # Down or restarting: its cache is empty, and the request never reached it, so another replica
                    # can take it. A request that did reach its engine (a timeout, a dropped stream) is never resent.
                    bal.mark_down(i)
                    tried.append(i)
                    if len(tried) < len(upstreams):
                        logger.warning("load balancer: replica %d unreachable (%s); sending the request to another",
                                       i, exc)
                        continue
                logger.warning("load balancer: replica %d unavailable: %s", i, exc)
                return JSONResponse({"error": {"message": f"replica {i} unavailable: {exc}",
                                               "type": "upstream_error"}}, status_code=502)
            except BaseException:  # cancelled while connecting, or a request httpx cannot build: the slot is released
                bal.release(i)
                raise

        def done() -> None:
            bal.release(i)
            if 200 <= up.status_code < 300:  # the engine took the prompt, so its prefix is in that replica's cache
                bal.answered(i, prompt, epoch)

        # Closed and released once, whether the stream ends, fails or is cancelled before its first chunk.
        managed = ManagedResponse(up, on_close=done)
        if "text/event-stream" in up.headers.get("content-type", ""):
            return ClosingStreamingResponse(managed.iter_bytes(), close=managed.close, status_code=up.status_code,
                                            media_type="text/event-stream", background=BackgroundTask(managed.close))
        try:
            content = await managed.read()
        except httpx.HTTPError as exc:
            logger.warning("load balancer: replica %d failed mid-response: %s", i, exc)
            status = 504 if isinstance(exc, httpx.TimeoutException) else 502
            return JSONResponse({"error": {"message": f"replica {i} unavailable: {exc}", "type": "upstream_error"}},
                                status_code=status)
        return Response(content=content, status_code=up.status_code, media_type=up.headers.get("content-type"))

    return app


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
    """One engine per GPU. Returns (replica set, error message or None)."""
    ports = _free_ports(len(gpus))
    stamp = int(time.time())
    procs = []
    for gpu, port in zip(gpus, ports):
        spec = backend.replica_launch_spec(_strip(cfg), model, port, gpu)
        log = log_dir / f"{stamp}_replica{gpu}.log" if log_dir else None
        procs.append(Process(spec, port, f"http://127.0.0.1:{port}{backend.health_path}", log_path=log).start())
    rs = ReplicaSet(procs)
    if not all(p.wait_ready(timeout=startup_timeout) for p in procs):
        err = "replicas failed to start: " + ", ".join(f"GPU {g} rc={p.returncode()}" for g, p in zip(gpus, procs))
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
        cfg = _strip(cfg)
        rs, err = launch_replicas(self.backend, cfg, self.model, gpus, self.log_dir, self.startup_timeout)
        if err:
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), launched=False, error=err,
                               replicas=len(gpus))
        lb = None
        try:
            lb = ProcessServer("lb", rs.urls, request_timeout=self.request_timeout,
                               log_path=(self.log_dir / f"{int(time.time())}_router.log") if self.log_dir else None
                               ).start()
            hooks = self.backend.workload_hooks(self.hw, self.model)
            if hooks.gpu_ids:
                hooks = dataclasses.replace(hooks, gpu_ids=list(gpus))
            # Two load-generator processes per replica: one Python client cannot drive several engines.
            more: Dict[str, Any] = {"answers": True} if self.answers else {}  # unchanged unless asked
            if self.on_level is not None:
                more["on_level"] = self.on_level
            m = run_trial(lb.url, hooks, self.workload, pid=None, request_timeout=self.request_timeout,
                          clients=2 * len(gpus), **more)
            if self.gate is not None and m.ok:  # the replicas are up and warm: grade them here
                self.gate.record(lb.url, hooks.model_name, cfg)
            return TrialResult(config=cfg, stage=stage, metrics=m, replicas=len(gpus),
                               error=None if m.ok else m.failure_summary())
        except Exception as exc:
            logger.exception("replica trial crashed")
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), error=str(exc), replicas=len(gpus))
        finally:
            if lb is not None:
                lb.stop()
            rs.stop()


class ReplicaSupervisor:
    """Serve N replicas, each kept alive by its own Supervisor pinned to one GPU."""

    def __init__(self, backend: BaseBackend, cfg: Config, model: PreparedModel, gpus: List[int],
                 log_dir: Optional[Path] = None, startup_timeout: float = 900.0, health_interval: float = 5.0):
        from rigtune.serve.supervisor import Supervisor

        self.gpus = gpus
        self.supervisors = [
            Supervisor(backend, _strip(cfg), model, log_path=(log_dir / f"serve-replica{g}.log") if log_dir else None,
                       startup_timeout=startup_timeout, health_interval=health_interval, gpu_index=g)
            for g in gpus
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


def _fallback(base: Profile, layout: str, reason: str) -> Profile:
    if layout != "auto":
        raise RuntimeError(f"--layout {layout} is not possible here: {reason}")
    out = base.model_copy(deep=True)
    out.layout = "auto"
    out.options = {**base.options, "layout": "auto"}
    out.notes = list(base.notes) + [f"--layout auto: {reason}; serving on one GPU"]
    return out


def _single_reference(profile: Profile) -> Optional[TrialResult]:
    key = profile.config.key()
    matches = [r for r in profile.calibration_table  # not the open-loop rate check, which shares the key
               if r.ok and r.config.key() == key and r.disagg is None and r.replicas == 1 and not r.metrics.open_loop]
    return max(matches, key=lambda r: r.metrics.tok_s) if matches else None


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
        _record(runner.run_replicas(base.config, gpus, "layout"))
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
        shape = f"{best.replicas} replicas" if best.replicas > 1 else f"tp={best.config.tp}"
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
    if chosen is not ref and chosen is not None and constraints is not None and constraints.arrival_rate is not None:
        notes.append(f"the rate check measured the single-GPU pick at {constraints.arrival_rate:g} req/s; the "
                     f"{'replicas' if chosen.replicas > 1 else 'tensor-parallel'} layout served was not re-measured "
                     f"at that rate, and records no idle tail")
    out.notes = list(base.notes) + tier_note + notes
    return out
