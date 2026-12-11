"""Disaggregated prefill and decode: two vLLM engines on two GPUs, joined by KV-cache transfer.

Prefill is compute bound and decode is memory-bandwidth bound, so a single engine configuration,
and a single GPU clock, is always a compromise between them. Disaggregation gives each phase its
own GPU and its own settings: the prefill engine runs a large chunked-prefill budget and few
concurrent sequences; the decode engine runs many sequences and a small prefill budget, and with
`--power` it is the GPU that gets capped, since decode is where extra clock buys nothing.

Request flow, as implemented by vLLM V1 KV connectors such as NixlConnector:

  1. The router sends the request to the prefill engine with max_tokens=1, stream=False and
     kv_transfer_params={"do_remote_decode": true, ...}. The engine computes the KV cache and
     returns kv_transfer_params naming the blocks for the decode engine to pull.
  2. The router sends the original request plus those kv_transfer_params to the decode engine,
     which pulls the KV cache over the connector and generates; its stream goes to the client.

Time to first token therefore includes the prefill, the KV transfer and the first decode step,
which is exactly what the client-side measurement sees through the router.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx
# Module level on purpose: with postponed annotations FastAPI resolves `request: Request` from the
# module's globals, so a function-local import leaves it unresolved and every call returns 422.
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask

from rigtune.backends.base import BaseBackend, Process
from rigtune.calibrate.measure import run_trial
from rigtune.calibrate.objectives import Constraints, capacity_level, pick, ranked_level, strict_refusal
from rigtune.calibrate.workload import Workload, with_minimum_requests
from rigtune.models import Config, DisaggSpec, GPUInfo, HardwareDescriptor, PreparedModel, Profile, TrialMetrics, TrialResult
from rigtune.power import PowerSetting, setting_of, with_power
from rigtune.serve.affinity import Balancer, Prompt, read_prompt
from rigtune.serve.streaming import ClosingStreamingResponse, ManagedResponse
from rigtune.serve.supervisor import MISSES_TOLERATED

logger = logging.getLogger(__name__)

PHASES = ("unified", "disaggregated", "auto")

# KV transfer connectors: the vLLM --kv-transfer-config each engine gets, and the Python package it
# needs. Anything else can be passed verbatim with a kv_transfer_config override.
CONNECTORS: Dict[str, Dict[str, Any]] = {
    "nixl": {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
}
CONNECTOR_PACKAGES: Dict[str, str] = {"nixl": "nixl"}

# Pool shapes tried during calibration, around the unified winner.
PREFILL_POOL_BUDGETS: Tuple[int, ...] = (8192, 16384)
PREFILL_POOL_MAX_SEQS = 64
DECODE_POOL_BUDGET = 2048
DECODE_POOL_MAX_SEQS = 256


# --------------------------------------------------------------------------- support


def kv_config(connector: str, override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if override:
        return dict(override)
    if connector not in CONNECTORS:
        raise ValueError(f"unknown KV connector {connector!r}; known: {', '.join(CONNECTORS)}")
    return dict(CONNECTORS[connector])


def connector_available(package: str) -> bool:
    return importlib.util.find_spec(package) is not None


def nvidia_gpus(hw: HardwareDescriptor) -> List[GPUInfo]:
    return [g for g in hw.gpus if g.vendor == "nvidia"]


def check_support(hw: HardwareDescriptor, backend: str, connector: str = "nixl",
                  override: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """None if disaggregated serving can run here, else the reason it cannot."""
    if backend != "vllm":
        return f"disaggregated serving needs vLLM, but the calibrated backend is {backend}"
    n = len(nvidia_gpus(hw))
    if n < 2:
        return f"disaggregated serving needs two NVIDIA GPUs; {n} visible"
    if override is None:
        if connector not in CONNECTORS:
            return f"unknown KV connector {connector!r}; known: {', '.join(CONNECTORS)}"
        pkg = CONNECTOR_PACKAGES.get(connector)
        if pkg and not connector_available(pkg):
            return f"the {connector} KV connector needs the `{pkg}` package (pip install {pkg})"
    return None


# --------------------------------------------------------------------------- candidate pairs


def _strip_power(cfg: Config) -> Config:
    return cfg.model_copy(update={"power_limit_w": None, "sm_clock_mhz": None})


def _fits(hw: HardwareDescriptor, gpu: GPUInfo, backend: BaseBackend, model: PreparedModel, cfg: Config) -> bool:
    from rigtune.memory import estimate

    one = hw.model_copy(update={"gpus": [gpu]})
    try:
        return estimate(one, model, cfg, backend.memory_model(one)).feasible
    except Exception as exc:  # no estimate for this config: let the launch decide
        logger.debug("no memory estimate for %s on GPU %d: %s", cfg.key(), gpu.index, exc)
        return True


def candidate_pairs(hw: HardwareDescriptor, backend: BaseBackend, model: PreparedModel, base: Config,
                    connector: str = "nixl", override: Optional[Dict[str, Any]] = None) -> List[DisaggSpec]:
    """Prefill/decode pool shapes to try, each checked against the memory of its own GPU."""
    gpus = nvidia_gpus(hw)
    if len(gpus) < 2:
        return []
    p_gpu, d_gpu = gpus[0], gpus[1]
    base = _strip_power(base)
    prefills = [base.model_copy(update={"batch": min(base.batch, PREFILL_POOL_MAX_SEQS), "prefill_budget": b})
                for b in PREFILL_POOL_BUDGETS]
    decodes = [base.model_copy(update={"batch": b, "prefill_budget": DECODE_POOL_BUDGET})
               for b in sorted({base.batch, DECODE_POOL_MAX_SEQS})]
    kv = kv_config(connector, override)
    out: List[DisaggSpec] = []
    for p in prefills:
        if not _fits(hw, p_gpu, backend, model, p):
            continue
        for d in decodes:
            if _fits(hw, d_gpu, backend, model, d):
                out.append(DisaggSpec(prefill=p, decode=d, prefill_gpu=p_gpu.index, decode_gpu=d_gpu.index,
                                      connector=connector, kv_transfer_config=kv))
    return out


def pool_splits(n: int) -> List[int]:
    """How many of n GPUs to give the prefill pool (the rest decode), for n >= 4: every split on 4 GPUs, and on
    more a quarter, half and three quarters."""
    if n < 4:
        return []
    if n == 4:
        return [1, 2, 3]
    q = max(1, n // 4)
    return sorted({q, n // 2, n - q})


def pool_candidates(hw: HardwareDescriptor, backend: BaseBackend, model: PreparedModel,
                    pair: DisaggSpec) -> List[DisaggSpec]:
    """kP + mD pools of a measured pair's configurations over every GPU (4 or more), each engine checked against
    the memory of its own GPU. None when the KV connector's config names an engine_id: every engine of a pool would
    share it, and a decode engine tells prefill engines apart by it."""
    gpus = nvidia_gpus(hw)
    out: List[DisaggSpec] = []
    if "engine_id" in (pair.kv_transfer_config or {}):
        return out
    for k in pool_splits(len(gpus)):
        pre, dec = gpus[:k], gpus[k:]
        if all(_fits(hw, g, backend, model, pair.prefill) for g in pre) and \
                all(_fits(hw, g, backend, model, pair.decode) for g in dec):
            out.append(pair.model_copy(update={
                "prefill_gpu": pre[0].index, "decode_gpu": dec[0].index,
                "prefill_gpus": [g.index for g in pre], "decode_gpus": [g.index for g in dec]}))
    return out


def with_decode_power(spec: DisaggSpec, setting: PowerSetting) -> DisaggSpec:
    return spec.model_copy(update={"decode": with_power(spec.decode, setting)})


# --------------------------------------------------------------------------- router

_REMOTE_DECODE = {
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "remote_engine_id": None,
    "remote_block_ids": None,
    "remote_host": None,
    "remote_port": None,
}


def prefill_request_body(body: Dict[str, Any]) -> Dict[str, Any]:
    """The request as the prefill engine should see it: compute KV, emit one token, keep the KV."""
    pre = dict(body)
    pre["kv_transfer_params"] = dict(_REMOTE_DECODE)
    pre["stream"] = False
    pre["max_tokens"] = 1
    if "max_completion_tokens" in pre:
        pre["max_completion_tokens"] = 1
    pre.pop("stream_options", None)
    return pre


def decode_request_body(body: Dict[str, Any], prefill_response: Dict[str, Any]) -> Dict[str, Any]:
    """The original request plus the KV handle the prefill engine returned."""
    dec = dict(body)
    kv = prefill_response.get("kv_transfer_params")
    if kv:
        dec["kv_transfer_params"] = kv
    return dec


def _urls(value: Any) -> List[str]:
    """A URL, a list of them, or a zero-arg callable returning either: as a list."""
    got = value() if callable(value) else value
    return [got] if isinstance(got, str) else list(got)


def create_pd_app(prefill_url: Any, decode_url: Any, profile: Optional[Profile] = None,
                  status_fn: Optional[Callable[[], Dict[str, Any]]] = None,
                  request_timeout: Optional[float] = None):
    """OpenAI-compatible front end that splits every completion across a prefill engine and a decode engine.
    `prefill_url` and `decode_url` may be a URL or a list of them (pools: kP + mD), or zero-arg callables returning
    either (so supervisor restarts update routes). With pools, the prefill engine is the one a Balancer picks for the
    prompt (its prefix cache counts, as for replicas), and the decode engine the one with the fewest in flight."""
    state: Dict[str, Any] = {"balancers": {}}

    def _prefill_url() -> str:
        return _urls(prefill_url)[0]

    def _decode_url() -> str:
        return _urls(decode_url)[0]

    def _balancer(phase: str, n: int) -> Balancer:
        """The phase's balancer, new when its pool changed size."""
        bal = state["balancers"].get(phase)
        if bal is None or len(bal.inflight) != n:
            bal = state["balancers"][phase] = Balancer(n)
        return bal

    @asynccontextmanager
    async def lifespan(_: Any):
        limits = httpx.Limits(max_connections=1024, max_keepalive_connections=128)
        state["client"] = httpx.AsyncClient(timeout=request_timeout, limits=limits)
        try:
            yield
        finally:
            await state["client"].aclose()

    app = FastAPI(title="rigtune (disaggregated prefill/decode)", lifespan=lifespan)

    def _err(msg: str, code: int = 502) -> JSONResponse:
        logger.warning("prefill/decode router: %s", msg)
        return JSONResponse({"error": {"message": msg, "type": "upstream_error"}}, status_code=code)

    @app.get("/health")
    async def health() -> JSONResponse:
        pre_urls, dec_urls = _urls(prefill_url), _urls(decode_url)
        body: Dict[str, Any] = {"status": "ok", "prefill": pre_urls[0] if len(pre_urls) == 1 else pre_urls,
                                "decode": dec_urls[0] if len(dec_urls) == 1 else dec_urls}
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
        """Each pool's engines: requests in flight, chosen, and (prefill) sent where the prefix was expected cached."""
        out: Dict[str, Any] = {}
        for phase, urls in (("prefill", _urls(prefill_url)), ("decode", _urls(decode_url))):
            snap = _balancer(phase, len(urls)).snapshot()
            for url, rep in zip(urls, snap["replicas"]):
                rep["url"] = url
            out[phase] = snap["replicas"]
        return JSONResponse(out)

    @app.get("/v1/models")
    async def models() -> Response:
        try:
            r = await state["client"].get(_decode_url() + "/v1/models")
        except httpx.HTTPError as exc:
            return _err(f"decode engine unavailable: {exc}")
        return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))

    async def _split(path: str, request: Request) -> Response:
        client: httpx.AsyncClient = state["client"]
        raw = await request.body()
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": {"message": "request body must be valid JSON",
                                           "type": "invalid_request_error"}}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": {"message": "request body must be a JSON object",
                                           "type": "invalid_request_error"}}, status_code=400)
        headers = {"X-Request-Id": request.headers.get("x-request-id") or uuid.uuid4().hex}
        if request.headers.get("authorization"):
            headers["Authorization"] = request.headers["authorization"]
        pre_urls, dec_urls = _urls(prefill_url), _urls(decode_url)
        pre_bal = _balancer("prefill", len(pre_urls))
        prompt = read_prompt(raw) if len(pre_urls) > 1 else Prompt()  # its prefix decides only among several
        p = pre_bal.choose(prompt)
        epoch = pre_bal.epoch(p)
        try:
            pre = await client.post(pre_urls[p] + path, json=prefill_request_body(body), headers=headers)
        except httpx.HTTPError as exc:
            return _err(f"prefill engine unavailable: {exc}",
                        504 if isinstance(exc, httpx.TimeoutException) else 502)
        finally:
            pre_bal.release(p)
        if pre.status_code != 200:
            logger.warning("prefill engine returned HTTP %d: %s", pre.status_code, pre.text[:300])
            return Response(content=pre.content, status_code=pre.status_code,
                            media_type=pre.headers.get("content-type"))
        try:
            pre_json = pre.json()
        except ValueError:
            return _err("prefill engine returned a non-JSON response")
        pre_bal.answered(p, prompt, epoch)  # that engine now holds the prompt's prefix
        dec_bal = _balancer("decode", len(dec_urls))
        d = dec_bal.choose(Prompt())
        try:
            req = client.build_request("POST", dec_urls[d] + path, json=decode_request_body(body, pre_json),
                                       headers=headers)
            up = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            dec_bal.release(d)
            return _err(f"decode engine unavailable: {exc}",
                        504 if isinstance(exc, httpx.TimeoutException) else 502)
        except BaseException:
            dec_bal.release(d)
            raise
        # Closed once, whether the stream ends, fails or is cancelled early; the decode slot with it.
        managed = ManagedResponse(up, on_close=lambda: dec_bal.release(d))
        if "text/event-stream" in up.headers.get("content-type", ""):
            return ClosingStreamingResponse(managed.iter_bytes(), close=managed.close, status_code=up.status_code,
                                            media_type="text/event-stream", background=BackgroundTask(managed.close))
        try:
            content = await managed.read()
        except httpx.HTTPError as exc:
            return _err(f"decode engine unavailable: {exc}",
                        504 if isinstance(exc, httpx.TimeoutException) else 502)
        return Response(content=content, status_code=up.status_code, media_type=up.headers.get("content-type"))

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _split("/v1/completions", request)

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        return await _split("/v1/chat/completions", request)

    return app


class ProcessServer:
    """Run a router (`python -m rigtune.router`) in its own process for a calibration trial.

    Not a thread: the load generator runs in the measuring process, and a router sharing its GIL
    caps the very throughput it is there to measure.
    """

    def __init__(self, kind: str, urls: Sequence[str], request_timeout: Optional[float] = None,
                 port: Optional[int] = None, log_path: Optional[Path] = None, prefills: int = 1):
        self.port = port or _free_ports(1)[0]
        self.argv = [sys.executable, "-m", "rigtune.router", kind, "--port", str(self.port)]
        if request_timeout is not None:
            self.argv += ["--timeout", str(request_timeout)]
        if kind == "pd" and prefills != 1:
            self.argv += ["--prefills", str(prefills)]
        self.argv += list(urls)
        self._proc: Optional[subprocess.Popen] = None
        # Keep the router's log next to the engines' when there is a log directory: its warnings are
        # the only record of why a request failed between the engines.
        self._log = open(log_path, "w+b") if log_path else tempfile.TemporaryFile()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 60.0) -> "ProcessServer":
        self._proc = subprocess.Popen(self.argv, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self._proc.poll() is None:
            try:
                httpx.get(self.url + "/health", timeout=1.0)
                return self
            except httpx.HTTPError:
                time.sleep(0.1)
        self._log.seek(0)
        tail = self._log.read().decode(errors="replace")[-800:]
        self.stop()
        raise RuntimeError(f"router failed to start: {tail}")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._log.close()


# --------------------------------------------------------------------------- processes


def _free_ports(n: int) -> List[int]:
    """n distinct free ports: sockets stay bound until all are allocated, so none repeats."""
    socks, ports = [], []
    try:
        for _ in range(n):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            socks.append(s)
            ports.append(s.getsockname()[1])
    finally:
        for s in socks:
            s.close()
    return ports


@dataclasses.dataclass
class PDProcesses:
    """A prefill engine and a decode engine, or pools of them (the first of each, then the rest)."""

    prefill: Process
    decode: Process
    more_prefills: List[Process] = dataclasses.field(default_factory=list)
    more_decodes: List[Process] = dataclasses.field(default_factory=list)

    @property
    def prefills(self) -> List[Process]:
        return [self.prefill, *self.more_prefills]

    @property
    def decodes(self) -> List[Process]:
        return [self.decode, *self.more_decodes]

    @property
    def prefill_url(self) -> str:
        return f"http://127.0.0.1:{self.prefill.port}"

    @property
    def decode_url(self) -> str:
        return f"http://127.0.0.1:{self.decode.port}"

    @property
    def prefill_urls(self) -> List[str]:
        return [f"http://127.0.0.1:{p.port}" for p in self.prefills]

    @property
    def decode_urls(self) -> List[str]:
        return [f"http://127.0.0.1:{p.port}" for p in self.decodes]

    def alive(self) -> bool:
        return all(p.alive() for p in (*self.prefills, *self.decodes))

    def wait_ready(self, timeout: float) -> bool:
        return all(p.wait_ready(timeout=timeout) for p in (*self.prefills, *self.decodes))

    def stop(self) -> None:
        for p in (*self.decodes, *self.prefills):
            try:
                p.stop()
            except Exception as exc:  # pragma: no cover
                logger.error("stop failed: %s", exc)


def _startup_error(pair: PDProcesses) -> str:
    """Why a pair or pool did not come up: the return codes and the first log tail that says anything."""
    pre = ",".join(str(p.returncode()) for p in pair.prefills)
    dec = ",".join(str(p.returncode()) for p in pair.decodes)
    tail = next((t for t in (p.tail_log(10) for p in (*pair.prefills, *pair.decodes)) if t), "")
    return f"engines failed to start (prefill rc={pre}, decode rc={dec})\n{tail}"


def launch_pair(backend: BaseBackend, spec: DisaggSpec, model: PreparedModel, log_dir: Optional[Path] = None,
                startup_timeout: float = 900.0, wait_ready: bool = True) -> Tuple[PDProcesses, Optional[str]]:
    """Start every prefill and decode engine on its GPU. Returns (processes, error message or None). With
    wait_ready=False it returns once all are created, for a caller that waits for them itself (DisaggSupervisor,
    so it can stop them while they start)."""
    roles = [("prefill", g, spec.prefill) for g in spec.prefill_pool] + [("decode", g, spec.decode)
                                                                        for g in spec.decode_pool]
    ports = _free_ports(2 * len(roles))  # an HTTP port and a KV side channel for each engine
    stamp = int(time.time())
    hp = backend.health_path
    one_each = len(roles) == 2
    started: List[Process] = []
    try:
        for k, (role, gpu, cfg) in enumerate(roles):
            port, side = ports[2 * k], ports[2 * k + 1]
            ls = backend.disagg_launch_spec(_strip_power(cfg), model, port, role, spec.kv_transfer_config, gpu, side)
            name = f"{stamp}_pd_{role}.log" if one_each else f"{stamp}_pd_{role}{gpu}.log"
            started.append(Process(ls, port, f"http://127.0.0.1:{port}{hp}",
                                   log_path=log_dir / name if log_dir else None).start())
    except BaseException:
        for p in started:  # no engine left running without its partners
            p.stop()
        raise
    n_pre = len(spec.prefill_pool)
    pair = PDProcesses(started[0], started[n_pre], more_prefills=started[1:n_pre], more_decodes=started[n_pre + 1:])
    if wait_ready and not pair.wait_ready(startup_timeout):
        err = _startup_error(pair)
        pair.stop()
        return pair, err
    return pair, None


class DisaggTrialRunner:
    """Measure a prefill/decode pair end to end through the router, with the unified driver."""

    def __init__(self, backend: BaseBackend, model: PreparedModel, hw: HardwareDescriptor, workload: Workload,
                 log_dir: Optional[Path] = None, startup_timeout: float = 900.0, request_timeout: float = 180.0,
                 power_for_gpu: Optional[Callable[[int], Any]] = None, power_settle_s: float = 2.0,
                 answers: bool = False, gate: Optional[Any] = None,
                 on_level: Optional[Callable[[int, list], None]] = None):
        self.backend = backend
        self.answers = answers  # record each level's AnswerStats (compare --verdict)
        self.gate = gate  # grades the pair's answers through the router (compare --check-answers)
        self.on_level = on_level  # given each level's requests as measured (compare --verdict)
        self.model = model
        self.hw = hw
        self.workload = workload
        self.log_dir = log_dir
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.power_for_gpu = power_for_gpu
        self.power_settle_s = power_settle_s

    def _hooks(self, spec: DisaggSpec):
        hooks = self.backend.workload_hooks(self.hw, self.model)
        if hooks.gpu_ids:  # energy is the whole system's: sample every engine's GPU
            hooks = dataclasses.replace(hooks, gpu_ids=[*spec.prefill_pool, *spec.decode_pool])
        return hooks

    def run(self, spec: DisaggSpec, stage: str) -> TrialResult:
        return self.sweep(spec, [setting_of(spec.decode)], stage)[0]

    def sweep(self, spec: DisaggSpec, settings: Sequence[PowerSetting], stage: str,
              progress: Optional[Callable] = None) -> List[TrialResult]:
        """Launch the pair once and measure it under each power setting of the decode GPU."""
        base = spec.model_copy(update={"decode": _strip_power(spec.decode), "prefill": _strip_power(spec.prefill)})
        pair, err = launch_pair(self.backend, base, self.model, self.log_dir, self.startup_timeout)
        if err:
            return [TrialResult(config=with_decode_power(base, s).decode, stage=stage, metrics=TrialMetrics(),
                                launched=False, error=err, disagg=with_decode_power(base, s)) for s in settings]
        router = None
        ctl = None
        results: List[TrialResult] = []
        try:
            router = ProcessServer("pd", [*pair.prefill_urls, *pair.decode_urls], request_timeout=self.request_timeout,
                                   log_path=(self.log_dir / f"{int(time.time())}_router.log") if self.log_dir
                                   else None, prefills=len(pair.prefill_urls)).start()
            # Two load-generator processes per engine of the larger pool: one Python client cannot drive several.
            clients = 2 * max(len(pair.prefill_urls), len(pair.decode_urls))
            hooks = self._hooks(base)
            from rigtune.calibrate.search import _point_workload  # sessions of their own per point, on one pair

            for i, s in enumerate(settings):
                variant = with_decode_power(base, s)
                if progress:
                    progress(stage, variant.decode, None)
                error: Optional[str] = None
                if not s.is_default and len(base.decode_pool) > 1:
                    error = "a decode power setting is measured on one decode engine, not a pool"
                elif not s.is_default:
                    if ctl is None and self.power_for_gpu is not None:
                        ctl = self.power_for_gpu(base.decode_gpu)
                    if ctl is None:
                        error = "power setting requested but no power controller is configured"
                    else:
                        try:
                            ctl.apply(s)
                            if self.power_settle_s > 0:
                                time.sleep(self.power_settle_s)
                        except Exception as exc:
                            error = f"power control unavailable: {exc}"
                elif ctl is not None and getattr(ctl, "applied", None) is not None:
                    ctl.restore()
                if error:
                    res = TrialResult(config=variant.decode, stage=stage, metrics=TrialMetrics(), error=error,
                                      disagg=variant)
                else:
                    try:
                        more: Dict[str, Any] = {"answers": True} if self.answers else {}  # if asked
                        if self.on_level is not None:
                            more["on_level"] = self.on_level
                        m = run_trial(router.url, hooks, _point_workload(self.workload, i, len(settings)), pid=None,
                                      request_timeout=self.request_timeout, clients=clients, **more)
                        res = TrialResult(config=variant.decode, stage=stage, metrics=m, disagg=variant,
                                          error=None if m.ok else m.failure_summary())
                        if self.gate is not None and m.ok:  # the pair is up and warm: grade it here
                            self.gate.record(router.url, hooks.model_name, variant.decode)
                    except Exception as exc:
                        logger.exception("disaggregated trial crashed")
                        res = TrialResult(config=variant.decode, stage=stage, metrics=TrialMetrics(), error=str(exc),
                                          disagg=variant)
                results.append(res)
                if progress:
                    progress(stage, variant.decode, res)
            return results
        finally:
            if ctl is not None and getattr(ctl, "applied", None) is not None:
                ctl.restore()
            if router is not None:
                router.stop()
            pair.stop()


# --------------------------------------------------------------------------- serving


class DisaggSupervisor:
    """Keep every engine alive; restart the pair or pools together, since the KV connector ties them."""

    def __init__(self, backend: BaseBackend, spec: DisaggSpec, model: PreparedModel, log_dir: Optional[Path] = None,
                 startup_timeout: float = 900.0, health_interval: float = 5.0, max_restarts: int = 5,
                 power: Optional[Any] = None):
        self.backend = backend
        self.spec = spec
        self.model = model
        self.log_dir = log_dir
        self.startup_timeout = startup_timeout
        self.health_interval = health_interval
        self.max_restarts = max_restarts
        self.power = power  # controller for the decode GPU, when the profile caps it
        self.power_error: Optional[str] = None
        self.pair: Optional[PDProcesses] = None
        self.restarts = 0
        self.last_error: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()  # as Supervisor._lock: held to create or stop the pair, not while it starts
        self._ready = False

    @property
    def prefill_url(self) -> str:
        assert self.pair is not None
        return self.pair.prefill_url

    @property
    def decode_url(self) -> str:
        assert self.pair is not None
        return self.pair.decode_url

    @property
    def prefill_urls(self) -> List[str]:
        assert self.pair is not None
        return self.pair.prefill_urls

    @property
    def decode_urls(self) -> List[str]:
        assert self.pair is not None
        return self.pair.decode_urls

    def start(self) -> None:
        if not self._launch():
            return  # stopped while starting
        with self._lock:
            if self._stop.is_set():
                return
            s = setting_of(self.spec.decode)
            if not s.is_default:
                if self.power is None:
                    self.power_error = "profile caps the decode GPU but no power controller was provided"
                else:
                    try:
                        self.power.apply(s)
                    except Exception as exc:
                        self.power_error = str(exc)
                        logger.warning("serving without the calibrated decode power setting: %s", exc)
            self._thread = threading.Thread(target=self._watch, name="rigtune-pd-supervisor", daemon=True)
            self._thread.start()

    def _launch(self) -> bool:
        """Start the pair and wait until both are ready. False when stop() came first: no engine is left running."""
        with self._lock:
            if self._stop.is_set():
                return False
            self._ready = False
            pair, _ = launch_pair(self.backend, self.spec, self.model, self.log_dir, self.startup_timeout,
                                  wait_ready=False)
            self.pair = pair
        ready = pair.wait_ready(self.startup_timeout)
        with self._lock:
            if self._stop.is_set():
                pair.stop()
                return False
            if not ready:
                err = _startup_error(pair)
                pair.stop()
                raise RuntimeError(err)
            self._ready = True
            self.last_error = None
            logger.info("prefill engines on GPUs %s (%s), decode engines on GPUs %s (%s)", self.spec.prefill_pool,
                        ", ".join(pair.prefill_urls), self.spec.decode_pool, ", ".join(pair.decode_urls))
            return True

    def healthy(self) -> bool:
        """One health poll: every engine alive and answering 2xx."""
        if self._stop.is_set() or self.pair is None or not self.pair.alive():
            return False
        try:
            with httpx.Client(timeout=5.0) as c:
                return all(200 <= c.get(u + self.backend.health_path).status_code < 300
                           for u in (*self.pair.prefill_urls, *self.pair.decode_urls))
        except httpx.HTTPError:
            return False

    def _watch(self) -> None:
        misses = 0
        while not self._stop.wait(self.health_interval):
            if self.healthy():
                misses = 0
                self._ready = True
                continue
            misses += 1
            alive = self.pair is not None and self.pair.alive()
            if misses >= MISSES_TOLERATED or not alive:
                self._ready = False
            if misses < MISSES_TOLERATED and alive:
                continue
            if self.restarts >= self.max_restarts:
                self.last_error = f"engine died and restart budget ({self.max_restarts}) exhausted"
                logger.error(self.last_error)
                return
            self.restarts += 1
            logger.warning("prefill/decode engines unhealthy; restart %d/%d", self.restarts, self.max_restarts)
            if self.pair is not None:
                self.pair.stop()
            if self._stop.wait(min(60.0, 2.0 ** self.restarts)):  # a shutdown during the backoff launches nothing
                return
            try:
                if not self._launch():
                    return
                misses = 0
            except Exception as exc:
                self.last_error = str(exc)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._ready = False
            if self.pair is not None:
                self.pair.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self.power is not None and getattr(self.power, "applied", None) is not None:
            try:
                self.power.restore()
            except Exception as exc:
                logger.error("power restore failed: %s (run `rigtune power reset`)", exc)

    def status(self) -> Dict[str, Any]:
        pair = self.pair
        return {
            "phases": "disaggregated",
            "backend": self.backend.name,
            "alive": bool(pair and pair.alive()),
            "ready": bool(self._ready and not self._stop.is_set() and pair and pair.alive()),
            "prefill": {"gpu": self.spec.prefill_gpu, "pid": pair.prefill.pid if pair else None,
                        "config": self.spec.prefill.key(),
                        **({"gpus": self.spec.prefill_pool, "pids": [p.pid for p in pair.prefills] if pair else []}
                           if len(self.spec.prefill_pool) > 1 else {})},
            "decode": {"gpu": self.spec.decode_gpu, "pid": pair.decode.pid if pair else None,
                       "config": self.spec.decode.key(),
                       **({"gpus": self.spec.decode_pool, "pids": [p.pid for p in pair.decodes] if pair else []}
                          if len(self.spec.decode_pool) > 1 else {})},
            "restarts": self.restarts,
            "last_error": self.last_error,
            "power": {
                "applied": (self.power.applied.label()
                            if self.power is not None and getattr(self.power, "applied", None) else None),
                "error": self.power_error,
            },
        }


# --------------------------------------------------------------------------- calibration


def _unified_reference(profile: Profile) -> Optional[TrialResult]:
    key = profile.config.key()
    matches = [r for r in profile.calibration_table  # not the open-loop rate check, which shares the key
               if r.ok and r.config.key() == key and r.disagg is None and not r.metrics.open_loop]
    return max(matches, key=lambda r: r.metrics.tok_s) if matches else None


def _fallback(base: Profile, phases: str, reason: str) -> Profile:
    if phases == "disaggregated":
        raise RuntimeError(f"--phases disaggregated is not possible here: {reason}")
    out = base.model_copy(deep=True)
    out.phases = phases
    out.notes = list(base.notes) + [f"--phases {phases}: {reason}; serving unified"]
    return out


def calibrate_disaggregated(
    hw: HardwareDescriptor,
    spec: Any,
    objective: str,
    base: Profile,
    reg: Dict[str, BaseBackend],
    workload: Optional[Workload] = None,
    constraints: Optional[Constraints] = None,
    phases: str = "disaggregated",
    connector: str = "nixl",
    kv_override: Optional[Dict[str, Any]] = None,
    progress: Optional[Callable] = None,
    runner: Optional[Any] = None,
    power_mode: str = "off",
    power_controller: Optional[Any] = None,
    log_dir: Optional[Path] = None,
) -> Profile:
    """Measure prefill/decode pairs built around the unified winner, then decide.

    `phases="disaggregated"` serves the best pair even if unified measured faster (the note says so);
    `phases="auto"` keeps whichever wins under the objective.
    """
    from rigtune.calibrate.workload import get_workload

    if phases not in ("disaggregated", "auto"):
        raise ValueError("calibrate_disaggregated needs phases 'disaggregated' or 'auto'")
    # The unified search's --min-requests holds for the pairs' measurements too.
    workload = with_minimum_requests(workload or get_workload(base.workload),
                                     int(base.options["samples"]) if "samples" in base.options else None)
    constraints = constraints or Constraints(ttft_ceiling_ms=workload.ttft_ceiling_ms,
                                             tpot_ceiling_ms=workload.tpot_ceiling_ms)
    reason = check_support(hw, base.backend, connector, kv_override)
    if reason:
        return _fallback(base, phases, reason)
    backend = reg[base.backend]
    model = base.prepared_all.get(base.backend) or base.prepared
    if model is None:
        return _fallback(base, phases, "the unified profile has no prepared model")
    pairs = candidate_pairs(hw, backend, model, base.config, connector, kv_override)
    if not pairs:
        return _fallback(base, phases, "no prefill/decode pair fits in the two GPUs' memory")
    # Refused only now, when pairs will really be measured: each fallback above serves the unified profile, which
    # carried out what was asked. resolve_profile refuses it before calibrating where it can tell.
    if base.eval_set is not None:
        raise RuntimeError("final accuracy certification is not supported for disaggregated layouts; "
                           "use --phases unified")
    if int(base.options.get("rounds", "1")) != 1:
        raise RuntimeError("repeated confirmation rounds are supported for --phases unified only")

    if runner is None:
        from rigtune.power import controller_for

        runner = DisaggTrialRunner(backend, model, hw, workload, log_dir=log_dir,
                                   power_for_gpu=(lambda i: power_controller or controller_for(i))
                                   if power_mode != "off" else None)
    from rigtune.pairing import redact_trial
    t0 = time.monotonic()
    results: List[TrialResult] = []
    for p in pairs:
        if progress:
            progress("pd", p.decode, None)
        res = redact_trial(runner.run(p, "pd"), model.spec_paths)  # before progress, the table or a note shows it
        results.append(res)
        if progress:
            progress("pd", p.decode, res)
    best, _ = pick(results, objective, constraints)
    if best is None:
        errors = "; ".join(sorted({(r.error or "failed").splitlines()[0] for r in results}))
        return _fallback(base, phases, f"every disaggregated trial failed ({errors})")

    notes: List[str] = [f"disaggregated: tried {len(pairs)} prefill/decode pairs on GPUs "
                        f"{pairs[0].prefill_gpu} (prefill) and {pairs[0].decode_gpu} (decode)"]
    pools = pool_candidates(hw, backend, model, best.disagg) if best.disagg is not None else []
    if pools:  # 4+ GPUs: the best pair's configurations as pools over every GPU
        for p in pools:
            if progress:
                progress("pd", p.decode, None)
            res = redact_trial(runner.run(p, "pd-pools"), model.spec_paths)
            results.append(res)
            if progress:
                progress("pd", p.decode, res)
        best, _ = pick(results, objective, constraints)
        notes.append("disaggregated pools: tried " + ", ".join(
            f"{len(p.prefill_pool)}P+{len(p.decode_pool)}D" for p in pools) + " of the best pair's configurations")
    if power_mode != "off" and best.disagg is not None and len(best.disagg.decode_pool) > 1:
        notes.append("decode-GPU power stage skipped: it measures one decode engine, and the best is a pool")
    elif power_mode != "off":
        from rigtune.power import candidate_points, controller_for

        sweep = getattr(runner, "sweep", None)
        try:
            ctl = power_controller or controller_for(best.disagg.decode_gpu)
            points = candidate_points(ctl.capabilities(), power_mode)
        except Exception as exc:
            points, sweep = [], None
            notes.append(f"decode-GPU power stage skipped: {exc}")
        if sweep is not None and len(points) > 1:
            results += [redact_trial(r, model.spec_paths)
                        for r in sweep(best.disagg, points, "pd-power", progress=progress)]
            best, _ = pick(results, objective, constraints)
            notes.append(f"decode-GPU power setting: {setting_of(best.config).label()}")

    ref = _unified_reference(base)
    chosen, pool = best, results
    if ref is not None:
        winner, _ = pick([ref] + results, objective, constraints)
        if phases == "auto":
            chosen, pool = winner, [ref] + results
    refusal = strict_refusal(chosen, pool, objective, constraints, "prefill/decode layout")
    if refusal:  # under auto a unified engine that meets them is served instead
        raise RuntimeError(refusal)
    if ref is not None:
        d, u = best.metrics, ref.metrics
        gain = (d.tok_s - u.tok_s) / u.tok_s * 100 if u.tok_s else 0.0
        verdict = "disaggregated wins" if winner.disagg is not None else "unified wins"
        what = "best pair" if len(best.disagg.prefill_pool) + len(best.disagg.decode_pool) == 2 else (
            f"best pools ({len(best.disagg.prefill_pool) + len(best.disagg.decode_pool)} GPUs; the unified engine runs "
            "on one)")
        notes.append(f"{what} {best.disagg.key()}: {d.tok_s:.0f} tok/s ({gain:+.1f}% vs unified "
                     f"{u.tok_s:.0f}); {verdict} under {objective}")
    elapsed = time.monotonic() - t0

    out = base.model_copy(deep=True)
    out.phases = phases
    out.power_mode = power_mode
    out.calibration_table = list(base.calibration_table) + results
    out.calibration_trials = base.calibration_trials + len(results)
    out.calibration_seconds = base.calibration_seconds + elapsed
    if chosen.disagg is not None:
        out.disagg = chosen.disagg
        out.config = chosen.disagg.decode
        from rigtune.pairing import redact_paths
        launch = backend.disagg_launch_spec(chosen.disagg.decode, model, 0, "decode",
                                            chosen.disagg.kv_transfer_config, chosen.disagg.decode_gpu, 0)
        # (a pool's: the first decode engine's)
        # Shown and saved: a local draft directory appears under its alias, as in the unified profile.
        out.launch_args = [redact_paths(arg, model.spec_paths) for arg in launch.args]
        out.served_concurrency = capacity_level(chosen, objective, constraints) or ranked_level(chosen, pool,
                                                                                               objective, constraints)
    else:
        notes.append("auto: serving unified, which measured better")
    if chosen.disagg is not None and constraints is not None and constraints.arrival_rate is not None:
        notes.append(f"the rate check measured the unified pick at {constraints.arrival_rate:g} req/s; the "
                     f"disaggregated engines served were not re-measured at that rate, and record no idle tail")
    out.notes = list(base.notes) + notes
    return out
