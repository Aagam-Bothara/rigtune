"""Backend interface (spec section 3) plus the subprocess wrapper every backend uses."""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, ContextManager, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import httpx

from rigtune.memory import HOST_TIER_RESERVE, MemoryModel
from rigtune.models import (
    Config,
    HardwareDescriptor,
    ModelSpec,
    PreparedModel,
    flag_name,
    is_flags_file_flag,
    is_trust_remote_code_flag,
)

logger = logging.getLogger(__name__)


@dataclass
class LlmtraceHooks:
    """How the calibration driver should talk to (and measure) this backend."""

    completions_path: str = "/v1/completions"
    # Session files are replayed as messages, so the engine applies its own chat template and turn n+1 starts with
    # exactly the bytes it rendered for turn n.
    chat_path: str = "/v1/chat/completions"
    health_path: str = "/health"
    models_path: str = "/v1/models"
    stream_usage: bool = True  # backend reports usage in the final stream chunk when asked
    model_name: Optional[str] = None  # value to put in the "model" field of requests
    tokenizer_id: Optional[str] = None  # HF id whose tokenizer counts tokens when usage is absent
    tokenizer_revision: Optional[str] = None  # the model's pinned revision, so its tokenizer is the one counted with
    gpu_ids: List[int] = field(default_factory=list)  # NVML indices llmtrace should sample
    process_memory: bool = False  # sample RSS of the backend process (CPU backends)
    # Prometheus endpoint with prefix-cache counters (vLLM), read around each level of a session file whose replies
    # carry no cached-token counts.
    metrics_path: Optional[str] = None
    # A trial with a KV-cache tier (Config.kv_tier): record where cached tokens came from and time to first
    # token on returning turns. Set by the trial runner; off for every other trial, whose metrics stay put.
    tier_report: bool = False
    # The request field asking the engine to split each reply's cached tokens by tier (SGLang's
    # return_cached_tokens_details, BaseBackend.tier_details_field), set with tier_report.
    tier_details_field: Optional[str] = None
    # Extra HTTP headers sent to the server (e.g. Authorization for external OpenAI endpoints); never logged/saved.
    headers: Dict[str, str] = field(default_factory=dict)
    # Forwarded to AutoTokenizer.from_pretrained when the model repo carries custom tokenizer code.
    trust_remote_code: bool = False


@dataclass
class LaunchSpec:
    args: List[str]
    env: Dict[str, str] = field(default_factory=dict)
    cwd: Optional[str] = None
    # Machine-local settings for this launch, such as a cache directory: set only where neither the caller's
    # environment nor `env` already sets the variable, and never recorded. Profiles, verdicts and the golden launch
    # commands carry `env` alone, so no local path reaches them and a setting here changes no configuration.
    runtime_env: Dict[str, str] = field(default_factory=dict)
    shown: Optional[str] = None  # the command as a log may print it, when its arguments hold a secret (recipes.py)
    # Steps that write what the launch reads (an MoE table set staged into its folder: rigtune.moe_tables.stage),
    # run by Process.start before the engine is spawned, so every way of launching a spec runs them and rendering a
    # spec to show it writes nothing. Never recorded.
    prestart: List[Callable[[], object]] = field(default_factory=list)


# An optional trial guard must own the private group even if interrupted during launch.
_trial_launch: ContextVar[Callable[[Process], ContextManager]] = ContextVar("trial_launch", default=nullcontext)


class LaunchPrepError(OSError):
    """A LaunchSpec.prestart step failed (staging an MoE table set): nothing was spawned. An OSError, so every caller
    that treats a failed start as one still does; one that can say more names it."""


class Process:
    """A launched backend server: subprocess + readiness probe + logs."""

    def __init__(self, spec: LaunchSpec, port: int, health_url: str, log_path: Optional[Path] = None):
        self.spec = spec
        self.port = port
        self.health_url = health_url
        self.log_path = log_path
        self._proc: Optional[subprocess.Popen] = None
        self.before_reap: Optional[Callable[[bool], None]] = None
        self._log_fh = None
        self.started_at: Optional[float] = None
        self.ready_at: Optional[float] = None
        self.log_start = 0  # bytes in the log before this launch: a restart, or a later serve, appends to it

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc else None

    def start(self) -> "Process":
        for step in self.spec.prestart:  # before anything is spawned: a failed step starts nothing
            try:
                step()
            except Exception as exc:  # noqa: BLE001  its own message may name private paths: only its kind
                raise LaunchPrepError(f"staging the MoE kernel table failed ({type(exc).__name__})") from exc
        env = dict(os.environ)
        env.update(self.spec.env)
        for name, value in self.spec.runtime_env.items():
            if name in env:  # the caller's own setting, or the configuration's, wins
                continue
            if name.endswith(("_DIR", "_ROOT", "_BASE")):  # a directory: created now, or left to the engine
                try:
                    Path(value).mkdir(parents=True, exist_ok=True)
                except OSError as exc:  # a read-only home: the engine keeps its own default rather than fail
                    logger.warning("%s not set: %s could not be created (%s); the engine uses its default",
                                   name, value, exc)
                    continue
            env[name] = value
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_start = self.log_size()
            self._log_fh = open(self.log_path, "ab")
            stdout = self._log_fh
        else:
            stdout = subprocess.DEVNULL
        logger.info("launch: %s", self.spec.shown if self.spec.shown is not None else " ".join(self.spec.args))
        kwargs = {}
        if sys.platform != "win32":
            kwargs["start_new_session"] = True  # own process group so we can kill children
        try:
            with _trial_launch.get()(self):
                self._proc = subprocess.Popen(
                    self.spec.args,
                    env=env,
                    cwd=self.spec.cwd,
                    stdout=stdout,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    **kwargs,
                )
        except BaseException:
            self.close_log()
            raise
        self._reaped = False
        self.started_at = time.monotonic()
        return self

    def alive(self) -> bool:
        return self._proc is not None and self.returncode() is None

    def returncode(self) -> Optional[int]:
        if self._proc is None:
            return None
        if self.before_reap is not None:
            # Only a capped Linux child has a watchdog. An exited, unreaped
            # leader pins its PID until the watchdog has relinquished the group.
            try:
                status = os.waitid(os.P_PID, self._proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                self.before_reap(False)  # ownership already lost: never signal this PID
            else:
                if status is None:
                    return None  # poll() here could reap a child that just exited
                self.before_reap(True)
            self._reaped = True  # the final group signal precedes Popen's waitpid
            self.before_reap = None
        return self._proc.poll()

    def _wait(self, timeout: float) -> None:
        if self.before_reap is None:
            self._proc.wait(timeout=timeout)
            return
        end = time.monotonic() + timeout
        while self.alive():
            left = end - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired("engine", timeout)
            time.sleep(min(0.02, left))

    def wait_ready(self, timeout: float = 600.0, poll: float = 1.0) -> bool:
        deadline = time.monotonic() + timeout
        with httpx.Client(timeout=5.0) as client:
            while time.monotonic() < deadline:
                if not self.alive():
                    logger.error("backend exited during startup (rc=%s); see %s", self.returncode(), self.log_path)
                    return False
                try:
                    r = client.get(self.health_url)
                    if 200 <= r.status_code < 300:  # a 404 or 503 is an engine that is not serving yet
                        self.ready_at = time.monotonic()
                        return True
                except httpx.HTTPError:
                    pass
                time.sleep(poll)
        logger.error("backend not ready after %.0fs; see %s", timeout, self.log_path)
        return False

    def gone(self) -> bool:
        """Whether nothing of this launch is left: the server, and every process still in its group (an engine's
        workers, which hold its memory and are signalled with it in stop(), not waited for). Only then is all its
        memory the kernel's again. True for one never started."""
        if self._proc is None:
            return True
        if self.alive():
            return False
        if sys.platform == "win32":
            return True
        try:
            os.killpg(self._proc.pid, 0)  # own session: group id == server pid
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return False

    def stop(self, grace: float = 15.0) -> None:
        try:
            if self._proc is None:
                return
            if self.alive():
                try:
                    if sys.platform != "win32":
                        os.killpg(self._proc.pid, signal.SIGTERM)  # own session: group id == server pid
                    else:
                        self._proc.terminate()
                except Exception:
                    pass
                try:
                    self._wait(grace)
                except subprocess.TimeoutExpired:
                    try:
                        if sys.platform != "win32":
                            os.killpg(self._proc.pid, signal.SIGKILL)
                        else:
                            self._proc.kill()
                    except Exception:
                        pass
                    try:
                        self._wait(10)
                    except subprocess.TimeoutExpired:
                        logger.warning("backend pid %s did not exit after SIGKILL", self._proc.pid)
            if sys.platform != "win32" and not getattr(self, "_reaped", False):
                # The server can be gone while its children are not: a vLLM API server that died leaves
                # VLLM::EngineCore holding the GPU, and every later trial then sees less memory. The
                # children share the server's process group, so reap whatever is left of it.
                try:
                    os.killpg(self._proc.pid, signal.SIGKILL)
                except OSError:
                    pass
            self._reaped = True
        finally:
            self.close_log()

    def close_log(self) -> None:
        fh = self._log_fh
        self._log_fh = None
        if fh is not None:
            fh.close()

    def log_size(self) -> int:
        """Bytes in the log so far: where log_since starts reading the lines written after this point."""
        try:
            return self.log_path.stat().st_size if self.log_path else 0
        except OSError:
            return 0

    def log_since(self, offset: int) -> str:
        """The log written from byte `offset` on; "" without a log."""
        if not self.log_path:
            return ""
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(offset)
                return fh.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def launch_log(self) -> str:
        """What this launch wrote to the log, not the launches appended before it."""
        return self.log_since(self.log_start)

    def tail_log(self, n: int = 40) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        try:
            lines = self.log_path.read_text(errors="replace").splitlines()
            return "\n".join(lines[-n:])
        except OSError:
            return ""


CTX_GRID = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
CTX_GRID_WIDTH = 3  # sizes tried per calibration: the smallest that fits the workload and the next two


def ctx_grid(max_pos: int, min_ctx: int = 0) -> List[int]:
    """Context lengths to try: the three smallest standard sizes that fit the model and hold the workload.

    Returns [] if the model cannot hold `min_ctx` at all.
    """
    if min_ctx > max_pos:
        return []
    grid = [c for c in CTX_GRID if min_ctx <= c <= max_pos]
    if not grid:
        # Workload needs more than the largest standard size that fits: use the model max.
        grid = [max_pos]
    return grid[:CTX_GRID_WIDTH]


# Engine flags (vLLM and SGLang spellings) that name a repository, or a revision of one, to load: a model,
# tokenizer, config, generation config or draft model.
_REPO_FLAGS = ("model", "model_path", "tokenizer", "tokenizer_path", "hf_config_path", "generation_config",
               "speculative_config", "speculative_draft_model_path", "speculative_model", "draft_model")
_REVISION_FLAGS = ("revision", "code_revision", "tokenizer_revision", "speculative_draft_model_revision",
                   "speculative_model_revision")
_SPEC_REPO_KEYS = ("model", "draft_model", "speculative_model")
_SPEC_REVISION_KEYS = ("revision", "code_revision", "tokenizer_revision")


def _points_elsewhere(key: str, value: object, model: PreparedModel) -> bool:
    """Whether an extra flag can make a launch load a repository other than the user's own: one of _REPO_FLAGS or
    _REVISION_FLAGS, or an abbreviation of one (argparse expands those), naming another id, path or revision. A flag
    naming the user's own repository or revision does not, nor does a speculative config that names neither a model
    nor a revision (ngram, suffix, the checkpoint's own MTP head). A key that carries its value or a sub-key
    ("tokenizer=...", "speculative_config.model") counts whenever its flag is one of them."""
    norm = flag_name(key)
    if len(norm) < 3:
        return False
    is_repo = any(flag.startswith(norm) for flag in _REPO_FLAGS)
    is_revision = any(flag.startswith(norm) for flag in _REVISION_FLAGS)
    if not (is_repo or is_revision):
        return False
    if "=" in str(key) or "." in str(key):
        return True
    own = {str(p).strip().lower() for p in (model.spec.hf_id, model.hf_path) if p}
    own_revision = (model.spec.revision or "").strip().lower()
    if isinstance(value, str):
        text = value.strip().lower()
        if is_revision and not is_repo:
            return text != own_revision
        if text in own or (norm == "generation_config" and text in ("auto", "vllm")):
            return False
    if norm == "speculative_config":
        payload = value
        if isinstance(value, str):
            try:
                payload = json.loads(value)
            except ValueError:
                return True
        if not isinstance(payload, dict):
            return True
        named = [payload.get(k) for k in _SPEC_REPO_KEYS if payload.get(k)]
        revisions = [payload.get(k) for k in _SPEC_REVISION_KEYS if payload.get(k)]
        return (any(str(n).strip().lower() not in own for n in named)
                or any(str(r).strip().lower() != own_revision for r in revisions))
    return value is not None and value is not False


def remote_code_allowed(cfg: Config, model: PreparedModel) -> bool:
    """Whether a launch passes --trust-remote-code. The opt-in (ModelSpec.trust_remote_code: the user's flag, or
    their own seed command's) covers the repository the user named, never one rigtune or a config chose: not a
    pre-quantized checkpoint from another uploader (PreparedModel.hf_paths), not a speculative draft model from
    another repository (which an engine may load with the target's setting), and not an extra flag that points the
    launch at another draft or tokenizer. Such a launch goes without the flag, and fails as a trial if that
    repository needs its own code."""
    if not model.spec.trust_remote_code or model.hf_paths.get(cfg.quant):
        return False
    if any(_points_elsewhere(k, v, model) for k, v in cfg.extra.items()):
        return False
    if cfg.spec_decode:
        from rigtune import speculative

        if speculative.parse(cfg.spec_decode)[1] is not None:
            return False
    return True


def _looks_like_an_option(value: str) -> bool:
    """A value that starts with "-" and is not a number (a negative number stays a separate value)."""
    if not value.startswith("-"):
        return False
    try:
        float(value)
    except ValueError:
        return True
    return False


def render_extra(extra: Dict[str, object], skip: Tuple[str, ...] = (), attach: bool = True) -> List[str]:
    """Extra launch flags. `True` renders as a bare flag; `False` and None are dropped. --trust-remote-code (any
    spelling) is never taken from them: it comes from ModelSpec.trust_remote_code alone (remote_code_allowed). A
    value that looks like an option ("--trust-remote-code" given as some flag's value) is attached, `--flag=value`,
    so the engine's parser never reads it as an option of its own (`attach`; off for llama.cpp, whose parser is not
    argparse). --config, which reads more flags from a file, is never rendered."""
    out: List[str] = []
    for k, v in extra.items():
        if k in skip or v is None or v is False or is_trust_remote_code_flag(k) or is_flags_file_flag(k):
            continue
        flag = f"--{k.replace('_', '-')}"
        if v is True:
            out.append(flag)
        elif attach and _looks_like_an_option(str(v)):
            out.append(f"{flag}={v}")  # attached, so a value can never be read as an option of its own
        else:
            out += [flag, str(v)]
    return out


def free_port(preferred: Optional[int] = None) -> int:
    if preferred:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", preferred))
                return preferred
            except OSError:
                pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@runtime_checkable
class Backend(Protocol):
    name: str

    def available(self, hw: HardwareDescriptor) -> bool: ...

    def supports(self, hw: HardwareDescriptor, model: ModelSpec) -> bool: ...

    def prepare(self, model: ModelSpec, hw: HardwareDescriptor, quants: Optional[List[str]] = None) -> PreparedModel: ...

    def memory_model(self, hw: HardwareDescriptor) -> MemoryModel: ...

    def estimate_memory(self, cfg: Config, model: PreparedModel, hw: HardwareDescriptor) -> int: ...

    def candidate_configs(self, hw: HardwareDescriptor, model: PreparedModel, min_ctx: int = 0) -> List[Config]: ...

    def launch_spec(self, cfg: Config, model: PreparedModel, port: int) -> LaunchSpec: ...

    def launch(self, cfg: Config, model: PreparedModel, port: int, log_path: Optional[Path] = None) -> Process: ...

    def workload_hooks(self, hw: HardwareDescriptor, model: PreparedModel) -> LlmtraceHooks: ...

    def default_config(self, hw: HardwareDescriptor, model: PreparedModel, min_ctx: int = 0) -> Config: ...

    def version(self, hw: HardwareDescriptor) -> Optional[str]: ...


class BaseBackend:
    """Shared plumbing. Concrete backends override the abstract-ish methods."""

    name: str = "base"
    runtime_workspace_bytes: int = 1024 * 1024 * 1024
    # Launch with the engine's flag for per-request cached-token counts. Fixed when the registry is built, from the
    # workload (registry(report_reuse=...)): only session files ask for it, so no other launch arguments change.
    report_reuse: bool = False

    def available(self, hw: HardwareDescriptor) -> bool:
        return hw.backend_available(self.name)

    def version(self, hw: HardwareDescriptor) -> Optional[str]:
        return hw.backend_version(self.name)

    def memory_model(self, hw: HardwareDescriptor) -> MemoryModel:
        raise NotImplementedError

    def facts(self, refresh: bool = False):
        """What the installed engine says it offers (rigtune.backends.facts.EngineFacts), asked once per install, or
        None: no probe for this backend, probing off, or the engine not found. `refresh` asks again."""
        return None

    def calibrated_memory(self, hw: HardwareDescriptor, kv_tokens_fn, device: str,
                          hybrid_fn=None, full_kv_fn=None, extra_weights_fn=None,
                          extra_layers_fn=None) -> MemoryModel:
        """MemoryModel using this machine's fitted workspace/margin when `rigtune memory-report --apply` ran.

        `hybrid_fn` (Config, ArchInfo) -> memory.HybridKV is given only by backends whose hybrid-attention KV
        rules were read from the engine's source; `full_kv_fn` ArchInfo -> reason, by those that keep a full
        KV cache on every layer of some hybrid layouts."""
        from rigtune.hardware import hardware_hash
        from rigtune.memcal import margin_override, workspace_override
        from rigtune.memory import DEFAULT_MARGIN_FRACTION

        hh = hardware_hash(hw)
        ws = workspace_override(hh, self.name)
        mf = margin_override(hh, self.name)
        return MemoryModel(
            runtime_workspace=ws if ws is not None else self.runtime_workspace_bytes,
            kv_tokens_fn=kv_tokens_fn,
            device=device,
            margin_fraction=mf if mf is not None else DEFAULT_MARGIN_FRACTION,
            calibrated=ws is not None or mf is not None,
            hybrid_fn=hybrid_fn,
            full_kv_fn=full_kv_fn,
            extra_weights_fn=extra_weights_fn,
            extra_layers_fn=extra_layers_fn,
        )

    def estimate_memory(self, cfg: Config, model: PreparedModel, hw: HardwareDescriptor) -> int:
        from rigtune.memory import estimate

        return estimate(hw, model, cfg, self.memory_model(hw)).total

    def materialize(self, model: PreparedModel, quants: List[str]) -> PreparedModel:
        """Download / convert weights for the quants the planner kept. Default: nothing to do."""
        return model

    def prefill_variants(self, cfg: Config) -> List[Config]:
        """Configs differing from `cfg` only in the prefill knob. Default: this backend has none."""
        return []

    def disagg_launch_spec(self, cfg: Config, model: PreparedModel, port: int, role: str,
                           kv_transfer_config: dict, gpu_index: int, side_channel_port: int) -> LaunchSpec:
        """Launch one engine of a disaggregated prefill/decode pair."""
        raise NotImplementedError(f"{self.name} does not support disaggregated prefill/decode")

    # ---- optional search dimensions (default: this backend offers none)

    supports_tp: bool = False

    def supported_quants(self, hw: HardwareDescriptor) -> List[str]:
        """Every weight precision this backend could run on `hw` (what --quant filters)."""
        return []

    def kv_dtypes(self, hw: HardwareDescriptor) -> List[str]:
        """Quantized KV-cache types worth trying on `hw`."""
        return []

    def batch_ladder(self) -> Tuple[int, ...]:
        """Batch sizes, smallest first, that a smaller KV cache may let the search step up to."""
        return ()

    def prefix_variants(self, cfg: Config) -> List[Config]:
        """Prefix-cache settings to try when the workload's prompts share a prefix."""
        return []

    def spec_variants(self, cfg: Config, model: PreparedModel, hw: Optional[HardwareDescriptor] = None,
                      all_methods: bool = False, min_batch: Optional[int] = None) -> List[Config]:
        """Speculative-decoding settings to try. `hw` lets a backend leave memory for a second model, and
        `all_methods` (--speculative all) adds the methods that have not run on hardware yet. `min_batch`, the
        workload's busiest level, lets a checkpoint's own MTP head that does not fit at `cfg`'s batch be tried at a
        smaller one that still covers it (own_head_fit); no other method changes the batch."""
        return []

    def spec_notes(self, cfg: Config, model: PreparedModel, hw: Optional[HardwareDescriptor] = None,
                   all_methods: bool = False, min_batch: Optional[int] = None) -> List[str]:
        """Notes for the profile about what spec_variants did with the same arguments: an MTP setting tried at a
        smaller batch, or not tried because it fits at none. Default: none."""
        return []

    def own_head_fit(self, variants: List[Config], model: PreparedModel, hw: HardwareDescriptor,
                     min_batch: Optional[int]) -> Tuple[List[Config], List[str]]:
        """The MTP `variants` the planner fits, each at its own batch or else at the largest batch that fits and is
        at least `min_batch` (the workload's busiest level, so every level can still be measured), with a note
        either way. Without `min_batch` nothing is lowered. On a 24 GB card Qwen3.5-9B in bf16 misses at vLLM's
        smallest grid batch (16) by 0.7 GB and fits at 8, so without this the head could never be tried there."""
        from rigtune.memory import estimate

        mm = self.memory_model(hw)

        def fits(c: Config) -> bool:
            try:
                return estimate(hw, model, c, mm).feasible
            except Exception:
                return False

        out: List[Config] = []
        notes: List[str] = []
        for v in variants:
            if fits(v):
                out.append(v)
                continue
            low, high, best = max(1, min_batch or 0), v.batch - 1, None
            while min_batch and low <= high:  # feasibility only falls as the batch grows
                mid = (low + high) // 2
                if fits(v.model_copy(update={"batch": mid})):
                    best, low = mid, mid + 1
                else:
                    high = mid - 1
            if best is not None:
                out.append(v.model_copy(update={"batch": best}))
                notes.append(f"{v.backend} {v.spec_decode} does not fit at batch {v.batch}; tried at batch {best}, the "
                             f"largest that fits and covers the workload's {min_batch} users")
            else:
                floor = f" or at any batch down to the workload's {min_batch} users" if min_batch else ""
                notes.append(f"{v.backend} {v.spec_decode} not tried: the planner does not fit it at batch "
                             f"{v.batch}{floor}")
        return out, notes

    def config_refusal(self, cfg: Config, model: PreparedModel) -> Optional[str]:
        """A model-dependent restriction, enforced at search and launch boundaries."""
        return None

    def kernels_refusal(self, cfg: Config, hw: HardwareDescriptor) -> Optional[str]:
        """Why this engine would refuse `cfg`'s kernel settings on this machine, where a rule read in its source says
        so and config_refusal, which does not see the card, could not. Default: no rule."""
        return None

    def kernels_same_as_default(self, cfg: Config, hw: HardwareDescriptor) -> Optional[str]:
        """Why `cfg`'s kernel settings are what this engine does anyway, so trying them would measure nothing; None
        when they are a change, or when no rule says. Default: no rule."""
        return None

    def known_failure(self, cfg: Config) -> Optional[str]:
        """Why `cfg` is expected to fail at start-up or under load, so the search does not try it. Default: never."""
        return None

    def launch_note(self) -> Optional[str]:
        """Something in the environment the engines inherit that will stop every launch of this backend, said once at
        the start of a calibration (nothing is refused for it: the launches would fail on their own). Default: nothing."""
        return None

    def text_only_refusal(self) -> Optional[str]:
        """Why a multimodal model whose multimodal profiling failed at start-up cannot be retried serving its language
        model alone (Config.text_only), or None when it can. Default: this backend has no such mode."""
        return f"rigtune has no text-only launch for {self.name}"

    # ---- KV-cache tier (--kv-tier; default: this backend offers none)

    def tier_refusal(self, cfg: Config, model: PreparedModel) -> Optional[str]:
        """Why `cfg` cannot get a host-RAM KV-cache tier (Config.kv_tier), or None when it can. The engines'
        rules are read from their source; a backend without them offers no tier."""
        return f"{self.name} has no KV-cache tier"

    def tier_disk_refusal(self) -> Optional[str]:
        """Why no disk tier can sit behind the host one (under rigtune.kvtier.trial_dir), or None when it can.
        A disk tier is offered only where the engine bounds its size."""
        return f"{self.name} has no disk tier"

    def tier_host_cap(self) -> Optional[int]:
        """Host bytes the engine can give a tier at most, beyond the planner's budget (vLLM: /dev/shm)."""
        return None

    def tier_host_reserve(self) -> int:
        """Host RAM the tier must leave free: the planner's reserve, or more where the engine checks it."""
        return HOST_TIER_RESERVE

    def tier_check(self, cfg: Config, model: PreparedModel, host_bytes: int) -> Tuple[Optional[str], int]:
        """(tier_refusal, tier_host_need where there is none), from one look at the model: an engine whose answers
        both come from a file it must read (SGLang: a second model's config) reads it once."""
        reason = self.tier_refusal(cfg, model)
        return (reason, 0) if reason else (None, self.tier_host_need(cfg, model, host_bytes))

    def tier_host_need(self, cfg: Config, model: PreparedModel, host_bytes: int) -> int:
        """Host RAM a tier of `host_bytes` takes with `cfg`: more than that where the engine adds pools. Asked only
        where tier_refusal has nothing against it."""
        return host_bytes

    def tier_details_field(self) -> Optional[str]:
        """The request field that makes each reply say which tier its cached tokens came from (LlmtraceHooks
        .tier_details_field), or None: the engine's /metrics counters, if any, are all a tier trial gets."""
        return None

    def find_second_models(self, prepared: PreparedModel, hw: Optional[HardwareDescriptor] = None) -> List[str]:
        """Under --speculative all: look up second models (EAGLE3 heads, drafts) on the Hub and record them in
        `prepared`; with the machine known (`hw`), passing over one this engine release refused before
        (headsearch.refuse). Returns notes for the profile, such as a lookup the Hub could not answer. Default:
        none."""
        return []

    def release(self, hw: Optional[HardwareDescriptor]) -> Optional[str]:
        """This engine's release as refusals are recorded under it ("vllm 0.33.0"), or None when not known."""
        version = self.version(hw) if hw is not None else None
        return f"{self.name} {version}" if version else None

    def find_pairs(self, prepared: PreparedModel, ctx: int = 4096, *, draft: Optional[str] = None,
                   hub: str = "on", hw: Optional[HardwareDescriptor] = None) -> List[str]:
        """Verified full-model/assistant pairs; opt-in and unsupported by default."""
        return []

    def replica_launch_spec(self, cfg: Config, model: PreparedModel, port: int,
                            gpu_index: Union[int, Sequence[int]]) -> LaunchSpec:
        """One full engine pinned to one GPU, or to a group of cfg.tp GPUs, for the replicas layout. A KV-cache tier
        is this engine's own, as large as cfg.kv_tier says (the caller budgets them all together: layout.py), and a
        tensor-parallel engine gets none, as everywhere (tier_refusal). A group's tensor-parallel engine judges
        peer-to-peer by NVLink between the group's own GPUs (launch_spec's `gpus`)."""
        if cfg.dcp > 1 or cfg.attn_dp > 1:
            raise ValueError("DCP and attention DP are not supported in a replica group")
        group = [gpu_index] if isinstance(gpu_index, int) else list(gpu_index)
        if len(group) > 1:
            cfg = cfg.model_copy(update={"kv_tier": None})
        if len(group) > 1 and self.supports_tp:
            spec = self.launch_spec(cfg, model, port, gpus=group)  # type: ignore[call-arg]
        else:
            spec = self.launch_spec(cfg, model, port)
        spec.env = {**spec.env, "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in group)}
        return spec

    def launch_spec(self, cfg: Config, model: PreparedModel, port: int) -> LaunchSpec:
        raise NotImplementedError

    health_path: str = "/health"

    def workload_hooks(self, hw: HardwareDescriptor, model: PreparedModel) -> LlmtraceHooks:
        return LlmtraceHooks(gpu_ids=[hw.gpu.index] if hw.gpu else [])

    def launch(self, cfg: Config, model: PreparedModel, port: int, log_path: Optional[Path] = None, *,
               prepare: Optional[Callable[[LaunchSpec], None]] = None) -> Process:
        spec = self.launch_spec(cfg, model, port)
        if prepare is not None:
            prepare(spec)
        return Process(spec, port, f"http://127.0.0.1:{port}{self.health_path}", log_path=log_path).start()
