"""Hub entry format: allow-list packing, hostile-input parsing, and Config rebuilding.

A HubEntry is plain immutable data describing one measured rigtune pick. It is built strictly from an
allow-list of fields on `Profile` (never by dumping a Profile and deleting secrets) and parsed as hostile
input: size-bounded, no unknown fields, no duplicate JSON keys, no NaN/Infinity, no control or BiDi
characters, no `Config.extra`, and pinned commits for every second-model speculative drafter.
"""

from __future__ import annotations

from datetime import datetime
import json
import math
import re
import time
import unicodedata
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from rigtune import kernels, speculative
from rigtune.cache import _looks_local_path
from rigtune.calibrate.workload import WORKLOAD_NAMES
from rigtune.evalset import BUNDLED as BUNDLED_EVAL_SETS
from rigtune.models import Config, Profile, TrialMetrics, TrialResult, parse_kv_tier
from rigtune.pairing import is_local
from rigtune.quantized import PREQUANTIZED

SCHEMA = 1
# An entry that carries an MoE kernel table set (rigtune.moe_tables), and only such an entry, is schema 2: every other
# pick still packs as schema 1, byte for byte, and a reader of schema 1 alone refuses schema 2 as "newer".
SCHEMA_TABLES = 2
SCHEMA_MAX = SCHEMA_TABLES
MAX_ENTRY_BYTES = 64 * 1024  # 64 KiB hard ceiling before JSON parsing
MAX_JSON_DEPTH = 12
MAX_KV_TIER_HOST_GIB = 1024
MAX_KV_TIER_DISK_GIB = 4096

KNOWN_BACKENDS = frozenset({"vllm", "sglang", "llamacpp-cuda", "llamacpp-cpu", "vllm-cpu"})
KNOWN_OBJECTIVES = frozenset({"throughput", "latency", "balanced", "efficiency", "custom"})
KNOWN_VENDORS = frozenset({"nvidia", "amd", "apple", "cpu", "unknown"})
KNOWN_INTERCONNECTS = frozenset({"nvlink", "pcie", "single", "unknown"})
KNOWN_SPEC_KINDS = frozenset({*speculative.LOOKUP, *speculative.SELF_HEAD, *speculative.SECOND_MODEL})

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:+/-]{0,63}$")
_QUANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_ISO_UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$", re.ASCII)
_FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


class HubError(RuntimeError):
    """A Hub operation failed for a reason the user can act on."""


class HubSchemaVersionError(HubError):
    """A Hub entry uses a schema version newer than this rigtune release supports."""


def _safe_error_text(text: str, *, max_chars: int = 240) -> str:
    """Make an untrusted error fragment safe and bounded to print in any terminal."""
    out: List[str] = []
    for ch in text:
        if unicodedata.category(ch) in _FORBIDDEN_CATEGORIES:
            out.append(ascii(ch)[1:-1])
        else:
            out.append(ch)
        if len(out) >= max_chars:
            return "".join(out) + f"... ({len(text)} chars)"
    return "".join(out)


def _short_repr(value: Any, *, max_chars: int = 80) -> str:
    """ASCII-escaped repr capped to `max_chars` so giant hostile keys never flood the terminal."""
    raw = ascii(value)
    if len(raw) <= max_chars:
        return raw
    return f"{raw[:max_chars]}... ({len(str(value))} chars)"


def _check_clean_text(value: str, label: str, *, max_len: int = 160) -> str:
    """Reject control chars (C0/C1), format/BiDi chars, surrogates, and line/paragraph separators."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if len(value) > max_len:
        raise ValueError(f"{label} exceeds {max_len} characters")
    for ch in value:
        cat = unicodedata.category(ch)
        if cat in _FORBIDDEN_CATEGORIES:
            raise ValueError(f"{label} contains forbidden character U+{ord(ch):04X} ({cat})")
    return value


def _check_hub_repo(value: str, label: str) -> str:
    """Require an `owner/name` Hugging Face repository ID with no paths, URLs, or traversal."""
    _check_clean_text(value, label, max_len=193)
    if _looks_local_path(value) or ".." in value or "://" in value or not _HUB_REPO_RE.fullmatch(value):
        raise ValueError(f"{label} must be a Hugging Face repo id 'owner/name', not {value!r}")
    return value


def _check_commit(value: Optional[str], label: str) -> Optional[str]:
    if value is None:
        return None
    _check_clean_text(value, label, max_len=40)
    if not _HEX40_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 40-character lowercase hex commit SHA, not {value!r}")
    return value


def _check_finite(value: Optional[float], label: str, *, min_v: Optional[float] = None,
                  max_v: Optional[float] = None) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    f = float(value)
    if min_v is not None and f < min_v:
        raise ValueError(f"{label} must be >= {min_v}")
    if max_v is not None and f > max_v:
        raise ValueError(f"{label} must be <= {max_v}")
    return f


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class EntryModel(_StrictModel):
    id: str
    revision: str

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return _check_hub_repo(v, "model.id")

    @field_validator("revision")
    @classmethod
    def _v_rev(cls, v: str) -> str:
        sha = _check_commit(v, "model.revision")
        if not sha:
            raise ValueError("model.revision must be a 40-character lowercase hex commit SHA")
        return sha


class EntryHardware(_StrictModel):
    gpu_vendor: str
    gpu_name: str
    compute_capability: Optional[Tuple[int, int]] = None
    vram_gib: int = Field(ge=0, le=4096)
    gpu_count: int = Field(ge=0, le=64)
    unified_memory: bool = False
    interconnect: str = "unknown"

    @field_validator("gpu_vendor")
    @classmethod
    def _v_vendor(cls, v: str) -> str:
        if v not in KNOWN_VENDORS:
            raise ValueError(f"unknown gpu_vendor {v!r}")
        return v

    @field_validator("gpu_name")
    @classmethod
    def _v_name(cls, v: str) -> str:
        v = _check_clean_text(v, "hardware.gpu_name", max_len=120)
        if not v.strip():
            raise ValueError("hardware.gpu_name must not be empty")
        return v

    @field_validator("compute_capability")
    @classmethod
    def _v_cc(cls, v: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        if v is None:
            return None
        if len(v) != 2 or not (0 <= v[0] <= 99 and 0 <= v[1] <= 99):
            raise ValueError(f"invalid compute_capability {v!r}")
        return (int(v[0]), int(v[1]))

    @field_validator("interconnect")
    @classmethod
    def _v_interconnect(cls, v: str) -> str:
        if v not in KNOWN_INTERCONNECTS:
            raise ValueError(f"unknown interconnect {v!r}")
        return v


class EntryEngine(_StrictModel):
    name: str
    version: Optional[str] = None
    libs: Dict[str, str] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _v_name(cls, v: str) -> str:
        if v not in KNOWN_BACKENDS:
            raise ValueError(f"unknown engine {v!r}; expected one of {sorted(KNOWN_BACKENDS)}")
        return v

    @field_validator("version")
    @classmethod
    def _v_version(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        _check_clean_text(v, "engine.version", max_len=64)
        if not _SAFE_TOKEN_RE.fullmatch(v):
            raise ValueError(f"invalid engine.version {v!r}")
        return v

    @field_validator("libs")
    @classmethod
    def _v_libs(cls, v: Dict[str, str]) -> Dict[str, str]:
        if len(v) > 16:
            raise ValueError("engine.libs may list at most 16 libraries")
        out: Dict[str, str] = {}
        for k, val in v.items():
            _check_clean_text(k, "engine.libs key", max_len=40)
            _check_clean_text(val, "engine.libs value", max_len=64)
            if not _QUANT_RE.fullmatch(k) or not _SAFE_TOKEN_RE.fullmatch(val):
                raise ValueError(f"invalid engine.libs entry {k!r}: {val!r}")
            out[k] = val
        return out


class EntrySettings(_StrictModel):
    quant: str
    ctx: int = Field(ge=128, le=2_097_152)
    batch: int = Field(ge=1, le=4096)
    gpu_memory_utilization: Optional[float] = None
    gmu_before_spec: Optional[float] = None
    prefill_budget: Optional[int] = Field(default=None, ge=1, le=2_097_152)
    kv_dtype: str = "auto"
    prefix_cache: Optional[bool] = None
    spec_decode: Optional[str] = None
    spec_head_quant: Optional[str] = None
    spec_revision: Optional[str] = None
    tp: int = Field(default=1, ge=1, le=16)
    replicas: int = Field(default=1, ge=1, le=16)
    dcp: int = Field(default=1, ge=1, le=16)
    attn_dp: int = Field(default=1, ge=1, le=16)
    kv_tier: Optional[str] = None
    kernels: Optional[str] = None
    text_only: bool = False
    n_gpu_layers: Optional[int] = Field(default=None, ge=0, le=1024)
    n_batch: Optional[int] = Field(default=None, ge=1, le=65536)

    @field_validator("quant")
    @classmethod
    def _v_quant(cls, v: str) -> str:
        _check_clean_text(v, "quant", max_len=32)
        if not _QUANT_RE.fullmatch(v):
            raise ValueError(f"invalid precision {v!r}")
        if v.lower() in PREQUANTIZED:
            raise ValueError(
                f"pre-quantized precision {v!r} loads weights from another repository and is not "
                f"supported in schema {SCHEMA} (external weight repositories cannot be pinned yet)"
            )
        return v

    @field_validator("kv_dtype")
    @classmethod
    def _v_kv_dtype(cls, v: str) -> str:
        _check_clean_text(v, "kv_dtype", max_len=32)
        if not _QUANT_RE.fullmatch(v):
            raise ValueError(f"invalid kv_dtype {v!r}")
        return v

    @field_validator("spec_head_quant")
    @classmethod
    def _v_shq(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        _check_clean_text(v, "spec_head_quant", max_len=32)
        if not _QUANT_RE.fullmatch(v):
            raise ValueError(f"invalid spec_head_quant {v!r}")
        return v

    @field_validator("gpu_memory_utilization", "gmu_before_spec")
    @classmethod
    def _v_gmu(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v, "gpu_memory_utilization", min_v=0.10, max_v=0.99)

    @field_validator("spec_revision")
    @classmethod
    def _v_spec_rev(cls, v: Optional[str]) -> Optional[str]:
        return _check_commit(v, "settings.spec_revision")

    @field_validator("kv_tier")
    @classmethod
    def _v_tier(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        _check_clean_text(v, "kv_tier", max_len=40)
        host_gib, disk_gib = parse_kv_tier(v)
        if host_gib > MAX_KV_TIER_HOST_GIB or disk_gib > MAX_KV_TIER_DISK_GIB:
            raise ValueError(f"kv_tier {v!r} exceeds allowed bounds")
        return v

    @field_validator("kernels")
    @classmethod
    def _v_kernels(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        _check_clean_text(v, "kernels", max_len=160)
        parsed = kernels.parse(v)
        for key, val in parsed.items():
            if val.startswith("-"):
                raise ValueError(f"kernel setting {key!r} value must not start with '-' ({val!r})")
            if key in ("cgmax", "cgpmax", "tcmax"):
                n = int(val)
                if not (1 <= n <= 65_536):
                    raise ValueError(f"kernel setting {key!r} must be 1..65536, not {n}")
            elif key == "O":
                n = int(val)
                if not (0 <= n <= 3):
                    raise ValueError(f"kernel setting 'O' must be 0..3, not {n}")
            elif key == "cgsizes":
                parts = [int(p) for p in val.split("+")]
                if len(parts) > 64 or any(not (1 <= p <= 65_536) for p in parts):
                    raise ValueError(f"kernel setting 'cgsizes' exceeds allowed bounds ({val!r})")
        return kernels.format_settings(parsed)

    @model_validator(mode="after")
    def _v_spec_decode_and_pin(self) -> "EntrySettings":
        if self.tp * self.replicas > 64:
            raise ValueError("tp * replicas must be <= 64")
        if self.spec_decode is None:
            if self.spec_revision is not None:
                raise ValueError("spec_revision requires spec_decode")
            if self.spec_head_quant is not None:
                raise ValueError("spec_head_quant requires spec_decode")
            return self
        _check_clean_text(self.spec_decode, "spec_decode", max_len=220)
        try:
            kind, second, k = speculative.parse(self.spec_decode)
        except ValueError as exc:
            raise ValueError(f"invalid spec_decode {self.spec_decode!r}: {exc}") from None
        if kind not in KNOWN_SPEC_KINDS:
            raise ValueError(f"unknown speculative method {kind!r}")
        if not (1 <= k <= 64):
            raise ValueError(f"spec_decode draft count must be 1..64, not {k}")
        if self.spec_head_quant is not None and (kind != "mtp" or self.spec_head_quant != "fp8"):
            raise ValueError("spec_head_quant is only valid as 'fp8' with an mtp speculative head")
        if second is not None:
            if kind not in speculative.SECOND_MODEL:
                raise ValueError(f"spec_decode {kind!r} must not name a second repository")
            _check_hub_repo(second, "spec_decode draft repo")
            if self.spec_revision is None:
                raise ValueError(
                    f"spec_decode {self.spec_decode!r} names a draft model and must include a pinned "
                    "40-character spec_revision commit SHA"
                )
        else:
            if kind in speculative.SECOND_MODEL and not speculative.own_drafter(self.spec_decode):
                raise ValueError(f"spec_decode {kind!r} requires a draft repository id")
            if self.spec_revision is not None:
                raise ValueError(f"spec_decode {self.spec_decode!r} takes no spec_revision")
        return self


class EntryWorkload(_StrictModel):
    name: str
    objective: str
    prompt_tokens_p50: Optional[int] = Field(default=None, ge=0, le=2_097_152)
    prompt_tokens_p90: Optional[int] = Field(default=None, ge=0, le=2_097_152)
    decode_tokens: Optional[int] = Field(default=None, ge=0, le=2_097_152)
    concurrencies: Tuple[int, ...] = ()
    in_flight: Optional[int] = Field(default=None, ge=1, le=4096)
    overload: Optional[float] = None
    sessions: bool = False
    ttft_ceiling_ms: Optional[float] = None
    tpot_ceiling_ms: Optional[float] = None

    @field_validator("name")
    @classmethod
    def _v_name(cls, v: str) -> str:
        v = _check_clean_text(v, "workload.name", max_len=64)
        if not v.strip() or _looks_local_path(v) or "/" in v or "\\" in v:
            raise ValueError(f"workload.name must be a short label, not a path ({v!r})")
        return v

    @field_validator("objective")
    @classmethod
    def _v_obj(cls, v: str) -> str:
        if v not in KNOWN_OBJECTIVES:
            raise ValueError(f"unknown objective {v!r}")
        return v

    @field_validator("concurrencies")
    @classmethod
    def _v_conc(cls, v: Tuple[int, ...]) -> Tuple[int, ...]:
        if len(v) > 16 or any(c < 1 or c > 4096 for c in v):
            raise ValueError(f"invalid concurrencies {v!r}")
        return tuple(v)

    @field_validator("overload")
    @classmethod
    def _v_overload(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v, "workload.overload", min_v=0.1, max_v=100.0)

    @field_validator("ttft_ceiling_ms", "tpot_ceiling_ms")
    @classmethod
    def _v_ceil(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v, "workload ceiling", min_v=0.1, max_v=600_000.0)


class EntryMetrics(_StrictModel):
    served_concurrency: int = Field(ge=1, le=4096)
    tok_s: float
    ttft_p50_ms: Optional[float] = None
    ttft_p95_ms: Optional[float] = None
    tpot_ms: Optional[float] = None
    requests: int = Field(ge=1, le=1_000_000)
    failed: int = Field(default=0, ge=0, le=1_000_000)
    duration_s: float = 0.0
    prefix_reuse: Optional[float] = None
    spec_accept_rate: Optional[float] = None
    baseline_tok_s: Optional[float] = None
    suspect: bool = False
    client_bound: bool = False
    looping_answers: Optional[int] = Field(default=None, ge=0, le=1_000_000)

    @field_validator("tok_s")
    @classmethod
    def _v_tok_s(cls, v: float) -> float:
        out = _check_finite(v, "metrics.tok_s", min_v=0.001, max_v=10_000_000.0)
        assert out is not None
        return out

    @field_validator("duration_s")
    @classmethod
    def _v_dur(cls, v: float) -> float:
        out = _check_finite(v, "metrics.duration_s", min_v=0.0, max_v=86_400.0)
        assert out is not None
        return out

    @field_validator("ttft_p50_ms", "ttft_p95_ms", "tpot_ms")
    @classmethod
    def _v_ms(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v, "metrics latency", min_v=0.0, max_v=600_000.0)

    @field_validator("prefix_reuse", "spec_accept_rate")
    @classmethod
    def _v_ratio(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v, "metrics ratio", min_v=0.0, max_v=1.0)

    @field_validator("baseline_tok_s")
    @classmethod
    def _v_base(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v, "metrics.baseline_tok_s", min_v=0.0, max_v=10_000_000.0)


class EntryAccuracy(_StrictModel):
    eval_name: str
    items: int = Field(ge=1, le=100_000)
    correct: int = Field(ge=0, le=100_000)
    answered: int = Field(ge=0, le=100_000)
    delta_points: Optional[float] = None
    delta_ci95_low: Optional[float] = None
    admitted: Optional[bool] = None

    @field_validator("eval_name")
    @classmethod
    def _v_eval(cls, v: str) -> str:
        v = _check_clean_text(v, "accuracy.eval_name", max_len=64)
        if not v.strip() or _looks_local_path(v) or "/" in v or "\\" in v:
            raise ValueError(f"accuracy.eval_name must be a short label, not a path ({v!r})")
        return v

    @field_validator("delta_points", "delta_ci95_low")
    @classmethod
    def _v_delta(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v, "accuracy delta", min_v=-100.0, max_v=100.0)


class HubEntry(_StrictModel):
    """Immutable, strictly-validated Hub entry for one measured rigtune pick."""

    schema_version: Literal[1, 2] = Field(default=SCHEMA, alias="schema")  # type: ignore[assignment]
    rigtune_version: str
    created_at: str
    title: str = ""
    model: EntryModel
    hardware: EntryHardware
    engine: EntryEngine
    settings: EntrySettings
    workload: EntryWorkload
    metrics: EntryMetrics
    accuracy: Optional[EntryAccuracy] = None
    artifacts: Dict[str, Any] = Field(default_factory=dict)
    # Schema 2 only: the MoE kernel table set the pick stages (kernels `moecfg`), as rigtune.moe_tables.
    # transport_record writes it: tables by name, each tuned rows or a sibling card's shipped table by name and sha256.
    moe_tables: Optional[Dict[str, Any]] = None

    @field_validator("moe_tables")
    @classmethod
    def _v_moe_tables(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if v is not None:
            from rigtune import moe_tables

            moe_tables.check_record(v)
        return v

    @field_validator("rigtune_version")
    @classmethod
    def _v_rv(cls, v: str) -> str:
        _check_clean_text(v, "rigtune_version", max_len=40)
        if not _SAFE_TOKEN_RE.fullmatch(v):
            raise ValueError(f"invalid rigtune_version {v!r}")
        return v

    @field_validator("created_at")
    @classmethod
    def _v_created(cls, v: str) -> str:
        _check_clean_text(v, "created_at", max_len=32)
        if not _ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"created_at must be ASCII ISO-8601 UTC (YYYY-MM-DDTHH:MM:SSZ), not {v!r}")
        try:
            datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            raise ValueError(f"created_at is not a valid calendar timestamp: {v!r}") from None
        return v

    @field_validator("title")
    @classmethod
    def _v_title(cls, v: str) -> str:
        return _check_clean_text(v, "title", max_len=140)

    @field_validator("artifacts")
    @classmethod
    def _v_artifacts(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        if v:
            raise ValueError("artifacts must be empty in schema 1 (compiled kernels are not supported yet)")
        return v

    @model_validator(mode="after")
    def _v_tables_match_schema(self) -> "HubEntry":
        """Schema 2 exactly when the pick stages an MoE table set, carrying that set, for one vLLM engine on the card
        the entry names."""
        from rigtune import moe_tables

        staged = kernels.parse(self.settings.kernels).get("moecfg") if self.settings.kernels else None
        if self.schema_version == SCHEMA:
            if staged is not None or self.moe_tables is not None:
                raise ValueError(f"a pick that stages an MoE kernel table (moecfg) is schema {SCHEMA_TABLES}")
            return self
        if staged is None or self.moe_tables is None:
            raise ValueError(f"schema {SCHEMA_TABLES} is for a pick that stages an MoE kernel table, with its tables")
        if self.moe_tables["set"] != staged:
            raise ValueError(f"the entry's MoE tables are set {self.moe_tables['set']}, and its pick stages {staged}")
        if self.engine.name != "vllm" or self.settings.replicas != 1:
            raise ValueError("an MoE kernel table is carried for one vLLM engine")
        card = moe_tables.vllm_device_name(self.hardware.gpu_name)
        for name in self.moe_tables["files"]:
            parsed = moe_tables.parse_name(name)
            if parsed is None or parsed.device != card:
                raise ValueError(f"MoE table {name} is not for the entry's card ({card})")
        return self

    @model_validator(mode="after")
    def _v_hardware_matches_engine(self) -> "HubEntry":
        if self.engine.name.endswith("-cpu"):
            if self.hardware.gpu_count != 0:
                raise ValueError(
                    f"CPU engine {self.engine.name!r} requires hardware.gpu_count == 0, got {self.hardware.gpu_count}"
                )
            if self.settings.tp != 1:
                raise ValueError(f"CPU engine {self.engine.name!r} requires settings.tp == 1, got {self.settings.tp}")
        else:
            expected_gpus = self.settings.tp * self.settings.replicas
            if self.hardware.gpu_count != expected_gpus:
                raise ValueError(
                    f"hardware.gpu_count ({self.hardware.gpu_count}) must equal tp * replicas ({expected_gpus})"
                )
        if self.settings.spec_decode and self.settings.spec_revision:
            _, second, _ = speculative.parse(self.settings.spec_decode)
            if second and second.lower() == self.model.id.lower() and self.settings.spec_revision != self.model.revision:
                raise ValueError(
                    f"conflicting commits for the same repository {self.model.id!r}: "
                    f"model.revision={self.model.revision} vs spec_revision={self.settings.spec_revision}"
                )
        return self

    def to_json(self) -> bytes:
        """Canonical UTF-8 JSON bytes with sorted keys (deterministic for hashing and diffs)."""
        data = self.model_dump(mode="json", by_alias=True)
        if data.get("moe_tables") is None:  # schema 1: the same bytes as before the field existed
            data.pop("moe_tables", None)
        return (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")


# --------------------------------------------------------------------------- strict hostile parser


def _reject_constant(token: str) -> Any:
    raise HubError(f"refused Hub entry: non-standard JSON constant {_short_repr(token)}")


def _no_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise HubError(f"refused Hub entry: duplicate JSON key {_short_repr(k)}")
        out[k] = v
    return out


def _check_depth(obj: Any, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise HubError(f"refused Hub entry: JSON nesting deeper than {MAX_JSON_DEPTH}")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_depth(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            _check_depth(v, depth + 1)


def parse(data: bytes) -> HubEntry:
    """Parse untrusted Hub entry bytes strictly; raises HubError on anything outside SCHEMA."""
    if not isinstance(data, (bytes, bytearray)):
        raise HubError("refused Hub entry: expected raw bytes")
    if len(data) > MAX_ENTRY_BYTES:
        raise HubError(f"refused Hub entry: size {len(data)} bytes exceeds {MAX_ENTRY_BYTES}-byte limit")
    if not data:
        raise HubError("refused Hub entry: empty file")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HubError(f"refused Hub entry: not valid UTF-8 ({exc})") from None
    try:
        raw = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except HubError:
        raise
    except (ValueError, RecursionError) as exc:
        raise HubError(f"refused Hub entry: invalid JSON ({_safe_error_text(str(exc))})") from None
    if not isinstance(raw, dict):
        raise HubError("refused Hub entry: top-level JSON must be an object")
    _check_depth(raw)
    raw_schema = raw.get("schema")
    if isinstance(raw_schema, int) and not isinstance(raw_schema, bool) and raw_schema > SCHEMA_MAX:
        raise HubSchemaVersionError(
            f"refused Hub entry: schema {raw_schema} is newer than supported schema {SCHEMA_MAX}; update rigtune"
        )
    if raw_schema not in range(SCHEMA, SCHEMA_MAX + 1) or isinstance(raw_schema, bool):
        raise HubError(
            f"refused Hub entry: schema {_short_repr(raw_schema)} is not supported "
            f"(this rigtune reads schemas {SCHEMA} to {SCHEMA_MAX})"
        )
    try:
        return HubEntry.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc_parts = [_short_repr(p) if isinstance(p, str) else repr(p) for p in first.get("loc", ())]
        loc = ".".join(loc_parts)
        msg = _safe_error_text(str(first.get("msg", "validation failed")))
        raise HubError(f"refused Hub entry at {loc or 'root'}: {msg}") from None


# --------------------------------------------------------------------------- allow-list packer


def _metrics_for_served_level(metrics: TrialMetrics, served: Optional[int]) -> Tuple[TrialMetrics, int]:
    """Return `(level_metrics, served_concurrency)` from the exact concurrency level measured.

    Never mixes top-level fastest-concurrency `tok_s` with a different `served_concurrency`.
    """
    by_c = metrics.by_concurrency
    if by_c:
        if served is not None:
            level = by_c.get(str(served))
            if level is None:
                raise HubError(
                    f"cannot pack profile: served_concurrency={served} was not measured in "
                    f"by_concurrency ({sorted(by_c)})"
                )
            return level, served
        level = by_c.get(str(metrics.concurrency))
        if level is not None:
            return level, metrics.concurrency
        # Fall back to the highest-throughput valid level in by_concurrency and label with THAT level.
        valid = [(int(k), v) for k, v in by_c.items() if k.isdigit() and v.tok_s > 0]
        if valid:
            best_c, best_m = max(valid, key=lambda kv: kv[1].tok_s)
            return best_m, best_c
    if served is not None and served != metrics.concurrency:
        raise HubError(
            f"cannot pack profile: served_concurrency={served} does not match trial concurrency "
            f"{metrics.concurrency} and no per-concurrency breakdown was recorded"
        )
    return metrics, metrics.concurrency


def _winning_trial(profile: Profile) -> Optional[TrialResult]:
    key = profile.config.key()
    matches = [
        t for t in profile.calibration_table
        if t.ok and t.config.key() == key and t.disagg is None and t.replicas == profile.replicas
        and not t.metrics.open_loop
    ]
    if not matches:
        return None
    served = profile.served_concurrency

    def _score(t: TrialResult) -> float:
        if served is not None and str(served) in t.metrics.by_concurrency:
            return t.metrics.by_concurrency[str(served)].tok_s
        return t.metrics.tok_s

    return max(matches, key=_score)


def _baseline_tok_s(profile: Profile, served: int) -> Optional[float]:
    base = [
        t for t in profile.calibration_table
        if t.ok and t.stage in ("baseline", "seed") and not t.metrics.open_loop
    ]
    vals: List[float] = []
    for t in base:
        if t.metrics.by_concurrency:
            lvl = t.metrics.by_concurrency.get(str(served))
            if lvl is not None and lvl.tok_s > 0:
                vals.append(lvl.tok_s)
        elif t.metrics.concurrency == served and t.metrics.tok_s > 0:
            vals.append(t.metrics.tok_s)
    return max(vals, default=None)


def _sanitised_workload_name(profile: Profile) -> str:
    raw = (profile.workload or "default").strip()
    if raw in WORKLOAD_NAMES:
        return raw
    return "custom-sessions" if profile.workload_spec.get("sessions") else "custom"


def _pick_accuracy(profile: Profile) -> Optional[EntryAccuracy]:
    if not profile.accuracy or profile.eval_set is None:
        return None
    key = profile.config.key()
    chosen = next((a for a in profile.accuracy if a.config == key), None)
    if chosen is None:
        return None
    raw_eval = (profile.eval_set.name or "").strip()
    eval_name = raw_eval if raw_eval in BUNDLED_EVAL_SETS else "custom"
    return EntryAccuracy(
        eval_name=eval_name,
        items=chosen.items,
        correct=chosen.correct,
        answered=chosen.answered,
        delta_points=chosen.delta_points,
        delta_ci95_low=chosen.delta_ci95[0] if chosen.delta_ci95 else None,
        admitted=chosen.admitted,
    )


def pack(profile: Profile, title: str = "") -> HubEntry:
    """Build a shareable HubEntry from `profile` via an explicit allow-list.

    Raises HubError if the profile cannot be shared safely (local model path, trust_remote_code,
    disaggregated layout, extra flags, unpinned draft model, or no valid measurement).
    """
    if profile.disagg is not None:
        raise HubError("cannot share a disaggregated prefill/decode profile on the Hub yet")
    if profile.config.extra:
        if profile.backend == "llamacpp-cpu" and set(profile.config.extra) == {"threads"}:
            raise HubError(
                "cannot share a llamacpp-cpu pick that sets Config.extra['threads'] in schema 1: "
                "Hub entries forbid Config.extra flags and do not carry CPU thread counts yet"
            )
        raise HubError(
            "cannot share a profile with Config.extra flags "
            f"({', '.join(sorted(profile.config.extra))}): Hub entries allow typed settings only"
        )
    if profile.config.power_limit_w is not None or profile.config.sm_clock_mhz is not None:
        raise HubError(
            "cannot share a profile calibrated with GPU power_limit_w or sm_clock_mhz locks: "
            "Hub entries do not apply device power or clock limits"
        )
    if (profile.config.long_prefill_token_threshold is not None
            or profile.config.long_prefill_token_threshold_adaptive):
        raise HubError(
            "cannot share a profile with long_prefill_token_threshold in schema 1: "
            "Hub entries do not carry vLLM adaptive long-prefill thresholds yet"
        )
    staged = kernels.parse(profile.config.kernels).get("moecfg") if profile.config.kernels else None
    tables: Optional[Dict[str, Any]] = None
    if staged is not None:
        from rigtune import moe_tables

        if profile.replicas != 1:
            raise HubError("cannot share an MoE kernel table for replicas: a table is carried for one engine")
        try:
            tables = moe_tables.transport_record(staged)
        except ValueError as exc:
            raise HubError(f"cannot share this pick's MoE kernel table: {exc}") from None
    models = [profile.prepared, *profile.prepared_all.values()]
    if any(pm is not None and pm.spec.trust_remote_code for pm in models):
        raise HubError("cannot share a profile calibrated with --trust-remote-code")
    if is_local(profile.model_id) or any(pm is not None and is_local(pm.spec.hf_id) for pm in models):
        raise HubError(f"cannot share a local model path ({profile.model_id!r}) on the Hub")
    try:
        _check_hub_repo(profile.model_id, "model_id")
    except ValueError as exc:
        raise HubError(f"cannot share this profile: {exc}") from None
    if not profile.model_revision or not _HEX40_RE.fullmatch(profile.model_revision):
        raise HubError(
            f"cannot share {profile.model_id!r} without a pinned 40-character model_revision commit SHA "
            "(local models and unpinned checkpoints cannot be shared on the Hub)"
        )
    for pm in models:
        if pm is not None and pm.spec.revision and pm.spec.revision != profile.model_revision:
            raise HubError(
                f"cannot share {profile.model_id!r}: prepared model revision ({pm.spec.revision!r}) "
                f"does not match profile.model_revision ({profile.model_revision!r})"
            )

    winner = _winning_trial(profile)
    if winner is None:
        raise HubError("cannot share a profile with no valid measured trial")

    cfg = profile.config
    if cfg.quant.lower() in PREQUANTIZED:
        raise HubError(
            f"cannot share a pre-quantized {cfg.quant!r} pick in schema {SCHEMA}: "
            "external pre-quantized weight repositories cannot be pinned yet"
        )
    pm_active = profile.prepared_all.get(profile.backend) or profile.prepared
    if pm_active is not None:
        ext_weights = pm_active.hf_paths.get(cfg.quant)
        if ext_weights and ext_weights.strip().lower() != profile.model_id.strip().lower():
            raise HubError(
                f"cannot share a {cfg.quant!r} pick whose weights come from another repository "
                f"({ext_weights!r} via hf_paths): schema {SCHEMA} cannot pin external pre-quantized "
                "weight repositories yet"
            )
        if (
            pm_active.hf_path
            and _HUB_REPO_RE.fullmatch(pm_active.hf_path.strip())
            and pm_active.hf_path.strip().lower() != profile.model_id.strip().lower()
        ):
            raise HubError(
                f"cannot share a pick whose prepared hf_path ({pm_active.hf_path!r}) differs from "
                f"model_id ({profile.model_id!r}): external weight repositories cannot be pinned yet"
            )
        gguf_ref = pm_active.gguf_paths.get(cfg.quant)
        if gguf_ref:
            norm_gguf = gguf_ref.replace("\\", "/")
            converted_suffix = f"/converted/{pm_active.spec.safe_id}/{pm_active.spec.safe_id}-{cfg.quant}.gguf"
            if not (gguf_ref.startswith("convert://") or norm_gguf.endswith(converted_suffix)):
                raise HubError(
                    f"cannot share a {cfg.quant!r} llama.cpp pick whose GGUF weights come from an "
                    f"external or unpinned source ({gguf_ref!r} via gguf_paths): schema {SCHEMA} "
                    "cannot pin external GGUF repositories yet"
                )

    spec_revision: Optional[str] = None
    if cfg.spec_decode:
        try:
            kind, second, _ = speculative.parse(cfg.spec_decode)
        except ValueError as exc:
            raise HubError(f"cannot share profile with invalid spec_decode: {exc}") from None
        if second is not None:
            if pm_active is not None and pm_active.draft_paths.get(second):
                raise HubError(
                    f"cannot share a pick whose draft model {second!r} loads an external or unpinned "
                    f"GGUF via draft_paths ({pm_active.draft_paths[second]!r}): schema {SCHEMA} "
                    "cannot pin external GGUF repositories yet"
                )
            pm = profile.prepared_all.get(profile.backend) or profile.prepared
            spec_revision = pm.spec_revisions.get(second) if pm is not None else None
            if not spec_revision or not _HEX40_RE.fullmatch(spec_revision):
                raise HubError(
                    f"cannot share a profile whose draft model {second!r} has no pinned 40-character "
                    "commit SHA (recalibrate with verified drafts or pin the draft revision)"
                )

    need_gpus = max(1, cfg.tp) * max(1, profile.replicas)
    gpus = profile.hardware.gpus
    if gpus and not profile.backend.endswith("-cpu"):
        if len(gpus) < need_gpus:
            raise HubError(
                f"cannot share a {need_gpus}-GPU pick (tp={cfg.tp}, replicas={profile.replicas}) "
                f"recorded with only {len(gpus)} GPU(s)"
            )
        used = gpus[:need_gpus]
        g0 = used[0]
        g0_vram_gib = max(0, round(g0.vram_total_bytes / 2**30))
        for gx in used[1:]:
            gx_vram_gib = max(0, round(gx.vram_total_bytes / 2**30))
            if (
                gx.vendor != g0.vendor
                or gx.name.strip().lower() != g0.name.strip().lower()
                or gx.compute_capability != g0.compute_capability
                or abs(gx_vram_gib - g0_vram_gib) > 1
            ):
                names = ", ".join(x.name for x in used)
                raise HubError(
                    f"cannot share a multi-GPU pick measured on mixed GPUs ({names}): "
                    f"schema {SCHEMA} describes homogeneous GPU groups only"
                )
        hw_entry = EntryHardware(
            gpu_vendor=g0.vendor if g0.vendor in KNOWN_VENDORS else "unknown",
            gpu_name=g0.name,
            compute_capability=g0.compute_capability,
            vram_gib=g0_vram_gib,
            gpu_count=need_gpus,
            unified_memory=bool(g0.unified_memory),
            interconnect="single" if need_gpus == 1 else "unknown",
        )
    else:
        hw_entry = EntryHardware(
            gpu_vendor="cpu",
            gpu_name="CPU",
            compute_capability=None,
            vram_gib=0,
            gpu_count=0,
            unified_memory=False,
            interconnect="single",
        )

    recorded = profile.hardware.backends.get(profile.backend)
    libs = dict(recorded.libs) if recorded is not None else {}
    ws = profile.workload_spec or {}
    m, in_flight = _metrics_for_served_level(winner.metrics, profile.served_concurrency)
    concs = tuple(int(c) for c in ws.get("concurrencies", ()) if isinstance(c, int) and c >= 1)
    if not concs and winner.metrics.by_concurrency:
        concs = tuple(sorted(int(k) for k in winner.metrics.by_concurrency if k.isdigit() and int(k) >= 1))
    if not concs and in_flight >= 1:
        concs = (in_flight,)
    seen_p = m.prompt_tokens_seen or winner.metrics.prompt_tokens_seen or {}
    p50 = seen_p.get("p50") or (int(ws["prefill_tokens"]) if isinstance(ws.get("prefill_tokens"), int) else None)
    p90 = seen_p.get("p90")
    decode_t = int(ws["decode_tokens"]) if isinstance(ws.get("decode_tokens"), int) else None
    overload_val = ws.get("overload")
    overload = float(overload_val) if isinstance(overload_val, (int, float)) and not isinstance(overload_val, bool) else None
    cons = profile.calibration_constraints or {}
    base_tok = _baseline_tok_s(profile, in_flight)
    spec_acc = m.spec_acceptance if m.spec_acceptance is not None else winner.metrics.spec_acceptance
    ans = m.answers if m.answers is not None else winner.metrics.answers

    try:
        entry = HubEntry(
            schema_version=SCHEMA if tables is None else SCHEMA_TABLES,
            rigtune_version=profile.rigtune_version,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(profile.created_at)),
            title=title,
            model=EntryModel(id=profile.model_id, revision=profile.model_revision),
            hardware=hw_entry,
            engine=EntryEngine(name=profile.backend, version=profile.backend_version, libs=libs),
            settings=EntrySettings(
                quant=cfg.quant,
                ctx=cfg.ctx,
                batch=cfg.batch,
                gpu_memory_utilization=cfg.gpu_memory_utilization,
                gmu_before_spec=cfg.gmu_before_spec,
                prefill_budget=cfg.prefill_budget,
                kv_dtype=cfg.kv_dtype,
                prefix_cache=cfg.prefix_cache,
                spec_decode=cfg.spec_decode,
                spec_head_quant=cfg.spec_head_quant,
                spec_revision=spec_revision,
                tp=cfg.tp,
                replicas=profile.replicas,
                dcp=int(getattr(cfg, "dcp", 1)),
                attn_dp=int(getattr(cfg, "attn_dp", 1)),
                kv_tier=cfg.kv_tier,
                kernels=cfg.kernels,
                text_only=cfg.text_only,
                n_gpu_layers=cfg.n_gpu_layers,
                n_batch=cfg.n_batch,
            ),
            workload=EntryWorkload(
                name=_sanitised_workload_name(profile),
                objective=profile.objective,
                prompt_tokens_p50=p50,
                prompt_tokens_p90=p90,
                decode_tokens=decode_t,
                concurrencies=concs,
                in_flight=in_flight,
                overload=overload,
                sessions=bool(ws.get("sessions", False)),
                ttft_ceiling_ms=cons.get("ttft_ceiling_ms"),
                tpot_ceiling_ms=cons.get("tpot_ceiling_ms"),
            ),
            metrics=EntryMetrics(
                served_concurrency=in_flight,
                tok_s=round(m.tok_s, 3),
                ttft_p50_ms=round(m.ttft_ms, 3) if m.ttft_ms is not None else None,
                ttft_p95_ms=round(m.ttft_p95_ms, 3) if m.ttft_p95_ms is not None else None,
                tpot_ms=round(m.tpot_ms, 3) if m.tpot_ms is not None else None,
                requests=m.requests,
                failed=m.failed,
                duration_s=round(m.duration_s, 3),
                prefix_reuse=round(m.prefix_reuse, 4) if m.prefix_reuse is not None else None,
                spec_accept_rate=round(spec_acc.rate, 4) if spec_acc is not None else None,
                baseline_tok_s=round(base_tok, 3) if base_tok is not None else None,
                suspect=bool(m.suspect),
                client_bound=bool(m.client_bound),
                looping_answers=ans.looping_answers if ans is not None else None,
            ),
            accuracy=_pick_accuracy(profile),
            artifacts={},
            moe_tables=tables,
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", ()))
        raise HubError(f"cannot pack profile at {loc or 'root'}: {first.get('msg')}") from None
    return entry


# --------------------------------------------------------------------------- config_of & pins_of


def table_kind(entry: HubEntry) -> Optional[str]:
    """"tuned" when a schema-2 entry carries any MoE table tuned on its card, "shipped" when it carries only sibling
    cards' shipped tables, None for an entry without tables."""
    if entry.moe_tables is None:
        return None
    return "tuned" if any("tuned" in f for f in entry.moe_tables["files"].values()) else "shipped"


def table_line(entry: HubEntry) -> Optional[str]:
    """The line `rigtune hub pull` and `rigtune pull` print for an entry's MoE tables, or None."""
    kind = table_kind(entry)
    if kind is None or entry.moe_tables is None:
        return None
    n = len(entry.moe_tables["files"])
    return f"moe table: {kind} set {entry.moe_tables['set']} ({n} table{'s' if n != 1 else ''}, for "  \
           f"{entry.hardware.gpu_name})"


def pins_of(entry: HubEntry) -> Dict[str, str]:
    """Pinned Hub commits (`repo_id -> 40-char SHA`) for the target model and any draft model.

    Refuses entries that pin the same repository (case-insensitively) to two different commits.
    """
    out: Dict[str, str] = {entry.model.id: entry.model.revision}
    by_lower: Dict[str, str] = {entry.model.id.lower(): entry.model.revision}
    if entry.settings.spec_decode and entry.settings.spec_revision:
        _, second, _ = speculative.parse(entry.settings.spec_decode)
        if second:
            key = second.lower()
            if key in by_lower and by_lower[key] != entry.settings.spec_revision:
                raise HubError(
                    f"conflicting commits for the same repository {second!r}: "
                    f"{by_lower[key]} vs {entry.settings.spec_revision}"
                )
            if key not in by_lower:
                out[second] = entry.settings.spec_revision
                by_lower[key] = entry.settings.spec_revision
    return out


def config_of(entry: HubEntry) -> Tuple[Config, int]:
    """Rebuild `(Config, replicas)` locally from a validated HubEntry.

    Never reads launch arguments, sets `extra={}`, and refuses `dcp` / `attn_dp` > 1 until this
    rigtune's `Config` supports those fields.
    """
    s = entry.settings
    fields = Config.model_fields
    if s.dcp != 1 and "dcp" not in fields:
        raise HubError(f"this pick requires dcp={s.dcp}, which this version of rigtune does not support yet")
    if s.attn_dp != 1 and "attn_dp" not in fields:
        raise HubError(
            f"this pick requires attn_dp={s.attn_dp}, which this version of rigtune does not support yet"
        )
    kwargs: Dict[str, Any] = {
        "backend": entry.engine.name,
        "quant": s.quant,
        "ctx": s.ctx,
        "batch": s.batch,
        "gpu_memory_utilization": s.gpu_memory_utilization,
        "gmu_before_spec": s.gmu_before_spec,
        "n_gpu_layers": s.n_gpu_layers,
        "n_batch": s.n_batch,
        "prefill_budget": s.prefill_budget,
        "kv_dtype": s.kv_dtype,
        "prefix_cache": s.prefix_cache,
        "spec_decode": s.spec_decode,
        "spec_head_quant": s.spec_head_quant,
        "tp": s.tp,
        "kv_tier": s.kv_tier,
        "kernels": s.kernels,
        "extra": {},
        "text_only": s.text_only,
    }
    if "dcp" in fields:
        kwargs["dcp"] = s.dcp
    if "attn_dp" in fields:
        kwargs["attn_dp"] = s.attn_dp
    return Config(**kwargs), s.replicas
