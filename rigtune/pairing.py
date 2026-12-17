"""Evidence for a second model. A name proposes a pair; files decide it.

Checking is pure. Readers are lazy and injectable; importing this module never asks
the Hub or loads model code. Missing facts are unknown, never proof of compatibility.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from rigtune.hfconfig import INDEX, listed_bytes, local_checkpoint_bytes


class PairFiles(BaseModel):
    repo: Optional[str] = None
    sha: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    tokenizer_sha256: Optional[str] = None
    token_ids: Optional[Dict[str, int]] = None
    tokenizer_bytes: Optional[int] = None
    template_sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    num_params: Optional[int] = None
    gated: Optional[bool] = None
    source: Optional[str] = None


class PairVerdict(BaseModel):
    status: str
    reasons: List[str] = Field(default_factory=list)
    evidence: Dict[str, Any] = Field(default_factory=dict)


# Engines' draft-config rewrites, not model-name heuristics. Sources:
# vLLM v0.29.0/v0.33.0 config/speculative.py hf_config_override;
# SGLang v0.5.19/v0.5.23 configs/model_config.py _config_draft_model.
REWRITTEN_TYPES = frozenset({
    "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
    "qwen3_next", "deepseek_v3", "deepseek_v32", "deepseek_v4", "mimo", "mimo_v2",
    "glm4_moe", "glm4_moe_lite", "ernie4_5_moe", "nemotron_h", "exaone_moe", "exaone4_5",
    "gemma4_assistant", "gemma4_unified_assistant", "longcat_flash", "dots1",
})
REWRITTEN_AS_HEAD = {
    "vllm": frozenset({"Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
                       "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM", "Qwen3NextForCausalLM",
                       "Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM"}),
    "sglang": frozenset({"Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
                         "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM", "Qwen3NextForCausalLM",
                         "Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM"}),
}

# Plain-model families checked against both release trees above. An unrecognised
# loader is unknown, rather than assumed safe because our rewrite list is finite.
PLAIN_ARCHS = frozenset({"LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM",
                         "MistralForCausalLM", "Mistral3ForConditionalGeneration", "Ministral3ForCausalLM",
                         "Gemma4ForConditionalGeneration", "Gemma4ForCausalLM",
                         "Gemma4UnifiedForConditionalGeneration", "Gemma4UnifiedForCausalLM"})


def text_config(config: Optional[dict]) -> dict:
    """The top-level config with its text_config's values over it. A null in text_config does not hide the top-level
    value: Gemma 4's published configs (12B-it and its assistant, 16 Nov 2026) carry `"architectures": null` there,
    which made every Gemma 4 assistant pair `architecture_unread`."""
    raw = config or {}
    return {**raw, **{k: v for k, v in (raw.get("text_config") or {}).items() if v is not None}}


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def check_pair(target: PairFiles, second: PairFiles, kind: str, ctx: int,
               *, engine: str = "vllm") -> PairVerdict:
    """Check raw vocabulary, token ids, context, loader semantics and cost."""
    a, b = text_config(target.config), text_config(second.config)
    refused, unknown = [], []
    evidence: Dict[str, Any] = {
        "engine": engine, "context": ctx, "kind": kind,
        "target_tokenizer_sha256": target.tokenizer_sha256,
        "second_tokenizer_sha256": second.tokenizer_sha256,
        "template": ("unread" if not (target.template_sha256 and second.template_sha256)
                     else "same" if target.template_sha256 == second.template_sha256 else "differs"),
    }
    av, bv = a.get("vocab_size"), b.get("vocab_size")
    evidence["vocab_sizes"] = [av, bv]
    if not (_positive(av) and _positive(bv)):
        unknown.append("vocab_unread")
    elif av != bv:
        refused.append("vocab_differs")
    same_hash = bool(target.tokenizer_sha256 and target.tokenizer_sha256 == second.tokenizer_sha256)
    same_maps = bool(target.token_ids and second.token_ids and target.token_ids == second.token_ids)
    if kind == "draft":
        if same_hash or same_maps:
            evidence["ids"] = "same_hash" if same_hash else "same_map"
        elif target.token_ids and second.token_ids:
            refused.append("ids_differ")
        else:
            unknown.append("ids_unread")
        length = b.get("max_position_embeddings")
        if not _positive(length):
            unknown.append("context_unread")
        elif length < ctx:
            refused.append("context_too_short")
        archs = b.get("architectures") or []
        if not archs or not b.get("model_type"):
            unknown.append("architecture_unread")
        elif any(arch not in PLAIN_ARCHS for arch in archs):
            unknown.append("plain_loader_unchecked")
        if b.get("quantization_config"):
            refused.append("quantized_second_unsupported")
        if (set(archs) & REWRITTEN_AS_HEAD.get(engine, frozenset())
                or b.get("model_type") in REWRITTEN_TYPES
                or any(word in str(b.get("model_type", "")).lower() for word in ("mtp", "eagle", "dflash", "dspark"))):
            refused.append("rewritten_as_head")
        if engine == "vllm" and any(s in (second.repo or "").lower()
                                    for s in ("eagle-", "eagle3", "dflash", "dspark")):
            refused.append("method_changing_name")
        if not (_positive(target.num_params) and _positive(second.num_params)):
            unknown.append("cost_unread")
        else:
            evidence["parameter_ratio"] = second.num_params / target.num_params
            if second.num_params > target.num_params * .25:
                refused.append("over_cost_bound")
    elif kind == "assistant":
        target_archs, second_archs = a.get("architectures") or [], b.get("architectures") or []
        if not target_archs or not second_archs:
            unknown.append("architecture_unread")
        else:
            expected = {"Gemma4ForConditionalGeneration": "Gemma4AssistantForCausalLM",
                        "Gemma4ForCausalLM": "Gemma4AssistantForCausalLM",
                        "Gemma4UnifiedForConditionalGeneration": "Gemma4UnifiedAssistantForCausalLM",
                        "Gemma4UnifiedForCausalLM": "Gemma4UnifiedAssistantForCausalLM"}.get(target_archs[0])
            if expected is None or second_archs != [expected]:
                refused.append("assistant_variant_differs")
        evidence["ids"] = "same_hash" if same_hash else "same_map" if same_maps else "unread"
        if target.token_ids and second.token_ids and not same_maps:
            subset = all(target.token_ids.get(t) == i for t, i in second.token_ids.items())
            evidence["ids"] = "target_only_tokens" if subset else "differs_shared_embeddings"
    else:
        refused.append("unsupported_kind")
    if not _positive(second.size_bytes):
        unknown.append("size_unread")
    if not target.sha or not second.sha:
        unknown.append("revision_unread")
    return PairVerdict(status="refused" if refused else "unknown" if unknown else "ok",
                       reasons=refused + unknown, evidence=evidence)


TOKENIZER_LIMIT = 64_000_000


class HubLookupError(RuntimeError):
    def __init__(self, why: str):
        self.why = why
        super().__init__(f"pair files not checked: {why}")


def _lookup_error(exc: Exception, source: str) -> HubLookupError:
    code = getattr(getattr(exc, "response", None), "status_code", None)
    why = {401: "gated", 403: "gated", 404: "not_found", 429: "rate_limited"}.get(code)
    if why is None:
        why = "offline" if source == "cache" or type(exc).__name__ in (
            "OfflineModeIsEnabled", "LocalEntryNotFoundError") else "error"
    return HubLookupError(why)


def _get(obj: Any, key: str, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def local_alias(repo: str, digest: str) -> str:
    """Portable, path-free identity; works with Windows paths on Linux too."""
    name = PureWindowsPath(repo).name if "\\" in repo or re.match(r"^[A-Za-z]:", repo) else Path(repo).name
    return f"local/{name}-{digest[:8]}"


def is_local(repo: str) -> bool:
    return Path(repo).is_dir() or Path(repo).is_absolute() or bool(re.match(r"^[A-Za-z]:[\\/]", repo))


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        value = json.load(fh)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _tokens(path: Path) -> Dict[str, int]:
    data = _json(path)
    vocab = data.get("model", {}).get("vocab")
    if isinstance(vocab, list):  # SentencePiece/Unigram: [[piece, score], ...]
        vocab = {entry[0]: i for i, entry in enumerate(vocab)}
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("tokenizer has no vocabulary")
    out = dict(vocab)
    for entry in data.get("added_tokens", []):
        token, ident = entry["content"], entry["id"]
        if token in out and out[token] != ident:
            raise ValueError("token has conflicting ids")
        out[token] = ident
    if any(not isinstance(k, str) or not isinstance(v, int) or v < 0 for k, v in out.items()):
        raise ValueError("invalid vocabulary")
    if len(set(out.values())) != len(out):
        raise ValueError("duplicate token ids")
    return out


def _template(root: Path) -> Optional[str]:
    if (root / "chat_template.jinja").is_file():
        return _hash_file(root / "chat_template.jinja")
    if (root / "tokenizer_config.json").is_file():
        template = _json(root / "tokenizer_config.json").get("chat_template")
        if template is not None:
            return hashlib.sha256(json.dumps(template, sort_keys=True).encode()).hexdigest()
    return None


def _local_params(root: Path, weights: List[Path], ple: Optional[dict] = None) -> Optional[int]:
    """Count actual tensor elements only when every declared shard is present and valid."""
    from rigtune.introspect import SAFETENSORS_DTYPE_BYTES
    if not weights:
        return None
    try:
        index = root / "model.safetensors.index.json"
        mapping = _json(index).get("weight_map") if index.is_file() else None
        if index.is_file() and (not isinstance(mapping, dict) or not mapping
                                or set(mapping.values()) != {f.name for f in weights}):
            return None
        if mapping is None:
            shards = [re.search(r"-(\d+)-of-(\d+)\.safetensors$", f.name) for f in weights]
            if any(shards) and (not all(shards) or {int(s[2]) for s in shards} != {len(weights)}
                                or {int(s[1]) for s in shards} != set(range(1, len(weights) + 1))):
                return None
        total, names = 0, set()
        for path in weights:
            file_size = path.stat().st_size
            with path.open("rb") as fh:
                prefix = fh.read(8)
                length = int.from_bytes(prefix, "little")
                if len(prefix) != 8 or not 0 < length <= min(100_000_000, file_size - 8):
                    return None
                header = json.loads(fh.read(length))
            if not isinstance(header, dict):
                return None
            spans = []
            for name, tensor in header.items():
                if name == "__metadata__":
                    continue
                if name in names or not isinstance(tensor, dict) or (mapping is not None and mapping.get(name) != path.name):
                    return None
                shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
                width = SAFETENSORS_DTYPE_BYTES.get(tensor.get("dtype"))
                if (not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape)
                        or not isinstance(offsets, list) or len(offsets) != 2
                        or any(type(d) is not int or d < 0 for d in offsets) or width is None):
                    return None
                count = math.prod(shape)
                if offsets[1] - offsets[0] != count * width:
                    return None
                if ple is not None and ".ple.ple_embedding.ngram_embedding." in name:
                    ple[name] = (tensor["dtype"], shape)
                spans.append(tuple(offsets))
                names.add(name)
                total += count
            end = 0
            for start, stop in sorted(spans):
                if start != end:
                    return None
                end = stop
            if end != file_size - 8 - length:
                return None
        if mapping is not None and names != set(mapping):
            return None
        return total or None
    except (OSError, ValueError, TypeError, KeyError):
        return None
def _shards_missing(root: Path, weights: List[Path]) -> bool:
    """Whether the directory holds only some of its weight files: a shard its index names, or one a present shard's
    own name counts (`-00001-of-00003`), is absent. A cache snapshot keeps whatever was downloaded so far."""
    present = {f.name for f in weights}
    declared = set()
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = _json(index).get("weight_map")
        declared |= {v for v in mapping.values() if isinstance(v, str)} if isinstance(mapping, dict) else set()
    for name in present:
        shard = re.search(r"-(\d+)-of-(\d+)\.safetensors$", name)
        if shard:
            declared |= {f"{name[:shard.start()]}-{i:0{len(shard[1])}d}-of-{shard[2]}.safetensors"
                         for i in range(1, int(shard[2]) + 1)}
    return bool(present) and not declared <= present


def _from_directory(root: Path, repo: Optional[str] = None, sha: Optional[str] = None,
                    source: str = "local") -> PairFiles:
    config = _json(root / "config.json")
    weights = sorted(root.glob("*.safetensors"))
    # Some shards of several: the size is unknown, not the sum of those present, which would plan too little memory.
    size = None if _shards_missing(root, weights) else local_checkpoint_bytes(root)
    if size is None and not weights and (root / "model.safetensors.index.json").is_file():
        size = _json(root / "model.safetensors.index.json").get("metadata", {}).get("total_size")
    tokenizer = root / "tokenizer.json"
    ts = tokenizer.stat().st_size if tokenizer.is_file() else None
    digest = _hash_file(tokenizer) if ts and ts <= TOKENIZER_LIMIT else None
    if source == "local":
        # Content, including the weights, identifies a mutable local directory: its .bin files when it has no
        # safetensors, which is when the engines load them (hfconfig._bin_sizes).
        loaded = weights or sorted(root.glob("*.bin"))
        entries = sorted({*loaded, *(f for f in root.iterdir() if f.suffix in (".json", ".jinja"))})
        sha = hashlib.sha256(json.dumps([(f.name, _hash_file(f)) for f in entries]).encode()).hexdigest()
        repo = local_alias(str(root), sha)
    params = _local_params(root, weights) if not text_config(config).get("quantization_config") else None
    return PairFiles(repo=repo, sha=sha, config=config, size_bytes=size, num_params=params,
                     tokenizer_bytes=ts, tokenizer_sha256=digest,
                     token_ids=_tokens(tokenizer) if digest else None, template_sha256=_template(root), source=source)


def read_files(repo: str, source: str = "hub", *, revision: Optional[str] = None,
               info_fetcher=None, file_fetcher=None) -> PairFiles:
    """Read metadata and config at one immutable revision, never model weights from the Hub.

    A cache read uses only local_files_only downloads (no API call). A local read
    hashes content so a directory changed in place cannot keep an old verdict.
    """
    try:
        if is_local(repo):
            return _from_directory(Path(repo))
        if file_fetcher is None:
            from huggingface_hub import hf_hub_download
            file_fetcher = hf_hub_download
        if source == "cache":
            config_file = Path(file_fetcher(repo, "config.json", revision=revision, local_files_only=True))
            # Cache snapshots have immutable commit directories; a missing pin is unknown.
            sha = next((part for part in config_file.parts if re.fullmatch(r"[a-f0-9]{40}", part)), None)
            return _from_directory(config_file.parent, repo, sha, "cache")
        if info_fetcher is None:
            from huggingface_hub import HfApi
            info_fetcher = HfApi().model_info
        info = info_fetcher(repo, revision=revision, files_metadata=True)
        sha = _get(info, "sha")
        if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{40}", sha):
            raise HubLookupError("error")
        config = _json(Path(file_fetcher(repo, "config.json", revision=sha)))
        files = {_get(s, "rfilename"): s for s in (_get(info, "siblings") or [])}
        try:  # the files the engines load: an unreadable index leaves the size unread, not the pair
            size = listed_bytes({name: _get(s, "size") for name, s in files.items()},
                                lambda: file_fetcher(repo, INDEX, revision=sha))
        except Exception:
            size = None
        tok = files.get("tokenizer.json")
        digest = _get(_get(tok, "lfs"), "sha256")  # a git blob id is NOT sha256
        ts = _get(tok, "size")
        params = _get(_get(info, "safetensors"), "total")
        template = None
        if "chat_template.jinja" in files:
            template = _hash_file(Path(file_fetcher(repo, "chat_template.jinja", revision=sha)))
        elif "tokenizer_config.json" in files:
            cfg = _json(Path(file_fetcher(repo, "tokenizer_config.json", revision=sha)))
            if cfg.get("chat_template") is not None:
                template = hashlib.sha256(json.dumps(cfg["chat_template"], sort_keys=True).encode()).hexdigest()
        return PairFiles(repo=repo, sha=sha, config=config, tokenizer_sha256=digest, tokenizer_bytes=ts,
                         size_bytes=size, num_params=params, gated=bool(_get(info, "gated")),
                         template_sha256=template, source=source)
    except HubLookupError:
        raise
    except Exception as exc:
        raise _lookup_error(exc, source) from None


def read_tokenizers(target: PairFiles, second: PairFiles, *, source: str = "hub", file_fetcher=None) -> None:
    """Download only when hashes cannot prove equality and BOTH files fit the bound."""
    if target.tokenizer_sha256 and target.tokenizer_sha256 == second.tokenizer_sha256:
        return
    if not all(f.tokenizer_bytes and f.tokenizer_bytes <= TOKENIZER_LIMIT for f in (target, second)):
        return
    if file_fetcher is None:
        from huggingface_hub import hf_hub_download
        file_fetcher = hf_hub_download
    for f in (target, second):
        if f.token_ids is not None or not f.repo or f.repo.startswith("local/"):
            continue
        try:
            path = Path(file_fetcher(f.repo, "tokenizer.json", revision=f.sha, local_files_only=source == "cache"))
            if path.stat().st_size > TOKENIZER_LIMIT:
                continue
            digest = _hash_file(path)
            if f.tokenizer_sha256 and digest != f.tokenizer_sha256:
                raise HubLookupError("error")
            f.token_ids = _tokens(path)
            f.tokenizer_sha256 = digest
        except HubLookupError:
            raise
        except Exception as exc:
            raise _lookup_error(exc, source) from None


class PairRecord(BaseModel):
    target: PairFiles
    second: PairFiles
    kind: str
    verdict: PairVerdict
    checked_at: str
    refuted_by: List[str] = Field(default_factory=list)


def _safe_files(files: PairFiles) -> PairFiles:
    # Raw HF configs sometimes embed _name_or_path and machine-specific auto_map
    # values. Keep only the facts the pure check consumes, never those paths.
    cfg = text_config(files.config)
    keys = ("architectures", "model_type", "vocab_size", "max_position_embeddings",
            "torch_dtype", "dtype", "quantization_config", "num_hidden_layers")
    cfg = {k: cfg[k] for k in keys if k in cfg}
    from rigtune.backends.facts import _scrub
    cfg = _scrub(cfg)
    repo = files.repo
    if repo and is_local(repo):
        repo = local_alias(repo, files.sha or hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest())
    return files.model_copy(update={"repo": repo, "config": cfg})


def record_path(target: PairFiles, second: PairFiles, kind: str) -> Path:
    from rigtune.paths import pairs_dir
    a, b = _safe_files(target), _safe_files(second)
    key = json.dumps([a.repo, a.sha, b.repo, b.sha, kind], separators=(",", ":"))
    return pairs_dir() / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")


def load_record(path: Path) -> Optional[PairRecord]:
    try:
        record = PairRecord.model_validate_json(path.read_text(encoding="utf-8"))
        if record.verdict.status not in ("ok", "refused") or not record.target.sha or not record.second.sha:
            return None
        return record
    except (OSError, ValueError):
        return None


def _write_record(path: Path, record: PairRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as fh:
            stage = Path(fh.name)
            fh.write(record.model_dump_json())
        for attempt in range(3):
            try:
                os.replace(stage, path)
                break
            except PermissionError:  # short Windows reader/antivirus locks
                if attempt == 2:
                    raise
                time.sleep(.02 * (attempt + 1))
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)


def save_record(target: PairFiles, second: PairFiles, kind: str, verdict: PairVerdict) -> Optional[Path]:
    if verdict.status not in ("ok", "refused"):
        return None
    path = record_path(target, second, kind)
    previous = load_record(path)
    record = PairRecord(target=_safe_files(target), second=_safe_files(second), kind=kind,
                        verdict=verdict, checked_at=datetime.now(timezone.utc).isoformat(),
                        refuted_by=previous.refuted_by if previous else [])
    _write_record(path, record)
    return path


def immutable_revision(revision: Optional[str]) -> bool:
    return bool(revision and re.fullmatch(r"[a-f0-9]{40}", revision))


def _commit_cached(repo: str, sha: str) -> bool:
    try:
        return read_files(repo, "cache", revision=sha).sha == sha
    except HubLookupError:
        return False


def pin_target(spec, *, draft: Optional[str] = None, hub: str = "on", notes: Optional[List[str]] = None):
    """Resolve one target commit before any backend prepares its architecture or grid.

    Offline, kept pair evidence may name the commit, but only one whose files are in the local cache: an engine
    cannot be launched at a commit that was never downloaded. Otherwise the target stays unpinned, with a note."""
    if is_local(spec.hf_id) or immutable_revision(spec.revision):
        return spec
    source = "cache" if hub_off(hub) else "hub"
    try:
        files = read_files(spec.hf_id, source, revision=spec.revision)
        if immutable_revision(files.sha):
            return spec.model_copy(update={"revision": files.sha})
    except HubLookupError:
        pass
    if source == "cache" and spec.revision in (None, "main"):
        from rigtune.speculative import candidates_for
        records = [r for kind, repo in candidates_for(spec.hf_id, draft) if not is_local(repo)
                   for r in kept_pairs(spec.hf_id, repo, kind)]
        records = sorted((r for r in records if immutable_revision(r.target.sha)),
                         key=lambda r: r.checked_at, reverse=True)
        for sha in dict.fromkeys(r.target.sha for r in records):
            if _commit_cached(spec.hf_id, sha):
                return spec.model_copy(update={"revision": sha})
        if records and notes is not None:
            notes.append(f"{spec.hf_id}: kept pair evidence names commit {records[0].target.sha[:12]}, whose files "
                         "are not in the local cache; the target is left unpinned")
    return spec  # baseline planning can continue, but must not offer an unpinned verified pair


def _merge_kept(fresh: Optional[PairFiles], kept: PairFiles) -> PairFiles:
    if fresh is None:
        return kept.model_copy(deep=True)
    if fresh.repo != kept.repo or fresh.sha != kept.sha:
        return fresh
    fill = {k: v for k, v in kept.model_dump().items() if getattr(fresh, k) is None and v is not None}
    # Never attach an old map to a newly conflicting tokenizer hash, even in a corrupt cache.
    if fresh.tokenizer_sha256 and fresh.tokenizer_sha256 != kept.tokenizer_sha256:
        fill.pop("token_ids", None)
    return fresh.model_copy(update=fill)


def discover(prepared, engine: str, ctx: int = 4096, *, draft: Optional[str] = None,
             hub: str = "on", version: Optional[str] = None) -> List[str]:
    """Check proposed repositories, record outcomes, retain at most two plain drafts."""
    from rigtune.speculative import candidates_for
    notes: List[str] = []
    prepared.drafts_mode = "verified"
    proposed = candidates_for(prepared.spec.hf_id, draft)
    if not proposed:
        return [f"{engine}: no second model listed for this target; no claim that none exists"]
    source = "cache" if hub == "off" or os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on") else "hub"
    try:
        target = read_files(prepared.spec.hf_id, source, revision=prepared.spec.revision)
    except HubLookupError as exc:
        if source != "cache":
            return [f"{engine}: second models not checked: target files {exc.why}"]
        target = None
    if source == "cache":
        notes.append(f"{engine}: Hub not asked; using local pair evidence only; run rigtune recalibrate with --hub on to recheck")
    accepted = []
    for kind, repo in proposed:
        label = local_alias(repo, "unread00") if is_local(repo) else repo
        second = None
        problem = "offline"
        try:
            second = read_files(repo, source)
            if target is None:
                raise HubLookupError("offline")
            read_tokenizers(target, second, source=source)
        except HubLookupError as exc:
            problem = exc.why
        # A successful cache read can still lack weights, tokenizer bytes or Hub metadata.
        # Fill those gaps from evidence for these exact commits. Mutable directories never qualify.
        if source == "cache" and not is_local(repo) and not is_local(prepared.spec.hf_id):
            record = kept_pair(prepared.spec.hf_id, repo, kind,
                               target.sha if target else prepared.spec.revision,
                               second.sha if second else None)
            if record is not None:
                merged_target = _merge_kept(target, record.target)
                merged_second = _merge_kept(second, record.second)
                if merged_target != target or merged_second != second:
                    notes.append(f"{engine}: {label} kept evidence used, not rechecked against the Hub; "
                                 "run rigtune recalibrate with --hub on")
                target, second = merged_target, merged_second
        if target is None or second is None:
            notes.append(f"{engine}: {label} not checked: {problem}; no usable kept evidence")
            continue
        verdict = check_pair(target, second, kind, ctx, engine=engine)
        path = save_record(target, second, kind, verdict)
        label = second.repo
        if verdict.status != "ok":
            state = "refused" if verdict.status == "refused" else "not checked"
            notes.append(f"{engine}: {label} {state}: {', '.join(verdict.reasons)}")
            continue
        record = load_record(path) if path else None
        if record and f"{engine} {version}" in record.refuted_by:
            notes.append(f"{engine}: {label} not offered: rigtune's check was wrong on {engine} {version}")
            continue
        accepted.append((kind, second, repo, path))
        notes.append(f"{engine}: {label} checked at {second.sha}; template: {verdict.evidence['template']}")
    count = 0
    for kind, second, repo, path in sorted(accepted, key=lambda row: row[1].num_params or row[1].size_bytes):
        if kind == "draft":
            if count == 2:
                continue
            count += 1
        alias = second.repo
        prepared.spec_pairs.append({"kind": kind, "repo": alias, "params": second.num_params,
                                    "size_bytes": second.size_bytes, "context": text_config(second.config).get("max_position_embeddings"),
                                    "record": path.name if path else None})
        prepared.spec_revisions[alias] = second.sha
        prepared.spec_bytes[alias] = second.size_bytes
        if is_local(repo):
            prepared.spec_paths[alias] = repo
    if prepared.spec_pairs and not is_local(prepared.spec.hf_id):
        prepared.spec = prepared.spec.model_copy(update={"revision": target.sha})
    return notes


def eligible_pairs(model, kind: str, ctx: int):
    return [p for p in model.spec_pairs if p["kind"] == kind and
            (kind == "assistant" or (p.get("context") or 0) >= ctx)]


def hub_off(hub: str = "on") -> bool:
    return hub == "off" or os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")


def kept_pair(target_repo: str, second_repo: str, kind: str, target_sha: Optional[str] = None,
              second_sha: Optional[str] = None) -> Optional[PairRecord]:
    records = kept_pairs(target_repo, second_repo, kind, target_sha, second_sha)
    return records[0] if records else None


def kept_pairs(target_repo: str, second_repo: str, kind: str, target_sha: Optional[str] = None,
               second_sha: Optional[str] = None) -> List[PairRecord]:
    """Every kept record of the pair, newest check first."""
    from rigtune.paths import pairs_dir
    records = []
    for path in pairs_dir().glob("*.json"):
        record = load_record(path)
        if (record and record.target.repo == target_repo and record.second.repo == second_repo and record.kind == kind
                and (target_sha is None or target_sha == record.target.sha)
                and (second_sha is None or second_sha == record.second.sha)):
            records.append(record)
    return sorted(records, key=lambda r: r.checked_at, reverse=True)


def restore_local_paths(model, draft: Optional[str]) -> bool:
    """Reattach the user-supplied directory only if its content still matches the pin."""
    wanted = {repo: sha for repo, sha in model.spec_revisions.items() if repo.startswith("local/")}
    if not wanted:
        return True
    if not draft or not is_local(draft):
        return False
    try:
        files = read_files(draft)
    except HubLookupError:
        return False
    if wanted != {files.repo: files.sha}:
        return False
    model.spec_paths[files.repo] = draft
    return True


def redact_paths(text: str, paths: Dict[str, str]) -> str:
    for alias, path in paths.items():
        text = text.replace(json.dumps(path)[1:-1], alias).replace(path, alias)
    return text


def redact_trial(trial, paths: Dict[str, str]):
    """Remove supplied private directories before a result reaches progress or a ledger."""
    if not paths:
        return trial
    if trial.error:
        trial.error = redact_paths(trial.error, paths)
    def metrics(value):
        value.errors = [redact_paths(error, paths) for error in value.errors]
        for level in value.by_concurrency.values():
            metrics(level)
    metrics(trial.metrics)
    return trial


def extra_weights(cfg, model) -> int:
    """Second-model weights at the target's activation dtype; draft KV remains unplanned."""
    from rigtune.hfconfig import dtype_bytes
    from rigtune.speculative import parse
    if not cfg.spec_decode:
        return 0
    _, repo, _ = parse(cfg.spec_decode)
    for pair in model.spec_pairs:
        if pair["repo"] == repo:
            dtype = cfg.quant if cfg.quant in ("bf16", "fp16") else model.arch.torch_dtype
            return int(pair["params"] * dtype_bytes(dtype)) if pair.get("params") else pair["size_bytes"]
    return 0


def refute(model, spec: str, engine: str, version: Optional[str]) -> bool:
    """Remember an engine disproving a positive check, scoped to its exact release."""
    from rigtune.paths import pairs_dir
    from rigtune.speculative import parse
    _, repo, _ = parse(spec)
    for pair in model.spec_pairs:
        name = pair.get("record")
        if pair.get("repo") != repo or not isinstance(name, str) or not re.fullmatch(r"[a-f0-9]{24}\.json", name):
            continue
        path = pairs_dir() / name
        record = load_record(path)
        if record and record.verdict.status == "ok":
            release = f"{engine} {version}"
            if release not in record.refuted_by:
                record.refuted_by.append(release)
                _write_record(path, record)
            return True
    return False
