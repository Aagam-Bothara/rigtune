"""Later-child experiment for ordinary text checkpoints. Never change the parent or a saved launch."""

import json
import os
import re
from pathlib import Path

from rigtune import hfconfig
from rigtune.backends.base import BaseBackend, LaunchSpec
from rigtune.models import Config, PreparedModel
from rigtune.pairing import immutable_revision


def _weights(root: Path, expected: int) -> bool:
    files = {p.name: p.stat().st_size for p in root.glob("*.safetensors") if p.is_file()}
    index = root / hfconfig.INDEX
    if not expected or sum(files.values()) != expected or not all(files.values()):
        return False
    if not index.exists():
        return set(files) == {"model.safetensors"}
    mapped = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if not isinstance(mapped, dict) or set(mapped.values()) != set(files):
        return False
    # Even a partial index and a partial snapshot can agree on a byte count.
    return set(files) == {f"model-{i:05}-of-{len(files):05}.safetensors" for i in range(1, len(files) + 1)}


def _complete(root: Path, expected: int) -> bool:
    config, generation, tokenizer, vocab = (
        json.loads((root / name).read_text(encoding="utf-8"))
        for name in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json")
    )
    if not all(isinstance(doc, dict) and doc and "auto_map" not in doc
               for doc in (config, generation, tokenizer, vocab)):
        return False
    # The earlier measurement proved these fast-tokenizer files worked. Other formats may
    # also require external vocabularies, processors, custom model code or quantization files.
    fast = {"PreTrainedTokenizerFast", "LlamaTokenizerFast", "Qwen2Tokenizer", "Qwen2TokenizerFast"}
    if (config.get("model_type") not in {"llama", "qwen2", "qwen3", "qwen3_moe"}
            or config.keys() & {"vision_config", "audio_config", "quantization_config"}
            or tokenizer.get("tokenizer_class") not in fast
            or tokenizer.get("tokenizer_file") not in {None, "tokenizer.json"}
            or not vocab.get("model", {}).get("vocab")):
        return False
    template = tokenizer.get("chat_template") or (root / "chat_template.jinja").read_text(encoding="utf-8")
    return isinstance(template, str) and bool(template.strip()) and _weights(root, expected)


def apply_offline(spec: LaunchSpec, cfg: Config, model: PreparedModel, backend: BaseBackend) -> Path | None:
    """After a healthy measurement of this model, restrict just this child's Hub lookups.

    Only backend-generated launches are eligible. The default tokenizer follows --revision
    on both engines (see their launch_spec). A moving Hub ref is never an identity check.
    """
    from huggingface_hub import constants

    if (backend.name not in {"vllm", "sglang"} or backend.name != cfg.backend or cfg.backend != model.backend
            or cfg.tp != 1 or cfg.extra or cfg.fixed_parallel or cfg.spec_decode or cfg.quant in model.hf_paths
            or model.spec.trust_remote_code or model.arch.has_mm_config or model.hub_off or spec.cwd):
        return
    blocked = {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
               "HF_ENDPOINT", "TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE"}
    child = spec.env.keys() | spec.runtime_env.keys()
    if blocked.intersection(os.environ) or child & (blocked | {"HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"}):
        return

    repo, revision = model.spec.hf_id, model.spec.revision
    args = spec.args

    def has_value(flag: str, value: str) -> bool:
        if args.count(flag) != 1:
            return False
        i = args.index(flag) + 1
        return i < len(args) and args[i] == value

    flag = "--model-path" if backend.name == "sglang" else ("serve" if args[1:2] == ["serve"] else "--model")
    if (model.hf_path != repo or not has_value(flag, repo)
            or any(a.startswith(("--tokenizer", "--trust-remote-code", "--download-dir", "--revision="))
                   for a in args)):
        return
    try:
        if Path(constants.HF_TOKEN_PATH).exists():
            return
        root = Path(repo)
        if root.is_dir():
            if revision or "--revision" in args:
                return
        else:
            if (not immutable_revision(revision) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
                    or not has_value("--revision", revision)):
                return
            snapshot = hfconfig.snapshot_dir(model.spec, cache_dir=constants.HF_HUB_CACHE)
            if snapshot is None or snapshot.name != revision:
                return
            root = snapshot
        if _complete(root, model.arch.checkpoint_bytes or 0):
            spec.runtime_env["HF_HUB_OFFLINE"] = "1"
            if backend.name == "vllm" and revision:
                return root
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return  # Unreadable, incomplete or changing cache. Leave normal Hub resolution alone.
