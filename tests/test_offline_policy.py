"""A healthy earlier launch alone cannot prove that later children can use only local files."""

import json
import os
from types import SimpleNamespace

import pytest

from rigtune import hfconfig
from rigtune.backends.base import LaunchSpec
from rigtune.models import Config

SHA = "a" * 40
SHARDS = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


@pytest.fixture
def snapshot(tmp_path, monkeypatch, prepared_vllm):
    from huggingface_hub import constants

    for key in list(os.environ):
        if key.startswith(("HF_", "HUGGING", "TRANSFORMERS_", "PYTORCH_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(tmp_path / "token"))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    root = tmp_path / "models--org--model" / "snapshots" / SHA
    root.mkdir(parents=True)
    for name, body in {
        "config.json": {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
        "generation_config.json": {"eos_token_id": 1},
        "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast", "chat_template": "template"},
        "tokenizer.json": {"model": {"type": "BPE", "vocab": {"one": 1}}},
        hfconfig.INDEX: {"weight_map": dict(zip(["a", "b"], SHARDS))},
    }.items():
        (root / name).write_text(json.dumps(body), encoding="utf-8")
    for shard in SHARDS:
        (root / shard).write_bytes(b"test")
    prepared_vllm.arch.checkpoint_bytes = 8
    prepared_vllm.spec.hf_id = prepared_vllm.hf_path = str(root)
    return root, prepared_vllm


def launch(model, engine="vllm", pinned=False):
    if pinned:
        model.spec.hf_id = model.hf_path = "org/model"
        model.spec.revision = SHA
    model.backend = engine
    args = (["vllm", "serve"] if engine == "vllm" else ["python", "-m", "sglang.launch_server", "--model-path"])
    args += [model.hf_path, "--served-model-name", model.spec.hf_id]
    if pinned:
        args += ["--revision", SHA]
    return LaunchSpec(args), Config(backend=engine, quant="bf16"), model, SimpleNamespace(name=engine)


def apply(*args):
    from rigtune.backends.offline_policy import apply_offline

    apply_offline(*args)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("pinned", [True, False])
def test_complete_local_or_pinned_snapshot_only_changes_child_runtime_env(snapshot, engine, pinned):
    trial = launch(snapshot[1], engine, pinned)
    spec = trial[0]
    command = list(spec.args)
    spec.runtime_env["OTHER"] = "keep"
    apply(*trial)
    assert spec.runtime_env == {"OTHER": "keep", "HF_HUB_OFFLINE": "1"}
    assert spec.args == command and not spec.env and "HF_HUB_OFFLINE" not in os.environ


@pytest.mark.parametrize("missing", ["config.json", "generation_config.json", "tokenizer.json",
                                     "tokenizer_config.json", hfconfig.INDEX, SHARDS[1]])
def test_missing_file_stays_online(snapshot, missing):
    root, model = snapshot
    (root / missing).unlink()
    trial = launch(model)
    apply(*trial)
    assert not trial[0].runtime_env


@pytest.mark.parametrize("risk", ["auth", "saved-token", "explicit", "remote", "unpinned", "wrong-commit",
                                  "other-tokenizer", "revision-flag", "other-repo", "template", "corrupt",
                                  "unknown-tokenizer", "truncated", "unlisted-shard", "draft", "custom-code",
                                  "multimodal"])
def test_unproven_or_explicit_paths_are_untouched(snapshot, monkeypatch, risk):
    root, model = snapshot
    trial = launch(model, pinned=True)
    spec, cfg = trial[:2]
    if risk == "auth":
        monkeypatch.setenv("HF_TOKEN", "placeholder")
    elif risk == "saved-token":
        (root.parents[2] / "token").write_text("placeholder")
    elif risk == "explicit":
        spec.env["HF_HUB_OFFLINE"] = "0"
    elif risk == "remote":
        model.spec.trust_remote_code = True
    elif risk == "unpinned":
        model.spec.revision = "main"
        spec.args[-1] = "main"
    elif risk == "wrong-commit":
        monkeypatch.setattr(hfconfig, "snapshot_dir", lambda *a, **kw: root)
        model.spec.revision = spec.args[-1] = "b" * 40
    elif risk == "other-tokenizer":
        spec.args += ["--tokenizer-revision=main"]
    elif risk == "revision-flag":
        spec.args[-1] = "main"
    elif risk == "other-repo":
        spec.args[2] = "other/repo"
    elif risk == "unknown-tokenizer":
        (root / "tokenizer_config.json").write_text('{"tokenizer_class":"Custom","chat_template":"ok"}')
    elif risk == "template":
        (root / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')
    elif risk == "corrupt":
        (root / "tokenizer.json").write_text("{")
    elif risk == "truncated":
        (root / SHARDS[1]).write_bytes(b"x")
    elif risk == "unlisted-shard":
        (root / SHARDS[1]).unlink()
        (root / hfconfig.INDEX).write_text(json.dumps({"weight_map": {"a": SHARDS[0]}}))
        model.arch.checkpoint_bytes = 4
    elif risk == "draft":
        cfg.spec_decode = "draft:org/draft:3"
    elif risk == "custom-code":
        (root / "config.json").write_text('{"model_type":"llama","auto_map":{"AutoConfig":"other/model"}}')
    else:
        model.arch.has_mm_config = True
    apply(*trial)
    assert not spec.runtime_env

def test_direct_snapshot_single_file_and_vllm_module(snapshot):
    root, model = snapshot
    for name in [*SHARDS, hfconfig.INDEX]:
        (root / name).unlink()
    (root / "model.safetensors").write_bytes(b"complete")
    trial = launch(model)
    spec = trial[0]
    spec.args = ["python", "-m", "vllm.entrypoints.openai.api_server", "--model", str(root)]
    apply(*trial)
    assert spec.runtime_env == {"HF_HUB_OFFLINE": "1"}


@pytest.mark.parametrize("mode,warm,offline", [
    ("offline", False, False), ("offline", True, True), ("offline-control", True, False)
])
def test_vllm_offline_arms_share_one_compile_path(snapshot, mode, warm, offline):
    from rigtune.backends import startup_policy
    from rigtune.models import TrialTiming

    root, model = snapshot
    spec, cfg, model, backend = launch(model, pinned=True)
    timing = TrialTiming()
    startup_policy.prepare(spec, mode, timing, cfg, model, backend, warm)
    assert spec.args[2] == str(root)
    assert spec.args[4] == "org/model"  # the served name stays the same
    assert spec.runtime_env == ({"HF_HUB_OFFLINE": "1"} if offline else {})
    assert timing.startup_trial == ("offline" if offline else "offline-control")
    assert timing.compile_key_changed is True
    assert str(root) not in timing.model_dump_json()
