"""Startup experiments may change only the trial child's environment."""

import os

import pytest

from rigtune.backends import fork_policy
from rigtune.backends.base import LaunchSpec
from rigtune.backends.facts import EngineFacts
from rigtune.backends.vllm import VllmBackend
from rigtune.models import ArchInfo, Config, GPUInfo, ModelSpec, PreparedModel

METHOD = "VLLM_WORKER_MULTIPROC_METHOD"
GEMMA = "Gemma4ForConditionalGeneration"


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.setattr(fork_policy.platform, "system", lambda: "Linux")
    monkeypatch.setattr(fork_policy.platform, "release", lambda: "6.8.0")
    monkeypatch.setattr(os, "environ", {"CUDA_VISIBLE_DEVICES": "0"})
    gpu = GPUInfo(vendor="nvidia", name="A100", compute_capability=(8, 0), uuid="GPU-123")
    monkeypatch.setattr(fork_policy, "_probe_gpus_pynvml", lambda: [gpu])
    arch = ArchInfo(architecture="Qwen3ForCausalLM", num_layers=4, hidden_size=32,
                    num_attention_heads=4, num_kv_heads=4, head_dim=8)
    model = PreparedModel(spec=ModelSpec(hf_id="org/model"), backend="vllm", arch=arch)
    cfg = Config(backend="vllm", quant="bf16")
    backend = VllmBackend()
    facts = EngineFacts(engine="vllm", version="0.33.0", archs=[arch.architecture, GEMMA],
                        flags={"--mm-tensor-ipc": {"default": "direct_rpc"}})
    monkeypatch.setattr(backend, "facts", lambda: facts)
    spec = LaunchSpec(args=["/bin/vllm", "serve", "org/model", "--port", "5000", "--dtype", "bfloat16"])
    return spec, cfg, model, backend


def test_only_trial_child_changes(trial):
    spec, *_ = trial
    spec.runtime_env["TRITON_CACHE_DIR"] = "cache"
    before = list(spec.args)
    fork_policy.apply_fork(*trial)
    assert spec.runtime_env == {"TRITON_CACHE_DIR": "cache", METHOD: "fork"}
    assert not spec.env and METHOD not in os.environ and spec.args == before


@pytest.mark.parametrize("ipc,expected", [("direct_rpc", True), ("torch_shm", False), (None, False)])
def test_text_only_gemma_still_needs_verified_ipc(trial, ipc, expected):
    spec, cfg, model, backend = trial
    model.arch.architecture = GEMMA
    cfg.text_only = True
    spec.args.append("--language-model-only")
    backend.facts().flags["--mm-tensor-ipc"]["default"] = ipc
    fork_policy.apply_fork(*trial)
    assert (METHOD in spec.runtime_env) is expected


@pytest.mark.parametrize("layer", ["process", "env", "runtime_env"])
def test_explicit_spawn_wins(trial, layer):
    spec, *_ = trial
    (os.environ if layer == "process" else getattr(spec, layer))[METHOD] = "spawn"
    fork_policy.apply_fork(*trial)
    assert spec.runtime_env == ({METHOD: "spawn"} if layer == "runtime_env" else {})


@pytest.mark.parametrize("args", [
    ["--numa-bind"], ["--config", "custom.yaml"], ["--mm_tensor_ipc=torch_shm"],
    ["--mm-tensor-ipc", "torch_shm"], ["-tp", "2"], ["--distributed-executor-backend", "ray"],
    ["--trust-remote-code"], ["--unknown"], ["--language-model-only"],
])
def test_command_overrides_keep_default(trial, args):
    trial[0].args.extend(args)
    fork_policy.apply_fork(*trial)
    assert not trial[0].runtime_env


@pytest.mark.parametrize("field,value", [
    ("backend", "sglang"), ("tp", 2), ("attn_dp", 2), ("dcp", 2),
    ("extra", {"numa_bind": True}), ("fixed_parallel", True), ("spec_decode", "mtp:3"),
    ("kv_tier", "host:4"), ("text_only", True),
])
def test_unreviewed_config_keeps_default(trial, field, value):
    setattr(trial[1], field, value)
    fork_policy.apply_fork(*trial)
    assert not trial[0].runtime_env


@pytest.mark.parametrize("key,value", [
    ("CUDA_VISIBLE_DEVICES", ""), ("CUDA_VISIBLE_DEVICES", "0,1"), ("CUDA_VISIBLE_DEVICES", "5"),
    ("CUDA_VISIBLE_DEVICES", "MIG-123"), ("RAY_ADDRESS", "auto"), ("WSL_DISTRO_NAME", "ubuntu"),
    ("VLLM_PLUGINS", "custom"), ("VLLM_TARGET_DEVICE", "cpu"),
])
def test_unsafe_environment_keeps_default(trial, key, value):
    os.environ[key] = value
    fork_policy.apply_fork(*trial)
    assert not trial[0].runtime_env


@pytest.mark.parametrize("issue", [
    "mac", "wsl", "unknown_gpu", "no_gpu", "no_probe", "old_version", "unregistered",
    "unknown_arch", "mm", "remote", "wrapper", "other_backend",
])
def test_unknown_paths_keep_default(trial, monkeypatch, issue):
    spec, _, model, backend = trial
    if issue == "mac":
        monkeypatch.setattr(fork_policy.platform, "system", lambda: "Darwin")
    elif issue == "wsl":
        monkeypatch.setattr(fork_policy.platform, "release", lambda: "5.0-Microsoft-WSL2")
    elif issue == "unknown_gpu":
        def unavailable():
            raise OSError
        monkeypatch.setattr(fork_policy, "_probe_gpus_pynvml", unavailable)
    elif issue == "no_gpu":
        monkeypatch.setattr(fork_policy, "_probe_gpus_pynvml", lambda: [])
    elif issue == "no_probe":
        monkeypatch.setattr(backend, "facts", lambda: None)
    elif issue == "old_version":
        backend.facts().version = "0.32.0"
    elif issue == "unregistered":
        backend.facts().archs = None
    elif issue == "unknown_arch":
        model.arch.architecture = "CustomForCausalLM"
        backend.facts().archs.append(model.arch.architecture)
    elif issue == "mm":
        model.arch.has_mm_config = True
    elif issue == "remote":
        model.spec.trust_remote_code = True
    elif issue == "wrapper":
        spec.args[0] = "launcher"
    elif issue == "other_backend":
        model.backend = "sglang"
    fork_policy.apply_fork(*trial)
    assert not spec.runtime_env


def test_launch_spec_on_the_gemma_pilot(trial, monkeypatch):
    from rigtune.backends import vllm

    _, cfg, model, backend = trial
    model.arch.architecture = GEMMA
    cfg.text_only = True
    monkeypatch.setattr(vllm, "kernel_cache_env", lambda: {"VLLM_CACHE_ROOT": "cache"})
    monkeypatch.setattr(vllm, "_serve_cli", lambda: "/bin/vllm")
    monkeypatch.setattr(backend, "config_refusal", lambda *_: None)
    spec = backend.launch_spec(cfg, model, 5000)
    fork_policy.apply_fork(spec, cfg, model, backend)
    assert spec.runtime_env[METHOD] == "fork"


def test_unreadable_probe_skips_fork(trial, monkeypatch):
    def unreadable():
        raise OSError

    monkeypatch.setattr(trial[3], "facts", unreadable)
    fork_policy.apply_fork(*trial)
    assert not trial[0].runtime_env
