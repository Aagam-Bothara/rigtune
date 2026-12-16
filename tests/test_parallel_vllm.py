"""Check actual vLLM launch arguments and placement, without starting an engine."""

import pytest

from rigtune.backends import get_backend, vllm
from rigtune.models import Config


@pytest.fixture
def gqa(prepared_vllm, monkeypatch):
    # Synthetic TP4 Llama with two copies of each KV head.
    prepared_vllm.arch.num_kv_heads = 2
    monkeypatch.setattr(vllm, "vllm_serve_head", lambda model: ["vllm", "serve", model])
    monkeypatch.setattr(vllm, "engine_gpu_indices", lambda width: list(range(width)))
    monkeypatch.setattr(vllm, "nvlink_between", lambda group: False)
    return prepared_vllm


def test_dcp_reuses_tp_ranks_and_keeps_pcie_guards_and_prefix_setting(gqa):
    backend = get_backend("vllm")
    cfg = Config(backend="vllm", quant="bf16", tp=4, dcp=2, prefix_cache=False)
    assert backend.known_failure(cfg) is None
    spec = backend.launch_spec(cfg, gqa, 8123)
    args = spec.args
    assert args.count("--decode-context-parallel-size") == 1
    assert args[args.index("--decode-context-parallel-size") + 1] == "2"
    assert args[args.index("--tensor-parallel-size") + 1] == "4"
    assert "--no-enable-prefix-caching" in args and "--data-parallel-size" not in args
    assert spec.env["NCCL_P2P_DISABLE"] == "1" and args.count("--disable-custom-all-reduce") == 1


def test_never_duplicate_or_override_the_users_dcp_argument(gqa):
    backend = get_backend("vllm")
    cfg = Config(backend="vllm", quant="bf16", tp=4, extra={"decode_context_parallel_size": "2"})
    args = backend.launch_spec(cfg, gqa, 8123).args
    assert args.count("--decode-context-parallel-size") == 1
    assert args[args.index("--decode-context-parallel-size") + 1] == "2"
    with pytest.raises(ValueError):
        backend.launch_spec(cfg.model_copy(update={"dcp": 2}), gqa, 8123)


def test_dcp_support_is_rechecked_at_launch_on_reloaded_profiles(gqa):
    backend = get_backend("vllm")
    cfg = Config(backend="vllm", quant="bf16", tp=4, dcp=2)
    gqa.arch.architecture = "Qwen4MoeForConditionalGeneration"
    with pytest.raises(ValueError):
        backend.launch_spec(cfg, gqa, 8123)


def test_dcp_with_tier_is_refused_before_launch(gqa):
    backend = get_backend("vllm")
    cfg = Config(backend="vllm", quant="bf16", tp=4, dcp=2, kv_tier="host:4")
    assert backend.known_failure(cfg)
    with pytest.raises(ValueError):
        backend.launch_spec(cfg, gqa, 8123)


def test_no_dcp_in_a_split_server_or_replica(gqa):
    backend = get_backend("vllm")
    cfg = Config(backend="vllm", quant="bf16", tp=4, dcp=2)
    with pytest.raises(ValueError):
        backend.disagg_launch_spec(cfg, gqa, 8123, "decode", {}, 0, 8124)
    with pytest.raises(ValueError):
        backend.replica_launch_spec(cfg, gqa, 8123, [0, 1, 2, 3])
