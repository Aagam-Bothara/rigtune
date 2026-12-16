"""Only split real KV copies on verified full attention implementations."""

import pytest

from rigtune import parallel
from rigtune.models import ArchInfo, Config


def arch(**changes):
    a = ArchInfo(architecture="LlamaForCausalLM", num_layers=16, hidden_size=4096, num_attention_heads=32,
                 num_kv_heads=2, head_dim=128)
    return a.model_copy(update=changes)


def mla(**changes):
    return arch(architecture="DeepseekV2ForCausalLM", num_kv_heads=32, mla_head_dim=576, **changes)


@pytest.mark.parametrize("engine,version", [("vllm", "0.33.0"), ("sglang", "0.5.23")])
def test_degrees_split_only_kv_copies_and_require_a_known_version(engine, version):
    pick = parallel.choices(engine, version, arch(), 8)
    assert list(pick.dcp) == ([2, 4] if engine == "vllm" else [])
    assert list(parallel.choices(engine, version, mla(), 8).dcp) == [2, 4, 8]
    # A degree of 3 would straddle two KV heads despite dividing 12 and Q/K.
    odd = arch(num_attention_heads=36, num_kv_heads=3)
    assert list(parallel.choices(engine, version, odd, 12).dcp) == ([2, 4] if engine == "vllm" else [])
    for unsupported in ("", "0.29.0", version + ".dev1"):
        choice = parallel.choices(engine, unsupported, mla(), 8)
        assert not choice.dcp and choice.notes
    for bad in [arch(num_kv_heads=8), arch(num_attention_heads=18), arch(linear_layers=1),
                arch(sliding_window=1024), arch(architecture="Qwen4MoeForConditionalGeneration"),
                arch(architecture="Qwen4ExpForCausalLM"), arch(mla_unknown="unknown"),
                mla(layout_note="unresolved"), arch(num_kv_heads=3, num_attention_heads=24),
                arch(architecture="Other")]:
        choice = parallel.choices(engine, version, bad, 8)
        assert not choice.dcp and choice.notes


@pytest.mark.parametrize("change", [{"tp": 3, "dcp": 2}, {"dcp": 8}, {"spec_decode": "mtp:1"}, {"kernels": "attn=x"},
                                     {"extra": {"decode_context_parallel_size": 1}}, {"kv_tier": "host:2"},
                                     {"kv_dtype": "fp8_e5m2"}])
def test_validate_before_launch(change):
    cfg = Config(backend="vllm", quant="bf16", dcp=2, tp=4)
    parallel.validate_parallel(cfg, arch())
    with pytest.raises(ValueError, match="DCP"):
        parallel.validate_parallel(cfg.model_copy(update=change), arch())


def test_replica_cannot_be_mixed_with_dcp(prepared_vllm):
    from rigtune.backends import get_backend

    cfg = Config(backend="vllm", quant="bf16", dcp=2, tp=4)
    with pytest.raises(ValueError, match="replica"):
        get_backend("vllm").replica_launch_spec(cfg, prepared_vllm, 8000, 0)


@pytest.mark.parametrize("compressed", [False, True])
def test_per_rank_estimate_charges_partial_pages_once(hw_a100, prepared_vllm, compressed):
    from rigtune.memory import MemoryModel, estimate

    a = mla() if compressed else arch()
    model = prepared_vllm.model_copy(update={"arch": a})
    mm = MemoryModel(0, lambda cfg: 3 * 4097)
    cfg = Config(backend="vllm", quant="bf16", tp=4, dcp=2, batch=3)
    base = estimate(hw_a100, model, cfg.model_copy(update={"dcp": 1}), mm)
    split = estimate(hw_a100, model, cfg, mm)
    row = (576 if compressed else 2 * 128) * 16 * 2
    assert base.kv_cache == 3 * 4097 * row
    assert split.kv_cache == 3 * (2048 + (64 if compressed else 16)) * row
    assert split.weights == base.weights


def test_sglang_cuda_fused_moe_writes_are_not_verified_for_dcp():
    a = arch(architecture="Qwen3MoeForCausalLM")
    assert not parallel.choices("sglang", "0.5.23", a, 4).dcp
    assert parallel.choices("vllm", "0.33.0", a, 4).dcp


@pytest.mark.parametrize("family", ["Llama", "Qwen2", "Qwen3", "Gemma"])
def test_no_sglang_dcp_when_one_rank_can_skip_the_gather(family):
    model = arch(architecture=family + "ForCausalLM")
    s = parallel.choices("sglang", "0.5.23", model, 8)
    assert not s.dcp and "prefix" in s.reason_for("DCP")
    assert parallel.choices("vllm", "0.33.0", model, 8).dcp


def test_split_implementation_guards(monkeypatch):
    def pick(a):
        return parallel.choices("vllm", "0.33.0", a, 8)

    assert pick(mla()).dcp
    assert not pick(mla().model_copy(update={"mla_head_dim": 512})).dcp
    assert not pick(arch(head_dim=96)).dcp
    monkeypatch.setenv("VLLM_MLA_DISABLE", "1")
    assert not pick(mla()).dcp and not pick(mla()).attn_dp
