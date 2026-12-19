"""Attention groups use the same physical GPUs. They are independent of the DCP pressure signal."""

import pytest

from rigtune import parallel
from rigtune.models import Config
from tests.test_parallel import arch, mla


def moe(**changes):
    return arch(architecture="Qwen3MoeForCausalLM", **changes)


@pytest.mark.parametrize("engine,version", [("vllm", "0.33.0"), ("sglang", "0.5.23")])
def test_only_offer_proven_attention_groups(engine, version):
    for bad in (arch(), moe(num_attention_heads=18), moe(linear_layers=1),
                arch(architecture="Qwen4ExpForCausalLM"), mla(mla_unknown="unknown")):
        assert not parallel.choices(engine, version, bad, 8).attn_dp
    assert not parallel.choices(engine, version + ".dev", moe(), 8).attn_dp
    assert parallel.choices(engine, version, moe(), 8).attn_dp == (2, 4, 8)
    assert parallel.choices(engine, version, mla(), 8).attn_dp == (2, 4, 8)
    # W=12, K=4. T=6 and T=3 cannot split or replicate four KV heads evenly.
    a = moe(num_attention_heads=48, num_kv_heads=4)
    assert parallel.choices(engine, version, a, 12).attn_dp == (3, 6, 12)


@pytest.mark.parametrize("change", [{"attn_dp": 3}, {"dcp": 2}, {"extra": {"attn_dp_size": 2}},
                                     {"kernels": "attn=triton"}, {"spec_decode": "ngram:1"},
                                     {"kv_tier": "host:2"}, {"kv_dtype": "fp8_e5m2"}])
def test_attention_dp_guard_at_launch(change):
    cfg = Config(backend="sglang", quant="bf16", tp=8, attn_dp=4)
    parallel.validate_parallel(cfg, moe())
    with pytest.raises(ValueError, match="attention DP"):
        parallel.validate_parallel(cfg.model_copy(update=change), moe())
    with pytest.raises(ValueError, match="attention DP"):
        parallel.validate_parallel(cfg, arch())


@pytest.mark.parametrize("engine,key", [("vllm", "data_parallel_size"), ("sglang", "attn_dp_size"),
                                         ("sglang", "attention_data_parallel_size")])
def test_explicit_groups_keep_their_width(engine, key):
    cfg = Config(backend=engine, quant="bf16", tp=8, extra={key: "4"})
    assert parallel.explicit_parallel(cfg)
    assert parallel.attention_groups(cfg) == 4
    assert parallel.attention_groups(cfg.model_copy(update={"extra": {}})) == 1
    assert parallel.attention_groups(cfg.model_copy(update={"extra": {}, "attn_dp": 2})) == 2


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_attention_dp_budget_checks_attention_group_and_full_history(hw_a100, prepared_vllm, engine):
    from rigtune.memory import MemoryModel, estimate

    model = prepared_vllm.model_copy(update={"arch": moe(num_kv_heads=8)})
    mm = MemoryModel(0, lambda cfg: 4096)
    cfg = Config(backend=engine, quant="bf16", tp=8, attn_dp=4)
    group = estimate(hw_a100, model, cfg.model_copy(update={"tp": 2}), mm)
    split = estimate(hw_a100, model, cfg, mm)
    assert split.kv_cache == group.kv_cache == 4096 * 16 * 4 * 2 * 128 * 2
    assert split.weights == group.weights == model.weights_for("bf16") // 2
    assert split.config_key == cfg.key()


@pytest.mark.parametrize("setting", [{"batch": 3}, {"batch": 7}, {"prefill_budget": 112}])
def test_sglang_avoid_truncating_group_batch_and_misaligned_prefill(setting):
    cfg = Config(backend="sglang", quant="bf16", tp=8, attn_dp=4)
    with pytest.raises(ValueError, match="attention DP"):
        parallel.validate_parallel(cfg.model_copy(update=setting), moe())


def test_explicit_names_before_parsing():
    assert parallel.explicit_parallel_flags(["--attention-data-parallel-size=4"])
    assert not parallel.explicit_parallel_flags(["attention-backend", "tensor-parallel-size"])


def test_sglang_unknown_default_chunk_cannot_be_proved_aligned_for_three_groups():
    cfg = Config(backend="sglang", quant="bf16", tp=12, attn_dp=3, batch=48)
    a = moe(num_attention_heads=48, num_kv_heads=4)
    with pytest.raises(ValueError, match="prefill"):
        parallel.validate_parallel(cfg, a)
    parallel.validate_parallel(cfg.model_copy(update={"prefill_budget": 6144}), a)


@pytest.mark.parametrize("engine,extra", [
    ("vllm", {"data_parallel_size": "2"}), ("sglang", {"attn_dp_size": "2"}),
    ("sglang", {"enable_dp_attention": True, "dp_size": "2"}),
])
@pytest.mark.parametrize("quant,size", [("bf16", 2), ("fp8", 1), ("ckpt-fp8", 1)])
@pytest.mark.parametrize("family,sparse", [("DeepseekV3", 3), ("Qwen3Moe", 4)])
def test_only_routed_experts_share_the_full_width(hw_a100, prepared_vllm, engine, extra, quant, size, family, sparse):
    from rigtune.hfconfig import arch_from_config
    from rigtune.memory import MemoryModel, estimate

    raw = dict(architectures=[family + "ForCausalLM"], num_hidden_layers=8, num_attention_heads=32,
               hidden_size=4096, moe_intermediate_size=1024)
    if family == "DeepseekV3":
        raw.update(n_routed_experts=16, first_k_dense_replace=1, moe_layer_freq=2,
                   kv_lora_rank=512, qk_rope_head_dim=64)
    else:
        raw.update(num_experts=16, decoder_sparse_step=2)
    if quant == "ckpt-fp8":
        raw.update(quantization_config=dict(quant_method="fp8", activation_scheme="dynamic"))
    a = arch_from_config(raw, for_tp=True)
    routed = sparse * 16 * 4096 * 1024 * 3 * size
    remainder = 4 * 2**30
    model = prepared_vllm.model_copy(update=dict(backend=engine, arch=a, weights_bytes={quant: routed + remainder}))
    mm = MemoryModel(0, lambda cfg: 4096)
    cfg = Config(backend=engine, quant=quant, tp=8, attn_dp=2)
    for variant in [cfg, cfg.model_copy(update={"attn_dp": 1, "extra": extra})]:
        assert estimate(hw_a100, model, variant, mm).weights == routed // 8 + remainder // 4
    assert estimate(hw_a100, model, cfg.model_copy(update={"attn_dp": 1}), mm).weights == (routed + remainder) // 8


@pytest.mark.parametrize("family,total,unpadded,padded", [
    ("DeepseekV2", 472_000_000_000, 62_320_614_400, 80_880_409_600),
    ("Qwen3Moe", 470_000_000_000, 60_725_901_056, 79_650_600_704),
])
@pytest.mark.parametrize("quant,scale", [("bf16", 1), ("fp8", 2)])
def test_sglang_pads_each_local_expert_shard_only(hw_a100, prepared_vllm, family, total, unpadded, padded,
                                                 quant, scale):
    from rigtune.hfconfig import arch_from_config
    from rigtune.memory import MemoryModel, estimate

    raw = dict(architectures=[family + "ForCausalLM"], num_attention_heads=128, moe_intermediate_size=1536)
    if family == "DeepseekV2":
        raw.update(num_hidden_layers=60, hidden_size=5120, n_routed_experts=160, first_k_dense_replace=1,
                   kv_lora_rank=512, qk_rope_head_dim=64)
    else:
        raw.update(num_hidden_layers=94, hidden_size=4096, num_experts=128)
    prepared_vllm.arch = arch_from_config(raw, for_tp=True)
    prepared_vllm.weights_bytes = {quant: total // scale}
    mm = MemoryModel(0, lambda cfg: 0)
    # 1536 / 8 = 192 columns, rounded to 256 only on SGLang. The remainder is sharded four ways.
    for backend, expected in [("vllm", unpadded), ("sglang", padded)]:
        model = prepared_vllm.model_copy(deep=True, update={"backend": backend})
        cfg = Config(backend=backend, quant=quant, tp=8, attn_dp=2)
        assert estimate(hw_a100, model, cfg, mm).weights == expected // scale
        assert estimate(hw_a100, model, cfg.model_copy(update={"attn_dp": 1}), mm).weights == total // scale // 8
        model.arch.routed_width = 1537  # non-divisible geometry cannot be credited
        assert estimate(hw_a100, model, cfg, mm).weights == total // scale // 4
