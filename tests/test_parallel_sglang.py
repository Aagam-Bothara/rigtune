"""Intra-engine layouts retain full GPU width, PCIe safeguards and user-supplied flags."""

import pytest

from rigtune.backends import sglang
from rigtune.hfconfig import arch_from_config
from rigtune.models import Config, ModelSpec, PreparedModel


@pytest.fixture
def launch(monkeypatch):
    monkeypatch.setattr(sglang, "sglang_python", lambda: "python")
    monkeypatch.setattr(sglang, "feature", lambda name: True)
    monkeypatch.setattr(sglang, "engine_gpu_indices", lambda tp: list(range(tp)))
    monkeypatch.setattr(sglang, "nvlink_between", lambda group: False if group == list(range(8)) else True)

    def spec(mla, moe=False, **settings):
        raw = dict(architectures=["LlamaForCausalLM"], model_type="llama", num_hidden_layers=32,
                   num_attention_heads=32, num_key_value_heads=2, hidden_size=4096, torch_dtype="bfloat16")
        if mla:
            raw.update(architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3", num_attention_heads=128,
                       num_key_value_heads=128, hidden_size=7168, kv_lora_rank=512, qk_rope_head_dim=64,
                       qk_nope_head_dim=128)
        elif moe:
            raw.update(architectures=["Qwen3MoeForCausalLM"], model_type="qwen3_moe", head_dim=128,
                       moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8)
        model = PreparedModel(backend="sglang", spec=ModelSpec(hf_id="test/model"), arch=arch_from_config(raw))
        cfg = Config(backend="sglang", quant="bf16", tp=8, **settings)
        return sglang.SglangBackend().launch_spec(cfg, model, 12345)

    return spec


def test_dcp_uses_the_whole_tp_group_and_a_compatible_backend(launch):
    spec = launch(True, dcp=4)
    for flag, value in (("--tp-size", "8"), ("--dcp-size", "4"), ("--attention-backend", "flashinfer")):
        assert spec.args.count(flag) == 1
        assert spec.args[spec.args.index(flag) + 1] == value
    assert spec.env["NCCL_P2P_DISABLE"] == "1"
    assert spec.args.count("--disable-custom-all-reduce") == 1
    assert "--decode-context-parallel-size" not in spec.args


def test_unsafe_dcp_is_refused_before_rendering_arguments(launch):
    cfg = Config(backend="sglang", quant="bf16", tp=8, dcp=3)
    assert sglang.SglangBackend().known_failure(cfg)
    with pytest.raises(ValueError):
        launch(False, dcp=3)
    with pytest.raises(ValueError):
        launch(False, dcp=8)  # two KV heads, only four identical copies each
    with pytest.raises(ValueError):
        launch(False, dcp=2, extra={"decode_context_parallel_size": 4})


def test_user_supplied_dcp_is_kept_as_given(launch):
    spec = launch(False, extra={"decode_context_parallel_size": 2})
    assert spec.args.count("--decode-context-parallel-size") == 1
    assert spec.args[spec.args.index("--decode-context-parallel-size") + 1] == "2"
    assert "--dcp-size" not in spec.args and "--attention-backend" not in spec.args
    with pytest.raises(ValueError, match="prefix"):
        launch(False, dcp=2)
    auto = launch(True, dcp=2)
    assert "--dcp-size" in auto.args and "--decode-context-parallel-size" not in auto.args


@pytest.mark.parametrize("mla", [False, True])
def test_attention_dp_keeps_engine_totals_and_pcie_guards(launch, mla):
    spec = launch(mla, moe=True, attn_dp=4, batch=64, prefill_budget=4096)
    # SGLang divides both request slots and chunked prefill across the four local schedulers.
    for flag, value in (("--tp-size", "8"), ("--attn-dp-size", "4"), ("--max-running-requests", "64"),
                        ("--chunked-prefill-size", "4096")):
        assert spec.args.count(flag) == 1
        assert spec.args[spec.args.index(flag) + 1] == value
    assert not {"--dp-size", "--enable-dp-attention", "--dcp-size", "--attention-backend"}.intersection(spec.args)
    assert spec.env["NCCL_P2P_DISABLE"] == "1"
    assert spec.args.count("--disable-custom-all-reduce") == 1


def test_attention_dp_rechecks_width_conflicts_and_model_before_launch(launch):
    cfg = Config(backend="sglang", quant="bf16", tp=8, attn_dp=3)
    assert sglang.SglangBackend().known_failure(cfg)
    with pytest.raises(ValueError):
        launch(True, attn_dp=3)
    with pytest.raises(ValueError):
        launch(True, attn_dp=4, dcp=2)
    with pytest.raises(ValueError):
        launch(True, attn_dp=4, extra={"dp_size": 2})
    with pytest.raises(ValueError):
        launch(False, attn_dp=4)  # dense Llama is outside the verified MoE layouts


def test_seed_attention_dp_keeps_the_original_spelling(launch):
    alias = launch(True, extra={"attention_data_parallel_size": 4})
    assert alias.args.count("--attention-data-parallel-size") == 1
    assert alias.args[alias.args.index("--attention-data-parallel-size") + 1] == "4"
    assert "--attn-dp-size" not in alias.args
    legacy = launch(True, extra={"dp_size": 4, "enable_dp_attention": True})
    assert legacy.args.count("--dp-size") == legacy.args.count("--enable-dp-attention") == 1
    assert legacy.args[legacy.args.index("--dp-size") + 1] == "4"
    assert "--attn-dp-size" not in legacy.args
    assert "--attn-dp-size" in launch(True, attn_dp=4).args


@pytest.mark.parametrize("vram,batch,reserve_mib", [
    (80, 300, 3600),   # 300 * 4 * 3, global cap before splitting requests across schedulers
    (80, 304, 5472),   # 304 * 4 * 4.5, surcharge strictly above 300
    (40, 512, 1920),   # 160 * 4 * 3, physical TP8 cap on this card (attention TP2 would give 32)
    (80, 1024, 9216),  # 512 * 4 * 4.5, engine cap
])
def test_attention_dp_decode_graph_reserve(vram, batch, reserve_mib):
    cfg = Config(backend="sglang", quant="bf16", tp=8, batch=batch)
    total = vram * 1024**3
    assert sglang.sglang_graph_bytes(cfg, total, "0.5.23") == 0
    split = cfg.model_copy(update={"attn_dp": 4})
    assert sglang.sglang_graph_bytes(split, total, "0.5.23") == reserve_mib * 1024**2


@pytest.mark.parametrize("vram,version", [(0, "0.5.23"), (24, "unknown")])
def test_unknown_graph_cap_budgets_the_largest_graph(vram, version):
    cfg = Config(backend="sglang", quant="bf16", tp=8, batch=512, attn_dp=8)
    assert sglang.sglang_graph_bytes(cfg, vram * 2**30, version) == 18 * 2**30


def test_only_automatic_attention_dp_balances_by_total_requests(launch):
    args = launch(True, attn_dp=2).args
    flag = "--load-balance-method"
    assert args.count(flag) == 1 and args[args.index(flag) + 1] == "total_requests"
    assert flag not in launch(True, dcp=2).args
    assert flag not in launch(True, extra={"attn_dp_size": 2}).args
    fixed = launch(True, extra={"attn_dp_size": 2, "load_balance_method": "round_robin"}).args
    assert fixed.count(flag) == 1 and fixed[fixed.index(flag) + 1] == "round_robin"
