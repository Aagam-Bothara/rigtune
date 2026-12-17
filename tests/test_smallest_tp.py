"""The sharded starting grid must fit every selected card, before a server is started."""

from __future__ import annotations

import json

import pytest

from rigtune import layout
from rigtune.backends.llamacpp import LlamaCppCudaBackend
from rigtune.backends.sglang import SglangBackend
from rigtune.backends.vllm import VllmBackend
from rigtune.calibrate.pressure import allow_overload
from rigtune.hfconfig import arch_from_config, load_arch
from rigtune.memory import plan
from rigtune.models import Config, GiB, ModelSpec, PreparedModel
from tests.test_mla import V3


@pytest.fixture(autouse=True)
def visible_order(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def machine(hw, *free):
    return hw.model_copy(update={"gpus": [
        hw.gpu.model_copy(update={"index": i, "vram_free_bytes": n * GiB, "vram_total_bytes": 80 * GiB})
        for i, n in enumerate(free)
    ]})


def model(be, weights, raw=None):
    raw = raw or dict(num_hidden_layers=8, hidden_size=3072, num_attention_heads=24, num_key_value_heads=6)
    return PreparedModel(backend=be.name, arch=arch_from_config(raw), spec=ModelSpec(hf_id="test/local"),
                         weights_bytes={"bf16": weights * GiB})


def checkpoint(tmp_path, be, weights, raw):
    """Read the same additional split constraints a freshly prepared model carries."""
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    spec = ModelSpec(hf_id=str(tmp_path))
    return PreparedModel(backend=be.name, arch=load_arch(spec), spec=spec, weights_bytes={"bf16": weights * GiB})


def row(be, **fields):
    base = Config(backend=be.name, quant="bf16", ctx=2048, batch=16, gpu_memory_utilization=0.95)
    return base.model_copy(update=fields)


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
def test_first_legal_width_can_leave_gpus_idle(hw_a100, backend):
    be = backend()
    hw = machine(hw_a100, 79, 79, 79, 79)
    pm = model(be, 150)  # 75 GiB per GPU plus overhead fails at TP2. TP3 splits both 24 and 6.
    grid = [row(be), row(be, gpu_memory_utilization=0.9), row(be, batch=64), row(be, batch=256, ctx=65536)]
    before = [c.model_dump() for c in grid]
    kept = layout.smallest_tp_plan(hw, pm, grid, be)
    assert [(c.tp, c.batch, c.gpu_memory_utilization) for c, _ in kept] == [(3, 16, 0.9), (3, 64, 0.9)]
    assert all(e.feasible and e.config_key == c.key() and e.weights == 50 * GiB for c, e in kept)
    assert [c.model_dump() for c in grid] == before


def test_a_single_gpu_fit_preserves_the_original_grid_and_fraction(hw_a100):
    be = VllmBackend()
    hw = machine(hw_a100, 79, 79)
    pm = model(be, 50)
    grid = [row(be), row(be, batch=64)]
    kept = layout.smallest_tp_plan(hw, pm, grid, be)
    assert kept and kept == plan(hw, pm, grid, be.memory_model(hw))


@pytest.mark.parametrize("heads,kv,full,expected", [
    (9, 3, None, 3),  # query heads do not split across two
    (24, 3, None, 3),  # K and T must divide one another
    (24, 6, 3, 3),  # full-attention layers impose a second constraint
    (24, 1, None, 2),  # one KV head can be copied
])
def test_head_constraints(hw_a100, heads, kv, full, expected):
    be = VllmBackend()
    pm = model(be, 100)
    pm.arch.num_attention_heads, pm.arch.num_kv_heads, pm.arch.full_kv_heads = heads, kv, full
    [(cfg, _)] = layout.smallest_tp_plan(machine(hw_a100, 79, 79, 79), pm, [row(be)], be)
    assert cfg.tp == expected


@pytest.mark.parametrize("dims", [
    {"intermediate_size": 4096}, {"moe_intermediate_size": 2048},
    {"moe_intermediate_size": 768, "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}},
])
def test_unshardable_projection_or_fp8_block_rules_out_an_apparent_fit(hw_a100, dims, tmp_path):
    be = VllmBackend()
    # 12 heads allow TP3. 4096 and 2048 do not. For block FP8, 768/4 = 192 is not block-aligned.
    blocked = "quantization_config" in dims
    raw = dict(V3, num_attention_heads=16 if blocked else 12, v_head_dim=128, **dims)
    pm = checkpoint(tmp_path, be, 200 if blocked else 150, raw)
    count = 4 if blocked else 3
    assert not layout.smallest_tp_plan(machine(hw_a100, *([79] * count)), pm, [row(be)], be)


def test_mla_ignores_advertised_kv_heads_but_sglang_checks_routed_experts(hw_a100, tmp_path):
    hw = machine(hw_a100, 79, 79)
    raw = dict(V3, num_key_value_heads=3, n_routed_experts=1)
    be = VllmBackend()
    [(c, _)] = layout.smallest_tp_plan(hw, checkpoint(tmp_path, be, 100, raw), [row(be)], be)
    assert c.tp == 2
    sg = SglangBackend()
    assert not layout.smallest_tp_plan(hw, checkpoint(tmp_path, sg, 100, raw), [row(sg)], sg)


def test_check_each_reservation_and_report_the_tightest_rank(hw_a100):
    be = VllmBackend()
    pm = model(be, 100)
    hw = machine(hw_a100, 79, 63, 79, 79)
    assert not layout.smallest_tp_plan(hw, pm, [row(be)], be)  # second card cannot reserve 72 GiB
    hw.gpus[1].vram_total_bytes = 64 * GiB
    [(cfg, est)] = layout.smallest_tp_plan(hw, pm, [row(be)], be)
    assert cfg.tp == 2 and est.budget == int(0.9 * 64 * GiB)


def test_overload_wrapper_can_change_minimum_width(hw_a100):
    be = VllmBackend()
    pm = model(be, 120, V3)
    hw = machine(hw_a100, 79, 79, 79, 79)
    grid = [row(be, ctx=32768)]
    [(base, _)] = layout.smallest_tp_plan(hw, pm, grid, be)
    allow_overload({be.name: be}, 4)
    [(overloaded, e)] = layout.smallest_tp_plan(hw, pm, grid, be)
    assert (base.tp, overloaded.tp) == (4, 2)
    assert e.kv_cache == 70_272 * 32768


def test_no_width_for_an_unknown_pool_no_cards_or_a_backend_without_tp(hw_a100):
    be = VllmBackend()
    hw = machine(hw_a100, 79, 79)
    assert not layout.smallest_tp_plan(hw, model(be, 100, dict(V3, index_topk=2048)), [row(be)], be)
    assert not layout.smallest_tp_plan(machine(hw_a100), model(be, 100), [row(be)], be)
    lc = LlamaCppCudaBackend()
    assert not layout.smallest_tp_plan(hw, model(lc, 100), [row(lc)], lc)


def test_backend_refusal_and_unknown_weight_size_cannot_start_a_search(hw_a100):
    be = VllmBackend()
    grid = [row(be, quant="missing"), row(be, spec_decode="mtp:3", kv_dtype="fp8_e5m2")]
    assert not layout.smallest_tp_plan(machine(hw_a100, 79, 79), model(be, 100), grid, be)


@pytest.mark.parametrize("order", ["2,0,1", "GPU-two,GPU-zero,GPU-one"])
def test_cuda_visibility_changes_which_cards_must_fit(hw_a100, monkeypatch, order):
    be = VllmBackend()
    hw = machine(hw_a100, 79, 79, 30)
    for gpu, name in zip(hw.gpus, ["zero", "one", "two"]):
        gpu.uuid = f"GPU-{name}-suffix"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", order)
    assert not layout.smallest_tp_plan(hw, model(be, 100), [row(be)], be)


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
def test_every_rank_must_support_the_requested_precision(hw_a100, backend):
    be = backend()
    hw = machine(hw_a100, 79, 79)
    hw.gpus[1].compute_capability = (7, 5)
    assert not layout.smallest_tp_plan(hw, model(be, 100), [row(be)], be)


def test_dense_fp8_projection_shard_must_contain_whole_blocks(hw_a100, tmp_path):
    be = VllmBackend()
    raw = dict(V3, v_head_dim=128, intermediate_size=1920, moe_intermediate_size=2048,
               quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]})
    pm = checkpoint(tmp_path, be, 100, raw)
    pm.weights_bytes = {"ckpt-fp8": 100 * GiB}
    assert not layout.smallest_tp_plan(machine(hw_a100, 79, 79), pm, [row(be, quant="ckpt-fp8")], be)


@pytest.mark.parametrize("backend,cc,quant,dtype", [
    (VllmBackend, [(8, 9), (8, 0)], "bf16", "fp8"),
    (SglangBackend, [(8, 0), (7, 5)], "fp16", "fp8_e5m2"),
    (SglangBackend, [(8, 0), (7, 5)], "awq", "fp8_e5m2"),
])
def test_kv_precision_must_work_on_the_second_rank(hw_a100, backend, cc, quant, dtype):
    be = backend()
    hw = machine(hw_a100, 79, 79)
    for gpu, capability in zip(hw.gpus, cc):
        gpu.compute_capability = capability
    pm = model(be, 100)
    pm.weights_bytes = {quant: 100 * GiB}
    cfg = row(be, quant=quant, kv_dtype=dtype, gpu_memory_utilization=0.9)
    assert not layout.smallest_tp_plan(hw, pm, [cfg], be)
    if quant != "fp16":  # These weight formats alone are supported on both cards.
        [(kept, _)] = layout.smallest_tp_plan(hw, pm, [row(be, quant=quant)], be)
        assert kept.tp == 2


def test_reordered_rank_zero_does_not_exempt_the_original_first_card(hw_a100, monkeypatch):
    be = SglangBackend()
    hw = machine(hw_a100, 79, 79)
    hw.gpus[1].compute_capability = (8, 9)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    pm = model(be, 100)
    pm.weights_bytes = {"fp8": 100 * GiB}
    assert not layout.smallest_tp_plan(hw, pm, [row(be, quant="fp8")], be)


@pytest.mark.parametrize("backend,kv", [(VllmBackend, 6_979_321_856), (SglangBackend, 9_003_401_216)])
def test_only_visible_card_sets_hybrid_cache_defaults(hw_a100, monkeypatch, backend, kv):
    from tests.test_hybrid_layout import GEMMA4, load

    hw = machine(hw_a100, 159, 47)
    for gpu, name, size, cc in zip(hw.gpus, ["H200", "L40S"], [160, 48], [(9, 0), (8, 9)]):
        gpu.name, gpu.vram_total_bytes, gpu.compute_capability = name, size * GiB, cc
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    be = backend()
    cfg = row(be, ctx=4096, prefix_cache=False, gpu_memory_utilization=0.90)
    [(kept, est)] = layout.smallest_tp_plan(hw, model(be, 24, load(GEMMA4)), [cfg], be)
    assert kept.tp == 1 and est.kv_cache == kv


BLOCK_FP8 = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
def test_unaligned_fp8_expert_fails_even_on_one_gpu(hw_a100, tmp_path, backend):
    be = backend()
    raw = dict(V3, n_routed_experts=256, intermediate_size=1024, moe_intermediate_size=700,
               quantization_config=BLOCK_FP8)
    hw_a100.gpu.compute_capability = (8, 9)
    assert not layout.smallest_tp_plan(hw_a100, checkpoint(tmp_path, be, 40, raw), [row(be)], be)


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
@pytest.mark.parametrize("dims", [
    {"num_attention_heads": 12, "v_head_dim": 128},  # Q = 3 * 192
    {"num_attention_heads": 12, "qk_nope_head_dim": 64, "v_head_dim": 128},  # KV = 3 * 192
    {"num_attention_heads": 12, "qk_nope_head_dim": 64, "v_head_dim": 64},  # O = 3 * 64
])
def test_block_fp8_requires_aligned_attention_shards(hw_a100, tmp_path, backend, dims):
    be = backend()
    hw = machine(hw_a100, 79, 79, 79, 79)
    for gpu in hw.gpus:
        gpu.compute_capability = (8, 9)
    raw = dict(V3, intermediate_size=2048, moe_intermediate_size=1024, quantization_config=BLOCK_FP8, **dims)
    assert not layout.smallest_tp_plan(hw, checkpoint(tmp_path, be, 200, raw), [row(be)], be)
    raw["num_attention_heads"] = 16  # Four heads per rank align all three projections.
    [(cfg, _)] = layout.smallest_tp_plan(hw, checkpoint(tmp_path, be, 200, raw), [row(be)], be)
    assert cfg.tp == 4


@pytest.mark.parametrize("dims", [{"num_key_value_heads": 4, "head_dim": 64},
                                  {"num_key_value_heads": 4, "head_dim": 128}])
def test_block_fp8_checks_each_kv_projection(hw_a100, tmp_path, dims):
    be = SglangBackend()
    raw = dict(architectures=["Qwen3ForCausalLM"], num_attention_heads=16, intermediate_size=2048,
               quantization_config=BLOCK_FP8, **dims)
    hw = machine(hw_a100, 79, 79, 79, 79)
    kept = layout.smallest_tp_plan(hw, checkpoint(tmp_path, be, 200, raw), [row(be)], be)
    assert [c.tp for c, _ in kept] == ([4] if dims["head_dim"] == 128 else [])


@pytest.mark.parametrize("broken", [{"weight_block_size": [128]}, {"weight_block_size": [0, 128]}, {}])
def test_unverified_block_or_mla_projection_skips_with_reason(hw_a100, tmp_path, caplog, broken):
    be = VllmBackend()
    raw = dict(V3, intermediate_size=2048, quantization_config=dict(BLOCK_FP8, **broken))
    # The V3 fixture has no v_head_dim. Neither a malformed block nor a missing value width proves a split.
    with caplog.at_level("INFO"):
        assert not layout.smallest_tp_plan(machine(hw_a100, 79, 79), checkpoint(tmp_path, be, 100, raw), [row(be)], be)
    assert "TP2" in caplog.text and "FP8" in caplog.text


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
@pytest.mark.parametrize("dims", [
    dict(architectures=["Qwen3_5ForCausalLM"], intermediate_size=12288,
         linear_num_key_heads=16, linear_num_value_heads=32),
    dict(architectures=["Qwen3NextForCausalLM"], linear_num_key_heads=16, linear_num_value_heads=48),
    dict(architectures=["Qwen3NextForCausalLM"], linear_num_key_heads=12, linear_num_value_heads=32),
    dict(architectures=["Qwen2MoeForCausalLM"], moe_intermediate_size=1536, shared_expert_intermediate_size=2048),
])
def test_linear_heads_and_shared_experts_can_rule_out_tp3(hw_a100, tmp_path, backend, dims):
    be = backend()
    raw = dict(num_attention_heads=24, num_key_value_heads=6, **dims)
    # 6 KV heads also prevent TP4.
    hw = machine(hw_a100, 79, 79, 79, 79)
    assert not layout.smallest_tp_plan(hw, checkpoint(tmp_path, be, 150, raw), [row(be)], be)


@pytest.mark.parametrize("arch", ["DeepseekV2ForCausalLM", "DeepseekForCausalLM"])
def test_sglang_expert_limit_is_independent_of_attention(hw_a100, tmp_path, arch):
    be = SglangBackend()
    raw = dict(architectures=[arch], num_attention_heads=24, num_key_value_heads=6, n_routed_experts=1,
               qk_nope_head_dim=0, qk_rope_head_dim=0, kv_lora_rank=None)
    assert not layout.smallest_tp_plan(machine(hw_a100, 79, 79), checkpoint(tmp_path, be, 100, raw), [row(be)], be)


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
@pytest.mark.parametrize("routed,freq,expected", [(256, 1, 3), (256, 2, 4), (None, 1, 4)])
def test_ignore_unused_dense_width_only_for_pure_deepseek_moe(hw_a100, tmp_path, backend, routed, freq, expected):
    be = backend()
    raw = dict(V3, num_attention_heads=12, first_k_dense_replace=0, n_routed_experts=routed, moe_layer_freq=freq,
               intermediate_size=1000, moe_intermediate_size=1536)
    hw = machine(hw_a100, 79, 79, 79, 79)
    [(c, _)] = layout.smallest_tp_plan(hw, checkpoint(tmp_path, be, 150, raw), [row(be)], be)
    assert c.tp == expected


def test_v3_default_experts_and_no_dense_prefix_allow_tp3(hw_a100, tmp_path):
    be = VllmBackend()
    raw = dict(V3, num_attention_heads=12, first_k_dense_replace=0, intermediate_size=1000, moe_intermediate_size=1536)
    [(cfg, _)] = layout.smallest_tp_plan(machine(hw_a100, 79, 79, 79, 79),
                                         checkpoint(tmp_path, be, 150, raw), [row(be)], be)
    assert cfg.tp == 3


def test_tp_specific_backend_refusal_excludes_an_otherwise_fitting_split(hw_a100):
    from tests.test_hybrid_layout import load

    be = VllmBackend()
    hw = machine(hw_a100, 79, 79)
    pm = model(be, 100, load("inkling_2_mini_config.json"))
    # Inkling's convolution states are replicated. vLLM planning only supports its TP1 layout.
    split = row(be, tp=2, gpu_memory_utilization=0.9)
    assert not be.known_failure(split) and be.config_refusal(split, pm)
    assert plan(hw, pm, [split], be.memory_model(hw))
    assert not layout.smallest_tp_plan(hw, pm, [row(be)], be)


@pytest.mark.parametrize("wrong", ["model", "grid", "sharded"])
def test_tp_search_only_accepts_its_own_single_device_grid(hw_a100, wrong):
    be, other = VllmBackend(), SglangBackend()
    hw = machine(hw_a100, 79, 79)
    pm = model(other if wrong == "model" else be, 10)
    cfg = row(other if wrong == "grid" else be, tp=2 if wrong == "sharded" else 1)
    assert not layout.smallest_tp_plan(hw, pm, [cfg], be)


def test_unknown_mla_rows_cannot_select_a_gpu_count(hw_a100, caplog):
    be = VllmBackend()
    hw = machine(hw_a100, 79, 79)
    pm = model(be, 100, V3)
    mixed = row(be, extra={"kv_cache_dtype_skip_layers": 0})
    plain = row(be)
    unknown = model(be, 100, dict(V3, index_topk=2048))
    with caplog.at_level("INFO"):
        assert not layout.smallest_tp_plan(hw, unknown, [plain], be)
        assert not layout.smallest_tp_plan(hw, pm, [mixed], be)
        kept = layout.smallest_tp_plan(hw, pm, [mixed, plain], be)
    assert "unknown size" in caplog.text and "mixed per-layer" in caplog.text
    assert [(c.tp, c.extra) for c, _ in kept] == [(2, {})]


def test_qwen3_cached_expert_count_limits_sglang_tp(prepared_vllm):
    raw = dict(architectures=["Qwen3MoeForCausalLM"], num_attention_heads=32, num_key_value_heads=8,
               num_hidden_layers=8, num_experts=4, moe_intermediate_size=1024, hidden_size=4096)
    prepared_vllm.arch = arch_from_config(raw, for_tp=True)
    prepared_vllm.backend = "sglang"
    saved = PreparedModel.model_validate_json(prepared_vllm.model_dump_json())
    for model in (prepared_vllm, saved):
        assert layout._tp_width_reason(model, 4) is None
        assert layout._tp_width_reason(model, 8) == "more ranks than routed experts"
        assert model.arch.routed_experts == 4
