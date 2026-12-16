"""Planner checks for one compressed row per layer per rank, using no engine or checkpoint."""

from __future__ import annotations

import pytest

from rigtune.backends.sglang import SglangBackend
from rigtune.backends.vllm import VllmBackend
from rigtune.calibrate.pressure import allow_overload
from rigtune.hfconfig import arch_from_config
from rigtune.memory import estimate, kv_cache_bytes, layout_note, plan, working_set_bytes
from rigtune.models import Config, GiB, ModelSpec, PreparedModel

V3 = dict(architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3", num_hidden_layers=61,
          num_attention_heads=128, num_key_value_heads=128, hidden_size=7168, torch_dtype="bfloat16",
          kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128, num_nextn_predict_layers=1)


def prepared(engine, raw=V3, repo="deepseek-ai/DeepSeek-V3"):
    return PreparedModel(backend=engine, spec=ModelSpec(hf_id=repo), arch=arch_from_config(raw),
                         weights_bytes={"bf16": 320 * GiB})


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_tp_splits_weights_but_copies_the_latent_and_rotary_key(hw_a100, backend, tp):
    be = backend()
    pm = prepared(be.name)
    cfg = Config(backend=be.name, quant="bf16", ctx=32768, batch=16, tp=tp, gpu_memory_utilization=0.9)
    mm = be.memory_model(hw_a100)
    # 61 layers x 576 elements, with no separate V and no inactive prediction head.
    assert pm.arch.kv_bytes_per_token(2) == 70_272
    est = estimate(hw_a100, pm, cfg, mm)
    assert est.kv_cache == 70_272 * 131_072
    assert est.weights == 320 * GiB // tp
    assert est.feasible == (tp == 8)
    assert working_set_bytes(pm, cfg, 123, 4, mm) == 70_272 * 123
    assert pm.arch.num_kv_heads == 128


@pytest.mark.parametrize("repo,model_type,arch,layers,rank,rope,expected", [
    ("deepseek-ai/DeepSeek-V2", "deepseek_v2", "DeepseekV2ForCausalLM", 60, 512, 64, 34_560),
    ("deepseek-ai/DeepSeek-R1", "deepseek_v3", "DeepseekV3ForCausalLM", 61, 512, 64, 35_136),
    ("moonshotai/Kimi-K2", "kimi_k2", "DeepseekV3ForCausalLM", 61, 512, 64, 35_136),
    ("local", "deepseek_v2", "DeepseekV2ForCausalLM", 4, 128, 32, 640),
])
@pytest.mark.parametrize("engine,dtype", [("vllm", "fp8"), ("sglang", "fp8_e5m2")])
def test_fp8_uses_declared_width_and_depth(repo, model_type, arch, layers, rank, rope, expected, engine, dtype):
    raw = dict(V3, architectures=[arch], model_type=model_type, num_hidden_layers=layers,
               kv_lora_rank=rank, qk_rope_head_dim=rope)
    pm = prepared(engine, raw, repo)
    cfg = Config(backend=engine, quant="bf16", ctx=1024, batch=16, kv_dtype=dtype)
    assert kv_cache_bytes(pm, cfg, 3) == 3 * expected


def test_overload_controls_resident_tokens_once(hw_a100):
    be = VllmBackend()
    pm = prepared(be.name)
    allow_overload({be.name: be}, 8)
    cfg = Config(backend=be.name, quant="bf16", ctx=32768, batch=16, tp=8)
    [(kept, est)] = plan(hw_a100, pm, [cfg], be.memory_model(hw_a100))
    assert kept == cfg
    assert est.kv_cache == 70_272 * 32_768  # one full request, even with 8x overload


@pytest.mark.parametrize("raw", [
    dict(V3, index_topk=2048), dict(V3, index_topk=None), dict(V3, is_causal=False),
    dict(V3, use_mla=False), dict(V3, compress_ratios=[0, 4, 128]), dict(V3, sliding_window=4096),
    dict(V3, kv_lora_rank=None), dict(V3, qk_rope_head_dim=-1), dict(V3, kv_lora_rank=True),
    {k: v for k, v in V3.items() if k != "num_hidden_layers"},
    dict(V3, layer_types=["full_attention", "linear_attention"]),
    {"architectures": ["DeepseekV4ForCausalLM"], "compress_ratios": [0, 4, 128]},
    {"model_type": "deepseek_v41"}, {"architectures": ["GlmMoeDsaForCausalLM"]},
    {"architectures": ["KimiK25ForConditionalGeneration"], "text_config": V3},
    {"architectures": ["DeepseekVL2ForCausalLM"], "language_config": V3},
    {"architectures": ["MiniCPM3ForCausalLM"]}, {"model_type": "kimi_linear"},
    {"model_type": "future", "kv_lora_rank": 256, "qk_rope_head_dim": 64},
])
def test_unverified_layout_explains_why_it_cannot_claim_a_fit(hw_a100, raw):
    pm = prepared("vllm", raw)
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8)
    mm = VllmBackend().memory_model(hw_a100)
    note = layout_note(pm, mm)
    assert note and "MLA" in note and "unknown size" in note
    assert not plan(hw_a100, pm, [cfg], mm)


def test_nested_type_and_geometry_survive_a_profile_roundtrip(hw_a100):
    pm = prepared("sglang", {"text_config": V3})
    pm = PreparedModel.model_validate_json(pm.model_dump_json())
    mm = SglangBackend().memory_model(hw_a100)
    cfg = Config(backend="sglang", quant="bf16", ctx=1024, batch=16, tp=4)
    assert estimate(hw_a100, pm, cfg, mm).kv_cache == 70_272 * 4096


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
def test_active_prediction_layer_is_cached_once_regardless_of_draft_length(hw_a100, backend):
    be = backend()
    pm = prepared(be.name)
    cfg = Config(backend=be.name, quant="bf16", ctx=2048, batch=16, tp=4, spec_decode="mtp:3")
    assert estimate(hw_a100, pm, cfg, be.memory_model(hw_a100)).kv_cache == 71_424 * 8192


def test_disabled_mla_only_invalidates_the_vllm_estimate(hw_a100, monkeypatch):
    monkeypatch.setenv("VLLM_MLA_DISABLE", "1")
    pm = prepared("vllm")
    mm = VllmBackend().memory_model(hw_a100)
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8)
    assert "VLLM_MLA_DISABLE" in (layout_note(pm, mm) or "")
    assert not plan(hw_a100, pm, [cfg], mm)
    assert layout_note(prepared("sglang"), SglangBackend().memory_model(hw_a100)) is None


@pytest.mark.parametrize("dtype", ["int8_per_token_head", "fp8_ds_mla", "nvfp4"])
def test_packed_or_scaled_formats_do_not_use_an_ordinary_row(hw_a100, dtype, caplog):
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8, kv_dtype=dtype)
    with caplog.at_level("INFO"):
        assert not plan(hw_a100, prepared("vllm"), [cfg], VllmBackend().memory_model(hw_a100))
    assert "unknown size" in caplog.text and dtype in caplog.text


@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
def test_block_drafter_still_shards_its_own_heads(hw_a100, backend):
    be = backend()
    pm = prepared(be.name)
    pm.spec_facts["local/draft"] = {"kv_elements": 9216, "kv_by_heads": {8: 9216}}
    cfg = Config(backend=be.name, quant="bf16", ctx=1024, batch=16, tp=4, spec_decode="dflash:local/draft:7")
    # Per rank the draft has 2304 elements, exactly four target rows.
    assert estimate(hw_a100, pm, cfg, be.memory_model(hw_a100)).kv_cache == (70_272 + 4608) * 4096


@pytest.mark.parametrize("quant", [{"kv_cache_scheme": {"num_bits": 4}},
                                   {"quantization": {"kv_cache_quant_algo": "FP8"}}])
def test_checkpoint_kv_overrides_are_not_guessed_from_the_weight_dtype(hw_a100, quant):
    pm = prepared("vllm", dict(V3, quantization_config=quant))
    assert "unknown size" in (layout_note(pm, VllmBackend().memory_model(hw_a100)) or "")


def test_ordinary_attention_on_v2_without_latent_dimensions_stays_dense():
    pm = prepared("vllm", dict(V3, architectures=["DeepseekV2ForCausalLM"], model_type="deepseek_v2",
                               qk_nope_head_dim=0, qk_rope_head_dim=0, kv_lora_rank=None))
    assert pm.arch.kv_bytes_per_token(2) == 1_748_992


@pytest.mark.parametrize("wrapper,language", [
    ("DeepseekVL2ForCausalLM", {"use_mla": False}),
    ("DeepseekOCR2ForCausalLM", {"qk_nope_head_dim": 0, "qk_rope_head_dim": 0, "kv_lora_rank": 512}),
])
def test_non_mla_language_decoder_keeps_its_original_plan(hw_a100, wrapper, language):
    pm = prepared("sglang", {"architectures": [wrapper], "language_config": language})
    cfg = Config(backend="sglang", quant="bf16", ctx=512, batch=16, tp=8)
    [(kept, est)] = plan(hw_a100, pm, [cfg], SglangBackend().memory_model(hw_a100))
    assert kept == cfg and est.kv_cache == 134_217_728


def test_vllm_vl_wrapper_name_does_not_default_to_dense(hw_a100):
    pm = prepared("vllm", {"architectures": ["DeepseekVLV2ForCausalLM"]})
    assert "unknown size" in (layout_note(pm, VllmBackend().memory_model(hw_a100)) or "")


def test_modelopt_sidecar_can_set_a_different_cache_dtype(hw_a100, tmp_path):
    import json

    from rigtune.hfconfig import load_arch

    (tmp_path / "config.json").write_text(json.dumps(V3), encoding="utf-8")
    sidecar = {"quantization": {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8"}}
    (tmp_path / "hf_quant_config.json").write_text(json.dumps(sidecar), encoding="utf-8")
    pm = prepared("vllm")
    pm.arch = load_arch(ModelSpec(hf_id=str(tmp_path)))
    assert "unknown size" in (layout_note(pm, VllmBackend().memory_model(hw_a100)) or "")


@pytest.mark.parametrize("raw", [
    {"vision_config": {"hidden_size": 1152}, "text_config": V3},
    dict(V3, audio_config={"hidden_size": 1024}),
])
def test_unverified_multimodal_wrapper_cannot_borrow_plain_mla_layout(hw_a100, raw):
    pm = prepared("vllm", raw)
    mm = VllmBackend().memory_model(hw_a100)
    assert pm.arch.has_mm_config and pm.arch.mla_head_dim is None
    assert "unknown size" in (layout_note(pm, mm) or "")
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8)
    assert not plan(hw_a100, pm, [cfg], mm)


@pytest.mark.parametrize("key,value", [
    ("kv_cache_dtype_skip_layers", "0"), ("kv-cache-dtype-skip-layers", "0"),
    ("--kv-cache-dtype-skip-layers", "0"), ("kv-cache-dtype-skip-layers", 0), ("kv-cache-dtype-skip", 0),
])
def test_mixed_layer_dtypes_are_not_planned_as_uniform_fp8(hw_a100, key, value):
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8, kv_dtype="fp8",
                 extra={key: value})
    assert not plan(hw_a100, prepared("vllm"), [cfg], VllmBackend().memory_model(hw_a100))


@pytest.mark.parametrize("raw", [
    {"architectures": ["DeepseekV2ForCausalLM"]},
    {"architectures": ["DeepseekV2ForCausalLM"], "model_type": "deepseek_v2", "kv_lora_rank": None},
    {"architectures": ["DeepseekV2ForCausalLM"], "model_type": "deepseek", "kv_lora_rank": 512},
    {"architectures": ["DeepseekOCR2ForCausalLM"], "language_config": {},
     "vision_config": {"model_name": "DeepEncoderV2"}},
    {"architectures": ["DeepseekOCR2ForCausalLM"], "language_config": {}, "projector_config": {"input_dim": 896}},
    {"architectures": ["LlamaForCausalLM"], "kv_lora_rank": 0},
])
def test_ordinary_decoders_keep_the_pre_mla_plan(hw_a100, raw):
    be = SglangBackend() if "language_config" in raw else VllmBackend()
    pm = prepared(be.name, raw)
    cfg = Config(backend=be.name, quant="bf16", ctx=512, batch=16, tp=8)
    mm = be.memory_model(hw_a100)
    assert layout_note(pm, mm) is None
    [(kept, est)] = plan(hw_a100, pm, [cfg], mm)
    # 32 layers, 32 heads split eight ways, 128 elements per K and V, 2048 resident tokens.
    assert kept == cfg and est.kv_cache == 134_217_728


@pytest.mark.parametrize("raw", [
    {"architectures": ["DeepseekV2ForCausalLM"], "model_type": "deepseek_v2"},
    {"architectures": ["DeepseekV2ForCausalLM"], "kv_lora_rank": 512},
    {"architectures": ["DeepseekOCR2ForCausalLM"], "language_config": {}},
    dict(V3, kv_lora_rank=0),
])
def test_missing_mla_dimensions_do_not_prove_ordinary_attention(raw):
    assert arch_from_config(raw).mla_unknown


@pytest.mark.parametrize("extra", [{"kv_cache_dtype_skip_layers": False}, {"kv-cache-dtype-skip-layers": None},
                                   {"kv-cache-dtype": "fp8"}])
def test_ordinary_or_omitted_kv_flags_do_not_imply_mixed_layers(hw_a100, extra):
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8, kv_dtype="fp8", extra=extra)
    assert plan(hw_a100, prepared("vllm"), [cfg], VllmBackend().memory_model(hw_a100))


def test_dense_prepared_model_omits_mla_fields_in_profile_json():
    import json

    pm = prepared("vllm", {"architectures": ["LlamaForCausalLM"]})
    saved = json.loads(pm.model_dump_json())["arch"]
    assert saved["architecture"] == "LlamaForCausalLM"
    assert "mla_head_dim" not in saved and "mla_unknown" not in saved


@pytest.mark.parametrize("engine", ["llamacpp-cuda", "vllm-cpu"])
def test_unverified_backend_cannot_assume_a_native_mla_cache(hw_a100, engine):
    from rigtune.backends import get_backend

    pm = prepared(engine)
    pm.weights_bytes = {"bf16": 2 * GiB}
    mm = get_backend(engine).memory_model(hw_a100)
    note = layout_note(pm, mm)
    assert note and "unknown size" in note and engine in note
    assert not plan(hw_a100, pm, [Config(backend=engine, quant="bf16", ctx=512, batch=1)], mm)


def test_unverified_mla_direct_size_query_cannot_fall_back_to_dense_heads():
    arch = arch_from_config(dict(V3, index_topk=2048))
    with pytest.raises(ValueError, match="unknown size"):
        arch.kv_bytes_per_token(2)
