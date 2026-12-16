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
def test_unverified_layout_explains_its_estimate(hw_a100, raw):
    pm = prepared("vllm", raw)
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8)
    mm = VllmBackend().memory_model(hw_a100)
    note = layout_note(pm, mm)
    assert note and "MLA" in note and "unknown size" in note
    assert_ordinary_plan(hw_a100, pm, cfg, mm)


def assert_ordinary_plan(hw, pm, cfg, mm):
    from rigtune.predict import situation

    dense = pm.arch.model_copy(update={"mla_unknown": None, "mla_head_dim": None})
    control = pm.model_copy(update={"arch": dense})
    before = pm.model_dump()
    expected = plan(hw, control, [cfg], mm)
    assert expected and plan(hw, pm, [cfg], mm) == expected
    assert working_set_bytes(pm, cfg, 513, 1, mm) == working_set_bytes(control, cfg, 513, 1, mm)
    assert situation(pm, cfg, 128, 32) == situation(control, cfg, 128, 32)
    assert pm.model_dump() == before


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
    assert_ordinary_plan(hw_a100, pm, cfg, mm)
    assert layout_note(prepared("sglang"), SglangBackend().memory_model(hw_a100)) is None


@pytest.mark.parametrize("dtype", ["int8_per_token_head", "fp8_ds_mla", "nvfp4"])
def test_packed_or_scaled_formats_warn_and_use_ordinary_attention(hw_a100, dtype, caplog):
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8, kv_dtype=dtype)
    with caplog.at_level("INFO"):
        assert_ordinary_plan(hw_a100, prepared("vllm"), cfg, VllmBackend().memory_model(hw_a100))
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
    assert_ordinary_plan(hw_a100, pm, cfg, mm)


@pytest.mark.parametrize("key,value", [
    ("kv_cache_dtype_skip_layers", "0"), ("kv-cache-dtype-skip-layers", "0"),
    ("--kv-cache-dtype-skip-layers", "0"), ("kv-cache-dtype-skip-layers", 0), ("kv-cache-dtype-skip", 0),
])
def test_mixed_layer_dtypes_fall_back_without_changing_other_rows(hw_a100, key, value):
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, tp=8, kv_dtype="fp8",
                 extra={key: value})
    pm = prepared("vllm")
    mm = VllmBackend().memory_model(hw_a100)
    assert_ordinary_plan(hw_a100, pm, cfg, mm)
    plain = cfg.model_copy(update={"extra": {}})
    rows = plan(hw_a100, pm, [cfg, plain], mm)
    assert [e.kv_cache for _, e in rows] == [109_312 * 2048, 35_136 * 2048]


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
    assert_ordinary_plan(hw_a100, pm, Config(backend=engine, quant="bf16", ctx=512, batch=1), mm)


def test_unverified_mla_direct_size_query_cannot_fall_back_to_dense_heads():
    arch = arch_from_config(dict(V3, index_topk=2048))
    with pytest.raises(ValueError, match="unknown size"):
        arch.kv_bytes_per_token(2)


# Synthetic A100 fixtures. The hashes cover every ordered (config, estimate) pair
# from 4e23452, including budgets and feasibility, before MLA recognition.
@pytest.mark.parametrize("name,kind,layers,hidden,heads,rank,weights,vllm_hash,sglang_hash", [
    ("MiniCPM3ForCausalLM", "minicpm3", 62, 2560, 40, 256, 8,
     "6ed4fbfd876abffb601321dea759c392de192c845bdb2067671c6b177e56cabd",
     "292ae29dca3a0e4b08f356e90502cba2ed98f1664c0f3dc869e557c56488f77e"),
    ("Glm4MoeLiteForCausalLM", "glm4_moe_lite", 47, 2048, 20, 512, 30,
     "70213989c05d9c02010e6e29f1d12710b9c3c86069a86ac847f95a3bbf86fef4",
     "b02904577f42f2bca6487ae4da2f757a4ffcc0b73e894e9e2a2be376495edf6e"),
], ids=["minicpm3", "glm4-moe-lite"])
@pytest.mark.parametrize("backend", [VllmBackend, SglangBackend])
def test_unknown_mla_keeps_4e23452_plan(hw_a100, backend, name, kind, layers, hidden, heads, rank, weights,
                                       vllm_hash, sglang_hash):
    import hashlib
    import json

    be = backend()
    raw = dict(architectures=[name], model_type=kind, num_hidden_layers=layers, hidden_size=hidden,
               num_attention_heads=heads, num_key_value_heads=heads, kv_lora_rank=rank, qk_rope_head_dim=64,
               torch_dtype="bfloat16", max_position_embeddings=32768)
    pm = prepared(be.name, raw, "local/test")
    pm.weights_bytes = {"bf16": weights * GiB}
    assert pm.arch.mla_unknown
    grid = be.candidate_configs(hw_a100, pm)
    mm = be.memory_model(hw_a100)
    rows = plan(hw_a100, pm, grid, mm)
    assert (len(rows), len(grid)) == (15, 27)
    for c, e in rows:
        assert e.kv_cache == 2 * layers * heads * (hidden // heads) * 2 * mm.kv_tokens_fn(c)
    pairs = [[c.model_dump(), e.model_dump()] for c, e in rows]
    expected = vllm_hash if be.name == "vllm" else sglang_hash
    assert hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest() == expected


@pytest.mark.parametrize("as_json", [False, True])
def test_unknown_mla_note_is_visible_with_plans(hw_a100, monkeypatch, as_json):
    import json

    import rigtune.backends.vllm as vl
    import rigtune.hardware as hwmod
    from typer.testing import CliRunner

    from rigtune.cli import app

    arch = arch_from_config(dict(architectures=["MiniCPM3ForCausalLM"], model_type="minicpm3",
                                 num_hidden_layers=62, hidden_size=2560, num_attention_heads=40,
                                 kv_lora_rank=256, qk_rope_head_dim=64))
    monkeypatch.setattr(hwmod, "probe", lambda: hw_a100)
    monkeypatch.setattr(vl, "load_arch", lambda spec, token=None: arch)
    monkeypatch.setattr(vl, "vllm_registry_archs", lambda: {arch.architecture})
    args = ["plan", "local/test", "--backend", "vllm"]
    result = CliRunner().invoke(app, args + (["--json"] if as_json else []))
    assert result.exit_code == 0, result.output
    if as_json:
        data = json.loads(result.output)
        note = data["_notes"]["vllm"]
        assert data["vllm"] and not data["_errors"]
    else:
        assert "note: " in result.output
        note = " ".join(result.output.split())
    assert "unknown size" in note and "ordinary attention" in note and "may be far" in note


def test_profile_warns_about_the_selected_kv_format(hw_a100, capsys):
    from rigtune.cli import _print_profile
    from rigtune.models import Profile

    pm = prepared("vllm")
    cfg = Config(backend="vllm", quant="bf16", ctx=512, batch=16, kv_dtype="fp8_ds_mla")
    profile = Profile(rigtune_version="test", hardware_hash="test", hardware=hw_a100, model_id=pm.spec.hf_id,
                      objective="throughput", backend="vllm", backend_version=None, config=cfg, prepared=pm,
                      launch_args=[])
    _print_profile(profile)
    note = " ".join(capsys.readouterr().out.split())
    assert "ordinary attention" in note and "fp8_ds_mla" in note and "may be far" in note
