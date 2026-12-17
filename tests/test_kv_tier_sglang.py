"""SGLang's hierarchical cache as a KV-cache tier: exact arguments and environment, and feature checks read
from the source of the SGLang that would run."""

from __future__ import annotations

import json
import os

import pytest

import rigtune.backends.sglang as sg
from rigtune import kvtier
from rigtune.backends import get_backend
from rigtune.memory import HOST_TIER_RESERVE
from rigtune.models import Config, GiB

ALL = frozenset({"hicache", "file", "file_cap"})
ARGS = "enable_hierarchical_cache: bool = False\nhicache_size: int = 0\nhicache_storage_backend: str = None\n"
ENVIRON = ("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR = EnvStr(None)\n"
           "SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE = EnvStr(None)\n")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGTUNE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sg, "sglang_python", lambda: "python")
    return tmp_path / "home"


def test_a_host_tier_is_a_hicache_size_in_decimal_gb(prepared_vllm, home, monkeypatch):
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    cfg = Config(backend="sglang", quant="bf16", batch=64, gpu_memory_utilization=0.88, kv_tier="host:40")
    spec = get_backend("sglang").launch_spec(cfg, prepared_vllm, 8100)
    i = spec.args.index("--enable-hierarchical-cache")
    assert spec.args[i:] == ["--enable-hierarchical-cache", "--hicache-size", "42"]  # 40 GiB = 42.9 GB
    assert spec.env == {}


def test_a_disk_tier_is_the_file_backend_in_this_engines_own_directory(prepared_vllm, home, monkeypatch):
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    cfg = Config(backend="sglang", quant="bf16", batch=64, kv_tier="host:40+disk:200")
    spec = get_backend("sglang").launch_spec(cfg, prepared_vllm, 8100)
    assert spec.args[-5:] == ["--enable-hierarchical-cache", "--hicache-size", "42",
                              "--hicache-storage-backend", "file"]
    own = home / "kv-tier" / f"pid{os.getpid()}-port8100"
    assert spec.env == {"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": str(own),
                        "SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE": str(200 * GiB)}  # always capped
    # A profile records its launch at port 0, with a placeholder each server replaces with its own directory.
    recorded = get_backend("sglang").launch_spec(cfg, prepared_vllm, 0)
    assert recorded.env["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] == kvtier.DIR_PLACEHOLDER


def test_a_disk_tier_is_offered_only_where_sglang_can_cap_it(monkeypatch):
    be = get_backend("sglang")
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    assert be.tier_disk_refusal() is None
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL - {"file_cap"})
    assert "cannot cap" in be.tier_disk_refusal()
    monkeypatch.setattr(sg, "_hicache_features", lambda: frozenset({"hicache"}))
    assert "no file backend" in be.tier_disk_refusal()


def test_a_disk_tier_on_a_network_filesystem_is_refused_not_launched_host_only(prepared_vllm, monkeypatch):
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    monkeypatch.setattr(sg, "sglang_python", lambda: "python")
    monkeypatch.setattr(kvtier, "refusal", lambda *a, **k: "rigtune's cache dir is on a nfs4 filesystem")
    cfg = Config(backend="sglang", quant="bf16", batch=64, kv_tier="host:40+disk:200")
    with pytest.raises(ValueError, match="nfs4"):
        get_backend("sglang").launch_spec(cfg, prepared_vllm, 8100)
    host_cfg = cfg.model_copy(update={"kv_tier": "host:40"})
    host_only = get_backend("sglang").launch_spec(host_cfg, prepared_vllm, 8100)
    assert "--hicache-storage-backend" not in host_only.args  # a host tier needs no directory at all


def test_without_a_tier_the_launch_is_unchanged(prepared_vllm, home, monkeypatch):
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    cfg = Config(backend="sglang", quant="bf16", batch=64, gpu_memory_utilization=0.88)
    plain = get_backend("sglang").launch_spec(cfg, prepared_vllm, 8100)
    assert not any("hicache" in a or "hierarchical" in a for a in plain.args) and plain.env == {}
    tiered = get_backend("sglang").launch_spec(cfg.model_copy(update={"kv_tier": "host:8"}), prepared_vllm,
                                               8100)
    assert tiered.args[:len(plain.args)] == plain.args


def test_features_are_read_from_source_text():
    assert sg.hicache_features_in(ARGS, ENVIRON) == ALL
    assert sg.hicache_features_in("", ENVIRON) == frozenset()
    assert sg.hicache_features_in(ARGS, "") == {"hicache"}  # no storage-dir variable: files would go to /tmp
    assert sg.hicache_features_in(ARGS, "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR\n") == {"hicache", "file"}


def test_features_of_the_sglang_that_would_run(tmp_path, monkeypatch):
    pkg = tmp_path / "sglang"
    (pkg / "srt").mkdir(parents=True)
    (pkg / "srt" / "server_args.py").write_text(ARGS, encoding="utf-8")
    (pkg / "srt" / "environ.py").write_text(ENVIRON, encoding="utf-8")
    monkeypatch.setattr(sg, "sglang_python", lambda: "python")
    monkeypatch.setattr(sg, "_sglang_package_dir", lambda python: pkg)
    sg._hicache_features.cache_clear()
    try:
        assert sg._hicache_features() == ALL
        monkeypatch.setattr(sg, "_sglang_package_dir", lambda python: None)  # not found: nothing, no crash
        sg._hicache_features.cache_clear()
        assert sg._hicache_features() == frozenset()
    finally:
        sg._hicache_features.cache_clear()


def test_what_refuses_a_tier(prepared_vllm, monkeypatch):
    be = get_backend("sglang")
    cfg = Config(backend="sglang", quant="bf16", batch=64)
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    assert be.tier_refusal(cfg, prepared_vllm) is None
    no_radix = cfg.model_copy(update={"prefix_cache": False})
    assert "disable-radix-cache" in be.tier_refusal(no_radix, prepared_vllm)
    assert "tensor parallelism" in be.tier_refusal(cfg.model_copy(update={"tp": 2}), prepared_vllm)
    monkeypatch.setattr(sg, "_hicache_features", lambda: frozenset({"hicache"}))
    assert be.tier_refusal(cfg, prepared_vllm) is None
    monkeypatch.setattr(sg, "_hicache_features", lambda: frozenset())
    assert "hierarchical-cache" in be.tier_refusal(cfg, prepared_vllm)


HEAD = {"model_type": "llama", "architectures": ["LlamaForCausalLMEagle3"], "num_hidden_layers": 1,
        "num_attention_heads": 24, "num_key_value_heads": 8, "hidden_size": 3072}  # 8 x 128: 4,096 B a token in bf16


def _tiered(spec_decode, **kw):
    return Config(backend="sglang", **{"quant": "bf16", "batch": 64, "kv_tier": "host:16", "spec_decode": spec_decode,
                                       **kw})


def test_host_ram_sglang_needs_beyond_the_pool(prepared_vllm, monkeypatch):
    be, pm = get_backend("sglang"), prepared_vllm
    assert be.tier_host_reserve() == max(HOST_TIER_RESERVE, 10 * GiB)  # SGLang itself keeps 10 GiB free
    cfg = Config(backend="sglang", quant="bf16", batch=64)
    assert be.tier_host_need(cfg, pm, 40 * GiB) == 40 * GiB
    assert be.tier_host_need(cfg.model_copy(update={"spec_decode": "ngram:12"}), pm, 40 * GiB) == 40 * GiB
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: HEAD)
    eagle = cfg.model_copy(update={"spec_decode": "eagle3:lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B:3"})
    # One layer of 8 heads beside Llama 3.2 3B's 28 of the same: as many tokens as the target's pool holds.
    assert be.tier_host_need(eagle, pm, 28 * GiB) == 29 * GiB


def test_a_draft_wider_than_the_target_is_budgeted_at_its_own_width(monkeypatch):
    """The review's case: 32 layers of 2 heads draft with 16 layers of 16, 32,768 B a token against 131,072, so SGLang
    asked for 316.65 GiB on four engines where 128 were planned. What SGLang allocates, from its own arithmetic
    (pool_host/base.py lines 214-235: tokens from --hicache-size and the target's row; mha.py 290-296: the row)."""
    from rigtune.models import ArchInfo, ModelSpec, PreparedModel

    arch = ArchInfo(architecture="LlamaForCausalLM", num_layers=32, hidden_size=4096, num_attention_heads=32,
                    num_kv_heads=2, head_dim=128)
    pm = PreparedModel(spec=ModelSpec(hf_id="synthetic/target"), backend="sglang", arch=arch)
    draft = {"model_type": "llama", "num_hidden_layers": 16, "num_attention_heads": 16, "num_key_value_heads": 16,
             "head_dim": 128, "hidden_size": 2048}
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: draft)
    be, cfg = get_backend("sglang"), _tiered("draft:synthetic/draft:3")
    need = be.tier_host_need(cfg, pm, 16 * GiB)
    size_gb = int(sg.sglang_tier_launch(cfg, 8000)[0][-1])
    target_row, draft_row = 32 * 2 * 256 * 2, 16 * 16 * 256 * 2
    tokens = int(size_gb * 1e9 // target_row) + 1  # its padding page, of one token here
    assert tokens == 518_799 and abs(4 * tokens * (target_row + draft_row) / GiB - 316.65) < 0.01
    assert tokens * (target_row + draft_row) <= need == 5 * 16 * GiB


@pytest.mark.parametrize("kind, kv_dtype, row", [
    ("eagle3", "auto", 2), ("draft", "auto", 2), ("draft", "fp8_e4m3", 1),  # --kv-cache-dtype is the draft's too
    ("dflash", "fp8_e4m3", 2), ("dspark", "fp8_e4m3", 2)])  # a block drafter's fa4 attention keeps its own dtype
def test_the_drafts_kv_type_is_the_one_sglang_gives_it(prepared_vllm, monkeypatch, kind, kv_dtype, row):
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: HEAD)
    cfg = _tiered(f"{kind}:org/second:3", kv_dtype=kv_dtype)
    target = 28 * (2 if kv_dtype == "auto" else 1)
    assert get_backend("sglang").tier_host_need(cfg, prepared_vllm, 56 * GiB) == (56 + 56 * row // target) * GiB


STATIC_FP8 = {"type": "float", "num_bits": 8, "strategy": "tensor", "symmetric": True, "dynamic": False}
W8A8 = {"quant_method": "compressed-tensors", "config_groups": {"group_0": {}}}


def _served_as(monkeypatch, pm, quant, config, kv_dtype="auto"):
    """GiB a 28 GiB tier takes with a one-layer head beside a checkpoint served at `quant` whose config.json is
    `config`: 29 with a 2-byte cache, 30 where SGLang turns the target's to fp8 (twice the tokens, in the head's pool
    too), and what was read to tell."""
    read = []
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: HEAD)
    monkeypatch.setattr(sg, "checkpoint_config", lambda repo, revision, hub_off, path=None:
                        read.append((repo, revision)) or config)
    cfg = _tiered("eagle3:org/second:3", quant=quant, kv_dtype=kv_dtype)
    return get_backend("sglang").tier_host_need(cfg, pm, 28 * GiB) / GiB, read


@pytest.mark.parametrize("quant", ["bf16", "fp16", "fp8", "awq", "gptq"])
def test_what_cannot_turn_the_cache_to_fp8_is_not_counted_as_if_it_did(prepared_vllm, monkeypatch, quant):
    """Under --kv-cache-dtype auto SGLang 0.5.23 takes fp8 only where the quantization config it loaded says
    kv_cache_quant_algo FP8 (mem_cache/kv_cache_dtype.py lines 47-58). Its AWQ and GPTQ configs have no such field
    (layers/quantization/awq/awq.py, gptq/gptq.py), an fp8 one made at launch for plain weights has it unset
    (model_loader/weight_utils.py line 373), and plain weights load none."""
    pm = prepared_vllm.model_copy(update={"hf_paths": {"awq": "org/model-AWQ", "gptq": "org/model-GPTQ"}})
    assert _served_as(monkeypatch, pm, quant, {"quantization_config": {"kv_cache_scheme": STATIC_FP8}}) == (29, [])


@pytest.mark.parametrize("scheme, gib", [
    (STATIC_FP8, 30), ({"type": "float", "num_bits": 8, "strategy": "tensor"}, 30),  # symmetric and static unless said
    (None, 29), ({**STATIC_FP8, "dynamic": True}, 29), ({**STATIC_FP8, "symmetric": False}, 29),
    ({**STATIC_FP8, "strategy": "channel"}, 29), ({**STATIC_FP8, "num_bits": 4}, 29), ({**STATIC_FP8, "type": "int"}, 29),
    ("fp8", 30)])  # not a scheme SGLang's compressed-tensors config can read: not known, so the larger
def test_a_w8a8_checkpoint_keeps_an_fp8_cache_only_where_it_declares_one_sglang_takes(prepared_vllm, monkeypatch,
                                                                                    scheme, gib):
    # layers/quantization/compressed_tensors/compressed_tensors.py lines 142-151 and 1276-1285.
    pm = prepared_vllm.model_copy(update={"hf_paths": {"w8a8": "RedHatAI/model-quantized.w8a8"}})
    q = dict(W8A8) if scheme is None else {**W8A8, "kv_cache_scheme": scheme}
    assert _served_as(monkeypatch, pm, "w8a8", {"quantization_config": q}) == (
        gib, [("RedHatAI/model-quantized.w8a8", None)])  # the repository the launch names, not the model's own


@pytest.mark.parametrize("config, gib", [
    ({"quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic"}}, 29),
    ({"quantization_config": {"quant_method": "fp8", "kv_cache_quant_algo": "fp8"}}, 30),  # fp8.py lines 366-368
    ({"quantization_config": {**W8A8, "kv_cache_scheme": STATIC_FP8}}, 30),
    ({"quantization_config": W8A8}, 29),
    ({"text_config": {"quantization_config": {**W8A8, "kv_cache_scheme": STATIC_FP8}}}, 30),
    # checkpoint_quantization.py lines 53-72: the top level's first, then the text model's, then compression_config
    ({"quantization_config": W8A8, "text_config": {"quantization_config": {**W8A8, "kv_cache_scheme": STATIC_FP8}}}, 29),
    ({"compression_config": {**W8A8, "kv_cache_scheme": STATIC_FP8}}, 30),
    ({"text_config": {"quantization_config": W8A8}}, 29), ({"compression_config": W8A8}, 29),  # read, and say none
    ({"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}}, 30),  # a method not read here
    ({}, 30),  # declared in another file (ModelOpt's hf_quant_config.json): not known
    (None, 30)])  # could not be read
def test_a_checkpoint_served_as_stored_keeps_the_cache_its_config_declares(prepared_vllm, monkeypatch, config, gib):
    pm = prepared_vllm.model_copy(update={"spec": prepared_vllm.spec.model_copy(update={"revision": "a" * 40})})
    assert _served_as(monkeypatch, pm, "ckpt-fp8", config) == (gib, [(pm.spec.hf_id, "a" * 40)])


@pytest.mark.parametrize("update, config", [
    ({}, HEAD), ({"spec_decode": "ngram:12"}, HEAD), ({"spec_decode": "draft:org/second:3"}, HEAD),
    ({"spec_decode": "draft:org/second:3"}, None),  # the second model's config cannot be read
    ({"prefix_cache": False}, HEAD), ({"tp": 2}, HEAD)])  # the engine's own rules, before any config is read
def test_one_look_answers_as_the_two_questions_do(prepared_vllm, monkeypatch, update, config):
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: config)
    be, cfg = get_backend("sglang"), _tiered(None).model_copy(update=update)
    refusal = be.tier_refusal(cfg, prepared_vllm)
    need = 0 if refusal else be.tier_host_need(cfg, prepared_vllm, 28 * GiB)
    assert be.tier_check(cfg, prepared_vllm, 28 * GiB) == (refusal, need)
    assert (refusal is None) == (update in ({}, {"spec_decode": "ngram:12"}) or (config is HEAD and len(update) == 1
                                                                             and "spec_decode" in update))


def test_a_cache_type_asked_for_is_the_one_counted_whatever_the_checkpoint_declares(prepared_vllm, monkeypatch):
    config = {"quantization_config": {**W8A8, "kv_cache_scheme": STATIC_FP8}}
    assert _served_as(monkeypatch, prepared_vllm, "ckpt-fp8", config, kv_dtype="fp8_e4m3") == (29, [])  # 1 over 28
    assert _served_as(monkeypatch, prepared_vllm, "ckpt-fp8", config, kv_dtype="bf16") == (29, [])


def test_an_mtp_head_is_counted_by_its_own_layers(monkeypatch):
    from tests.test_hybrid_memory import qwen35

    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    pm = qwen35("sglang")
    pm.arch.mtp_layers = 1  # beside 8 full layers of the same heads
    be = get_backend("sglang")
    assert be.tier_host_need(_tiered("mtp:3"), pm, 8 * GiB) == 9 * GiB
    pm.arch.mtp_layers = 0
    assert "MTP head" in be.tier_refusal(_tiered("mtp:3"), pm)


def test_a_hybrid_targets_tokens_are_its_full_attention_layers(monkeypatch):
    from tests.test_hybrid_memory import qwen35

    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: {**HEAD, "head_dim": 256, "num_key_value_heads": 4})
    # 8 of Qwen3.5-9B's 32 layers hold K and V, at 4 x 256: one draft layer of the same is an eighth, not a 32nd.
    assert get_backend("sglang").tier_host_need(_tiered("draft:org/second:3"), qwen35("sglang"), 8 * GiB) == 9 * GiB


def test_a_gemma_4_assistant_reads_the_targets_cache_and_has_no_pool(prepared_vllm, monkeypatch):
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: pytest.fail("no pool: nothing to read"))
    assert get_backend("sglang").tier_host_need(_tiered("assist:google/gemma-4-assistant:3"), prepared_vllm,
                                                GiB) == GiB


@pytest.mark.parametrize("config, why", [
    (None, "could not be read"),
    ({**HEAD, "num_key_value_heads": None}, "does not say"),
    ({**HEAD, "head_dim": 128, "v_head_dim": 64}, "does not say"),
    ({"model_type": "qwen3", "num_hidden_layers": 1, "num_attention_heads": 16, "num_key_value_heads": 8,
      "hidden_size": 1024}, "does not say"),  # transformers' default head size for qwen3 is not hidden / heads
    ({**HEAD, "layer_types": ["sliding_attention"], "sliding_window": 4096}, "not all full attention"),
    ({**HEAD, "kv_lora_rank": 512, "qk_rope_head_dim": 64}, "not all full attention"),
    ({**HEAD, "model_type": "nemotron_h"}, "not all full attention")])
def test_a_second_model_whose_cache_is_not_known_for_certain_gets_no_tier(prepared_vllm, monkeypatch, config, why):
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: config)
    be = get_backend("sglang")
    said = be.tier_refusal(_tiered("draft:org/second:3"), prepared_vllm)
    assert said.startswith("SGLang gives org/second a host pool of its own beside the tier") and why in said
    assert be.tier_refusal(_tiered("ngram:12"), prepared_vllm) is None
    with pytest.raises(ValueError):
        be.tier_host_need(_tiered("draft:org/second:3"), prepared_vllm, GiB)


def test_a_target_whose_rows_are_not_known_gets_no_tier_with_a_draft(prepared_vllm, monkeypatch):
    monkeypatch.setattr(sg, "_hicache_features", lambda: ALL)
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: HEAD)
    for unknown in ({"layout_note": "unrecognised layer types mamba"}, {"mla_unknown": "indexed"}):
        pm = prepared_vllm.model_copy(update={"arch": prepared_vllm.arch.model_copy(update=unknown)})
        assert "this model's own" in get_backend("sglang").tier_refusal(_tiered("eagle3:org/head:3"), pm)


def test_the_second_models_config_is_read_from_the_commit_the_launch_names(prepared_vllm, monkeypatch, tmp_path):
    import rigtune.hfconfig as hc

    asked, read = [], hc.fetch_config

    def fetch(spec, token=None):
        if os.path.isdir(spec.hf_id):
            return read(spec)
        asked.append((spec.hf_id, spec.revision))
        return HEAD

    monkeypatch.setattr(hc, "snapshot_dir", lambda spec, cache_dir=None: None)
    monkeypatch.setattr(hc, "fetch_config", fetch)
    pm = prepared_vllm.model_copy(update={"spec_revisions": {"org/head": "c" * 40}})
    assert sg.second_model_config("org/head", pm) == HEAD and asked == [("org/head", "c" * 40)]
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "kept"}), encoding="utf-8")
    monkeypatch.setattr(hc, "snapshot_dir", lambda spec, cache_dir=None: tmp_path)  # kept already: the Hub is not asked
    assert sg.second_model_config("org/head", pm) == {"model_type": "kept"} and len(asked) == 1
    monkeypatch.setattr(hc, "snapshot_dir", lambda spec, cache_dir=None: None)
    assert sg.second_model_config("org/head", pm.model_copy(update={"hub_off": True})) is None and len(asked) == 1
    assert sg.second_model_config("local/head-1234", pm) is None and len(asked) == 1  # its folder is not known here
    here = pm.model_copy(update={"spec_paths": {"local/head-1234": str(tmp_path)}, "hub_off": True})
    assert sg.second_model_config("local/head-1234", here) == {"model_type": "kept"} and len(asked) == 1
    monkeypatch.setattr(hc, "fetch_config", lambda spec, token=None: 1 / 0)
    assert sg.second_model_config("org/head", pm) is None


def test_no_second_pool_is_planned_for_a_vllm_tier(prepared_vllm):
    cfg = Config(backend="vllm", quant="bf16", batch=64, kv_tier="host:16", spec_decode="eagle3:org/head:3")
    assert get_backend("vllm").tier_host_need(cfg, prepared_vllm, GiB) == GiB  # cpu_bytes_to_use is the whole tier
