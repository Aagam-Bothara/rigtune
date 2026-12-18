"""Small local checkpoints, no engines or GPU. PLE layer ids are one-based."""

import json

import pytest

from rigtune.backends.sglang import SglangBackend
from rigtune.backends.vllm import VllmBackend
from rigtune.memory import estimate, plan
from rigtune.models import Config, GiB, ModelSpec, PreparedModel

VL = "Qwen4ExpForConditionalGeneration"
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
VERSIONS = {"vllm": "0.33.0", "sglang": "0.5.23"}


def checkpoint(root, *, arch=VL, fp8=False, bad=None, **overrides):
    text = dict(ple_layer_ids=[2], num_hidden_layers=3, ple_embed_dim=32, ngram_size=3, heads_per_ngram=1,
                ngram_vocab_size_base=11, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=2,
                hidden_size=64, num_attention_heads=2, dtype="bfloat16", hc_count=4)
    if fp8:
        text["ple_embedding_dtype"] = "float8_e4m3fn"
    text.update(overrides)
    raw = dict(architectures=[arch], text_config=text)
    if fp8:
        raw["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic"}
    (root / "config.json").write_text(json.dumps(raw))
    prefix = PREFIX if arch == VL else PREFIX.replace("language_model.", "")
    # The first two primes >= 11 sum to 24 rows. Two shards of 12 x 16.
    header, end = {}, 0
    for name, shape in [("shard_0.weight", [12, 16]), ("shard_1.weight", [12, 16])]:
        if name == "shard_1.weight":
            if bad == "missing":
                continue
            if bad == "shape":
                shape = [6, 32]
            if bad == "name":
                name = "shard_2.weight"
        dtype = "F8_E4M3" if fp8 else "BF16"
        start = end
        end += shape[0] * shape[1] * (1 if dtype == "F8_E4M3" else 2)
        header[prefix + name] = dict(dtype=dtype, shape=shape, data_offsets=[start, end])
    if fp8 and bad != "scale":
        header[prefix + "weight_scale"] = dict(dtype="F32", shape=[1], data_offsets=[end, end + 4])
        end += 4
    embed = "model.language_model.embed_tokens.weight" if arch == VL else "model.embed_tokens.weight"
    header[embed] = dict(dtype="BF16", shape=[64, 64], data_offsets=[end, end + 8192])
    end += 8192
    data = json.dumps(header).encode()
    (root / "model.safetensors").write_bytes(len(data).to_bytes(8, "little") + data + bytes(end - (bad == "short")))
    return ModelSpec(hf_id=str(root))


def setup(hw, root, be, version="pinned", **kwargs):
    hw.backends[be.name].version = VERSIONS[be.name] if version == "pinned" else version
    pm = be.prepare(checkpoint(root, **kwargs), hw, ["bf16"])
    c = Config(backend=be.name, quant=next(iter(pm.weights_bytes)), batch=1, ctx=256, gpu_memory_utilization=0.9)
    return pm, c, be.memory_model(hw)


@pytest.mark.parametrize("be,arch,fp8,credit,host", [
    (VllmBackend(), VL, False, 768, 768),
    (VllmBackend(), "Qwen4ExpForCausalLM", False, 768, 768),
    (VllmBackend(), VL, True, 384, 384),
    (SglangBackend(), VL, False, 768, 2048),  # SGLang rounds again to 64 rows on TP1
])
def test_only_count_verified_tables_once(hw_a100, tmp_path, be, arch, fp8, credit, host):
    pm, c, mm = setup(hw_a100, tmp_path, be, arch=arch, fp8=fp8)
    original = pm.weights_for(c.quant)
    assert estimate(hw_a100, pm, c, mm).weights == original - credit
    assert pm.engram_for(c) == (credit, host)
    assert PreparedModel.model_validate_json(pm.model_dump_json()).engram_for(c) == (credit, host)
    assert pm.weights_for(c.quant) == original
    assert plan(hw_a100, pm, [c], mm)
    hw_a100.cpu.ram_free_bytes = 8 * GiB
    assert not estimate(hw_a100, pm, c, mm).feasible
    assert not plan(hw_a100, pm, [c], mm)


@pytest.mark.parametrize("change", [
    dict(arch="Qwen4MoeForConditionalGeneration"), dict(version="0.1.dev26393+gf247de72b"),
    dict(version=None), dict(ple_layer_ids=[]), dict(ple_layer_ids=[1]), dict(ple_layer_ids=[2, 3]),
    dict(ngram_vocab_size_base=13), dict(ple_embedding_dtype="nvfp4"), dict(split_ngram_parts=0),
    dict(bad="missing"), dict(bad="name"), dict(bad="shape"), dict(bad="short"),
])
def test_unproven_layout_keeps_the_entire_plan(hw_a100, tmp_path, change):
    pm, c, mm = setup(hw_a100, tmp_path, VllmBackend(), **change)
    assert estimate(hw_a100, pm, c, mm).weights == pm.weights_for(c.quant)
    assert "engram" not in pm.model_dump()


def test_deduction_does_not_follow_overrides_or_other_repos(hw_a100, tmp_path):
    pm, c, mm = setup(hw_a100, tmp_path, VllmBackend())
    pm.weights_bytes["fp8"] = 5120
    for override in (dict(extra={"--engram-config.cpu_offload": "false"}), dict(extra={"hf_over": "{}"}),
                     dict(fixed_parallel=True), dict(tp=2), dict(quant="fp8")):
        changed = c.model_copy(update=override)
        assert estimate(hw_a100, pm, changed, mm).weights == pm.weights_for(changed.quant) // changed.tp
    hw_a100.gpu.unified_memory = True
    other, c, mm = setup(hw_a100, tmp_path, VllmBackend())
    assert estimate(hw_a100, other, c, mm).weights == other.weights_for(c.quant)


def test_host_and_device_budgets_include_the_table_once(hw_a100, tmp_path, monkeypatch):
    from rigtune.models import TrialResult
    from rigtune.pipeline import gpu_pool_bytes, tier_refusal

    be = VllmBackend()
    pm, c, mm = setup(hw_a100, tmp_path, be)
    monkeypatch.setattr(be, "tier_host_cap", lambda: None)
    monkeypatch.setattr(be, "tier_refusal", lambda *args: None)
    free = 20 * GiB  # 18 GiB after both margins, 10 GiB after the engine reserve
    hw_a100.cpu.ram_free_bytes = free
    c.kv_tier = "host:10"
    assert "host RAM" in tier_refusal(hw_a100, be, pm, c)
    c.kv_tier = "host:9"
    assert tier_refusal(hw_a100, be, pm, c) is None
    leader = TrialResult(config=c, stage="quant", metrics={})
    assert gpu_pool_bytes(leader, hw_a100, pm, mm) == (72 * GiB - 8192 - mm.runtime_workspace, "planned")


def test_exact_device_boundary_and_sglang_extra_padding(hw_a100, tmp_path):
    from rigtune.memory import host_tier_budget

    pm, c, mm = setup(hw_a100, tmp_path, SglangBackend())
    # Just enough for checkpoint rows, not SGLang's additional host padding.
    hw_a100.cpu.ram_free_bytes = (8 * GiB + GiB // 2 + 1024) * 100 // 95
    assert 768 < host_tier_budget(hw_a100) < 2048
    assert not estimate(hw_a100, pm, c, mm).feasible
    hw_a100.cpu.ram_free_bytes += GiB
    size = estimate(hw_a100, pm, c, mm)
    c.gpu_memory_utilization = size.total / hw_a100.gpu.vram_total_bytes
    assert plan(hw_a100, pm, [c], mm)
    c.extra = {"no-ple-offload-embedding": True}
    assert not plan(hw_a100, pm, [c], mm)


def test_cached_hub_snapshot_needs_the_same_validated_files(hw_a100, tmp_path, monkeypatch):
    import rigtune.engram as engram

    pm, c, _ = setup(hw_a100, tmp_path, VllmBackend())
    pm.spec = ModelSpec(hf_id="some/checkpoint")
    pm.engram.clear()
    monkeypatch.setattr(engram, "snapshot_dir", lambda spec: tmp_path)
    assert engram.account_engram(pm, hw_a100).engram_for(c) == (768, 768)
    pm.engram.clear()
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"x":"missing.safetensors"}}')
    assert not engram.account_engram(pm, hw_a100).engram


def test_sglang_nested_config_reads_the_parent_split_count(hw_a100, tmp_path):
    spec = checkpoint(tmp_path)
    config = tmp_path / "config.json"
    raw = json.loads(config.read_text())
    raw["split_ngram_parts"] = raw["text_config"].pop("split_ngram_parts")
    config.write_text(json.dumps(raw))
    hw_a100.backends["sglang"].version = VERSIONS["sglang"]
    pm = SglangBackend().prepare(spec, hw_a100, ["bf16"])
    assert pm.engram_for(Config(backend="sglang", quant="bf16")) == (768, 2048)


def test_implicit_fp8_needs_no_layer_exclusions(hw_a100, tmp_path):
    pm, c, mm = setup(hw_a100, tmp_path, VllmBackend(), fp8=True, ple_embedding_dtype=None)
    assert pm.engram_for(c) == (384, 384)
    config = tmp_path / "config.json"
    raw = json.loads(config.read_text())
    raw["quantization_config"]["modules_to_not_convert"] = [PREFIX.rstrip(".")]
    config.write_text(json.dumps(raw))
    pm = VllmBackend().prepare(pm.spec, hw_a100, ["bf16"])
    assert estimate(hw_a100, pm, c, mm).weights == pm.weights_for(c.quant)


def test_saved_profile_rechecks_host_ram_before_serving(hw_a100, tmp_path, monkeypatch):
    from rigtune.serve.supervisor import Supervisor

    be = VllmBackend()
    pm, c, _ = setup(hw_a100, tmp_path, be)
    pm = PreparedModel.model_validate_json(pm.model_dump_json())
    hw_a100.cpu.ram_free_bytes = GiB
    monkeypatch.setattr("rigtune.hardware.probe_cpu", lambda: hw_a100.cpu)
    monkeypatch.setattr("rigtune.kvtier.sweep", lambda: None)
    attempted = []
    server = Supervisor(be, c, pm, port=12345)
    monkeypatch.setattr(server, "_launch", lambda: attempted.append(True))
    with pytest.raises(RuntimeError, match="Engram"):
        server.start()
    assert not attempted
    hw_a100.cpu.ram_free_bytes = 64 * GiB
    server.start()
    assert attempted == [True]


def test_fp8_requires_the_device_scale(hw_a100, tmp_path):
    pm, c, mm = setup(hw_a100, tmp_path, VllmBackend(), fp8=True, bad="scale")
    assert estimate(hw_a100, pm, c, mm).weights == pm.weights_for(c.quant)


def test_saved_replicas_check_ram_before_the_first_start(hw_a100, tmp_path, monkeypatch):
    from rigtune.layout import ReplicaSupervisor

    be = VllmBackend()
    pm, c, _ = setup(hw_a100, tmp_path, be)
    hw_a100.cpu.ram_free_bytes = 14 * GiB
    monkeypatch.setattr("rigtune.hardware.probe_cpu", lambda: hw_a100.cpu)
    monkeypatch.setattr("rigtune.serve.supervisor.free_port", lambda: 12345)
    servers = ReplicaSupervisor(be, c, pm, [0, 1])
    for server in servers.supervisors:
        monkeypatch.setattr(server, "start", lambda: pytest.fail("first engine started"))
    with pytest.raises(RuntimeError, match="Engram"):
        servers.start()
