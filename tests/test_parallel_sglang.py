"""A DCP trial must keep the engine width, select a sharded decode path and retain PCIe safeguards."""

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

    def spec(mla, **settings):
        raw = dict(architectures=["LlamaForCausalLM"], model_type="llama", num_hidden_layers=32,
                   num_attention_heads=32, num_key_value_heads=2, hidden_size=4096, torch_dtype="bfloat16")
        if mla:
            raw.update(architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3", num_attention_heads=128,
                       num_key_value_heads=128, hidden_size=7168, kv_lora_rank=512, qk_rope_head_dim=64,
                       qk_nope_head_dim=128)
        model = PreparedModel(backend="sglang", spec=ModelSpec(hf_id="test/model"), arch=arch_from_config(raw))
        cfg = Config(backend="sglang", quant="bf16", tp=8, **settings)
        return sglang.SglangBackend().launch_spec(cfg, model, 12345)

    return spec


@pytest.mark.parametrize("mla,kernel", [(False, "triton"), (True, "flashinfer")])
def test_dcp_uses_the_whole_tp_group_and_a_compatible_backend(launch, mla, kernel):
    spec = launch(mla, dcp=4)
    for flag, value in (("--tp-size", "8"), ("--dcp-size", "4"), ("--attention-backend", kernel)):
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
    auto = launch(False, dcp=2)
    assert "--dcp-size" in auto.args and "--decode-context-parallel-size" not in auto.args
