"""vLLM's scheduler cap is independent of runner batch and graph capacity."""

import pytest

from rigtune.backends import vllm
from rigtune.backends.facts import EngineFacts
from rigtune.hub.entry import HubError, pack
from rigtune.memory import estimate
from rigtune.models import Config, Profile
from rigtune.seed import parse_command, seed_config

FLAG = "--max-num-active-seqs"
KEY = "max_num_active_seqs"


def installed(monkeypatch, flags):
    facts = EngineFacts(engine="vllm", version="0.33.0", flags=flags)
    monkeypatch.setattr(vllm, "_engine_facts", lambda: facts)


@pytest.mark.parametrize("value", [0, -1, 65, True, False, None, 1.5, "1.5", "1K"])
def test_invalid_cap_stops_before_launch(monkeypatch, prepared_vllm, value):
    installed(monkeypatch, {FLAG: {}})
    cfg = Config(backend="vllm", quant="bf16", batch=64, extra={KEY: value})
    with pytest.raises(ValueError, match=FLAG):
        vllm.VllmBackend().launch_spec(cfg, prepared_vllm, 9000)


def test_installed_parser_wins_and_source_fallback_requires_real_flag(tmp_path, monkeypatch, prepared_vllm):
    cfg = Config(backend="vllm", quant="bf16", extra={KEY: 1})
    monkeypatch.setattr(vllm, "_vllm_package", lambda: tmp_path)
    args = tmp_path / "engine" / "arg_utils.py"
    args.parent.mkdir()
    args.write_text("max_num_active_seqs = None")
    installed(monkeypatch, None)
    backend = vllm.VllmBackend()
    assert FLAG in backend.config_refusal(cfg, prepared_vllm)
    args.write_text('scheduler_group.add_argument(\n    "--max-num-active-seqs",\n'
                    '    **scheduler_kwargs["max_num_active_seqs"],\n)\n')
    assert backend.config_refusal(cfg, prepared_vllm) is None
    installed(monkeypatch, {})
    assert FLAG in backend.config_refusal(cfg, prepared_vllm)
    args.unlink()
    installed(monkeypatch, {FLAG: {}})
    assert backend.config_refusal(cfg, prepared_vllm) is None


@pytest.mark.parametrize("value", ["1", "64", "None"])
def test_explicit_seed_cap_round_trips_without_resizing(monkeypatch, hw_a100, prepared_vllm, tmp_home, value):
    installed(monkeypatch, {FLAG: {}})
    backend = vllm.VllmBackend()
    model = prepared_vllm
    cmd = f"vllm serve {model.spec.hf_id} --max-num-seqs 64 --max_num_active_seqs={value}"
    cfg, _ = seed_config(parse_command(cmd), hw_a100, model, ["bf16"])
    assert cfg.extra == {KEY: value}
    control = cfg.model_copy(update={"extra": {}})
    assert cfg.key() != control.key() and cfg.batch == 64
    mm = backend.memory_model(hw_a100)
    assert (estimate(hw_a100, model, cfg, mm).model_dump(exclude={"config_key"})
            == estimate(hw_a100, model, control, mm).model_dump(exclude={"config_key"}))
    args = backend.launch_spec(cfg, model, 9000).args
    assert args == backend.launch_spec(control, model, 9000).args + [FLAG, value]
    profile = Profile(rigtune_version="0.8", hardware_hash="h", hardware=hw_a100, model_id=model.spec.hf_id,
                      objective="throughput", backend="vllm", backend_version="0.33.0", config=cfg,
                      prepared=model, launch_args=args)
    restored = Profile.model_validate_json(profile.model_dump_json())
    assert restored.config.key() == cfg.key()
    assert backend.launch_spec(restored.config, restored.prepared, 9000).args == args
    with pytest.raises(HubError, match="Config.extra"):
        pack(restored)


def test_fixed_parallel_honors_explicit_and_hardware_default_limits(monkeypatch, hw_a100, prepared_vllm):
    installed(monkeypatch, {FLAG: {}})
    backend = vllm.VllmBackend()
    default = vllm.vllm_default_max_num_seqs(hw_a100)
    cmd = f"vllm serve {prepared_vllm.spec.hf_id} --data-parallel-size 2 {FLAG} "
    cfg, _ = seed_config(parse_command(cmd + str(default)), hw_a100, prepared_vllm, ["bf16"])
    assert cfg.fixed_parallel and cfg.batch == default
    assert backend.config_refusal(cfg, prepared_vllm) is None
    args = backend.launch_spec(cfg, prepared_vllm, 9000).args
    assert args.count(FLAG) == 1 and args[args.index(FLAG) + 1] == str(default) and "--max-num-seqs" not in args
    for value in (str(default + 1), "100000", "64 --max-num-seqs 32"):
        invalid, _ = seed_config(parse_command(cmd + value), hw_a100, prepared_vllm, ["bf16"])
        assert FLAG in (backend.config_refusal(invalid, prepared_vllm) or "")
    large, _ = seed_config(parse_command(cmd + "512 --max-num-seqs 512"), hw_a100, prepared_vllm, ["bf16"])
    assert backend.config_refusal(large, prepared_vllm) is None


@pytest.mark.parametrize("method", ["dflash:org/model:3", "dspark:org/model:3", "dspark:7"])
def test_experiment_avoids_engine_overrides_without_losing_manual_caps(monkeypatch, prepared_vllm, method):
    installed(monkeypatch, {FLAG: {}})
    cfg = Config(backend="vllm", quant="bf16", spec_decode=method, extra={KEY: 8})
    assert vllm.active_seqs_refusal(cfg)
    assert vllm.active_seqs_refusal(cfg.model_copy(update={"spec_decode": None})) is None
    assert vllm.VllmBackend().config_refusal(cfg, prepared_vllm) is None


def test_no_implicit_cap_or_probe(monkeypatch, prepared_vllm):
    monkeypatch.setattr(vllm, "feature_answer", lambda *_: pytest.fail("unexpected probe"))
    cfg = Config(backend="vllm", quant="bf16")
    assert FLAG not in vllm.VllmBackend().launch_spec(cfg, prepared_vllm, 9000).args
