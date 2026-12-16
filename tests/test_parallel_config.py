"""An optional layout must survive profile replay without changing the old wire format."""

import json
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from rigtune.models import Config, Profile


def test_dcp_preserves_legacy_profile_and_key_and_round_trips_when_active(hw_a100):
    # The Config payload and key saved at 884e76b.
    old = (
        '{"backend":"vllm","quant":"bf16","ctx":4096,"batch":64,"gpu_memory_utilization":null,"n_gpu_layers":null,'
        '"n_batch":null,"prefill_budget":null,"kv_dtype":"auto","prefix_cache":null,"spec_decode":null,"tp":8,'
        '"kv_tier":null,"extra":{},"text_only":false,"gmu_before_spec":null,"power_limit_w":null,"sm_clock_mhz":null}'
    )
    key = "vllm/bf16/ctx4096/b64/tp8"
    cfg = Config.model_validate_json(old)
    profile = Profile(
        rigtune_version="0.7", hardware_hash="host", hardware=hw_a100, model_id="model",
        objective="throughput", backend="vllm", backend_version="0.33.0", config=cfg, launch_args=[],
    )
    assert cfg.dcp == 1 and cfg.key() == key
    assert cfg.model_dump_json() == old
    assert cfg.model_copy(update={"dcp": 1}).model_dump() == json.loads(old)
    assert "dcp" not in json.loads(profile.model_dump_json())["config"]
    profile.config = cfg.model_copy(update={"dcp": 4})
    assert profile.config.key() == key + "/dcp4"
    assert profile.config.base_key() == profile.config.short() == profile.config.key()
    assert Profile.model_validate_json(profile.model_dump_json()).config.dcp == 4


def test_width_change_clears_inherited_dcp_and_keeps_explicit_replacement():
    cfg = Config(backend="sglang", quant="bf16", tp=8, dcp=4)
    updated = MappingProxyType({"tp": 4})
    assert cfg.model_copy(update=updated, deep=True).dcp == 1
    assert cfg.model_copy(update={"tp": 8}).dcp == 4
    assert cfg.model_copy(update={"tp": 4, "dcp": 2}).dcp == 2
    assert cfg.model_copy(update={"batch": 4}).dcp == 4
    assert cfg.dcp == 4 and cfg.tp == 8
    cfg.tp = 2
    assert cfg.dcp == 1


def test_reject_zero_dcp_in_saved_config():
    with pytest.raises(ValidationError, match="dcp"):
        Config(backend="vllm", quant="bf16", tp=8, dcp=0)


@pytest.mark.parametrize("short", ["-dcp 2", "-dcp=2"])
def test_vllm_seed_keeps_explicit_dcp_once(short):
    from rigtune.backends.base import render_extra
    from rigtune.seed import canonical, parse_command, server_flags

    base = "vllm serve m -tp 8 "
    long = base + "--decode-context-parallel-size 2"
    assert canonical(base + short) == canonical(long)
    for spelling in (short, "--decode_context_parallel_size=2", "--decode-context-parallel-size 2"):
        command = base + spelling
        seed = parse_command(command)
        assert seed.fields == {"tp": 8}
        assert render_extra(seed.extra) == ["--decode-context-parallel-size", "2"]
        assert server_flags(command.split())[1] == command.split()


@pytest.mark.parametrize("command,flag,replicate", [
    ("vllm serve m -tp 8", "--decode-context-parallel-size", "dcp-q-replicate"),
    ("sglang serve --model-path m --tp-size 8", "--dcp-size", "dcp-replicate-q-proj"),
    ("sglang serve --model-path m --tp-size 8", "--decode-context-parallel-size", "dcp-replicate-q-proj"),
])
def test_seed_does_not_add_or_drop_explicit_dcp_projection_settings(command, flag, replicate):
    from rigtune.backends.base import render_extra
    from rigtune.seed import parse_command

    for switch in ("--" + replicate, "--no-" + replicate):
        seed = parse_command(f"{command} {flag} 2 {switch}")
        assert seed.fields == {"tp": 8}
        assert render_extra(seed.extra) == [flag, "2", switch]


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("backend,flags", [
    ("vllm", "-tp 8 -dcp 2 --max-num-seqs 32 --max-model-len 4096"),
    ("sglang", "--tp-size 8 --dcp-size 2 --max-running-requests 32 --context-length 4096"),
])
def test_explicit_parallel_seed_is_the_only_trial(hw_a100, spec, backend, flags):
    from rigtune.pipeline import SearchOptions, _usable, calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    hw_a100.gpus = [hw_a100.gpu.model_copy(update={"index": i}) for i in range(8)]
    candidates, reg = select(hw_a100, spec, force=backend)
    planned = prepare_and_plan(hw_a100, spec, candidates, reg)
    assert planned.all_feasible
    runner = FakeRunner()
    prefix = "vllm serve" if backend == "vllm" else "sglang serve --model-path"
    opts = SearchOptions(seed=f"{prefix} {spec.hf_id} {flags}", explore=True, confirm=True)
    p = calibrate(hw_a100, spec, "throughput", planned, reg, runner=runner, options=opts)
    assert runner.calls == [p.config.key()] and [r.stage for r in p.calibration_table] == ["seed"]
    assert (p.config.tp, p.config.batch, p.config.ctx) == (8, 32, 4096)
    option = "--decode-context-parallel-size" if backend == "vllm" else "--dcp-size"
    assert p.launch_args.count(option) == 1 and p.launch_args[p.launch_args.index(option) + 1] == "2"
    assert any("explicit" in note and "parallel" in note for note in p.notes)
    # Earlier releases could save a different winner under exactly this command's key.
    assert _usable(p, opts, None)
    wrong_width = p.config.model_copy(update={"tp": 1})
    assert not _usable(p.model_copy(update={"config": wrong_width}), opts, None)
    other_engine = Config(backend="vllm" if backend == "sglang" else "sglang", quant="bf16")
    assert not _usable(p.model_copy(update={"config": other_engine}), opts, None)
    assert not _usable(p.model_copy(update={"replicas": 2}), opts, None)
    assert not _usable(p.model_copy(update={"calibration_table": []}), opts, None)


@pytest.mark.usefixtures("no_network")
def test_explicit_parallel_seed_failure_never_launches_alternatives(hw_a100, spec):
    from rigtune.pipeline import SearchOptions, calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    candidates, reg = select(hw_a100, spec, force="vllm")
    planned = prepare_and_plan(hw_a100, spec, candidates, reg)
    runner = FakeRunner()
    opts = SearchOptions(seed=f"vllm serve {spec.hf_id} -tp 8 -dcp 2 --gpu-memory-utilization 0.95")
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        calibrate(hw_a100, spec, "throughput", planned, reg, runner=runner, options=opts)
    assert len(runner.calls) == 1


@pytest.mark.usefixtures("no_network")
def test_explicit_parallel_seed_cannot_silently_skip_a_strict_target(hw_a100, spec):
    from rigtune.calibrate.objectives import Constraints
    from rigtune.pipeline import SearchOptions, calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    candidates, reg = select(hw_a100, spec, force="vllm")
    planned = prepare_and_plan(hw_a100, spec, candidates, reg)
    runner = FakeRunner()
    opts = SearchOptions(seed=f"vllm serve {spec.hf_id} -tp 8 -dcp 2")
    with pytest.raises(RuntimeError, match="strict"):
        calibrate(hw_a100, spec, "balanced", planned, reg, runner=runner, options=opts,
                  constraints=Constraints(strict=True, ttft_ceiling_ms=1))
    assert len(runner.calls) == 1


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("option", [{"eval_set": "unread"}, {"confirm_rounds": 2}])
def test_explicit_parallel_seed_cannot_grade_or_repeat_after_one_run(hw_a100, spec, option):
    from rigtune.pipeline import OptionRefused, SearchOptions, calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    candidates, reg = select(hw_a100, spec, force="vllm")
    planned = prepare_and_plan(hw_a100, spec, candidates, reg)
    runner = FakeRunner()
    opts = SearchOptions(seed=f"vllm serve {spec.hf_id} -tp 8 -dcp 2", **option)
    with pytest.raises(OptionRefused, match="explicit parallel"):
        calibrate(hw_a100, spec, "throughput", planned, reg, runner=runner, options=opts)
    assert not runner.calls


def test_explicit_parallel_command_is_never_split_into_separate_phases(hw_a100, spec, monkeypatch):
    from rigtune import disagg, pipeline
    from rigtune.calibrate.objectives import Constraints
    from rigtune.calibrate.workload import get_workload

    cfg = Config(backend="vllm", quant="bf16", tp=8, extra={"decode_context_parallel_size": "2"})
    profile = Profile(rigtune_version="0.7", hardware_hash="host", hardware=hw_a100, model_id=spec.hf_id,
                      objective="throughput", backend="vllm", backend_version="0.33.0", config=cfg, launch_args=[])
    monkeypatch.setattr(pipeline, "resolve_profile", lambda *a, **kw: profile)
    monkeypatch.setattr(pipeline, "select", lambda *a, **kw: ([], {}))
    monkeypatch.setattr(disagg, "calibrate_disaggregated", lambda *a, **kw: pytest.fail("changed the command"))
    out = pipeline._resolve_phased(spec, "throughput", None, True, get_workload("default"), Constraints(),
                                   None, hw_a100, None, "off", "auto", "nixl",
                                   pipeline.SearchOptions(seed=f"vllm serve {spec.hf_id} -tp 8 -dcp 2"))
    assert out.config == cfg and out.phases == "unified" and out.disagg is None
    assert any("explicit parallel" in note for note in out.notes)
