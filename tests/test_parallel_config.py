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


def test_attention_dp_preserves_legacy_profile_and_key_and_round_trips_when_active():
    old = Config(backend="vllm", quant="bf16", tp=8)
    assert old.attn_dp == 1 and "attn_dp" not in old.model_dump()
    assert old.key() == "vllm/bf16/ctx4096/b64/tp8"
    enabled = old.model_copy(update={"attn_dp": 2})
    assert enabled.key() == old.key() + "/attn_dp2"
    assert enabled.base_key() == enabled.short() == enabled.key()
    assert Config.model_validate_json(enabled.model_dump_json()).attn_dp == 2
    with pytest.raises(ValidationError, match="attn_dp"):
        Config(backend="sglang", quant="bf16", tp=8, attn_dp=0)


def test_width_change_clears_inherited_attention_dp_and_keeps_explicit_replacement():
    cfg = Config(backend="sglang", quant="bf16", tp=8, attn_dp=4)
    assert cfg.model_copy(update={"tp": 4}, deep=True).attn_dp == 1
    assert cfg.model_copy(update={"tp": 8}).attn_dp == 4
    assert cfg.model_copy(update={"batch": 4}).attn_dp == 4
    assert cfg.model_copy(update={"tp": 4, "attn_dp": 2}).attn_dp == 2
    assert cfg.model_copy(update={"tp": 4, "dcp": 2}).attn_dp == 1
    assert cfg.attn_dp == 4
    cfg.tp = 2
    assert cfg.attn_dp == 1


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
    assert Profile.model_validate_json(p.model_dump_json()).config.fixed_parallel
    for change in ({"tp": 4}, {"extra": {"dcp_size": "4"}}, {"fixed_parallel": False}):
        stale = p.model_copy(deep=True)
        stale.config = stale.calibration_table[0].config = p.config.model_copy(update=change)
        assert not _usable(stale, opts, None)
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


@pytest.mark.parametrize("flags,width", [
    ("--data-parallel-size 2 --tensor-parallel-size 4", 8),
    ("-tp 4 -dp 2", 8),
    ("-dp=2 -tp 4", 8),
    ("--data_parallel_size=2", 2),
])
def test_vllm_data_parallel_seed_tracks_total_width_only_once(flags, width):
    from rigtune.seed import canonical, parse_command

    command = "vllm serve m " + flags
    seed = parse_command(command)
    assert seed.fields == {"tp": width}
    assert seed.extra == {"data_parallel_size": "2"}
    group = "" if width == 2 else " -tp 4"
    assert canonical(command) == canonical("vllm serve m --data-parallel-size 2" + group)


@pytest.mark.parametrize("flags", [
    "--data-parallel-size 0", "-dp -2", "-tp 4 -dp 2 --data-parallel-size-local 1",
    "-tp 4 -dp 2 --data-parallel-rank 1", "-tp 4 -dp 2 -pp 2",
])
def test_vllm_data_parallel_seed_cannot_hide_other_width_changes(flags):
    from rigtune.seed import parse_command

    with pytest.raises(ValueError):
        parse_command("vllm serve m " + flags)


@pytest.mark.parametrize("flags,extra", [
    ("--attn-dp-size 2", {"attn_dp_size": "2"}),
    ("--attention-data-parallel-size=2", {"attention_data_parallel_size": "2"}),
    ("--enable-dp-attention --dp-size 2", {"enable_dp_attention": True, "dp_size": "2"}),
    ("--data-parallel-size 2 --enable-dp-attention", {"data_parallel_size": "2", "enable_dp_attention": True}),
])
def test_sglang_attention_dp_seed_keeps_full_tp_and_explicit_spelling(flags, extra):
    from rigtune.seed import parse_command

    seed = parse_command("sglang serve --model-path m --tp-size 8 " + flags)
    assert seed.fields == {"tp": 8}
    assert seed.extra == extra


@pytest.mark.parametrize("flags", [
    "--dp-size 2", "--data-parallel-size 2", "--enable-dp-attention --dp-size 0",
    "--enable-dp-attention --dp-size 3", "--enable-dp-attention --dp-size 2 --attn-dp-size 2",
    "--enable-dp-attention --data-parallel-size 2 --attention-data-parallel-size 2",
    "--enable-dp-attention --dp-size 2 --pp-size 2",
])
def test_sglang_attention_dp_seed_does_not_unlock_replication_or_invalid_legacy_pairs(flags):
    from rigtune.seed import parse_command

    with pytest.raises(ValueError):
        parse_command("sglang serve --model-path m --tp-size 8 " + flags)


@pytest.mark.parametrize("prefix,flags,kernel", [
    ("vllm serve m -tp 4", "-dcp 2", "FLASH_ATTN"),
    ("vllm serve m -tp 4", "-dp 2", "FLASH_ATTN"),
    ("sglang serve --model-path m --tp-size 8", "--dcp-size 2", "fa3"),
    ("sglang serve --model-path m --tp-size 8", "--attn-dp-size 2", "fa3"),
])
def test_explicit_parallel_seed_retains_attention_backend_in_either_order(prefix, flags, kernel):
    from rigtune.seed import parse_command

    backend = "--attention-backend " + kernel
    for tail in (backend + " " + flags, flags + " " + backend):
        seed = parse_command(prefix + " " + tail)
        assert seed.extra["attention_backend"] == kernel
        assert not any("--attention-backend is not kept" in n for n in seed.notes)
    assert "attention_backend" not in parse_command(prefix + " " + backend).extra


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("backend,flags,width,option", [
    ("vllm", "-tp 4 -dp 2", 8, "--data-parallel-size"),
    ("vllm", "-dp 2", 2, "--data-parallel-size"),
    ("sglang", "--tp-size 8 --attn-dp-size 2", 8, "--attn-dp-size"),
    ("sglang", "--tp-size 8 --enable-dp-attention --dp-size 2", 8, "--dp-size"),
])
def test_attention_dp_seed_measured_without_fitting_a_single_gpu(hw_a100, spec, backend, flags, width, option,
                                                                monkeypatch):
    from rigtune.pipeline import SearchOptions, _usable, calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    monkeypatch.setattr("rigtune.backends.vllm._attention_backend_flag", lambda: True)
    hw_a100.gpus = [hw_a100.gpu.model_copy(update={"index": i}) for i in range(width)]
    candidates, reg = select(hw_a100, spec, force=backend)
    plan = prepare_and_plan(hw_a100, spec, candidates, reg)
    plan.feasible.clear()
    assert not plan.all_feasible
    runner = FakeRunner()
    prefix = "vllm serve" if backend == "vllm" else "sglang serve --model-path"
    kernel = "FLASH_ATTN" if backend == "vllm" else "fa3"
    opts = SearchOptions(seed=f"{prefix} {spec.hf_id} {flags} --attention-backend {kernel}")
    p = calibrate(hw_a100, spec, "throughput", plan, reg, runner=runner, options=opts)
    assert runner.calls == [p.config.key()] and [r.stage for r in p.calibration_table] == ["seed"]
    assert (p.config.tp, p.config.dcp, p.config.attn_dp) == (width, 1, 1)
    assert _usable(p, opts, None)
    assert not _usable(p.model_copy(update={"replicas": 2}), opts, None)
    assert p.launch_args.count(option) == 1 and p.launch_args[p.launch_args.index(option) + 1] == "2"
    assert p.launch_args.count("--attention-backend") == 1
    assert p.launch_args[p.launch_args.index("--attention-backend") + 1] == kernel
    if backend == "sglang":
        assert p.launch_args[p.launch_args.index("--tp-size") + 1] == "8"
    else:
        tp = "--tensor-parallel-size"
        group = int(p.launch_args[p.launch_args.index(tp) + 1]) if tp in p.launch_args else 1
        assert group * 2 == width


@pytest.mark.parametrize("engine,prefix,flags,ctx,batch,mem", [
    ("vllm", "vllm serve m", "-tp 4 -dcp 2", "--max-model-len", "--max-num-seqs", "--gpu-memory-utilization"),
    ("sglang", "sglang serve --model-path m", "--tp-size 8 --attn-dp-size 2",
     "--context-length", "--max-running-requests", "--mem-fraction-static"),
])
def test_fixed_commands_leave_engine_defaults_alone_and_preserve_precision(
        engine, prefix, flags, ctx, batch, mem, hw_a100, prepared_vllm, monkeypatch):
    from rigtune.backends import get_backend
    from rigtune.seed import parse_command, seed_config

    monkeypatch.setattr("rigtune.backends.vllm.feature", lambda *args: False)
    model = prepared_vllm.model_copy(update={"backend": engine})
    for given in ("", f"{ctx} 4096 {batch} 37 {mem} 0.875 --dtype float16"):
        seed = parse_command(f"{prefix} {flags} --attention-backend triton {given} --api-key dontsave")
        cfg, notes = seed_config(seed, hw_a100, model, ["bf16"])
        assert "dontsave" not in cfg.model_dump_json()
        replay = Config.model_validate_json(cfg.model_dump_json())
        args = get_backend(engine).launch_spec(replay, model, 8000).args
        assert args.count("--attention-backend") == 1
        assert args[args.index("--attention-backend") + 1] == "triton"
        for option, value in [(ctx, "4096"), (batch, "37"), (mem, "0.875"), ("--dtype", "float16")]:
            if given:
                assert args.count(option) == 1 and args[args.index(option) + 1] == value
            else:
                assert option not in args and not any("launches 256" in n for n in notes)


def test_fixed_vllm_preserves_explicit_ngram_limits(hw_a100, prepared_vllm):
    from rigtune.backends import get_backend
    from rigtune.seed import parse_command, seed_config

    command = ("vllm serve m -tp 4 -dcp 2 --speculative-config.method ngram "
               "--speculative-config.num_speculative_tokens 3 --speculative-config.prompt_lookup_max 8")
    seed = parse_command(command)
    cfg, _ = seed_config(seed, hw_a100, prepared_vllm, ["bf16"])
    args = get_backend("vllm").launch_spec(cfg, prepared_vllm, 8000).args
    assert args.count("--speculative-config") == 1
    assert json.loads(args[args.index("--speculative-config") + 1]) == {
        "method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 8}
    assert not any("lookup" in n and "not kept" in n for n in seed.notes)


def test_parallel_seed_never_silently_drops_an_owned_engine_option():
    from rigtune.seed import parse_command

    with pytest.raises(ValueError, match="kv-transfer-config"):
        parse_command("vllm serve m -tp 4 -dcp 2 --kv-transfer-config '{}'")


@pytest.mark.parametrize("backend,flags", [
    ("vllm", ["max-model-len", "max-num-seqs", "gpu-memory-utilization", "max-num-batched-tokens",
              "decode-context-parallel-size", "speculative-config"]),
    ("sglang", ["context-length", "max-running-requests", "mem-fraction-static", "chunked-prefill-size",
                "dcp-size", "speculative-algorithm"]),
])
def test_old_profile_keeps_measured_settings_beside_parallel_extra(backend, flags, prepared_vllm):
    from rigtune.backends import get_backend

    cfg = Config.model_validate_json(json.dumps(dict(
        backend=backend, quant="fp8", tp=4, ctx=4096, batch=256, gpu_memory_utilization=.90,
        prefill_budget=8192, spec_decode="mtp:1", extra={flags[4].replace("-", "_"): "2"},
    )))
    args = get_backend(backend).launch_spec(cfg, prepared_vllm, 8000).args
    for flag, value in zip(flags[:5] + ["quantization"], ["4096", "256", "0.90", "8192", "2", "fp8"]):
        assert args.count("--" + flag) == 1 and args[args.index("--" + flag) + 1] == value
    assert "--" + flags[5] in args


@pytest.mark.parametrize("command,flags", [
    ("vllm serve m", "-dp=1 -dcp 1"),
    ("vllm serve m", "--data-parallel-size 1 --decode_context_parallel_size=1"),
    ("sglang serve --model-path m", "--attn-dp-size 1 --dcp-size=1"),
    ("sglang serve --model-path m", "--attention-data-parallel-size=1 --decode-context-parallel-size 1"),
    ("sglang serve --model-path m", "--enable-dp-attention --dp-size 1"),
    ("sglang serve --model-path m", "--enable-dp-attention"),
])
def test_default_parallel_flags_are_unset(command, flags):
    from rigtune.parallel import explicit_parallel_flags
    from rigtune.seed import canonical, parse_command

    seed = parse_command(command + " " + flags)
    assert seed.fixed_args is None
    assert canonical(command + " " + flags) == canonical(command)
    assert not explicit_parallel_flags({"decode_context_parallel_size": 1, "attn_dp_size": "1"})
    assert not explicit_parallel_flags(["--attention-data-parallel-size=1"])


@pytest.mark.parametrize("command", [
    "vllm serve m -tp 4 -dp 2 -dp 1",
    "sglang serve --model-path m --tp-size 4 --attn-dp-size 2 --attention-data-parallel-size 1",
    "sglang serve --model-path m --tp-size 4 --decode-context-parallel-size 2 --dcp-size 1",
    "sglang serve --model-path m --tp-size 4 --enable-dp-attention --dp-size 2 --data-parallel-size 1",
])
def test_last_degree_wins_even_when_it_is_the_default(command):
    from rigtune.seed import parse_command

    seed = parse_command(command)
    assert seed.fields["tp"] == 4 and seed.fixed_args is None and not seed.extra


def test_short_parallel_names_cannot_hide_a_group():
    from rigtune.seed import parse_command

    with pytest.raises(ValueError, match="short"):
        parse_command("sglang serve --model-path m --tp-size 8 --attn-dp-s 2")


@pytest.mark.usefixtures("no_network")
def test_default_dcp_runs_ordinary_search(hw_a100, spec):
    from rigtune.pipeline import SearchOptions, calibrate, prepare_and_plan, select
    from rigtune.seed import parse_command
    from tests.test_objectives_and_search import FakeRunner

    seed = f"vllm serve {spec.hf_id} --decode-context-parallel-size 1"
    assert parse_command(seed + " --compilation-config '{}'").fixed_args is None
    candidates, reg = select(hw_a100, spec, force="vllm")
    planned = prepare_and_plan(hw_a100, spec, candidates, reg)
    runner = FakeRunner()
    calibrate(hw_a100, spec, "throughput", planned, reg, runner=runner, options=SearchOptions(seed=seed))
    assert len(runner.calls) > 1


@pytest.mark.parametrize("backend,field,flag", [
    ("vllm", "dcp", "--decode-context-parallel-size"),
    ("sglang", "dcp", "--dcp-size"),
    ("vllm", "attn_dp", "--data-parallel-size"),
    ("sglang", "attn_dp", "--attn-dp-size"),
])
def test_explain_shows_changed_split(hw_a100, backend, field, flag):
    from rigtune.explain import explain
    from rigtune.models import TrialMetrics, TrialResult

    seed = Config(backend=backend, quant="bf16", tp=4)
    trial = TrialResult(config=seed, stage="seed", metrics=TrialMetrics(tok_s=120, requests=8, output_tokens=80))
    p = Profile(rigtune_version="0.7", hardware_hash="local", hardware=hw_a100, model_id="M",
                backend=backend, backend_version="0.33.0" if backend == "vllm" else "0.5.23",
                objective="throughput", config=seed.model_copy(update={field: 2}),
                launch_args=[], calibration_table=[trial])
    p.calibration_table.append(trial.model_copy(update={"config": p.config, "stage": "layout"}))
    lines = explain(p)
    assert not any("without this change" in line for line in lines)
    assert any(flag in line and "1 -> 2" in line for line in lines), lines
    if backend == "vllm" and field == "attn_dp":
        assert any("--tensor-parallel-size" in line and "4 -> 2" in line for line in lines)


@pytest.mark.parametrize("command", [
    "vllm serve M -tp 2 -dp 2",
    "vllm serve M -tp 2 --decode_context_parallel_size=2",
    "sglang serve --model-path M --tp-size 4 --attn-dp-size 2",
])
def test_parallel_dropin_announces_one_trial_instead_of_search(command):
    from rigtune.cli import drop_in_argv

    said = []
    drop_in_argv(command.split(), {}, said=said)
    message = " ".join(said).lower()
    assert "20m" not in message and "changes to it" not in message and "drafters" not in message
    assert "once" in message or "one trial" in message or "one measurement" in message
    as_is = []
    drop_in_argv(["--as-is", *command.split()], {}, said=as_is)
    assert "nothing is measured" in " ".join(as_is)
    ordinary = []
    drop_in_argv("vllm serve M -tp 2 -dp 1".split(), {}, said=ordinary)
    assert "changes to it" in " ".join(ordinary)


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("strict", [False, True])
def test_failed_dropin_keeps_original_command(monkeypatch, spec, strict):
    from rigtune import cli, pipeline
    from rigtune.backends.vllm import VllmBackend
    from rigtune.models import TrialMetrics, TrialResult
    from tests.test_tpxdp import _gpus

    hw = _gpus(4)
    hw.backends["vllm"].version = "0.33.0"
    candidates, reg = pipeline.select(hw, spec, force="vllm")
    plan = pipeline.prepare_and_plan(hw, spec, candidates, reg)
    calls, served = [], []

    class Failed:
        def run(self, cfg, stage):
            calls.append(cfg)
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), error="benchmark timed out")

    def stop(profile):
        served.append(profile)
        raise SystemExit(0)  # stop before serving

    calibrate = pipeline.calibrate
    monkeypatch.setattr(pipeline, "probe", lambda: hw)
    monkeypatch.setattr(pipeline, "prepare_and_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(pipeline, "calibrate", lambda *a, **kw: calibrate(*a, **kw, runner=Failed()))
    monkeypatch.setattr(pipeline.profile_cache, "load", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline.profile_cache, "save", lambda *a, **kw: pytest.fail("cached failed trial"))
    monkeypatch.setattr(VllmBackend, "materialize", lambda self, model, quants: model)
    monkeypatch.setattr(cli, "_print_profile", stop)
    command = f"vllm serve {spec.hf_id} -tp 2 -dp 2 --max-num-seqs 17".split()
    if strict:
        with pytest.raises(RuntimeError, match="benchmark timed out"):
            cli.main(["--strict-constraints", "--ttft-ceiling", "1", *command])
        assert len(calls) == 1 and not served
        return
    with pytest.raises(SystemExit) as stopped:
        cli.main(command)
    assert len(calls) == 1
    assert stopped.value.code == 0 and len(served) == 1
    assert served[0].config == calls[0]
    args = served[0].launch_args
    for flag, value in [("--tensor-parallel-size", "2"), ("--data-parallel-size", "2"), ("--max-num-seqs", "17")]:
        assert args.count(flag) == 1 and args[args.index(flag) + 1] == value
    assert "uncalibrated" in str(served[0].notes).lower()


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("flags,attention,warn", [
    ("--dcp-size 2", "ordinary", True),
    ("--decode-context-parallel-size=4", "ordinary", True),
    ("--dcp-size 2 --decode-context-parallel-size 1", "ordinary", False),
    ("--dcp-size 2", "mla", False),
    ("--dcp-size 2", "unknown_mla", False),
])
def test_sglang_explicit_dcp_warning_before_launch(hw_a100, prepared_vllm, caplog, flags, attention, warn):
    from rigtune.backends import get_backend
    from rigtune.seed import parse_command, seed_config

    model = prepared_vllm
    model.backend = "sglang"
    if attention == "mla":
        model.arch.mla_head_dim = 576
    if attention == "unknown_mla":
        model.arch.mla_unknown = "unknown cache format"
    command = f"sglang serve --model-path {model.spec.hf_id} --tp-size 4 {flags}"
    cfg, notes = seed_config(parse_command(command), hw_a100, model, ["bf16"])
    backend = get_backend("sglang")
    caplog.clear()
    args = backend.launch_spec(cfg, model, 30100).args
    if cfg.fixed_parallel:
        for flag, value in (("--tp-size", "4"), tuple(flags.replace("=", " ").split())):
            assert args.count(flag) == 1 and args[args.index(flag) + 1] == value
    for text in (caplog.text, " ".join(notes)):
        assert ("may hang" in text and "non-MLA" in text and "SGLang" in text) == warn


def test_raw_recipe_warns_conditionally_without_reading_the_checkpoint():
    from rigtune.recipes import read_command

    command = "sglang serve --model-path m --tp-size 4 --dcp-size 2"
    setup = read_command("custom", command)
    assert setup.args[-2:] == ("--dcp-size", "2")
    assert any("may hang" in note and "non-MLA" in note for note in setup.notes)
    reset = read_command("default", command + " --decode-context-parallel-size=1")
    assert not any("may hang" in note for note in reset.notes)
