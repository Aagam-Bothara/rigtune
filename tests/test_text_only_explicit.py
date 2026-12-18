"""Text-only must apply before the first sizing pass and survive all paths to a served profile."""

import pytest

from rigtune import pipeline
from rigtune.backends import registry
from rigtune.models import Profile
from rigtune.pipeline import OptionRefused, SearchOptions, prepare_and_plan
from tests.test_hybrid_memory import gemma4, qwen25
from tests.test_objectives_and_search import FakeRunner
from tests.test_text_only import _calibrate, lmo  # noqa: F401


def model_setup(monkeypatch, hw, pm):
    reg = registry()
    monkeypatch.setattr(reg["vllm"], "prepare", lambda *a, **kw: pm)
    monkeypatch.setattr(reg["sglang"], "prepare", lambda *a, **kw: pytest.fail("wrong backend"))
    return hw, pm.spec, ["sglang", "vllm"], reg


@pytest.mark.usefixtures("tmp_home", "lmo")
def test_plan_estimates_and_search_identity(monkeypatch, hw_a100):
    args = model_setup(monkeypatch, hw_a100, gemma4())
    plain = prepare_and_plan(args[0], args[1], ["vllm"], args[3])
    text = prepare_and_plan(*args, text_only=True)
    assert text.candidates == ["vllm"]
    assert text.all_feasible and all(c.text_only for c in text.all_feasible)
    assert all(e.config_key == c.key() for c, e in text.feasible["vllm"])
    expected = [e.model_dump(exclude={"config_key"}) for _, e in plain.feasible["vllm"]]
    assert [e.model_dump(exclude={"config_key"}) for _, e in text.feasible["vllm"]] == expected
    assert SearchOptions(text_only=True).key() == {"text_only": "on"}
    assert SearchOptions().key() == {}


@pytest.mark.usefixtures("tmp_home", "lmo")
@pytest.mark.parametrize("keep", [False, True])
def test_direct_calibration_exploration_and_confirmation_all_keep_mode(keep):
    pm = gemma4()
    seed = f"vllm serve {pm.spec.hf_id} --language-model-only --max-model-len 4096" if keep else None
    profile = _calibrate(pm, FakeRunner(), text_only=True, explore=True, seed=seed, keep=("context",) if keep else ())
    assert profile.options["text_only"] == "on"
    assert profile.config.text_only and profile.launch_args.count("--language-model-only") == 1
    assert all(row.config.text_only for row in profile.calibration_table)
    assert any(row.stage == "confirm" for row in profile.calibration_table)
    saved = Profile.model_validate_json(profile.model_dump_json())
    assert saved.config == profile.config and saved.launch_args == profile.launch_args
    saved.config.text_only = False
    assert not pipeline._usable(saved, SearchOptions(text_only=True), "vllm")


@pytest.mark.usefixtures("tmp_home")
def test_missing_probe_or_unsupported_target_never_falls_back(lmo, monkeypatch, hw_a100):  # noqa: F811
    args = model_setup(monkeypatch, hw_a100, gemma4())
    with pytest.raises(OptionRefused, match="vLLM"):
        prepare_and_plan(hw_a100, args[1], ["sglang"], args[3], text_only=True)
    with pytest.raises(OptionRefused, match="multimodal"):
        prepare_and_plan(*model_setup(monkeypatch, hw_a100, qwen25()), text_only=True)
    lmo(False)
    with pytest.raises(OptionRefused, match="language-model-only"):
        prepare_and_plan(*args, text_only=True)
    runner = FakeRunner()
    with pytest.raises(OptionRefused, match="language-model-only"):
        _calibrate(gemma4(), runner, text_only=True)
    assert not runner.calls


@pytest.mark.usefixtures("tmp_home", "lmo")
def test_seed_must_explicitly_match_text_mode():
    runner = FakeRunner()
    pm = gemma4()
    with pytest.raises(OptionRefused, match="--language-model-only"):
        _calibrate(pm, runner, text_only=True, seed=f"vllm serve {pm.spec.hf_id}")
    assert not runner.calls


@pytest.mark.usefixtures("tmp_home", "lmo")
@pytest.mark.parametrize("source", ["seed", "drop-in"])
def test_language_model_seed_defines_the_whole_grid_and_key(source):
    from rigtune.cli import drop_in_argv

    pm = gemma4()
    cmd = ["vllm", "serve", pm.spec.hf_id, "--language-model-only", "--max-model-len", "4096"]
    if source == "drop-in":
        args = drop_in_argv(cmd, {})
        seed = args[args.index("--seed") + 1]
    else:
        seed = " ".join(cmd)
    profile = _calibrate(pm, FakeRunner(), seed=seed, explore=True)
    assert all(row.config.text_only for row in profile.calibration_table)
    assert any(row.stage == "confirm" for row in profile.calibration_table)
    assert profile.options["text_only"] == "on"
    assert not SearchOptions(seed=seed).text_only  # a command alone cannot identify the model architecture
    assert profile.launch_args.count("--language-model-only") == 1
    assert not SearchOptions(seed="vllm serve org/language-model-only").text_only


@pytest.mark.usefixtures("tmp_home", "lmo")
@pytest.mark.parametrize("model,parallel", [
    (qwen25, ""), (gemma4, "--tensor-parallel-size 2"), (gemma4, "--data-parallel-size 2"),
])
def test_language_only_seed_outside_implicit_mode_keeps_ordinary_search(model, parallel):
    pm = model()
    seed = f"vllm serve {pm.spec.hf_id} --language-model-only {parallel}".strip()
    profile = _calibrate(pm, FakeRunner(), seed=seed)
    assert "text_only" not in profile.options
    trial, = [row for row in profile.calibration_table if row.stage == "seed"]
    assert trial.config.text_only
    if "data-parallel" in parallel:
        assert len(profile.calibration_table) == 1 and trial.config.fixed_parallel
        assert "--data-parallel-size" in profile.launch_args
    else:
        assert trial.config.tp == (2 if parallel else 1)
        assert any(not row.config.text_only for row in profile.calibration_table)


@pytest.mark.usefixtures("tmp_home", "lmo")
@pytest.mark.parametrize("model", [qwen25, gemma4])
def test_implicit_seed_cache_requires_the_matching_model_mode(monkeypatch, model):
    from rigtune.calibrate.workload import get_workload

    pm = model()
    seed = f"vllm serve {pm.spec.hf_id} --language-model-only"
    profile = _calibrate(pm, FakeRunner(), seed=seed)
    mm = pm.arch.multimodal_arch
    stale = profile.model_copy(deep=True)
    stale.options.pop("text_only", None)

    def lookup(*args, options, **kwargs):
        if ("text_only" in options) == mm:
            return profile
        return stale if mm else None

    monkeypatch.setattr(pipeline.profile_cache, "load", lookup)
    monkeypatch.setattr(pipeline, "select", lambda *a, **k: pytest.fail("missed a valid cached pick"))
    assert pipeline.resolve_profile(pm.spec, hw=profile.hardware, options=SearchOptions(seed=seed),
                                    workload=get_workload("chat")) is profile


@pytest.mark.usefixtures("tmp_home", "lmo", "no_network")
def test_language_only_prefix_serves_text_model_command(monkeypatch, hw_a100):
    from rigtune import cli

    pm = qwen25()
    plan = pipeline.PlanResult(hw_a100, pm.spec, ["vllm"], prepared={"vllm": pm})
    calibrate = pipeline.calibrate
    monkeypatch.setattr(pipeline, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "prepare_and_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(pipeline, "calibrate", lambda *a, **kw: calibrate(*a, **kw, runner=FakeRunner()))
    served = []

    def stop(profile):
        served.append(profile)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "_print_profile", stop)
    with pytest.raises(SystemExit) as done:
        cli.main(["vllm", "serve", pm.spec.hf_id, "--language-model-only"])
    assert done.value.code == 0 and len(served) == 1
    assert "text_only" not in served[0].options
    assert served[0].launch_args.count("--language-model-only") == 1


@pytest.mark.usefixtures("tmp_home", "lmo")
def test_as_is_language_only_command_has_no_single_gpu_comparison(monkeypatch, hw_a100):
    pm = gemma4()
    _, spec, _, reg = model_setup(monkeypatch, hw_a100, pm)
    monkeypatch.setattr(reg["vllm"], "materialize", lambda *a: None)
    seed = f"vllm serve {spec.hf_id} --language-model-only --data-parallel-size 2"
    plan = pipeline.PlanResult(hw_a100, spec, ["vllm"], prepared={"vllm": pm})
    profile = pipeline.seed_profile(hw_a100, spec, plan, reg, "throughput", SearchOptions(seed=seed))
    assert profile.config.text_only and profile.config.fixed_parallel
    assert "--language-model-only" in profile.launch_args and "--data-parallel-size" in profile.launch_args


def _two_gpu_resolve(monkeypatch, pm, stand_in):
    """resolve_profile on two A100s with `pm` planned and calibrated by stand-ins: returns a counted runner of
    (calibrations, the stand-in's calls) and the hardware."""
    from tests.conftest import make_hw

    hw = make_hw("a100")
    hw.gpus = hw.gpus + [hw.gpus[0].model_copy(update={"index": 1})]
    plan = pipeline.PlanResult(hw, pm.spec, ["vllm"], prepared={"vllm": pm})
    calibrate = pipeline.calibrate
    calls = {"calibrate": 0, "stand_in": 0}

    def counted(*a, **kw):
        calls["calibrate"] += 1
        return calibrate(*a, **kw, runner=FakeRunner())

    def standing(*a, **kw):
        calls["stand_in"] += 1
        return stand_in(*a, **kw)

    monkeypatch.setattr(pipeline, "probe", lambda: hw)
    monkeypatch.setattr(pipeline, "prepare_and_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(pipeline, "calibrate", counted)
    return calls, hw, standing


@pytest.mark.usefixtures("tmp_home", "lmo", "no_network")
@pytest.mark.parametrize("model", [gemma4, qwen25])
def test_a_layout_over_a_language_only_seed_is_found_again(monkeypatch, model):
    """A single-GPU language-only seed on a multimodal model is calibrated text-only (its profile's options carry
    text_only), so the layout built on it is saved under that key: the next run must find it there, not measure the
    layout again. A text model's seed is not promoted and is found under its ordinary key, as before."""
    import rigtune.layout as layout_mod

    pm = model()

    def layout(hw, objective, base, reg, layout, **kw):
        out = base.model_copy(deep=True)
        out.options = {**base.options, "layout": layout}
        return out

    calls, hw, standing = _two_gpu_resolve(monkeypatch, pm, layout)
    monkeypatch.setattr(layout_mod, "calibrate_layout", standing)
    seed = f"vllm serve {pm.spec.hf_id} --language-model-only"
    runs = [pipeline.resolve_profile(pm.spec, hw=hw, options=SearchOptions(seed=seed), layout="replicas")
            for _ in range(2)]
    assert calls == {"calibrate": 1, "stand_in": 1}
    assert ("text_only" in runs[1].options) == pm.arch.multimodal_arch
    assert runs[1].options == runs[0].options


@pytest.mark.usefixtures("tmp_home", "lmo", "no_network")
@pytest.mark.parametrize("model", [gemma4, qwen25])
def test_disaggregated_phases_over_a_language_only_seed_are_found_again(monkeypatch, model):
    """The same for --phases disaggregated: the pair built on a promoted text-only base is found again under the
    text-only key, and its prefill and decode engines both launch with --language-model-only."""
    import rigtune.disagg as disagg_mod
    from rigtune.backends import registry

    pm = model()
    pairs = []

    def disaggregate(hw, spec, objective, base, reg, *, phases, **kw):
        out = base.model_copy(deep=True)
        out.phases = phases
        pairs.append(base.config)
        return out

    calls, hw, standing = _two_gpu_resolve(monkeypatch, pm, disaggregate)
    monkeypatch.setattr(disagg_mod, "calibrate_disaggregated", standing)
    monkeypatch.setattr(disagg_mod, "check_support", lambda *a, **kw: None)
    seed = f"vllm serve {pm.spec.hf_id} --language-model-only"
    runs = [pipeline.resolve_profile(pm.spec, hw=hw, options=SearchOptions(seed=seed), phases="disaggregated")
            for _ in range(2)]
    assert calls == {"calibrate": 1, "stand_in": 1}
    assert ("text_only" in runs[1].options) == pm.arch.multimodal_arch
    vllm = registry()["vllm"]
    for role in ("prefill", "decode"):
        spec = vllm.disagg_launch_spec(pairs[0], pm, 8000, role, {"kv_connector": "NixlConnector"}, 0, 5600)
        assert spec.args.count("--language-model-only") == 1


@pytest.mark.usefixtures("tmp_home", "lmo")
@pytest.mark.parametrize("model", [gemma4, qwen25])
def test_a_language_only_seed_plans_no_other_engine_for_a_multimodal_model(monkeypatch, hw_a100, model):
    """calibrate keeps only vLLM for a single-GPU language-only seed on a multimodal model, so planning SGLang (and
    downloading what it needs) is wasted: it is dropped once its model is read. A text model plans every engine, in
    the same order as before."""
    pm = model()
    reg = registry()
    monkeypatch.setattr(reg["vllm"], "prepare", lambda *a, **kw: pm)
    monkeypatch.setattr(reg["sglang"], "prepare", lambda *a, **kw: pm)
    plan = prepare_and_plan(hw_a100, pm.spec, ["sglang", "vllm"], reg, language_seed=True)
    plain = prepare_and_plan(hw_a100, pm.spec, ["sglang", "vllm"], reg)
    if pm.arch.multimodal_arch:
        assert list(plan.feasible) == ["vllm"] and "sglang" not in plan.prepared
        assert plan.feasible["vllm"] == plain.feasible["vllm"]
    else:
        assert list(plan.feasible) == list(plain.feasible) == ["sglang", "vllm"]
        assert plan.all_feasible == plain.all_feasible


@pytest.mark.usefixtures("tmp_home", "lmo", "no_network")
@pytest.mark.parametrize("seed,expected", [
    ("vllm serve {m} --language-model-only", True),
    ("vllm serve {m}", False),
    ("vllm serve {m} --language-model-only --tensor-parallel-size 2", False),
])
def test_resolve_tells_planning_about_a_language_only_seed(monkeypatch, hw_a100, seed, expected):
    pm = gemma4()
    seen = []

    def plan(*a, **kw):
        seen.append(kw.get("language_seed", False))
        raise RuntimeError("planned")

    monkeypatch.setattr(pipeline, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "prepare_and_plan", plan)
    with pytest.raises(RuntimeError, match="planned"):
        pipeline.resolve_profile(pm.spec, hw=hw_a100, options=SearchOptions(seed=seed.format(m=pm.spec.hf_id)))
    assert seen == [expected]


@pytest.mark.usefixtures("tmp_home", "lmo")
def test_a_language_only_seed_drops_nothing_when_vllm_is_not_a_candidate(monkeypatch, hw_a100):
    pm = gemma4()
    reg = registry()
    monkeypatch.setattr(reg["sglang"], "prepare", lambda *a, **kw: pm)
    plan = prepare_and_plan(hw_a100, pm.spec, ["sglang"], reg, language_seed=True)
    assert list(plan.feasible) == ["sglang"] and plan.feasible["sglang"]
