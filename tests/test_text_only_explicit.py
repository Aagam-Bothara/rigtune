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
    assert SearchOptions(seed=seed).key() == SearchOptions(seed=seed, text_only=True).key()
    assert profile.launch_args.count("--language-model-only") == 1
    assert not SearchOptions(seed="vllm serve org/language-model-only").text_only


@pytest.mark.usefixtures("tmp_home", "lmo")
def test_implicit_text_mode_cannot_mix_a_tp_seed_with_the_single_gpu_grid():
    pm = gemma4()
    seed = f"vllm serve {pm.spec.hf_id} --language-model-only --tensor-parallel-size 2"
    runner = FakeRunner()
    with pytest.raises(OptionRefused, match="single-GPU"):
        _calibrate(pm, runner, seed=seed)
    assert not runner.calls


def test_implicit_parallel_text_seed_must_fail_before_cache_or_probe(monkeypatch, hw_a100, spec):
    monkeypatch.setattr(pipeline, "backend_registry", lambda: pytest.fail("should reject before backend lookup"))
    seed = f"vllm serve {spec.hf_id} --language-model-only --tensor-parallel-size 2"
    with pytest.raises(OptionRefused, match="single-GPU"):
        pipeline.resolve_profile(spec, hw=hw_a100, options=SearchOptions(seed=seed))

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
