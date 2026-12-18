"""Exercise the text-only CLI at the boundary before downloading or launching anything."""

from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

from rigtune import cli, hardware, layout, pipeline
from rigtune.models import Config
from rigtune.serve import supervisor


@pytest.mark.parametrize("command", ["plan", "bench", "recalibrate", "compare", "serve", "drop-in"])
def test_explicit_text_mode_reaches_planning_or_calibration(monkeypatch, hw_a100, spec, command):
    options, plans = [], []

    def prepare(*args, **kwargs):
        plans.append(kwargs.get("text_only"))
        return pipeline.PlanResult(hw_a100, spec, ["vllm"])

    def stop(*args, **kwargs):
        options.append(kwargs["options"])
        raise typer.Exit(0)

    monkeypatch.setattr(hardware, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "select", lambda *a, **k: (["vllm"], {}))
    monkeypatch.setattr(pipeline, "prepare_and_plan", prepare)
    monkeypatch.setattr(cli, "_calibrating", stop)
    if command == "drop-in":
        argv = cli.drop_in_argv(["--text-only", "vllm", "serve", spec.hf_id, "--language-model-only"], {})
    else:
        argv = [command, spec.hf_id, "--text-only"]
    result = CliRunner().invoke(cli.app, argv)
    assert result.exit_code == 0, (result.output, result.exception)
    assert plans == ([True] if command in ("plan", "bench") else [])
    if command == "plan":
        assert "--language-model-only" in result.output and "text-only" in result.output
    else:
        opts, = options
        assert opts.text_only
        if command == "drop-in":
            assert opts.seed == f"vllm serve {spec.hf_id} --language-model-only"


@pytest.mark.parametrize("command,extra", [
    ("plan", ["--backend", "sglang"]), ("bench", ["--backend", "vllm-cpu"]),
    ("recalibrate", ["--layout", "tp"]), ("compare", ["--phases", "auto"]),
    ("serve", ["--as-is"]), ("serve", ["--skip-calibration"]),
    ("serve", ["--seed", "vllm serve m --language-model-only --tensor-parallel-size 2"]),
    ("serve", ["--seed", "vllm serve m"]),
])
def test_refuse_unsupported_text_mode_before_work(command, extra, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("started an incompatible calibration")

    monkeypatch.setattr(hardware, "probe", unexpected)
    monkeypatch.setattr(cli, "_calibrating", unexpected)
    result = CliRunner().invoke(cli.app, [command, "m", "--text-only", *extra])
    assert result.exit_code == 2 and "Invalid value" in result.output and "text-only" in result.output


def test_drop_in_cannot_run_as_given_and_lose_explicit_text_mode(monkeypatch):
    monkeypatch.setattr(cli, "run_as_given", lambda *a: pytest.fail("ran without the requested mode"))
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--text-only", "vllm", "serve", "--config", "serve.yaml"])
    assert exit_info.value.code == 2


def test_refuse_mismatched_direct_profile(monkeypatch, tmp_path):
    path = tmp_path / "profile.json"
    path.write_text("{}", encoding="utf8")
    cfg = Config(backend="vllm", quant="bf16")
    monkeypatch.setattr(cli, "_portable_profile", lambda *a, **k: SimpleNamespace(config=cfg))
    monkeypatch.setattr(cli, "_prepare_replay", lambda *a: pytest.fail("loaded a non-text-only profile"))
    result = CliRunner().invoke(cli.app, ["serve", "m", "--profile", str(path), "--text-only"])
    assert result.exit_code == 2 and "Invalid value" in result.output and "text-only" in result.output


def test_check_saved_explicit_mode_before_replay(monkeypatch):
    def refuse(profile):
        raise ValueError("this vLLM cannot run --language-model-only")

    monkeypatch.setattr(supervisor, "check_text_only_profile", refuse, raising=False)
    monkeypatch.setattr(layout, "apply_replay_fraction", lambda *a: pytest.fail("already replaying"))
    with pytest.raises(typer.BadParameter, match="--language-model-only"):
        cli._prepare_replay(SimpleNamespace(options={"text_only": "on"}))


@pytest.mark.parametrize("command", ["plan", "bench"])
def test_probe_refusal_is_a_cli_error(monkeypatch, hw_a100, command):
    def refuse(*args, **kwargs):
        raise pipeline.OptionRefused("--text-only requires a supported vLLM installation")

    monkeypatch.setattr(hardware, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "select", lambda *a, **k: (["vllm"], {}))
    monkeypatch.setattr(pipeline, "prepare_and_plan", refuse)
    result = CliRunner().invoke(cli.app, [command, "m", "--text-only"])
    assert result.exit_code == 2 and "supported vLLM" in result.output


def test_compare_stock_rows_are_not_changed_by_the_pick(monkeypatch, hw_a100):
    def calibrated(*args, **kwargs):
        assert kwargs["options"].text_only
        return SimpleNamespace(prepared=None)

    def stock(*args, **kwargs):
        assert "text_only" not in kwargs and args[2] == ["vllm", "sglang"]
        raise typer.Exit(0)

    monkeypatch.setattr(cli, "_calibrating", calibrated)
    monkeypatch.setattr(cli, "_print_profile", lambda *_: None)
    monkeypatch.setattr(cli, "_prepare_replay", lambda *_: None)
    monkeypatch.setattr(hardware, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "select", lambda *a, **k: (["vllm", "sglang"], {}))
    monkeypatch.setattr(pipeline, "prepare_and_plan", stock)
    result = CliRunner().invoke(cli.app, ["compare", "m", "--text-only"])
    assert result.exit_code == 0, (result.output, result.exception)


def test_unrequested_stays_off_in_planning_and_search(monkeypatch, hw_a100, spec):
    def old_plan(*args, **kwargs):
        assert "text_only" not in kwargs
        return pipeline.PlanResult(hw_a100, spec, ["vllm"])

    def capture(*args, **kwargs):
        assert not kwargs["options"].text_only
        raise typer.Exit(0)

    monkeypatch.setattr(hardware, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "select", lambda *a, **k: (["vllm"], {}))
    monkeypatch.setattr(pipeline, "prepare_and_plan", old_plan)
    monkeypatch.setattr(cli, "_calibrating", capture)
    result = CliRunner().invoke(cli.app, ["bench", spec.hf_id])
    assert result.exit_code == 0, (result.output, result.exception)


@pytest.mark.parametrize("command", ["bench", "recalibrate", "compare", "serve"])
def test_text_only_recipe_refused_before_probe(command, monkeypatch):
    monkeypatch.setattr(hardware, "probe", lambda: pytest.fail("too late to reject a recipe"))
    args = [command, "org/model", "--seed", "recipe", "--text-only"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2 and "recipe" in result.output and "language-model-only" in result.output


def test_text_only_recipe_api_stops_before_profile_lookup(hw_a100, spec, monkeypatch):
    monkeypatch.setattr(pipeline, "backend_registry", lambda: pytest.fail("checked engine before seed"))
    with pytest.raises(pipeline.OptionRefused, match="recipe"):
        pipeline.resolve_profile(spec, hw=hw_a100, options=pipeline.SearchOptions(seed="recipe", text_only=True))


def test_bench_does_not_promote_a_parallel_language_seed_before_planning(monkeypatch, hw_a100, spec):
    seen = []

    def plan(*args, **kwargs):
        seen.append(kwargs.get("text_only", False))
        raise typer.Exit(0)

    monkeypatch.setattr(hardware, "probe", lambda: hw_a100)
    monkeypatch.setattr(pipeline, "select", lambda *a, **kw: (["vllm"], {}))
    monkeypatch.setattr(pipeline, "prepare_and_plan", plan)
    seed = f"vllm serve {spec.hf_id} --tensor-parallel-size 2 --language-model-only"
    result = CliRunner().invoke(cli.app, ["bench", spec.hf_id, "--seed", seed])
    assert result.exit_code == 0 and seen == [False], result.output
