"""What a seeded calibration did with the command (rigtune.explain), from the saved profile alone."""

from __future__ import annotations

import io

import pytest
from rich.console import Console
from typer.testing import CliRunner

from rigtune import cli
from rigtune.explain import changes, explain, seed_trial
from rigtune.models import Config, TrialMetrics, TrialResult
from rigtune.pipeline import SearchOptions, calibrate, prepare_and_plan, select
from tests.test_objectives_and_search import FakeRunner


def _calibrated(hw, spec, flags: str, **options):
    candidates, reg = select(hw, spec, force="vllm")
    planned = prepare_and_plan(hw, spec, candidates, reg)
    return calibrate(hw, spec, "throughput", planned, reg, runner=FakeRunner(),
                     options=SearchOptions(seed=f"vllm serve {spec.hf_id} {flags}", **options))


@pytest.fixture
def seeded(hw_a100, spec, no_network):
    # FakeRunner is faster with the batch and with fp8: the pick leaves the command's batch 16 and bf16 behind.
    return _calibrated(hw_a100, spec, "--max-num-seqs 16 --max-model-len 4096 --tool-call-parser hermes "
                                      "--compilation-config.mode 3")


def test_the_explanation_says_the_pick_what_changed_what_was_kept_and_what_was_never_tuned(seeded):
    lines = explain(seeded)
    assert seeded.config.quant == "fp8" and seeded.config.batch != 16
    # The search's own comparison first: nothing here re-derives a number the search already stated.
    assert lines[0] == next(n for n in seeded.notes if n.startswith("seed vllm/")) and "tok/s (+" in lines[0]
    at = lines.index("changed from your command:")
    changed = [n for n in lines[at + 1:] if n.startswith("  ")]
    assert changed[0].startswith("  weights: bf16 -> fp8")
    assert "can change answers" in changed[0] and "--quant bf16" in changed[0]
    assert any(n.startswith(f"  requests at once (--max-num-seqs): 16 -> {seeded.config.batch}") for n in changed)
    assert "can change answers" not in "".join(changed[1:])
    assert ("kept as your command has it: context (--max-model-len) 4096, GPU memory fraction "
            "(--gpu-memory-utilization) 0.90") in lines
    assert "passed to vllm unchanged, not tuned: --tool-call-parser" in lines
    assert any(n.startswith("--compilation-config is not kept") for n in lines)
    assert not any("hermes" in n and "not tuned" in n for n in lines)


def _trial(stage, tok_s, **cfg) -> TrialResult:
    base = {"backend": "vllm", "quant": "bf16", "ctx": 4096, "batch": 16, "gpu_memory_utilization": 0.9}
    m = TrialMetrics(tok_s=tok_s, ttft_ms=100, tpot_ms=10, requests=16, failed=0, output_tokens=2048)
    return TrialResult(config=Config(**{**base, **cfg}), stage=stage, metrics=m)


def test_a_change_s_gain_is_shown_only_when_a_trial_measured_the_pick_without_it(seeded):
    pick = {"quant": "fp8", "batch": 256, "spec_decode": "ngram:4"}
    table = [_trial("seed", 300), _trial("confirm", 660, **pick), _trial("confirm", 300),
             _trial("combine", 600, **{**pick, "quant": "bf16"}),  # the pick with the command's weights
             _trial("combine", 500, **{**pick, "batch": 16}), _trial("combine", 640, **{**pick, "batch": 16})]
    p = seeded.model_copy(update={"calibration_table": table, "config": table[1].config})
    lines = explain(p)
    assert any(n.startswith("  weights: bf16 -> fp8  (without this change: 600 tok/s, +10% with it)") for n in lines)
    assert "  requests at once (--max-num-seqs): 16 -> 256  (without this change: 640 tok/s, +3% with it)" in lines
    # No trial ran the pick without the drafter: the change is named, with no number made up for it.
    assert "  speculative decoding (--speculative-config): the engine's own -> ngram:4" in lines


def test_a_command_that_was_the_fastest_measured_is_said_to_be_unchanged(hw_a100, spec, no_network):
    p = _calibrated(hw_a100, spec, "--max-num-seqs 512 --max-model-len 4096 --quantization fp8",
                    speculative=False, kv_quant=False)
    lines = explain(p)
    assert p.config.key() == seed_trial(p).config.key()
    assert "kept as the pick" in lines[0] and "changed from your command: nothing" in lines
    assert not any(n.startswith("kept as your command has it") for n in lines)


def test_a_profile_without_a_command_has_no_explanation(hw_a100, spec, no_network):
    candidates, reg = select(hw_a100, spec, force="vllm")
    p = calibrate(hw_a100, spec, "throughput", prepare_and_plan(hw_a100, spec, candidates, reg), reg,
                  runner=FakeRunner())
    assert seed_trial(p) is None and explain(p) == []


def test_a_pass_through_flag_is_a_setting_of_its_own_in_the_changes():
    a = Config(backend="vllm", quant="bf16", extra={"enforce_eager": True, "seed": 1})
    b = Config(backend="vllm", quant="bf16", extra={"seed": 2, "block_size": 32})
    assert changes(a, b) == [("extra.block_size", "--block-size", None, 32),
                             ("extra.enforce_eager", "--enforce-eager", True, None),
                             ("extra.seed", "--seed", 1, 2)]


def test_explain_reprints_it_for_a_saved_profile_and_a_printed_profile_says_each_thing_once(seeded, tmp_path,
                                                                                         monkeypatch):
    path = tmp_path / "profile.json"
    path.write_text(seeded.model_dump_json(), encoding="utf-8")
    out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=100_000))
    assert CliRunner().invoke(cli.app, ["explain", str(path)]).exit_code == 0
    said = out.getvalue()
    assert "your command:" in said and "weights: bf16 -> fp8" in said and seeded.config.key() in said
    assert all(line in said for line in explain(seeded))
    # Printed with the profile (after a calibration, or a cache hit), no seed note is said twice.
    out.seek(0)
    out.truncate()
    cli._print_profile(seeded)
    said = out.getvalue()
    assert said.count("passed to vllm unchanged, not tuned") == 1 and said.count("tok/s (+") == 1
    assert "note: calibration took" in said and "note: seed" not in said


def test_explain_of_a_profile_without_a_command_says_so(hw_a100, spec, no_network, tmp_path):
    candidates, reg = select(hw_a100, spec, force="vllm")
    p = calibrate(hw_a100, spec, "throughput", prepare_and_plan(hw_a100, spec, candidates, reg), reg,
                  runner=FakeRunner())
    path = tmp_path / "profile.json"
    path.write_text(p.model_dump_json(), encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["explain", str(path)])
    assert result.exit_code == 2
