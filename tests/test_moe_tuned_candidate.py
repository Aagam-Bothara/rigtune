"""--tune-kernels: after vLLM fell back to its default MoE kernel config, a table tuned for the exact shape on this
card is one more candidate, beside the leader (vLLM's fallback) and the sibling card's shipped table. The GPU worker
is a stand-in here; the shape, top-k, activation and quantization come from the model's own config."""

from __future__ import annotations

import json

import pytest

from rigtune import moe_tables as mt
from rigtune import moe_tune as tu
from rigtune.backends import facts as engine_facts
from rigtune.backends import vllm as vllm_mod
from rigtune.calibrate.workload import get_workload
from rigtune.models import Config, StartupCost, TrialMetrics, TrialResult
from rigtune.pipeline import PlanResult, kernel_variants_fn, moe_shape

SERVER = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"
WORKSTATION = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
FACTS = engine_facts.EngineFacts(engine="vllm", version="0.33.0", flags={"--compilation-config": {}}, kernel={
    "attention_backends": [], "cudagraph_modes": [], "compilation_modes": [], "compilation_fields": [],
    "opt_levels": [], "pass_fields": []})
BASE = Config(backend="vllm", quant="ckpt-fp8", ctx=4096, batch=64, gpu_memory_utilization=0.90)
GEMMA_TEXT = {"hidden_size": 2816, "num_experts": 128, "top_k_experts": 8, "hidden_activation": "gelu_pytorch_tanh",
              "moe_intermediate_size": 704}
QUANT = {"quant_method": "compressed-tensors", "config_groups": {"group_0": {
    "weights": {"strategy": "channel", "num_bits": 8, "type": "float"},
    "input_activations": {"strategy": "token", "dynamic": True, "num_bits": 8, "type": "float"}}}}


class FakeWorker:
    made = []

    def __init__(self, python, spec, deadline, script=None):
        FakeWorker.made.append(spec)
        self.software = {"torch": "2.14", "triton": "3.5", "cuda": "13.0", "device": "RTX PRO 6000"}

    def defaults(self, grid):
        return {m: ROW for m in grid}

    def measure(self, m, control, candidates):
        times = [1.0] * len(candidates)
        if m == 64:
            times[0] = 0.5
        return 1.0, times

    def close(self):
        pass


@pytest.fixture
def setup(tmp_home, tmp_path, monkeypatch, hw_a100, spec, prepared_vllm):
    monkeypatch.setattr(vllm_mod, "_engine_facts", lambda: FACTS)
    monkeypatch.setattr(vllm_mod, "_vllm_python", lambda: "python")
    monkeypatch.setattr(tu, "WorkerClient", FakeWorker)
    monkeypatch.delenv(mt.ENV, raising=False)
    FakeWorker.made = []
    configs = tmp_path / "vllm" / "fused_moe" / "configs"
    configs.mkdir(parents=True)
    (configs / WORKSTATION).write_text(json.dumps({"1": ROW, "4096": ROW}))
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps({"text_config": GEMMA_TEXT, "quantization_config": QUANT}))
    pm = prepared_vllm.model_copy(update={"hf_path": str(snap)})
    plan = PlanResult(hw=hw_a100, spec=spec, candidates=["vllm"], prepared={"vllm": pm})

    def fn(minutes=10, room=None):
        return kernel_variants_fn(hw_a100, {"vllm": vllm_mod.VllmBackend()}, plan, "auto",
                                  workload=get_workload("high-concurrency"), tune_minutes=minutes, room=room)
    leader = TrialResult(config=BASE, stage="batch", metrics=TrialMetrics(tok_s=500.0),
                         startup=StartupCost(seconds=60.0, moe_default=[str(configs / SERVER)]))
    return fn, leader, snap


def _tables(admitted):
    return [c.kernels for c in admitted if "moecfg" in (c.kernels or "")]


def test_the_shape_comes_from_the_models_config(setup):
    _, _, snap = setup
    shape = moe_shape(str(snap), SERVER)
    assert (shape["E"], shape["N"], shape["K"], shape["topk"]) == (128, 704, 2816, 8)
    assert shape["activation"] == "gelu_tanh" and shape["per_channel"] and shape["per_token"]
    assert shape["dtype"] == "fp8_w8a8" and shape["block_shape"] is None


def test_a_config_without_a_top_k_is_not_tuned(setup, tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "config.json").write_text(json.dumps({"hidden_size": 2816, "hidden_act": "silu"}))
    with pytest.raises(ValueError, match="top-k"):
        moe_shape(str(bare), SERVER)


def test_tuning_adds_a_third_table_beside_the_sibling(setup):
    fn, leader, _ = setup
    admitted, note = fn()(leader)
    sibling, tuned = _tables(admitted)
    assert sibling != tuned and "tuned" in note
    rec = mt.load(tuned.split("=")[1])
    assert set(rec["files"][SERVER]) == {str(m) for m in tu.GRID} and rec["sources"] == {SERVER: "tuned"}
    assert rec["files"][SERVER]["64"] != ROW  # the one row the stand-in found faster
    assert FakeWorker.made[0]["topk"] == 8 and FakeWorker.made[0]["K"] == 2816


def test_a_second_calibration_reuses_the_validated_table(setup):
    fn, leader, _ = setup
    first = _tables(fn()(leader)[0])
    made = len(FakeWorker.made)
    again, note = fn()(leader)
    assert _tables(again) == first and "reused" in note and len(FakeWorker.made) == made + 1  # asked only its versions


def test_without_the_option_nothing_is_tuned(setup):
    fn, leader, _ = setup
    admitted, _ = fn(minutes=None)(leader)
    assert len(_tables(admitted)) == 1 and FakeWorker.made == []


def test_too_little_budget_left_skips_tuning_and_says_so(setup):
    fn, leader, _ = setup
    admitted, note = fn(room=lambda trials=1: 30.0)(leader)
    assert len(_tables(admitted)) == 1 and FakeWorker.made == [] and "budget" in note


def test_a_worker_that_refuses_costs_a_note_not_the_calibration(setup, monkeypatch):
    fn, leader, _ = setup

    class Refusing(FakeWorker):
        def __init__(self, *a, **k):
            raise tu.WorkerError("no CUDA GPU is visible to this Python")
    monkeypatch.setattr(tu, "WorkerClient", Refusing)
    admitted, note = fn()(leader)
    assert len(_tables(admitted)) == 1 and "no CUDA GPU" in note


def test_the_option_needs_kernel_auto_and_keys_its_own_profiles():
    import typer

    from rigtune.cli import _opts

    with pytest.raises(typer.BadParameter, match="--kernel auto"):
        _opts("auto", "on", "on", "on", kernel=None, tune_kernels=5)
    with pytest.raises(typer.BadParameter, match="--kernel auto"):
        _opts("auto", "on", "on", "on", kernel="cg=FULL", tune_kernels=5)
    tuned = _opts("auto", "on", "on", "on", kernel="auto", tune_kernels=5)
    plain = _opts("auto", "on", "on", "on", kernel="auto")
    assert tuned.tune_kernels == 5 and plain.tune_kernels is None and tuned.key() != plain.key()
    assert "tune_kernels" not in _opts("auto", "on", "on", "on").key()
    # The minutes are part of the pick, as --budget's seconds are: a 1-minute table is never served for 10.
    longer = _opts("auto", "on", "on", "on", kernel="auto", tune_kernels=10)
    assert tuned.key()["tune_kernels"] == "5m" and longer.key()["tune_kernels"] == "10m"


def test_the_cli_bounds_the_minutes():
    from typer.testing import CliRunner

    from rigtune.cli import app

    for command in ("bench", "recalibrate", "compare", "serve"):
        out = CliRunner().invoke(app, [command, "org/model", "--kernel", "auto", "--tune-kernels", "11"],
                                 env={"COLUMNS": "200"})
        assert out.exit_code == 2 and "tune-kernels" in out.output, command


def test_a_worker_stopped_at_the_deadline_keeps_what_it_tuned(setup, monkeypatch):
    fn, leader, _ = setup

    class Stops(FakeWorker):
        calls = 0

        def measure(self, m, control, candidates):
            Stops.calls += 1
            if Stops.calls == 3:
                raise tu.WorkerDeadline("the tuning deadline passed")
            times = [1.0] * len(candidates)
            times[0] = 0.5
            return 1.0, times
    monkeypatch.setattr(tu, "WorkerClient", Stops)
    admitted, note = fn()(leader)
    tuned = _tables(admitted)[-1]
    rows = mt.load(tuned.split("=")[1])["files"][SERVER]
    assert rows["1"] != ROW and rows["2"] != ROW and rows["4"] == ROW and "stopped at the deadline" in note


def test_the_budget_keeps_a_trial_for_each_moe_candidate(setup):
    fn, leader, _ = setup
    asked = []
    fn(room=lambda trials=1: asked.append(trials) or 10_000.0)(leader)
    assert asked == [2]  # the sibling's table and the tuned one are each measured after the tuning


def test_time_left_reserves_the_trials_it_is_asked_for():
    from rigtune.calibrate.search import StagedSearch
    from tests.test_accuracy_gate import GradingRunner

    s = StagedSearch(objective="throughput", runner=GradingRunner(), budget_s=1000.0, confirm_top=0,
                     clock=lambda: 0.0)
    s._trial_seconds = [100.0]
    assert s.time_left() == 900.0 and s.time_left(2) == 800.0 and s.time_left(0) == 1000.0


@pytest.mark.parametrize("act, want", [("silu", "silu"), ("gelu", "gelu"), ("gelu_new", "gelu_tanh"),
                                       ("gelu_pytorch_tanh", "gelu_tanh"), ("gelu_tanh", "gelu_tanh")])
def test_the_activation_is_vllms_name_for_it(tmp_path, act, want):
    (tmp_path / "config.json").write_text(json.dumps(dict(GEMMA_TEXT, hidden_activation=act)))
    assert moe_shape(str(tmp_path), SERVER)["activation"] == want


def _quant(*groups):
    return {"quant_method": "compressed-tensors", "config_groups": {f"group_{i}": g for i, g in enumerate(groups)}}


TENSOR = {"weights": {"strategy": "tensor"}, "input_activations": {"strategy": "tensor", "dynamic": False}}
CHANNEL = {"weights": {"strategy": "channel"}, "input_activations": {"strategy": "token", "dynamic": True}}


def test_the_scales_are_the_experts_quant_groups(tmp_path):
    groups = _quant(dict(TENSOR, targets=["re:.*self_attn.*"]), dict(CHANNEL, targets=["re:.*experts.*"]))
    (tmp_path / "config.json").write_text(json.dumps({**GEMMA_TEXT, "quantization_config": groups}))
    shape = moe_shape(str(tmp_path), SERVER)
    assert shape["per_channel"] and shape["per_token"]


def test_groups_that_do_not_say_which_the_experts_use_are_refused(tmp_path):
    groups = _quant(dict(TENSOR, targets=["Linear"]), dict(CHANNEL, targets=["Linear"]))
    (tmp_path / "config.json").write_text(json.dumps({**GEMMA_TEXT, "quantization_config": groups}))
    with pytest.raises(ValueError, match="experts"):
        moe_shape(str(tmp_path), SERVER)


@pytest.mark.parametrize("crash_on", [1, 2])
def test_a_worker_that_crashes_discards_the_run_and_says_so(setup, monkeypatch, crash_on):
    fn, leader, _ = setup

    class Crashes(FakeWorker):
        calls = 0

        def measure(self, m, control, candidates):
            Crashes.calls += 1
            if Crashes.calls == crash_on:
                raise tu.WorkerError("the worker exited")
            times = [1.0] * len(candidates)
            times[0] = 0.5
            return 1.0, times
    monkeypatch.setattr(tu, "WorkerClient", Crashes)
    admitted, note = fn()(leader)
    assert len(_tables(admitted)) == 1  # the sibling's table only
    assert "worker exited" in note and "deadline" not in note and "no candidate beat" not in note
    assert not (mt.store_dir() / "tuned-index.json").exists()  # nothing remembered for a later calibration


def test_the_routed_experts_group_is_preferred_over_the_shared_experts(tmp_path):
    groups = _quant(dict(CHANNEL, targets=["re:.*shared_expert.*"]), dict(TENSOR, targets=["re:.*mlp.experts.*"]))
    (tmp_path / "config.json").write_text(json.dumps({**GEMMA_TEXT, "quantization_config": groups}))
    shape = moe_shape(str(tmp_path), SERVER)
    assert not shape["per_channel"] and not shape["per_token"]  # the routed experts' tensor scales


def test_two_routed_experts_groups_are_refused(tmp_path):
    groups = _quant(dict(CHANNEL, targets=["re:.*experts.0.*"]), dict(TENSOR, targets=["re:.*experts.1.*"]))
    (tmp_path / "config.json").write_text(json.dumps({**GEMMA_TEXT, "quantization_config": groups}))
    with pytest.raises(ValueError, match="experts"):
        moe_shape(str(tmp_path), SERVER)


@pytest.mark.parametrize("where", ["start", "defaults"])
def test_a_deadline_before_any_row_is_reported_as_the_deadline(setup, monkeypatch, where, tmp_path):
    fn, leader, _ = setup

    class Late(FakeWorker):
        def __init__(self, *a, **k):
            if where == "start":
                raise tu.WorkerDeadline("the tuning deadline passed")
            super().__init__(*a, **k)

        def defaults(self, grid):
            raise tu.WorkerDeadline("the tuning deadline passed")
    monkeypatch.setattr(tu, "WorkerClient", Late)
    if where == "defaults":  # no sibling table: the controls come from the worker's defaults
        import glob
        import os
        for path in glob.glob(str(tmp_path / "vllm" / "fused_moe" / "configs" / "*")):
            os.remove(path)
    admitted, note = fn()(leader)
    assert "deadline" in note and "failed" not in note


@pytest.mark.parametrize("groups, said", [
    (_quant(dict(CHANNEL, targets=["re:.*(shared_)?experts.*"]), dict(TENSOR, targets=["re:.*self_attn.*"])),
     "group_0 targets re:.*(shared_)?experts.*, which names shared experts too"),
    (_quant(dict(CHANNEL, targets=["re:.*experts.0.*"]), dict(TENSOR, targets=["re:.*experts.1.*"])),
     "group_0 and group_1 both target routed experts"),
    (_quant(dict(CHANNEL, targets=["Linear"]), dict(TENSOR, targets=["Embedding"])),
     "none of its 2 quantization groups names the experts"),
])
def test_why_the_experts_group_is_not_known_is_said(tmp_path, groups, said):
    (tmp_path / "config.json").write_text(json.dumps({**GEMMA_TEXT, "quantization_config": groups}))
    with pytest.raises(ValueError) as exc:
        moe_shape(str(tmp_path), SERVER)
    assert said in str(exc.value)
