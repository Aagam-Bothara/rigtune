"""`--kernel auto` adds one candidate after vLLM fell back to its default MoE kernel config on the leader: the
sibling card's shipped table under the missing name, staged. Nothing changes for a leader without such a fallback."""

from __future__ import annotations

import json

import pytest

from rigtune import moe_tables as mt
from rigtune.backends import facts as engine_facts
from rigtune.backends import vllm as vllm_mod
from rigtune.calibrate.workload import get_workload
from rigtune.models import Config, StartupCost, TrialMetrics, TrialResult
from rigtune.pipeline import MAX_AUTO_KERNELS, PlanResult, kernel_variants_fn

SERVER = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"
WORKSTATION = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
FACTS = engine_facts.EngineFacts(
    engine="vllm", version="0.33.0",
    flags={"--attention-backend": {}, "--compilation-config": {}, "--optimization-level": {}},
    kernel={"attention_backends": ["FLASH_ATTN", "FLASHINFER", "TRITON_ATTN"],
            "cudagraph_modes": ["NONE", "PIECEWISE", "FULL", "FULL_AND_PIECEWISE"],
            "compilation_modes": ["NONE", "VLLM_COMPILE"],
            "compilation_fields": ["cudagraph_mode", "max_cudagraph_capture_size", "use_inductor_graph_partition"],
            "opt_levels": ["O0", "O1", "O2", "O3"], "pass_fields": []})
BASE = Config(backend="vllm", quant="bf16", ctx=4096, batch=128, gpu_memory_utilization=0.90)


@pytest.fixture
def setup(tmp_home, tmp_path, monkeypatch, hw_a100, spec, prepared_vllm):
    monkeypatch.setattr(vllm_mod, "_engine_facts", lambda: FACTS)
    monkeypatch.delenv(mt.ENV, raising=False)
    configs = tmp_path / "vllm" / "model_executor" / "layers" / "fused_moe" / "configs"
    configs.mkdir(parents=True)
    (configs / WORKSTATION).write_text(json.dumps({"1": ROW, "triton_version": "3.4.0"}))
    plan = PlanResult(hw=hw_a100, spec=spec, candidates=["vllm"], prepared={"vllm": prepared_vllm})

    def fn(setting="auto"):
        return kernel_variants_fn(hw_a100, {"vllm": vllm_mod.VllmBackend()}, plan, setting,
                                  workload=get_workload("high-concurrency"))
    return fn, configs


def _leader(missing=None, cfg=BASE):
    return TrialResult(config=cfg, stage="batch", metrics=TrialMetrics(tok_s=500.0),
                       startup=StartupCost(seconds=60.0, moe_default=missing))


def test_a_fallback_adds_the_sibling_table_first_and_beyond_the_cap(setup):
    fn, configs = setup
    admitted, note = fn()(_leader([str(configs / SERVER)]))
    first = admitted[0]
    dig = first.kernels.split("=", 1)[1]
    assert first.kernels == f"moecfg={dig}" and first.model_copy(update={"kernels": None}) == BASE
    rec = mt.load(dig)
    assert rec["files"] == {SERVER: {"1": ROW}} and rec["sources"] == {SERVER: f"shipped:{WORKSTATION}"}
    assert len(admitted) == 1 + len(fn()(_leader())[0]) and len(admitted) <= MAX_AUTO_KERNELS + 1
    assert SERVER in note and WORKSTATION in note and dig in note


def test_no_fallback_no_change(setup):
    fn, _ = setup
    admitted, note = fn()(_leader())
    assert not any("moecfg" in (c.kernels or "") for c in admitted) and "MoE" not in (note or "")


def test_the_users_own_folder_wins_and_says_so(setup, monkeypatch):
    fn, configs = setup
    monkeypatch.setenv(mt.ENV, "/opt/my-tables")
    admitted, note = fn()(_leader([str(configs / SERVER)]))
    assert not any("moecfg" in (c.kernels or "") for c in admitted) and mt.ENV in note
    assert not list(mt.store_dir().glob("*.json"))  # nothing stored for a table that is never tried


def test_no_sibling_table_says_why(setup):
    fn, configs = setup
    h100 = "E=128,N=704,device_name=NVIDIA_H100,dtype=fp8_w8a8.json"
    admitted, note = fn()(_leader([str(configs / h100)]))
    assert not any("moecfg" in (c.kernels or "") for c in admitted) and "no sibling card" in note


def test_a_named_kernel_setting_gets_no_table(setup):
    fn, configs = setup
    admitted, _ = fn("cg=FULL")(_leader([str(configs / SERVER)]))
    assert [c.kernels for c in admitted] == ["cg=FULL"]


def test_a_leader_that_already_stages_a_table_gets_no_second(setup):
    fn, configs = setup
    dig = mt.save({SERVER: {"1": ROW}}, {})
    admitted, _ = fn()(_leader([str(configs / SERVER)], BASE.model_copy(update={"kernels": f"moecfg={dig}"})))
    assert sum("moecfg" in (c.kernels or "") for c in admitted) == 0
