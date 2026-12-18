"""A trial run with a staged MoE table (`moecfg`) counts only when vLLM's log says it loaded that table from the
staged folder: otherwise it measured vLLM's default kernel config under the table's name, and is a failed trial."""

from __future__ import annotations

import pytest

import rigtune.calibrate.search as search_mod
from rigtune import moe_tables as mt
from rigtune.calibrate.search import KERNEL_REFUSED, SubprocessTrialRunner
from rigtune.calibrate.workload import Workload
from rigtune.models import Config, TrialMetrics
from tests.test_failure_kind import _Live, _LiveBackend

SERVER = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"
CONFIGS = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/configs"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
GOOD = TrialMetrics(requests=8, failed=0, output_tokens=800, tok_s=100.0, ttft_ms=50.0, tpot_ms=10.0)


def _runner(log: str) -> SubprocessTrialRunner:
    class _Logged(_Live):
        started_at, ready_at = 10.0, 70.0

        def tail_log(self, n: int = 50) -> str:
            return log

    class _Backend(_LiveBackend):
        def launch(self, cfg, model, port, log_path=None):
            return _Logged()

    return SubprocessTrialRunner(backends={"vllm": _Backend("")}, models={"vllm": None}, hw=None, workload=Workload())


def _hit(dig: str) -> str:
    return (f"(EngineCore pid=82) INFO 12-17 02:31:32 [fused_moe.py:1157] Using configuration from "
            f"{(mt.store_dir() / 'staged' / dig / SERVER).as_posix()} for MoE layer.\n")


MISS = ("(EngineCore pid=82) WARNING 12-17 02:31:32 [fused_moe.py:1165] Using default MoE config. Performance might "
        f"be sub-optimal! Config file not found at {CONFIGS}/{SERVER}\n")


@pytest.fixture
def dig(tmp_home, monkeypatch):
    monkeypatch.setattr(search_mod, "run_trial", lambda *a, **k: GOOD)
    return mt.save({SERVER: {"1": ROW}}, {SERVER: "tuned"})


def test_a_loaded_table_keeps_its_measurement(dig):
    res = _runner(_hit(dig)).run(Config(backend="vllm", quant="bf16", kernels=f"moecfg={dig}"), "kernels")
    assert res.ok and res.metrics.tok_s == 100.0


@pytest.mark.parametrize("log", ["", MISS, "Using configuration from /elsewhere/" + SERVER + " for MoE layer.\n"])
def test_a_table_the_log_does_not_show_loaded_is_not_credited(dig, log):
    res = _runner(log).run(Config(backend="vllm", quant="bf16", kernels=f"moecfg={dig}"), "kernels")
    assert not res.ok and res.error.startswith(KERNEL_REFUSED) and dig in res.error
    assert res.failure_kind == "kernel_refused"


def test_a_trial_without_a_staged_table_is_not_judged_by_it(dig):
    res = _runner(MISS).run(Config(backend="vllm", quant="bf16"), "batch")
    assert res.ok and res.startup.moe_default == [f"{CONFIGS}/{SERVER}"]
