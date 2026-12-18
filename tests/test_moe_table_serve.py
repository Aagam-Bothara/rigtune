"""rigtune serve says so, loudly, when the pick stages an MoE table (kernels `moecfg`) that vLLM did not load: the
server still runs, on vLLM's default kernel config, so it is not the configuration that was measured."""

from __future__ import annotations

import logging

from rigtune import moe_tables as mt
from rigtune.models import Config
from rigtune.serve.supervisor import Supervisor
from tests.test_serve_startup import FakeBackend, FakeProcess
from tests.test_startup_log import _log

SERVER = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}


def _serve(log: str, kernels):
    sup = Supervisor(FakeBackend("vllm", FakeProcess(log)),
                     Config(backend="vllm", quant="bf16", ctx=8192, batch=64, kernels=kernels), model=None, port=8000)
    assert sup._launch()
    return sup


def test_a_loaded_table_raises_no_warning(tmp_home, caplog):
    dig = mt.save({SERVER: {"1": ROW}}, {})
    hit = f"Using configuration from {(mt.store_dir() / 'staged' / dig / SERVER).as_posix()} for MoE layer."
    with caplog.at_level(logging.WARNING, logger="rigtune.serve.supervisor"):
        _serve(_log(hit), f"moecfg={dig}")
    assert "MoE" not in caplog.text


def test_a_table_not_loaded_is_a_warning_and_the_server_still_runs(tmp_home, caplog):
    dig = mt.save({SERVER: {"1": ROW}}, {})
    with caplog.at_level(logging.WARNING, logger="rigtune.serve.supervisor"):
        sup = _serve(_log("nothing about MoE"), f"moecfg={dig}")
    assert sup._ready and dig in caplog.text and "not the configuration that was measured" in caplog.text


def test_a_pick_without_a_table_is_not_checked(caplog):
    with caplog.at_level(logging.WARNING, logger="rigtune.serve.supervisor"):
        _serve(_log("nothing about MoE"), None)
    assert "MoE" not in caplog.text
