"""vLLM's MoE kernel-table lookups are read from its start-up log: which tables it fell back from, and which it loaded.

The miss line is copied from a real log (Gemma 4 26B FP8 on an RTX PRO 6000 Blackwell Server Edition, vLLM 0.33.0,
17 Dec 2026; the same line on all 22 starts of that session). The hit line is the format string of vllm 0.33.0
model_executor/layers/fused_moe/fused_moe.py:1157 filled in.
"""

from __future__ import annotations

from rigtune.memlog import parse_startup
from rigtune.models import StartupCost

CONFIGS = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/configs"
NAME = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"
MISS = ("(EngineCore pid=82) WARNING 12-17 02:31:32 [fused_moe.py:1165] Using default MoE config. Performance might "
        f"be sub-optimal! Config file not found at {CONFIGS}/{NAME}")
STAGED = "/root/.rigtune/moe-tables/staged/0123456789abcdef"
MISS_WITH_FOLDER = ("(EngineCore pid=82) WARNING 12-17 02:31:32 [fused_moe.py:1165] Using default MoE config. "
                    f"Performance might be sub-optimal! Config file not found at {STAGED}/{NAME}, {CONFIGS}/{NAME}")
HIT = (f"(EngineCore pid=82) INFO 12-17 02:31:32 [fused_moe.py:1157] Using configuration from {STAGED}/{NAME} for "
       "MoE layer.")


def _log(*lines: str) -> str:
    return "\n".join(("INFO 12-17 02:28:00 [api_server.py:1] vLLM API server version 0.33.0",) + lines) + "\n"


def test_a_fallback_names_every_path_vllm_looked_in():
    got = parse_startup("vllm", _log(MISS))
    assert got["moe_default"] == [f"{CONFIGS}/{NAME}"]
    assert "moe_loaded" not in got and "moe_lookup" in got["parsed"]


def test_a_fallback_with_a_tuned_folder_lists_both_paths():
    got = parse_startup("vllm", _log(MISS_WITH_FOLDER))
    assert got["moe_default"] == [f"{STAGED}/{NAME}", f"{CONFIGS}/{NAME}"]


def test_a_loaded_table_is_its_path():
    got = parse_startup("vllm", _log(HIT))
    assert got["moe_loaded"] == [f"{STAGED}/{NAME}"] and "moe_default" not in got
    assert "moe_lookup" in got["parsed"]


def test_repeated_lines_count_once_in_order():
    got = parse_startup("vllm", _log(MISS, MISS, HIT, HIT))
    assert got["moe_default"] == [f"{CONFIGS}/{NAME}"] and got["moe_loaded"] == [f"{STAGED}/{NAME}"]


def test_no_lookup_line_says_nothing():
    got = parse_startup("vllm", _log("INFO 12-17 02:30:23 [fp8.py:880] Using MoEPrepareAndFinalizeNoDPEPModular"))
    assert "moe_default" not in got and "moe_loaded" not in got and "moe_lookup" not in got["parsed"]


def test_sglang_logs_are_not_read_for_vllm_lines():
    assert "moe_default" not in parse_startup("sglang", _log(MISS))


def test_the_record_keeps_them_and_old_records_still_load():
    rec = StartupCost(seconds=1.0, **parse_startup("vllm", _log(MISS, HIT)))
    assert rec.moe_default == [f"{CONFIGS}/{NAME}"] and rec.moe_loaded == [f"{STAGED}/{NAME}"]
    old = StartupCost.model_validate({"seconds": 1.0, "parsed": []})
    assert old.moe_default is None and old.moe_loaded is None
    dumped = StartupCost(seconds=1.0).model_dump(exclude_none=True)
    assert "moe_default" not in dumped and "moe_loaded" not in dumped



def test_the_ledger_writes_them_only_when_found(tmp_path, hw_a100, spec):
    from rigtune import ledger as lg
    from rigtune.calibrate.workload import get_workload
    from rigtune.ledger import Ledger
    from rigtune.models import Config, TrialMetrics, TrialResult

    ledger = Ledger.for_calibration(hw_a100, spec, get_workload("default"), "throughput", {}, base=tmp_path)
    cfg = Config(backend="vllm", quant="bf16", gpu_memory_utilization=0.9)
    good = TrialMetrics(requests=8, failed=0, output_tokens=800, tok_s=100.0, ttft_ms=50.0, tpot_ms=10.0)
    for startup in (StartupCost(seconds=1.0), StartupCost(seconds=1.0, **parse_startup("vllm", _log(MISS)))):
        ledger.trial(TrialResult(config=cfg, stage="batch", metrics=good, startup=startup))
    first, second = [r["startup"] for r in lg.read(ledger.path) if r["type"] == "trial"]
    assert "moe_default" not in first and "moe_loaded" not in first
    assert second["moe_default"] == [f"{CONFIGS}/{NAME}"] and "moe_loaded" not in second


def test_paths_with_spaces_are_read_whole():
    configs = "/opt/my venv/lib/python3.12/site-packages/vllm/model_executor/layers/fused_moe/configs"
    staged = "C:/Users/Some One/.rigtune/moe-tables/staged/0123456789abcdef"
    miss = ("(EngineCore pid=82) WARNING 12-17 02:31:32 [fused_moe.py:1165] Using default MoE config. Performance "
            f"might be sub-optimal! Config file not found at {staged}/{NAME}, {configs}/{NAME}")
    hit = (f"(EngineCore pid=82) INFO 12-17 02:31:32 [fused_moe.py:1157] Using configuration from {staged}/{NAME} for "
           "MoE layer.")
    got = parse_startup("vllm", _log(miss, hit))
    assert got["moe_default"] == [f"{staged}/{NAME}", f"{configs}/{NAME}"]
    assert got["moe_loaded"] == [f"{staged}/{NAME}"]


def test_a_log_with_crlf_line_ends_is_read_too():
    got = parse_startup("vllm", _log(MISS, HIT).replace("\n", "\r\n"))
    assert got["moe_default"] == [f"{CONFIGS}/{NAME}"] and got["moe_loaded"] == [f"{STAGED}/{NAME}"]
