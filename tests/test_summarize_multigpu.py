"""benchmarks/summarize_multigpu.py: a run's summary as per-level tables, each contender against the best stock."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location("summarize_multigpu", ROOT / "benchmarks" / "summarize_multigpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(tok_s, reuse=None):
    return {"tok_s": tok_s, "ttft_ms": 300.0, "ttft_p95_ms": 900.0, "mean_in_flight": 31.5, "prefix_reuse": reuse,
            "prefix_reuse_later": None if reuse is None else reuse + 0.1, "reuse_source": ["usage"],
            "joules_per_token": 0.3, "failed": 0, "requests": 300}


SUMMARY = {"model": "Qwen/Qwen3-8B", "gpus": 4, "workload": "long-concurrent", "levels": "8,32", "repeats": 3,
           "codes": {"calibrate": 0, "stock-tp": 0, "stock-dp": 0, "rigtune": 0},
           "rigtune_pick": {"replicas": 4, "tp": 1, "batch": 64, "disagg": False},
           "per_level_median": {"stock-tp": {"8": _row(800.0), "32": _row(2000.0, 0.4)},
                                "stock-dp": {"8": _row(1000.0), "32": _row(2500.0, 0.3)},
                                "rigtune": {"8": _row(1100.0), "32": _row(3000.0, 0.7)}}}


def test_each_level_compares_every_contender_with_the_best_stock_one():
    text = _script().tables(SUMMARY)
    assert "rigtune's pick: 4 replicas, batch 64" in text
    at32 = text[text.index("### 32 users"):]
    assert "| rigtune | 3000 | +20.0% |" in at32  # against stock-dp, the better stock contender at 32
    assert "| stock-tp | 2000 | -20.0% |" in at32 and "| stock-dp | 2500 | +0.0% |" in at32
    assert "0.70 (0.80)" in at32  # prefix reuse, and on later turns
    assert "Steps that did not finish" not in text


def test_missing_values_and_failed_steps_are_shown_as_such():
    s = dict(SUMMARY, codes={"calibrate": 124, "stock-tp": 0, "stock-dp": 3, "rigtune": None}, rigtune_pick={},
             per_level_median={"stock-tp": {"8": _row(800.0)}})
    text = _script().tables(s)
    assert "no profile (calibration failed)" in text and "### 32 users" not in text
    assert "| stock-tp | 800 | +0.0% | 300 | 900 | — |" in text
    assert "calibrate (code 124), stock-dp (code 3)" in text and "rigtune (code" not in text
