"""benchmarks/modal_precheck.py: the cheap pre-check's plan, commands and cost, its image held to the main run's, and
the summary it builds from what the two checks write, run here against the fake engines of their own tests."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_the_plan_runs_both_checks_on_two_gpus_with_the_agreed_shapes():
    mod = _load("modal_precheck")
    p = mod.Params()
    assert mod.run_name(p) == "precheck-l4-qwen3-0.6b"
    sleep, switch = mod.plan(p, py="py", out="/o")
    assert sleep.cmd == ["py", "/src/bench/sleep_wake_check.py", "--model", "Qwen/Qwen3-0.6B", "--gpus", "0,1",
                         "--tp", "1,2", "--port", "9200", "--start-timeout", "300", "--out", "/o/sleep-wake.json"]
    assert switch.cmd[:2] == ["py", "/src/bench/switch_check.py"] and _flag(switch.cmd, "--gpus") == "0,1"
    assert _flag(switch.cmd, "--cycles") == "2" and _flag(switch.cmd, "--out") == "/o/switch.json"
    # The switch check splits --gpus in halves: heavy = TP=1 on GPU 0 and TP=1 on GPU 1, light = TP=2 on both.
    sw = _load("switch_check")
    check = sw.SwitchCheck("m", [0, 1], Path("."), memory=lambda g: {}, launcher=None)
    assert [(e.gpus, e.tp) for e in check.layouts["heavy"]] == [([0], 1), ([1], 1)]
    assert [(e.gpus, e.tp) for e in check.layouts["light"]] == [([0, 1], 2)]
    # Each check's limit inside the job's: the two, and the minutes around them, within the 40 min timeout.
    assert sleep.limit_minutes + switch.limit_minutes + 5 < mod.TIMEOUT_MINUTES == 40
    assert 15 < sum(c.minutes for c in (sleep, switch)) + 4 < 30
    with pytest.raises(ValueError, match="--sleep-tp"):
        mod.plan(mod.Params(sleep_tp="1,4"))


def test_the_image_is_the_main_runs_engine_image_without_rigtune():
    pre, main = _load("modal_precheck"), _load("modal_phase4")
    assert (pre.VLLM_IMAGE, pre.IMAGE_PYTHON, pre.FIND_ENGINE_PYTHON) == (main.VLLM_IMAGE, main.IMAGE_PYTHON,
                                                                          main.FIND_ENGINE_PYTHON)
    assert pre.INSTALL.startswith(main.FIND_ENGINE_PYTHON)
    assert "rigtune" not in pre.INSTALL and "pip install" not in pre.INSTALL  # vLLM's Python as it comes
    assert "SERVE_FLAGS_CHECK" not in pre.INSTALL and "every flag the run needs" not in pre.INSTALL
    assert pre.SCRIPTS == ("sleep_wake_check.py", "switch_check.py")
    for script in pre.SCRIPTS:  # the scripts need no rigtune either
        text = (ROOT / "benchmarks" / script).read_text(encoding="utf-8")
        assert "from rigtune" not in text and "import rigtune" not in text


def test_the_dry_run_prints_the_plan_and_the_cost_and_runs_nothing(monkeypatch, capsys):
    mod = _load("modal_precheck")

    def refuse(*a, **k):
        raise AssertionError("the dry run ran something")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    assert mod.cli(["--dry-run"]) == 0
    text = capsys.readouterr().out
    for check in mod.plan(mod.Params()):
        assert " ".join(check.cmd) in text
    c = mod.cost(mod.plan(mod.Params()), 0.80)
    assert "Qwen/Qwen3-0.6B on 2x L4, image vllm/vllm-openai:v0.33.0" in text
    assert f"about ${c['usd']:.2f} at $0.8 per GPU-hour" in text and "At most: 40 min, the Modal timeout, $1.07." in text
    assert "Hugging Face token: none" in text and "Nothing was run" not in text
    assert mod.cli(["--dry-run", "--gpu", "H200"]) == 2  # no price known: says so rather than guess
    assert mod.cli(["--dry-run", "--gpu", "H200", "--usd-per-gpu-hour", "4.5"]) == 0


def _checks_run_on_fakes(tmp_path, refuse_light=False, sick=False, size_by=None):
    """Both checks, run as the job runs them, against their tests' fake engines on two fake GPUs."""
    from tests import test_sleep_wake_check as sw_tests
    from tests import test_switch_check as sc_tests

    gpus = sw_tests.FakeGpus(2)
    sleep_out = tmp_path / "sleep-wake.json"
    sw_tests._script().main(["--model", "m", "--gpus", "0,1", "--tp", "1,2", "--port", str(sw_tests._free_base()),
                             "--out", str(sleep_out)],
                            launcher=sw_tests.FakeLauncher(gpus, wake="sick" if sick else "plain"), memory=gpus.read,
                            **sw_tests.FAST)
    gpus = sc_tests.FakeGpus(2)
    refuse = {"light": (2, "vllm serve: error: argument --kv-cache-memory-bytes: not allowed with argument "
                           "--gpu-memory-utilization\n")} if refuse_light else None
    switch_out = tmp_path / "switch.json"
    sc_tests._script().main(["--model", "m", "--gpus", "0,1", "--cycles", "2", "--load-seconds", "0.3",
                             "--light-users", "2", "--heavy-users", "2", "--max-tokens", "4", "--drain-poll-s",
                             "0.05", "--port", str(sc_tests._free_base()), "--out", str(switch_out),
                             *(["--size-by", size_by] if size_by else [])],
                            launcher=sc_tests.FakeLauncher(gpus, refuse=refuse), memory=gpus.read, **sc_tests.FAST)
    return (json.loads(sleep_out.read_text(encoding="utf-8")), json.loads(switch_out.read_text(encoding="utf-8")))


def test_a_precheck_that_passed_confirms_every_assumption(tmp_path):
    mod = _load("modal_precheck")
    sleep, switch = _checks_run_on_fakes(tmp_path)
    summary = mod.summarize(mod.Params(), sleep, switch, {"sleep-wake": 0, "switch": 0})
    found = {a["assumption"]: a for a in summary["assumptions"]}
    assert len(found) == 12 and all(a["status"] == "confirmed" for a in found.values()), [
        (a["assumption"], a["evidence"]) for a in found.values() if a["status"] != "confirmed"]
    health = next(a for k, a in found.items() if k.startswith("GET /health"))
    assert health["evidence"] == "tp 1: HTTP 200; tp 2: HTTP 200"

    text = mod.summary_md(summary)
    assert text.startswith("# Pre-check: Qwen/Qwen3-0.6B on 2x L4, vllm/vllm-openai:v0.33.0")
    assert text.count("- [confirmed]") == 12 and "**refuted**" not in text
    assert "## Sleep/wake check: sleep" in text and "### tensor-parallel 2: sleep" in text
    assert "| after | GPU 0 MiB | GPU 1 MiB |" in text and "| asleep |" in text  # memory after each step
    assert "## Switch check: switch ok" in text and "| 2 | heavy -> light |" in text
    assert "| 1 | light -> heavy | wake |" in text  # every GPU's memory after every step of every switch


def test_a_refused_assumption_is_shown_as_such_and_what_it_hid_as_not_reached(tmp_path):
    mod = _load("modal_precheck")
    sleep, switch = _checks_run_on_fakes(tmp_path, refuse_light=True, sick=True, size_by="kv-bytes")
    summary = mod.summarize(mod.Params(), sleep, switch, {"sleep-wake": 0, "switch": 1})
    status = {a["assumption"].split(" (")[0]: (a["status"], a["evidence"]) for a in summary["assumptions"]}

    kv = status["vLLM starts an engine given --kv-cache-memory-bytes and --gpu-memory-utilization together"]
    assert kv[0] == "refuted" and "not allowed with argument --gpu-memory-utilization" in kv[1]
    assert status["GET /health answers 200 while an engine is asleep"] == ("refuted", "tp 1: HTTP 503; tp 2: HTTP 503")
    assert status["POST /reset_prefix_cache succeeds on a drained engine"][0] == "not reached"
    assert status["a woken engine's first answer reuses no cached tokens"][0] == "not reached"
    assert status["POST /wake_up wakes the engine, and it answers a prompt as before the sleep"][0] == "confirmed"
    text = mod.summary_md(summary)
    assert "- [**refuted**] vLLM starts an engine given --kv-cache-memory-bytes" in text
    assert "- [not reached] POST /reset_prefix_cache succeeds on a drained engine: no switch got this far" in text
    assert "## Switch check: switch failed" in text


def test_no_result_at_all_is_reported_as_not_reached():
    mod = _load("modal_precheck")
    summary = mod.summarize(mod.Params(), None, None, {"sleep-wake": 124, "switch": 124})
    assert {a["status"] for a in summary["assumptions"]} == {"not reached"}
    text = mod.summary_md(summary)
    assert "## Sleep/wake check: no result" in text and "sleep-wake (code 124), switch (code 124)" in text


def test_leftovers_are_found_and_the_job_is_spared(tmp_path):
    mod = _load("modal_precheck")
    for pid, line in ((7, b"python3\0-u\0job.py\0"), (8, b"python3\0/usr/local/bin/vllm\0serve\0m\0"),
                      (9, b"VLLM::Worker_TP0\0"), (10, b"python3\0/src/bench/switch_check.py\0--model\0m\0"),
                      (11, b"sshd\0")):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(line)
    assert mod.leftovers(str(tmp_path), spare=(7,)) == [8, 9, 10]


def test_the_results_come_back_beside_the_other_sessions(tmp_path):
    mod = _load("modal_precheck")
    summary = mod.summarize(mod.Params(), None, None, {})
    session = mod.write_local({"summary": summary, "files": {"summary.md": "# x\n", "switch.json": "{}"}}, tmp_path)
    assert session == tmp_path / "benchmarks" / "sessions" / "2026-12" / "precheck-l4-qwen3-0.6b"
    assert (session / "summary.md").read_text(encoding="utf-8") == "# x\n"


def test_it_imports_and_plans_without_modal(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)  # as on a machine, or in CI, without it
    mod = _load("modal_precheck")
    assert mod.modal is None and not hasattr(mod, "app")
    assert len(mod.plan(mod.Params())) == 2



def test_by_default_the_light_layout_is_sized_by_its_memory_fraction_alone(tmp_path):
    mod = _load("modal_precheck")
    sleep, switch = _checks_run_on_fakes(tmp_path)
    summary = mod.summarize(mod.Params(), sleep, switch, {"sleep-wake": 0, "switch": 0})
    texts = {a["assumption"]: a for a in summary["assumptions"]}
    light = texts["the light layout starts beside the sleeping one at the --gpu-memory-utilization their leftover "
                  "allows, vLLM sizing its own KV cache"]
    assert light["status"] == "confirmed" and "--kv-cache-memory-bytes" not in light["evidence"]
    assert ", KV cache sized by vLLM." in mod.summary_md(summary)
