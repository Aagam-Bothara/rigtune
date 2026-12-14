"""benchmarks/modal_phase4.py: the paid run's plan and commands, its dry run, and the tables it builds from the files
its commands write. Nothing here starts Modal, a GPU or a server."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LEVELS = (8, 32, 64)  # long-concurrent's, given so the plan does not depend on the preset table
# Sessions per measurement's trace, as benchmarks/phase4_facts.py works them out for these levels.
NEEDS = {"finish:64": 640, "plain:8": 32, "plain:64": 256, "finish:8,32,64": 1920}


def _script():
    spec = importlib.util.spec_from_file_location("modal_phase4", ROOT / "benchmarks" / "modal_phase4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def _files(cmd):
    return [cmd[i + 1] for i, x in enumerate(cmd) if x == "--workload-file"]


def test_the_plan_runs_every_step_in_order_with_the_agreed_commands():
    mod = _script()
    steps = mod.build_plan(mod.Params(), py="py", out="/o", levels=LEVELS, needs=NEEDS)
    labels = [s.label for s in steps]
    assert labels == [f"trace-s{k}" for k in range(10)] + [
        "sleep-wake", "switch-check", "calibrate", "sched-fifo", "sched-priority", "sched-priority-share1",
        "ramp-rigtune", "ramp-stock-tp", "ramp-stock-dp", "explain-layout-8-1", "explain-layout-64-1", "layout-8-1",
        "layout-64-1"]
    by = {s.label: s for s in steps}

    sleep = by["sleep-wake"].cmd
    assert sleep[:2] == ["py", "/src/bench/sleep_wake_check.py"] and _flag(sleep, "--tp") == "2,4"
    assert _flag(sleep, "--gpus") == "0,1,2,3" and _flag(sleep, "--out") == "/o/sleep-wake.json"

    switch = by["switch-check"].cmd
    assert switch[:2] == ["py", "/src/bench/switch_check.py"] and _flag(switch, "--gpus") == "0,1,2,3"
    assert _flag(switch, "--cycles") == "5" and _flag(switch, "--load-seconds") == "60"
    assert _flag(switch, "--out") == "/o/switch.json" and by["switch-check"].kind == "switch"

    cal = by["calibrate"].cmd
    assert cal[:3] == ["rigtune", "recalibrate", "Qwen/Qwen3-8B"] and _flag(cal, "--layout") == "auto"
    assert _flag(cal, "--workload-file") == "/o/agent-s0-n480.jsonl"  # 2 x 3 levels x 64 x 1.25, as on 13 Dec

    for order in ("fifo", "priority"):
        s = by[f"sched-{order}"]
        assert s.server == ["rigtune", "serve", "Qwen/Qwen3-8B", "--profile", mod.PROFILE, "--port", "9100",
                            "--max-in-flight", "48", "--queue-order", order, "--queue-timeout", "600"]
        assert "--background-share" not in s.server  # left at its default
        assert s.flood == ["py", "/src/bench/background_flood.py", "--url", "http://127.0.0.1:9100", "--model",
                           "Qwen/Qwen3-8B", "--users", "32", "--prompt-words", "3000", "--max-tokens", "256",
                           "--duration", "1530", "--stop-file", f"/o/sched-{order}-flood.stop", "--priority",
                           "background", "--out", f"/o/sched-{order}-flood.json"]
        assert s.flood_stop == f"/o/sched-{order}-flood.stop"  # the harness creates it when the agents are done
        (label, level, cmd), = s.measures
        assert level == (64,) and _flag(cmd, "--levels") == "64" and "--finish-sessions" in cmd
        assert _flag(cmd, "--label") == label == f"sched-{order}" and _flag(cmd, "--clients") == "8"
        assert len(_files(cmd)) == 3 and s.fetch == "/rigtune/scheduler"
        # The agents run to their end, at most 20 min; the flood's --duration is only a cap past that.
        assert s.measure_timeout_s == 1200 and 30 + 1200 + 300 == 1530
    assert _files(by["sched-fifo"].measures[0][2]) == _files(by["sched-priority"].measures[0][2])
    # The third run: priority order with no cap on background slots, so order and cap can be told apart.
    third = by["sched-priority-share1"].server
    assert third[third.index("--queue-order") + 1] == "priority" and third[-2:] == ["--background-share", "1"]
    assert "--background-share" not in by["sched-priority"].server  # its default, 0.5
    assert _files(by["sched-priority-share1"].measures[0][2]) == _files(by["sched-fifo"].measures[0][2])

    for contender in ("rigtune", "stock-tp", "stock-dp"):
        s = by[f"ramp-{contender}"]
        assert [lv for _, lv, _ in s.measures] == [(8,), (64,), (8,)]
        labels = [_flag(cmd, "--label") for _, _, cmd in s.measures]
        assert labels == [f"ramp-{contender}-p1-8", f"ramp-{contender}-p2-64", f"ramp-{contender}-p3-8"]
        assert len({_flag(cmd, "--out") for _, _, cmd in s.measures}) == 3  # no phase overwrites another
        assert all(len(_files(cmd)) == 1 and "--finish-sessions" not in cmd for _, _, cmd in s.measures)
    assert by["ramp-stock-tp"].server[3:5] == ["--tensor-parallel-size", "4"]
    assert by["ramp-stock-dp"].server[3:5] == ["--data-parallel-size", "4"]
    assert "--enable-prompt-tokens-details" in by["ramp-stock-dp"].server
    assert by["ramp-rigtune"].server == ["rigtune", "serve", "Qwen/Qwen3-8B", "--profile", mod.PROFILE, "--port",
                                         "9100"]

    for mix, label in (("8=1", "layout-8-1"), ("64=1", "layout-64-1")):
        s = by[label]
        assert s.server == ["rigtune", "serve", "Qwen/Qwen3-8B", "--profile", mod.PROFILE, "--port", "9100",
                            "--traffic-mix", mix]
        (mlabel, levels, cmd), = s.measures
        assert mlabel == label and levels == (8, 32, 64) and _flag(cmd, "--levels") == "8,32,64"
        assert "--finish-sessions" in cmd and _flag(cmd, "--out") == f"/o/{label}.json"
        assert s.fetch == "/rigtune/profile" and mod.fetched(label, s.fetch) == f"{label}-profile.json"
    layout = _files(by["layout-8-1"].measures[0][2])
    assert layout == _files(by["layout-64-1"].measures[0][2]) and len(layout) == 3
    assert all(f.endswith("-n1920.jsonl") for f in layout)  # what finish mode asks for at 8, 32 and 64 users

    # Calibration's trace is never measured, and no two measurements on one server share a trace.
    sched = _files(by["sched-fifo"].measures[0][2])
    ramp = [_files(cmd)[0] for _, _, cmd in by["ramp-rigtune"].measures]
    measured = sched + ramp + layout
    assert len(set(measured)) == len(measured) and "/o/agent-s0-n480.jsonl" not in measured
    assert {s.creates for s in steps if s.kind == "trace"} == set(measured + ["/o/agent-s0-n480.jsonl"])


def test_a_profile_given_skips_calibration_and_its_trace():
    mod = _script()
    steps = mod.build_plan(mod.Params(profile="/vol/runs/mgpu-qwen3-8b-a100x4", contenders="stock-tp"), out="/o",
                           needs=NEEDS)
    labels = [s.label for s in steps]
    assert "calibrate" not in labels and "trace-s0" not in labels
    assert labels[-5:] == ["ramp-stock-tp", "explain-layout-8-1", "explain-layout-64-1", "layout-8-1", "layout-64-1"]


@pytest.mark.parametrize("change, message", [
    ({"contenders": "rigtune,sglang"}, "unknown contender 'sglang'"),
    ({"sleep_tp": "2,8"}, "--sleep-tp"),
    ({"ramp": "8,0"}, "levels of 1 or more"),
    ({"sched_measure_minutes": 0.0}, "--sched-measure-minutes"),
    ({"budget": "soon"}, "--budget takes 90s, 10m or 1h"),
    ({"layout_mixes": "8=1;light"}, "'light' is not LEVEL=WEIGHT"),
    ({"layout_levels": "", "layout_mixes": "8=1"}, "--layout-levels"),
    ({"gpus": 3, "sleep_tp": "2"}, "--gpus 3 is not even"),
    ({"sched_traces": -1}, "--sched-traces must be 0"),
    ({"dataset": "dolly"}, "unknown dataset 'dolly'"),
    ({"vllm_image": "nightly"}, "--vllm-image 'nightly'"),
    ({"vllm_image": "qwen4", "engine": "sglang", "contenders": "rigtune"}, "on engine vllm"),
])
def test_settings_that_cannot_run_are_refused_before_anything_starts(change, message):
    mod = _script()
    with pytest.raises(ValueError, match=message):
        mod.build_plan(mod.Params(**change), levels=LEVELS, needs=NEEDS)


def test_the_dry_run_prints_every_command_and_the_cost_and_runs_nothing(monkeypatch, capsys):
    mod = _script()

    import subprocess

    def refuse(cmd, *a, **k):  # reading the tree's version is all it may run
        if list(cmd[:2]) != ["git", "describe"]:
            raise AssertionError(f"the dry run ran {cmd}")
        return subprocess.CompletedProcess(cmd, 0, stdout="abc1234-dirty\n", stderr="")

    monkeypatch.setattr("subprocess.run", refuse)
    monkeypatch.setattr("subprocess.Popen", refuse)
    monkeypatch.setenv("HF_TOKEN", "hf_not_to_be_printed")
    assert mod.cli(["--dry-run", "--usd-per-gpu-hour", "3"]) == 0
    text = capsys.readouterr().out

    steps = mod.build_plan(mod.Params())
    for s in steps:
        for cmd in [s.cmd, s.server, s.flood] + [c for _, _, c in s.measures]:
            if cmd:
                assert mod._show(cmd, "<the profile step b calibrates>") in text
    assert "rigtune serve Qwen/Qwen3-8B --profile <the profile step b calibrates>" in text
    assert "GET http://127.0.0.1:9100/rigtune/scheduler" in text
    assert "then     create /vol/runs/p4-qwen3-8b-a100x4/sched-fifo-flood.stop: the flood finishes" in text
    c = mod.cost(mod.Params(), steps, 3.0)
    assert c["usd"] == round(c["minutes"] / 60 * 4 * 3.0, 2) and c["worst_usd"] > c["usd"] > 0
    assert f"At most: 6 h, the Modal timeout (--hours), ${c['worst_usd']:.0f}." in text
    assert f"{c['gpu_hours']:.1f} GPU-hours" in text and f"${c['usd']:.0f} at $3 per GPU-hour" in text
    assert "Hugging Face token: none" in text and "hf_not_to_be_printed" not in text
    assert "Nothing was run" not in text and "This tree: abc1234-dirty" in text

    assert mod.cli(["--dry-run", "--hf-secret", "hf-gated"]) == 0  # for a gated model: named, its value never shown
    text = capsys.readouterr().out
    assert "from the Modal secret 'hf-gated'" in text and "hf_not_to_be_printed" not in text


def test_the_modal_entrypoint_takes_every_setting_the_plan_has():
    """`modal run` builds the plan's settings from the entrypoint's own arguments: one missing would fail there,
    after the image was built."""
    pytest.importorskip("modal")
    import dataclasses
    import inspect

    mod = _script()
    taken = inspect.signature(mod.main.info.raw_f).parameters
    assert {f.name for f in dataclasses.fields(mod.Params)} <= set(taken)
    assert all(taken[f.name].default == f.default for f in dataclasses.fields(mod.Params))


FLOOD = """
import pathlib, sys, time
stop, out, hang = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3] == "hang"
deadline = time.monotonic() + 60
while time.monotonic() < deadline and (hang or not stop.exists()):
    time.sleep(0.02)
out.write_text("written after the stop file")
"""


def _flood_step(mod, tmp_path, label="sched-fifo"):
    return mod.Step(label, "sched", "t", 1.0, 1.0, server=["x"], flood=["flood"],
                    flood_stop=str(tmp_path / f"{label}-flood.stop"),
                    measures=[(label, (64,), ["measure"])], measure_timeout_s=60.0)


def test_the_flood_runs_through_the_measurement_and_stops_at_its_stop_file(tmp_path):
    import subprocess

    mod = _script()
    s = _flood_step(mod, tmp_path)
    Path(s.flood_stop).write_text("")  # left by a run cut off: it must not stop the new flood at once
    seen, timing = {}, {}

    def start_flood():
        seen["flood"] = subprocess.Popen([sys.executable, "-c", FLOOD, s.flood_stop, str(tmp_path / "flood.json"),
                                          "run"])
        return seen["flood"]

    def measure(label, cmd):
        seen["during"] = (seen["flood"].poll(), Path(s.flood_stop).exists())
        return 1  # some agent requests failed: a result, not a failed step

    three = {"runs": [{"repeat": k, "metrics": {"requests": 10, "failed": 1}} for k in (1, 2, 3)]}
    code = mod.run_beside_flood(s, start_flood, measure, lambda label: three, lambda proc: proc.kill(), timing,
                                lead_s=0.0, exit_s=30.0, sleep=lambda x: None)
    assert seen["during"] == (None, False)  # the flood was sending while the agents were measured
    assert code == 0 and timing["flood_code"] == 0 and Path(s.flood_stop).exists()
    assert (tmp_path / "flood.json").read_text() == "written after the stop file"
    assert timing["measures"]["sched-fifo"]["repeats"] == 3 and timing["measures"]["sched-fifo"]["code"] == 1
    assert timing["stop_file_s"] <= timing["flood_end_s"] and timing["flood_alone_s"] >= 0


def test_a_flood_that_ignores_its_stop_file_is_killed_and_the_step_fails(tmp_path):
    import subprocess

    mod = _script()
    s = _flood_step(mod, tmp_path)
    killed, timing = [], {}

    def start_flood():
        return subprocess.Popen([sys.executable, "-c", FLOOD, s.flood_stop, str(tmp_path / "flood.json"), "hang"])

    def kill(proc):
        killed.append(proc.pid)
        proc.kill()
        proc.wait()

    three = {"runs": [{"repeat": k, "metrics": {"requests": 10, "failed": 1}} for k in (1, 2, 3)]}
    code = mod.run_beside_flood(s, start_flood, lambda label, cmd: 0, lambda label: three, kill, timing,
                                lead_s=0.0, exit_s=0.5, sleep=lambda x: None)
    assert code == 124 and timing["flood_code"] == 124 and len(killed) == 1
    assert mod.run_beside_flood(mod.Step("ramp-x", "ramp", "t", 1, 1, measures=[("m", (8,), ["c"])]), None,
                                lambda label, cmd: 124, lambda label: 0, kill, {}) == 124  # a measurement cut off


def test_the_scheduler_load_is_set_so_the_queue_order_matters():
    """About 51 agents in flight (13 Dec, 64 users) and the flood's users offer more than the cap admits."""
    mod = _script()
    p = mod.Params()
    assert p.sched_level == 64 and 51 + p.flood_users > p.max_in_flight == 48 and p.flood_users == 32
    s = next(s for s in mod.build_plan(mod.Params(max_in_flight=40, flood_users=8), levels=LEVELS, needs=NEEDS)
             if s.label == "sched-priority")
    assert s.server[s.server.index("--max-in-flight") + 1] == "40" and s.flood[s.flood.index("--users") + 1] == "8"


def test_a_reused_profile_with_the_layout_arm_on_is_warned_about_loudly_but_not_refused(tmp_path, capsys):
    mod = _script()
    reused = mod.Params(profile="/vol/runs/mgpu-qwen3-8b-a100x4")
    assert mod.warnings(mod.Params()) == [] and mod.warnings(mod.Params(profile="/p.json", layout_mixes="")) == []
    (warning,) = mod.warnings(reused)
    assert "the layout arm (f) needs a fresh calibration" in warning and "under-tuned tp=4" in warning

    assert mod.cli(["--dry-run", "--profile", reused.profile]) == 0  # warned, still planned
    text = capsys.readouterr().out
    assert text.index(warning) < text.index("trace-s1")  # at the top, before any step
    fresh = mod.cost(reused, mod.build_plan(mod.Params()))
    assert "Expected, reusing the profile: about" in text
    assert (f"With calibration, the cost that applies to a meaningful layout arm: about {fresh['minutes']:.0f} min = "
            f"{fresh['gpu_hours']:.1f} GPU-hours, about ${fresh['usd']:.0f}.") in text
    assert mod.cli(["--dry-run"]) == 0 and "WARNING" not in capsys.readouterr().out

    summary = mod.summarize(tmp_path, reused, mod.build_plan(reused, out=str(tmp_path), needs=NEEDS), {})
    assert summary["warnings"] == [warning]
    text = mod.tables(summary)
    assert text.index(f"**{warning}**") < text.index("## a.")
    assert "**Served from a reused profile, not a fresh calibration: see the warning at the top.**" in text


def test_the_plan_reads_this_repos_presets(monkeypatch):
    mod = _script()
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p or ".").resolve() != ROOT])
    mod._this_repo_first()
    assert sys.path[0] == str(ROOT)
    mod._this_repo_first()
    assert sys.path.count(str(ROOT)) == 1


def test_the_cost_estimate_and_the_modal_timeout():
    mod = _script()
    steps = mod.build_plan(mod.Params(), levels=LEVELS, needs=NEEDS)
    c = mod.cost(mod.Params(), steps)
    # Traces, 30 s per 1000 sessions: (480 + 3 x 640 + 32 + 256 + 32 + 3 x 1920) / 1000 x 0.5 = 4.24
    # + sleep 2 x 6 + calibrate 2 x 30 + scheduler 3 x (4 + 0.5 lead + 3 repeats x 2 + 2)
    # + ramp (4 + 4.5 + 1) + 2 x (2.5 + 4.5 + 1) + layout 2 x (4 + 3 repeats x 3 levels x 1.5 + 1)
    # + switch 2 x 2.5 + 11 loads x (1 + 0.25) + 1, + 2 explains x 0.2
    assert c["minutes"] == pytest.approx(4.24 + 12 + 60 + 37.5 + 9.5 + 16 + 0.4 + 37 + 19.75, abs=0.05)
    assert c["usd"] == pytest.approx(c["minutes"] / 60 * 4 * 2.69, abs=0.01)
    reused = mod.build_plan(mod.Params(profile="/vol/p.json"), needs=NEEDS)
    assert mod.cost(mod.Params(), reused)["minutes"] < c["minutes"] - 59  # no calibration
    # At worst, every step at its limit or the 6 h Modal timeout, whichever comes first.
    assert c["worst_hours"] == min(c["limit_hours"], 6.0) == 6.0 and c["worst_usd"] == round(6.0 * 4 * 2.69, 2)
    short = mod.cost(mod.Params(), steps, hours=24.0)
    assert short["worst_hours"] == short["limit_hours"] < 24
    s = {x.label: x for x in steps}
    assert s["ramp-rigtune"].measure_timeout_s == 8 * 60 and s["layout-8-1"].measure_timeout_s == 20 * 60
    assert s["sched-fifo"].measure_timeout_s == 20 * 60
    assert mod.budget_minutes("90s") == 1.5 and mod.budget_minutes("1h") == 60 and mod.budget_minutes("30m") == 30


def _measure(label, level, repeats):
    return {"label": label, "levels": [level], "runs": [
        {"repeat": k + 1, "metrics": {"tok_s": 0.0, "by_concurrency": {str(level): m}}} for k, m in enumerate(repeats)]}


def _row(tok_s, p50=None, p95=None, done=None, unfinished=None, ttft=200.0, failed=0, requests=450):
    return {"tok_s": tok_s, "ttft_ms": ttft, "ttft_p95_ms": ttft * 3, "prefix_reuse": 0.8, "failed": failed,
            "requests": requests, "task_p50_s": p50, "task_p95_s": p95, "tasks_done": done,
            "tasks_unfinished": unfinished}


def _write(path: Path, data) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_the_tables_are_built_from_the_files_the_commands_write(tmp_path):
    mod = _script()
    p = mod.Params(contenders="rigtune,stock-tp")
    steps = mod.build_plan(p, out=str(tmp_path), levels=LEVELS, needs=NEEDS)
    _write(tmp_path / "sleep-wake.json", {
        "verdict": "sleep", "reason": "every step worked at every size, and the second engine fitted", "vllm": "0.33.0",
        "runs": {"2": {"verdict": "sleep", "failed_step": None, "wake_form": "plain", "second_util": 0.88,
                       "timings_s": {"first_start": 80.0, "sleep": 2.4, "wake": 3.1, "second_start": 75.0},
                       "memory_mib": {"residue": {"0": 1800.0, "1": 2100.0}, "freed": {"0": 70000.0, "1": 69800.0}}},
                 "4": {"verdict": "sleep", "failed_step": None, "wake_form": "tags", "second_util": 0.87,
                       "timings_s": {"first_start": 90.0, "sleep": 3.0, "wake": 4.2, "second_start": 82.0},
                       "memory_mib": {"residue": {"0": 2048.0}, "freed": {"0": 69000.0}}}}})
    _write(tmp_path / "sched-fifo.json", _measure("sched-fifo", 64, [
        _row(2500.0, 38.0, 80.0, 150, 1), _row(2600.0, 42.0, 100.0, 150, 1, failed=2)]))
    _write(tmp_path / "sched-priority.json", _measure("sched-priority", 64, [
        _row(2700.0, 30.0, 60.0, 160, 0), _row(2650.0, 31.0, 61.0, 158, 0), _row(2690.0, 29.0, 70.0, 161, 0)]))
    _write(tmp_path / "sched-fifo-flood.json", {"tok_s": 1500.4, "latency_p95_s": 61.25, "ok": 300, "failed": 0,
                                                "refused_429": 3, "stopped_by_file": True})
    _write(tmp_path / "sched-priority-flood.json", {"tok_s": 1210.0, "latency_p95_s": 95.0, "ok": 250, "failed": 0,
                                                    "refused_429": 40, "stopped_by_file": False})
    _write(tmp_path / "sched-fifo-timing.json", {"flood_alone_s": 45.2})
    cls = lambda adm, full, out, ev, p95: {"admitted": adm, "refused_full": full, "timed_out": out,  # noqa: E731
                                           "evicted": ev, "queue_wait_p95_s": p95, "in_flight": 0}
    _write(tmp_path / "sched-fifo-scheduler.json", {"status": 200, "body": {"order": "fifo", "classes": {
        "followup": cls(800, 0, 3, 0, 12.5), "interactive": cls(100, 0, 0, 0, 9.0), "background": cls(300, 0, 0, 0, 14.0)}}})
    _write(tmp_path / "sched-priority-scheduler.json", {"error": "ConnectionRefusedError: [Errno 111]"})
    for i, (level, tok) in enumerate([(8, 960.0), (64, 3010.0), (8, 940.0)]):
        _write(tmp_path / f"ramp-rigtune-p{i + 1}-{level}.json", _measure("x", level, [_row(tok)]))
    _write(tmp_path / "ramp-stock-tp-p1-8.json", _measure("x", 8, [_row(966.0)]))  # its later phases never ran

    codes = {"sleep-wake": 0, "calibrate": 0, "sched-fifo": 0, "sched-priority": 0, "ramp-rigtune": 0,
             "ramp-stock-tp": 3}
    summary = mod.summarize(tmp_path, p, steps, codes, "/vol/p.json", {"replicas": 2, "tp": 2})
    fifo, prio = summary["scheduler"]["fifo"], summary["scheduler"]["priority"]
    assert fifo["repeats"] == 2 and fifo["task_p50_s"] == 40.0 and fifo["task_p95_s"] == 90.0
    assert fifo["tasks_done"] == 300 and fifo["tasks_unfinished"] == 2 and fifo["failed"] == 2
    assert prio["repeats"] == 3 and prio["task_p50_s"] == 30.0 and prio["flood_alone_s"] is None
    assert [r["tok_s"] for r in summary["ramp"]["rigtune"]] == [960.0, 3010.0, 940.0]
    assert [r["measured"] for r in summary["ramp"]["stock-tp"]] == [True, False, False]
    assert summary["sleep_wake"]["per_tp"]["2"]["residue_mib_max"] == 2100.0

    text = mod.tables(summary)
    assert "## a. Sleep/wake check: sleep" in text
    assert "| 2 | sleep | 2.4 | 3.1 | 2.1 | 0.88 | 75 |" in text
    assert "| fifo | 2 | 40.0 | 90.0 | 300 | 2 | 2/900 | 1,500 | 61.2 | 3 | 45 |" in text
    assert "| priority | 3 | 30.0 | 61.0 | 479 | 0 | 0/1,350 | 1,210 | 95.0 | 40 | — |" in text
    assert "| rigtune | 2 | 64 | 3,010 | 200 | 600 | 0.80 | 0/450 |" in text
    assert "| stock-tp | 2 | 64 | — | — | — | — | — |" in text
    assert "Steps that did not finish: ramp-stock-tp (code 3)" in text
    assert "The flood beside priority ended at its --duration cap, not at its stop file" in text
    assert "Per class, from /rigtune/scheduler (--queue-timeout 600 s)" in text
    assert "| fifo | followup | 800 | 0 | 3 | 0 | 12.5 |" in text and "| fifo | background | 300 |" in text
    assert summary["scheduler"]["priority"]["classes"] == {}  # the snapshot could not be fetched: no rows
    assert fifo["flood_stopped_by_file"] is True


def test_the_layout_arm_is_tabled_level_by_level_with_each_mix_side_by_side(tmp_path):
    mod = _script()
    p = mod.Params()
    steps = mod.build_plan(p, out=str(tmp_path), levels=LEVELS, needs=NEEDS)
    light = [{"8": _row(960.0, 20.0, 31.0, 40, 0, ttft=100.0), "32": _row(2000.0, 40.0, 70.0, 120, 0),
              "64": _row(2600.0, 60.0, 99.0, 150, 1)},
             {"8": _row(980.0, 22.0, 33.0, 40, 0, ttft=110.0), "32": _row(2050.0, 41.0, 72.0, 120, 0),
              "64": _row(2650.0, 62.0, 101.0, 150, 0)}]
    _write(tmp_path / "layout-8-1.json", {"runs": [{"metrics": {"by_concurrency": r}} for r in light]})
    _write(tmp_path / "layout-8-1-profile.json", {"status": 200, "body": {"replicas": None, "config": {"tp": 4}}})
    _write(tmp_path / "layout-64-1.json", {"runs": [{"metrics": {"by_concurrency": {
        "8": _row(790.0, 25.0, 40.0, 40, 0), "64": _row(3040.0, 50.0, 80.0, 160, 0)}}}]})
    _write(tmp_path / "layout-64-1-profile.json", {"status": 200, "body": {"replicas": 2, "config": {"tp": 2}}})

    summary = mod.summarize(tmp_path, p, steps, {})
    light_8 = summary["layout"]["8=1"]["levels"]["8"]
    assert light_8["repeats"] == 2 and light_8["tok_s"] == 970.0 and light_8["ttft_ms"] == 105.0
    assert light_8["task_p50_s"] == 21.0 and light_8["task_p95_s"] == 32.0
    assert summary["layout"]["64=1"]["served"] == {"replicas": 2, "tp": 2, "batch": None}

    text = mod.tables(summary)
    at8 = text[text.index("## f. Layout arm"):]
    assert at8.index("| 8 | 8=1 |") < at8.index("| 8 | 64=1 |") < at8.index("| 32 | 8=1 |")
    assert "| 8 | 8=1 | 1 x tp4 | 2 | 970 | 105 | 315 | 21.0 | 32.0 | 0/900 |" in text
    assert "| 8 | 64=1 | 2 x tp2 | 1 | 790 | 200 | 600 | 25.0 | 40.0 | 0/450 |" in text
    assert "| 32 | 64=1 | 2 x tp2 | 0 | — | — | — | — | — | — |" in text  # a level it never measured
    assert "| 64 | 64=1 | 2 x tp2 | 1 | 3,040 |" in text


def test_the_switch_check_runs_only_after_the_sleep_verdict(tmp_path):
    mod = _script()
    assert mod.switch_gate(tmp_path) == "the sleep/wake check left no verdict"
    _write(tmp_path / "sleep-wake.json", {"verdict": "restart"})
    assert mod.switch_gate(tmp_path) == "the sleep/wake check said 'restart'"
    _write(tmp_path / "sleep-wake.json", {"verdict": "sleep"})
    assert mod.switch_gate(tmp_path) is None
    labels = [s.label for s in mod.build_plan(mod.Params(switch_cycles=0), levels=LEVELS, needs=NEEDS)]
    assert "switch-check" not in labels and "sleep-wake" in labels


def test_the_switch_table_shows_every_switch_and_the_first_tokens_after_it(tmp_path):
    mod = _script()
    p = mod.Params()
    steps = mod.build_plan(p, out=str(tmp_path), levels=LEVELS, needs=NEEDS)
    sw = lambda c, a, b, gap, ok: {"cycle": c, "from": a, "to": b, "gap_s": gap, "ok": ok, "steps_s": {  # noqa: E731
        "stop": 0.0, "drain": 2.0, "reset": 0.05, "sleep": 1.5, "wake": gap - 4.0, "canary": 0.45}}
    _write(tmp_path / "switch.json", {
        "verdict": "switch failed", "reason": "cycle 1, heavy->light: the gap was 16.0 s, over 15 s",
        "switches": [sw(1, "light", "heavy", 9.0, True), sw(1, "heavy", "light", 16.0, False)],
        "phases": [{"first_ttft_max_s": 0.2, "steady_ttft_p50_s": 0.1},
                   {"first_ttft_max_s": 1.75, "steady_ttft_p50_s": 0.3},
                   {"first_ttft_max_s": 0.9, "steady_ttft_p50_s": 0.12}],
        "gap_s": {"max": 16.0, "median": 12.5}, "creep_mib": 40.0, "creeps": False,
        "host_memory_peak": {"source": "rss", "gib": 48.2},
        "light_sizing": {"util": 0.9, "kv_cache_memory_bytes": 64 * 2**30}})
    summary = mod.summarize(tmp_path, p, steps, {"switch-check": 1})
    assert summary["switch"]["switches"][1]["first_ttft_max_s"] == 0.9  # the load after the second switch

    text = mod.tables(summary)
    assert "## g. Scripted switch: switch failed" in text and "the gap was 16.0 s, over 15 s" in text
    assert "| 1 | light -> heavy | 9.00 | 2.00 | 0.05 | 1.50 | 5.00 | 0.45 | yes | 1.75 | 0.30 |" in text
    assert "| 1 | heavy -> light | 16.00 | 2.00 | 0.05 | 1.50 | 12.00 | 0.45 | no | 0.90 | 0.12 |" in text
    assert "Leftover across cycles: steady (40 MiB). Host memory peak: 48.2 GiB (rss)" in text
    assert "--gpu-memory-utilization 0.90, KV cache 64.0 GiB" in text

    skipped = mod.summarize(tmp_path / "none", p, steps, {"switch-check": None},
                            skipped={"switch-check": "the sleep/wake check said 'restart'"})
    text = mod.tables(skipped)
    assert "## g. Scripted switch: not run" in text and "Not run: the sleep/wake check said 'restart'." in text
    assert "switch-check (code" not in text


def test_a_run_with_nothing_measured_still_gets_its_tables(tmp_path):
    mod = _script()
    p = mod.Params()
    steps = mod.build_plan(p, out=str(tmp_path), levels=LEVELS, needs=NEEDS)
    summary = mod.summarize(tmp_path, p, steps, {"sleep-wake": 124, "calibrate": 1, "sched-fifo": None})
    text = mod.tables(summary)
    assert "## a. Sleep/wake check: not run" in text and "the check left no result" in text
    assert "| fifo | 0 | — | — | — | — | — | — | — | — | — |" in text
    assert "sleep-wake (code 124), calibrate (code 1)" in text and "sched-fifo (code" not in text


def test_a_profile_is_found_in_a_file_or_under_a_run_directory(tmp_path):
    mod = _script()
    profiles = tmp_path / "run" / "rigtune-home" / "profiles" / "vllm"
    profiles.mkdir(parents=True)
    _write(profiles / "single.json", {"layout": None, "config": {"tp": 1}})
    _write(profiles / "auto.json", {"layout": "auto", "replicas": 2, "config": {"tp": 2, "batch": 128}})
    _write(tmp_path / "run" / "rigtune.json", {"layout": "auto"})  # a result, not under profiles/: never taken

    path, data = mod.resolve_profile(tmp_path / "run")
    assert path == profiles / "auto.json" and mod.pick_of(path, data)["replicas"] == 2
    assert mod.resolve_profile(profiles / "single.json")[0] == profiles / "single.json"
    assert mod.resolve_profile(tmp_path / "nowhere") == (None, {})
    assert mod.pick_of(None, {}) == {}


def test_results_are_written_beside_the_other_sessions(tmp_path):
    mod = _script()
    p = mod.Params(name="p4-test")
    summary = mod.summarize(tmp_path, p, mod.build_plan(p, levels=LEVELS, needs=NEEDS), {})
    files = mod.write_local(summary, repo=tmp_path)
    assert files[0] == tmp_path / "modal_p4-test.json"
    assert files[1] == tmp_path / "benchmarks" / "sessions" / "2026-12" / "p4-test" / "summary.json"
    assert json.loads(files[1].read_text(encoding="utf-8"))["name"] == "p4-test"
    assert files[2].read_text(encoding="utf-8").startswith("# Phase 4: Qwen/Qwen3-8B on 4 GPUs")


def test_the_layout_explain_names_is_read_without_its_score_over_the_mix():
    mod = _script()
    for line in ("  2 replicas of tp=2, batch 512: 100% (8: 100%)  <- served for this mix",
                 "2 replicas of tp=2, batch 512: 81% (8: 77%, 64: 98%)  <- served for this mix",
                 "  2 replicas of tp=2, batch 512: 93% (8: 100%, 64: 0%), missed the limits at 64  <- served"):
        assert mod.explained_layout(line) == "2 replicas of tp=2, batch 512"


def test_the_agents_wait_longer_than_the_servers_queue_holds_them():
    mod = _script()
    p = mod.Params()
    sched = [s for s in mod.build_plan(p, levels=[8, 32, 64]) if s.kind == "sched"]
    assert sched
    for s in sched:
        queue = float(s.server[s.server.index("--queue-timeout") + 1])
        for _, _, cmd in s.measures:
            assert float(cmd[cmd.index("--timeout") + 1]) > queue


SHAREGPT_NEEDS = {"plain:8": 192, "plain:64": 1536, "plain:8,32,64": 4608}  # phase4_facts --dataset sharegpt


def test_a_fast_sharegpt_run_on_qwen4_checks_the_engine_first_and_trusts_the_models_code_everywhere():
    mod = _script()
    p = mod.Params(model="Qwen/Qwen4-35B-A3B-FP8", dataset="sharegpt", smoke=True, trust_remote_code=True,
                   vllm_image="qwen4", sched_traces=0, sleep_tp="", switch_cycles=0, layout_mixes="")
    steps = mod.build_plan(p, py="py", out="/o", levels=LEVELS, needs=SHAREGPT_NEEDS)
    by = {s.label: s for s in steps}
    assert [s.label for s in steps] == ["smoke", "trace-s0", "trace-s1", "trace-s2", "trace-s3", "calibrate",
                                        "ramp-rigtune", "ramp-stock-tp", "ramp-stock-dp"]
    assert by["smoke"].kind == "smoke" and by["smoke"].server == by["ramp-stock-tp"].server
    # ShareGPT's blocks, one seed each: calibration's sized by the preset's own levels, each phase's by its level
    traces = {s.label: s.cmd for s in steps if s.kind == "trace"}
    assert all(c[1] == "/src/bench/make_sharegpt_sessions.py" for c in traces.values())
    assert [(_flag(c, "--seed"), _flag(c, "-n")) for c in traces.values()] == [
        ("0", "4608"), ("1", "192"), ("2", "1536"), ("3", "192")]
    assert _flag(by["calibrate"].cmd, "--workload-file") == "/o/sharegpt-s0-n4608.jsonl"
    assert [_files(c) for _, _, c in by["ramp-rigtune"].measures] == [
        ["/o/sharegpt-s1-n192.jsonl"], ["/o/sharegpt-s2-n1536.jsonl"], ["/o/sharegpt-s3-n192.jsonl"]]
    # every command that loads the model or its tokenizer trusts its code; the traces load neither
    loads = [by["calibrate"].cmd] + [s.server for s in steps if s.server] + [
        c for s in steps for _, _, c in s.measures]
    assert len(loads) == 1 + 4 + 9 and all("--trust-remote-code" in c for c in loads)
    assert not any("--trust-remote-code" in c for c in traces.values())
    assert mod.measurement_groups(p) == [((8,), False), ((64,), False)]


def test_without_its_own_options_the_run_trusts_no_code_and_starts_no_smoke_test():
    mod = _script()
    steps = mod.build_plan(mod.Params(), py="py", out="/o", levels=LEVELS, needs=NEEDS)
    assert "smoke" not in [s.label for s in steps]
    cmds = [s.cmd for s in steps] + [s.server for s in steps] + [c for s in steps for _, _, c in s.measures]
    assert not any("--trust-remote-code" in c for c in cmds)


def test_no_scheduler_traces_skips_the_scheduler_arm_and_its_traces():
    mod = _script()
    p = mod.Params(sched_traces=0)
    labels = [s.label for s in mod.build_plan(p, py="py", out="/o", levels=LEVELS, needs=NEEDS)]
    assert not any(x.startswith("sched-") for x in labels)
    assert labels[:4] == ["trace-s0", "trace-s1", "trace-s2", "trace-s3"]  # calibration's, then the ramp's three
    assert ((64,), True) not in mod.measurement_groups(p)
    assert ((64,), True) in mod.measurement_groups(mod.Params())


def test_the_dry_run_reads_switches_as_switches():
    mod = _script()
    assert mod.parse([]).smoke is False and mod.parse(["--smoke"]).smoke is True
    assert mod.parse(["--smoke", "--no-smoke"]).smoke is False
    assert mod.parse(["--trust-remote-code", "--vllm-image", "qwen4"]).vllm_image == "qwen4"
