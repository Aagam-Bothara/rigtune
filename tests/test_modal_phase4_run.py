"""benchmarks/modal_phase4.py's run in the container, driven through fake operations: every command the plan holds is
"run" by writing what the real one would write, so resuming, the gate on the switch check, cleanup and the flood's
lifecycle can be checked without Modal, a GPU or a server."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVELS = (8, 32, 64)
NEEDS = {"finish:64": 640, "plain:8": 32, "plain:64": 256, "finish:8,32,64": 1920}


def _script():
    spec = importlib.util.spec_from_file_location("modal_phase4", ROOT / "benchmarks" / "modal_phase4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _flag(cmd, name, default=None):
    return cmd[cmd.index(name) + 1] if name in cmd else default


class FakeProc:
    def __init__(self, cmd, on_exit=None, hang=False):
        self.cmd, self.on_exit, self.hang = cmd, on_exit, hang
        self.pid, self.returncode, self.killed = 7000, None, False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            if self.hang:
                raise subprocess.TimeoutExpired(self.cmd, timeout)
            self.returncode = self.on_exit() if self.on_exit else 0
        return self.returncode


def _measure_result(cmd):
    levels = [int(x) for x in _flag(cmd, "--levels").split(",")]
    files = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--workload-file"] or [None]
    row = {"tok_s": 1000.0, "ttft_ms": 200.0, "ttft_p95_ms": 600.0, "prefix_reuse": 0.8, "failed": 0,
           "requests": 100, "task_p50_s": 20.0, "task_p95_s": 40.0, "tasks_done": 50, "tasks_unfinished": 0}
    return {"label": _flag(cmd, "--label"), "levels": levels,
            "runs": [{"repeat": k + 1, "file": f, "metrics": {"tok_s": 1000.0, "failed": 0, "requests": 100,
                                                              "by_concurrency": {str(lv): row for lv in levels}}}
                     for k, f in enumerate(files)]}


class FakeOps:
    """Each command writes what the real one writes; `calls` keeps what was run, in order."""

    py = "py"

    def __init__(self, out: Path, sleep_verdict="sleep", calibrate_code=0, ready_state="ready", flood_hangs=False):
        self.out, self.sleep_verdict, self.calibrate_code = out, sleep_verdict, calibrate_code
        self.ready_state, self.flood_hangs = ready_state, flood_hangs
        self.dead = set()  # measurements whose every request fails
        self.serves = {"8=1": "1 x tp4", "64=1": "2 x tp2"}  # what explain says each mix serves
        self.refused = {}  # mix -> the reason rigtune serve --traffic-mix gives as it exits with code 2
        self.calls, self.commits, self.killed = [], 0, []

    def commit(self):
        self.commits += 1

    def facts(self, p):
        self.calls.append(("facts", p.workload))
        return {"levels": list(LEVELS), "needs": NEEDS}

    def sleep(self, s):
        pass

    def run_trace(self, cmd):
        self.calls.append(("trace", _flag(cmd, "--seed")))
        Path(_flag(cmd, "--out")).write_text("{}\n", encoding="utf-8")

    def popen(self, cmd, log_path):
        log_path.write_text(" ".join(cmd) + "\n", encoding="utf-8")
        if cmd[1].endswith("background_flood.py"):
            self.calls.append(("flood", Path(_flag(cmd, "--out")).name))
            stop, out = Path(_flag(cmd, "--stop-file")), Path(_flag(cmd, "--out"))

            def finish():  # what background_flood.py does once its stop file is there
                out.write_text(json.dumps({"tok_s": 900.0, "latency_p95_s": 30.0, "ok": 40, "failed": 0,
                                           "refused_429": 2, "stopped_by_file": stop.exists()}), encoding="utf-8")
                self.calls.append(("flood-exit", stop.exists()))
                return 0

            return FakeProc(cmd, finish, hang=self.flood_hangs)
        self.calls.append(("server", " ".join(cmd[:2]), _flag(cmd, "--queue-order") or _flag(cmd, "--traffic-mix")))
        mix = _flag(cmd, "--traffic-mix")
        if mix in self.refused:  # typer's refusal, as rigtune serve prints it before it exits with code 2
            log_path.write_text("Usage: rigtune serve [OPTIONS] MODEL\nTry 'rigtune serve --help' for help.\n"
                                "+- Error --------------------------------+\n"
                                f"| Invalid value for '--traffic-mix': {self.refused[mix]} |\n"
                                "+----------------------------------------+\n", encoding="utf-8")
            proc = FakeProc(cmd)
            proc.returncode = 2
            return proc
        return FakeProc(cmd)

    def kill_group(self, proc, grace_s=30.0):
        proc.killed, proc.returncode = True, -9
        self.killed.append(proc.cmd[1])

    def run_group(self, cmd, timeout_s, log_path, grace_s=30.0):
        log_path.write_text("ran\n", encoding="utf-8")
        script = cmd[1]
        if script.endswith("sleep_wake_check.py"):
            self.calls.append(("sleep-wake",))
            Path(_flag(cmd, "--out")).write_text(json.dumps({"verdict": self.sleep_verdict, "reason": "fake",
                                                             "runs": {}}), encoding="utf-8")
            return 0 if self.sleep_verdict == "sleep" else 1
        if script.endswith("switch_check.py"):
            self.calls.append(("switch",))
            Path(_flag(cmd, "--out")).write_text(json.dumps({"verdict": "switch ok", "reason": "fake",
                                                             "switches": [], "phases": []}), encoding="utf-8")
            return 0
        if cmd[:2] == ["rigtune", "recalibrate"]:
            self.calls.append(("calibrate",))
            summary = self.out / "summary.json"  # none yet when calibration is the first step
            self.summary_before_calibrate = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None
            profiles = self.out / "rigtune-home" / "profiles"
            profiles.mkdir(parents=True, exist_ok=True)
            (profiles / "auto.json").write_text(json.dumps({"layout": "auto", "replicas": 2, "config": {"tp": 2}}),
                                                encoding="utf-8")
            return self.calibrate_code
        if cmd[:2] == ["rigtune", "explain"]:
            mix = _flag(cmd, "--traffic-mix")
            self.calls.append(("explain", mix))
            level = mix.split("=")[0]  # as rigtune explain prints it: the score differs from mix to mix
            log_path.write_text(f"for the traffic mix {mix}, each layout's share of the best at each level, "
                                f"weighted:\n  {self.serves[mix]}: 100% ({level}: 100%)  <- served for this mix\n"
                                f"  other: 80% ({level}: 80%)\n", encoding="utf-8")
            return 0
        if script.endswith("measure_endpoint.py"):
            label = _flag(cmd, "--label")
            self.calls.append(("measure", label))
            result = _measure_result(cmd)
            if label in self.dead:  # the server refused every request
                for run in result["runs"]:
                    run["metrics"].update(failed=100, requests=100)
            Path(_flag(cmd, "--out")).write_text(json.dumps(result), encoding="utf-8")
            return 1 if label in self.dead else 0
        raise AssertionError(f"no fake for {cmd}")

    def kill_gpu_processes(self):
        self.calls.append(("cleanup",))

    def gpus_free(self, ports, timeout_s=180.0):
        return True

    def ready(self, proc, deadline):
        return f"exited with code {proc.returncode}" if proc.returncode is not None else self.ready_state

    def fetch(self, path, dest):
        self.calls.append(("fetch", path))
        dest.write_text(json.dumps({"status": 200, "body": {"classes": {}, "config": {"tp": 2}}}), encoding="utf-8")


SMALL = dict(sched_traces=1, contenders="rigtune,stock-tp", layout_mixes="8=1", switch_cycles=1)


def _run(mod, tmp_path, **kw):
    p = mod.Params(**{**SMALL, **kw.pop("params", {})})
    out = tmp_path / "runs" / p.name
    ops = FakeOps(out, **kw)
    return mod.Runner(p, out, ops).run(), ops, out


def test_a_whole_run_writes_every_result_and_its_summary(tmp_path, capsys):
    mod = _script()
    summary, ops, out = _run(mod, tmp_path)

    kinds = [c[0] for c in ops.calls if c[0] not in ("cleanup", "trace", "facts")]
    assert kinds[:3] == ["sleep-wake", "switch", "calibrate"]  # a and g need no calibration, so they come first
    assert ("server", "rigtune serve", "fifo") in ops.calls and ("server", "rigtune serve", "priority") in ops.calls
    assert summary["codes"] == {"sleep-wake": 0, "switch-check": 0, "calibrate": 0, "sched-fifo": 0,
                                "sched-priority": 0, "sched-priority-share1": 0, "ramp-rigtune": 0, "ramp-stock-tp": 0,
                                "explain-layout-8-1": 0, "layout-8-1": 0}
    assert summary["scheduler"]["fifo"]["flood_tok_s"] == 900.0 and summary["scheduler"]["fifo"]["repeats"] == 1
    assert summary["switch"]["verdict"] == "switch ok" and summary["rigtune_pick"]["replicas"] == 2
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["codes"] == summary["codes"]
    assert (out / "summary.md").read_text(encoding="utf-8").startswith("# Phase 4")
    assert all((out / f"{label}.done").read_text() == "0" for label in summary["codes"])
    # Every step that holds the GPUs starts and ends with a cleanup of whatever an earlier one left.
    for i, call in enumerate(ops.calls):
        if call[0] in ("sleep-wake", "switch", "calibrate"):
            assert ops.calls[i - 1] == ("cleanup",) and ops.calls[i + 1] == ("cleanup",)
    assert ops.killed.count("serve") == 6  # every server stopped: 3 scheduler runs, 2 ramps, 1 layout
    assert "fifo against priority-share1: the queue order alone" in mod.tables(summary)
    assert ops.commits >= len(summary["codes"])


def test_the_run_never_imports_rigtune_where_modals_python_has_none(tmp_path, monkeypatch):
    """In the container the harness runs on Modal's own Python, which has no rigtune: the plan, its rendering with
    the reused-profile warning (which prices a calibration) and the summary must do without it."""
    mod = _script()
    for name in [n for n in sys.modules if n == "rigtune" or n.startswith("rigtune.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "rigtune", None)  # any import of it now fails

    summary, ops, _ = _run(mod, tmp_path / "a")
    assert summary["codes"]["calibrate"] == 0 and ("facts", "long-concurrent") in ops.calls
    profiles = tmp_path / "reused" / "rigtune-home" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "p.json").write_text(json.dumps({"layout": "auto", "config": {"tp": 2}}), encoding="utf-8")
    summary, _, _ = _run(mod, tmp_path / "b", params={"profile": str(tmp_path / "reused")})
    assert summary["warnings"] and summary["codes"]["layout-8-1"] == 0 and "calibrate" not in summary["codes"]


def test_the_facts_script_gives_the_presets_levels_and_the_traces_sizes(capsys):
    spec = importlib.util.spec_from_file_location("phase4_facts", ROOT / "benchmarks" / "phase4_facts.py")
    facts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(facts)
    assert facts.main(["--workload", "long-concurrent", "--need", "finish:64", "--need", "plain:8"]) == 0
    # At 64 users finish mode asks for 320 sessions (128 for the turn budget, and fillers while the last finish),
    # and each level and its re-measure are dealt a share of their own: twice that.
    # The preset's own levels' need comes too: a ShareGPT calibration trace is sized by it.
    assert json.loads(capsys.readouterr().out) == {"levels": [8, 32, 64], "needs": {
        "finish:64": 640, "plain:8": 32, "plain:8,32,64": 768}}
    # ShareGPT's conversations are taken as one turn each, the fewest one kept has: an agent session's six times
    assert facts.main(["--workload", "long-concurrent", "--need", "plain:8", "--dataset", "sharegpt"]) == 0
    assert json.loads(capsys.readouterr().out)["needs"] == {"plain:8": 192, "plain:8,32,64": 4608}


def test_the_summary_is_written_after_every_step_not_only_at_the_end(tmp_path):
    mod = _script()
    _, ops, _ = _run(mod, tmp_path)
    assert ops.summary_before_calibrate["codes"] == {"sleep-wake": 0, "switch-check": 0}  # a run cut off keeps them


def test_a_run_whose_volume_commits_fail_still_finishes(tmp_path, capsys):
    mod = _script()
    p = mod.Params(**SMALL)
    out = tmp_path / "runs" / p.name
    ops = FakeOps(out)

    def broken():
        raise OSError("volume unavailable")

    ops.commit = broken
    summary = mod.Runner(p, out, ops).run()
    assert summary["codes"]["layout-8-1"] == 0 and (out / "layout-8-1.done").exists()
    assert "commit failed: volume unavailable" in capsys.readouterr().out


def test_a_command_that_hangs_or_is_missing_never_hangs_the_cleanup(monkeypatch):
    mod = _script()
    hung = [sys.executable, "-c", "import time; time.sleep(30)"]
    assert mod.ContainerOps.quick(hung, timeout_s=0.5) == ""  # killed at its timeout, not waited for
    assert mod.ContainerOps.quick(["no-such-command-on-this-machine"]) == ""
    ops = mod.ContainerOps(volume=None, env={}, py="py", ready_minutes=1.0)
    monkeypatch.setattr(mod.ContainerOps, "quick", staticmethod(lambda cmd, timeout_s=60.0: ""))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    assert ops.gpus_free([], timeout_s=0.05) is False  # no reading: not free, and no hang
    ops.kill_gpu_processes()  # nothing listed, nothing matched: returns


def test_the_cleanup_picks_every_leftover_of_the_run_and_nothing_else():
    mod = _script()
    procs = {
        1: "/sbin/init",
        10: "/usr/local/bin/python -u /root/modal_phase4.py",  # the harness: spared as an ancestor
        11: "/usr/bin/python3 -c import sys; sys.argv[0] = 'rigtune'; from rigtune.cli import main; main() serve "
            "Qwen/Qwen3-8B --profile /vol/p.json --port 9100",
        12: "/usr/bin/python3 /usr/local/bin/vllm serve Qwen/Qwen3-8B --port 9100",
        13: "VLLM::EngineCore", 14: "VLLM::Worker_TP0", 15: "VLLM::DPCoordinator",
        16: "/usr/bin/python3 /src/bench/background_flood.py --url http://127.0.0.1:9100",
        17: "/usr/bin/python3 /src/bench/measure_endpoint.py --label sched-fifo",
        18: "sshd: root@notty",
        19: "/usr/bin/python3 -m some.tool",  # only nvidia-smi says it holds a GPU
        20: "bash -c sleep 100",
    }
    assert mod.cleanup_targets(procs, gpu_pids=[19, 20, 4242], spare=[10, 1]) == [11, 12, 13, 14, 15, 16, 17, 19]
    # 20 holds a GPU but is not ours; 4242 is a pid of the host's that this container cannot see.


def test_the_cleanup_finds_sglangs_processes_too():
    """SGLang's server, its router's combined launcher (whose workers each take a process group of their own, out of
    reach of the launcher's), and the titles they give their processes."""
    mod = _script()
    procs = {20: "/usr/local/bin/python -m sglang.launch_server --model-path m --tp-size 4",
             21: "sglang::scheduler_TP0", 22: "sglang::detokenizer",
             23: "/usr/local/bin/python -m sglang_router.launch_server --model-path m --dp-size 4",
             24: "/usr/local/bin/python -u /root/modal_phase4_sglang.py", 25: "sshd: root@notty"}
    assert mod.cleanup_targets(procs, [], spare=[24]) == [20, 21, 22, 23]


def test_proc_is_read_and_the_harness_and_its_ancestors_are_found(tmp_path):
    mod = _script()
    for pid, cmdline, stat in ((123, b"python3\0-u\0harness.py\0", "123 (python3) S 45 123 123"),
                               (45, b"bash\0", "45 (bash (login)) S 1 45 45"), (1, b"init\0", "1 (init) S 0 1 1")):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(cmdline)
        (tmp_path / str(pid) / "stat").write_text(stat, encoding="ascii")
    (tmp_path / "self").mkdir()
    assert mod.read_proc(str(tmp_path)) == {123: "python3 -u harness.py", 45: "bash", 1: "init"}
    assert mod.ancestors(123, str(tmp_path)) == [123, 45, 1]
    assert mod.read_proc(str(tmp_path / "missing")) == {}


def test_the_flood_is_killed_when_a_measurement_breaks(tmp_path):
    mod = _script()
    s = mod.Step("sched-fifo", "sched", "t", 1.0, 1.0, server=["x"], flood=["flood"],
                 flood_stop=str(tmp_path / "stop"), measures=[("sched-fifo", (64,), ["measure"])])
    flood, killed = FakeProc(["flood"]), []

    def measure(label, cmd):
        raise KeyboardInterrupt  # what a stop of the run looks like mid-measurement

    try:
        mod.run_beside_flood(s, lambda: flood, measure, lambda label: 0, killed.append, {}, sleep=lambda x: None)
    except KeyboardInterrupt:
        pass
    assert killed == [flood]


def test_every_port_the_engines_take_is_checked_free():
    mod = _script()
    assert mod.ports_used(mod.Params()) == [9100, 9200, 9201, 9202, 9203, 9300, 9301, 9302]
    assert mod.ports_used(mod.Params(sleep_tp="")) == [9100, 9300, 9301, 9302]


def test_kill_group_ends_a_real_process_tree(tmp_path):
    import os
    import time

    import psutil

    mod = _script()
    pid_file = tmp_path / "worker.pid"
    code = ("import subprocess, sys, time\n"
            "w = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(w.pid))\n"
            "time.sleep(120)\n")
    ops = mod.ContainerOps(volume=None, env=dict(os.environ), py=sys.executable, ready_minutes=1.0)
    proc = ops.popen([sys.executable, "-c", code], tmp_path / "server.log")
    deadline = time.monotonic() + 30
    while not (pid_file.exists() and pid_file.read_text().strip()) and time.monotonic() < deadline:
        time.sleep(0.05)
    worker = int(pid_file.read_text())
    mod.kill_group(proc, grace_s=5.0)

    def gone(pid):
        try:
            return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True

    deadline = time.monotonic() + 10
    while not gone(worker) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.poll() is not None and gone(worker)


def test_a_step_stops_measuring_once_a_repeat_has_every_request_fail(tmp_path):
    mod = _script()
    p = mod.Params(**SMALL)
    out = tmp_path / "runs" / p.name
    ops = FakeOps(out)
    ops.dead = {"ramp-stock-tp-p1-8"}
    summary = mod.Runner(p, out, ops).run()

    assert ("measure", "ramp-stock-tp-p2-64") not in ops.calls and ("measure", "ramp-rigtune-p2-64") in ops.calls
    assert summary["codes"]["ramp-stock-tp"] == 7
    assert summary["cut_short"] == {"ramp-stock-tp": "after ramp-stock-tp-p1-8: every request of repeat 1 failed "
                                                     "(100/100); not run: ramp-stock-tp-p2-64, ramp-stock-tp-p3-8"}
    assert "ramp-stock-tp stopped measuring after ramp-stock-tp-p1-8" in mod.tables(summary)


def test_a_measurement_that_found_no_server_is_told_apart():
    mod = _script()
    ok = {"runs": [{"repeat": 1, "metrics": {"requests": 50, "failed": 49}}]}
    assert mod.measurement_dead(ok, 1) is None  # a struggling server is measured, not skipped
    assert mod.measurement_dead(None, 2) == "it wrote no result (exit code 2)"
    assert mod.measurement_dead({"runs": [{"repeat": 2, "metrics": {"requests": 0, "failed": 0}}]}, 1) == (
        "repeat 2 sent no request")


def test_a_run_started_again_picks_up_where_it_stopped(tmp_path):
    mod = _script()
    first, _, out = _run(mod, tmp_path)
    p = mod.Params(**SMALL)
    again = FakeOps(out)
    second = mod.Runner(p, out, again).run()
    # Nothing is run twice (traces, checks, servers); only the preset's levels are asked again, which is cheap.
    assert [c for c in again.calls if c[0] != "cleanup"] == [("facts", "long-concurrent")]
    assert second["codes"] == first["codes"] and second["scheduler"] == first["scheduler"]


def test_a_params_json_written_before_a_setting_existed_resumes_with_its_default(tmp_path):
    """A run in flight wrote its params.json with the settings of its day: a restart from a newer tree, which has a
    setting more, must take the missing one at its default rather than refuse the run."""
    from dataclasses import asdict

    mod = _script()
    p = mod.Params(**SMALL)
    out = tmp_path / "runs" / p.name
    out.mkdir(parents=True)
    old = {k: v for k, v in asdict(p).items() if k != "switch_load_seconds"}
    (out / "params.json").write_text(json.dumps({**old, "sources": ["9ed8a5c"]}), encoding="utf-8")
    mod.Runner(p, out, FakeOps(out)).run()  # not refused
    recorded = json.loads((out / "params.json").read_text(encoding="utf-8"))
    assert recorded["switch_load_seconds"] == p.switch_load_seconds and recorded["sources"] == ["9ed8a5c"]


def test_a_run_with_other_settings_in_the_same_directory_is_refused(tmp_path):
    mod = _script()
    _, _, out = _run(mod, tmp_path)
    try:
        mod.Runner(mod.Params(**{**SMALL, "max_in_flight": 40}), out, FakeOps(out)).run()
    except RuntimeError as exc:
        assert "holds a run with other settings" in str(exc)
    else:
        raise AssertionError("a run with other settings was resumed")


def test_the_switch_check_is_not_run_unless_the_sleep_check_said_sleep(tmp_path):
    mod = _script()
    summary, ops, _ = _run(mod, tmp_path, sleep_verdict="restart")
    assert ("switch",) not in ops.calls and summary["codes"]["switch-check"] is None
    assert summary["skipped"] == {"switch-check": "the sleep/wake check said 'restart'"}
    assert "Not run: the sleep/wake check said 'restart'." in mod.tables(summary)


def test_the_flood_starts_before_the_agents_and_stops_at_its_file_after_them(tmp_path):
    mod = _script()
    _, ops, out = _run(mod, tmp_path)
    for order in ("fifo", "priority"):
        flood = ops.calls.index(("flood", f"sched-{order}-flood.json"))
        measure = ops.calls.index(("measure", f"sched-{order}"))
        assert flood < measure < ops.calls.index(("flood-exit", True), flood)
        timing = json.loads((out / f"sched-{order}-timing.json").read_text(encoding="utf-8"))
        assert timing["flood_code"] == 0 and timing["server"] == "ready"
        assert ops.calls.index(("fetch", "/rigtune/scheduler"), measure)


def test_a_flood_that_hangs_is_killed_and_its_step_fails(tmp_path):
    mod = _script()
    summary, ops, _ = _run(mod, tmp_path, flood_hangs=True)
    assert summary["codes"]["sched-fifo"] == 124
    assert ops.killed.count("/src/bench/background_flood.py") == 3  # one flood per scheduler run


def test_nothing_is_served_from_a_calibration_that_failed(tmp_path):
    """It still left a profile, as a calibration cut off at its limit can: not served as if it were the pick."""
    mod = _script()
    summary, ops, _ = _run(mod, tmp_path, calibrate_code=124)
    assert summary["codes"]["calibrate"] == 124 and summary["profile"] is None
    for label in ("sched-fifo", "sched-priority", "sched-priority-share1", "ramp-rigtune", "layout-8-1"):
        assert summary["codes"][label] is None and summary["skipped"][label] == "calibration failed (code 124)"
    assert not [c for c in ops.calls if c[0] == "server" and c[1] == "rigtune serve"]
    assert summary["codes"]["ramp-stock-tp"] == 0  # stock vLLM needs no calibration
    assert "Not run: sched-fifo (calibration failed (code 124)); sched-priority" in mod.tables(summary)


def test_retry_failed_runs_again_only_the_steps_that_timed_out_or_never_got_ready(tmp_path):
    mod = _script()
    first, _, out = _run(mod, tmp_path, ready_state="not ready after 15 min")
    assert first["codes"]["sched-fifo"] == 3 and first["codes"]["calibrate"] == 0
    p = mod.Params(**SMALL)

    kept = FakeOps(out)
    assert mod.Runner(p, out, kept).run()["codes"]["sched-fifo"] == 3  # a plain restart keeps what ended
    assert not [c for c in kept.calls if c[0] == "server"]

    again = FakeOps(out)
    second = mod.Runner(p, out, again, retry_failed=True).run()
    assert all(second["codes"][label] == 0 for label in ("sched-fifo", "ramp-stock-tp", "layout-8-1"))
    assert ("calibrate",) not in again.calls and ("sleep-wake",) not in again.calls  # code 0: not run again


def test_a_mix_that_serves_a_layout_already_measured_is_measured_once(tmp_path):
    mod = _script()
    p = mod.Params(**{**SMALL, "layout_mixes": "8=1;64=1"})
    out = tmp_path / "runs" / p.name
    ops = FakeOps(out)
    ops.serves = {"8=1": "2 x tp2", "64=1": "2 x tp2"}
    summary = mod.Runner(p, out, ops).run()

    assert [c for c in ops.calls if c[0] == "explain"] == [("explain", "8=1"), ("explain", "64=1")]
    assert ("measure", "layout-8-1") in ops.calls and ("measure", "layout-64-1") not in ops.calls
    assert summary["codes"]["layout-64-1"] is None and summary["skipped"]["layout-64-1"] == (
        "--traffic-mix 8=1 serves the same layout (2 x tp2): measured once, there")
    assert "- --traffic-mix 64=1, explain: 2 x tp2" in mod.tables(summary)


def test_a_mix_rigtune_serve_refuses_is_the_arms_result_not_a_crash(tmp_path):
    mod = _script()
    p = mod.Params(**{**SMALL, "layout_mixes": "8=1;64=1"})
    out = tmp_path / "runs" / p.name
    ops = FakeOps(out)
    ops.refused = {"8=1": "calibration's pick has no level 8 of the mix"}
    summary = mod.Runner(p, out, ops).run()

    assert summary["codes"]["layout-8-1"] == 3 and summary["codes"]["layout-64-1"] == 0
    assert summary["layout"]["8=1"]["not_served"] == ("Invalid value for '--traffic-mix': calibration's pick has no "
                                                      "level 8 of the mix")
    assert "- --traffic-mix 8=1 was not served: Invalid value for '--traffic-mix'" in mod.tables(summary)


def test_a_server_that_never_gets_ready_is_stopped_and_not_measured(tmp_path):
    mod = _script()
    summary, ops, _ = _run(mod, tmp_path, ready_state="exited with code 2")
    assert all(summary["codes"][label] == 3 for label in ("sched-fifo", "ramp-rigtune", "layout-8-1"))
    assert not [c for c in ops.calls if c[0] in ("measure", "flood")]
    assert ops.killed.count("serve") == 6  # each started server is stopped all the same
