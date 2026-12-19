"""Offline safety checks for the 0.8 pilot's Modal orchestration. No Modal account, GPU or network needed."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import gpu08 as g


@pytest.mark.parametrize("kind,cost,seconds", [("pilot", 10.992996, 8100), ("moe", 3.8271912, 2820)])
def test_caps_and_costs_match_the_plan(kind, cost, seconds):
    # Modal list rates: $0.000942 + 10 x $0.0000131 + 128 x $0.00000222 = $0.00135716/s; 135 min $10.99, 47 min $3.83.
    plan = g.PLANS[kind]
    assert plan.rate() == pytest.approx(0.00135716)
    assert plan.cost(plan.hours) == pytest.approx(cost)
    assert round(plan.cost(plan.hours), 2) == {"pilot": 10.99, "moe": 3.83}[kind]
    opts = plan.options(plan.hours)
    assert opts["timeout"] == seconds and opts["retries"] == 0 and opts["single_use_containers"]
    assert opts["gpu"] == "RTX-PRO-6000" and opts["cpu"] == (10, 10) and opts["memory"] == (128 * 1024,) * 2
    assert opts["max_containers"] == 1


def test_the_whole_pilot_at_its_caps():
    assert round(sum(p.cost(p.hours) for p in g.PLANS.values()), 2) == 14.82


@pytest.mark.parametrize("args", [[], ["--dry-run", "--execute"], ["--execute", "--hours", "nan"],
                                  ["--execute", "--hours", "-1"], ["--execute", "--hours", "3"],
                                  ["--execute", "--hours", "0.001"], ["--execute", "--fault", "timeout"],
                                  ["--dry-run", "--fault", "no-such-fault"]])
def test_bad_limits_and_ambiguous_invocations_cannot_reach_modal(monkeypatch, args):
    monkeypatch.setitem(sys.modules, "modal", None)
    with pytest.raises(SystemExit) as err:
        g.main("pilot", None, args)
    assert err.value.code == 2


def test_dry_run_uses_no_modal_no_secret_and_a_private_home(monkeypatch, capsys):
    import os

    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.setenv("RIGTUNE_HOME", "user-home")
    seen = []

    def fake(job):
        seen.append(job.fault)
        assert job.dry and 0 < job.left() <= 8100
        assert "HF_TOKEN" not in job.env and os.environ["RIGTUNE_HOME"] == str(job.out / "home")
        assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["RIGTUNE_ENGINE_PROBE"] == "off"
        job.save({"a": 1})
        assert json.loads((job.out / "progress.json").read_text()) == {"a": 1}
        return {"status": "PASS", "summary": "stand-in"}

    assert g.main("pilot", fake, ["--dry-run"]) == 0
    assert g.main("pilot", fake, ["--dry-run", "--fault", "timeout"]) == 0
    assert seen == [None, "timeout"]
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "USD 10.99" in out and "stand-in" in out


def test_snapshots_keep_results_and_drop_secrets_weights_and_partial_lines(tmp_path):
    raw, safe = tmp_path / "raw", tmp_path / "safe"
    (raw / "nested").mkdir(parents=True)
    who, value = "private-lab", "hf_" + "abc123" * 6
    (raw / "nested" / "engine.log").write_text(f"public\n{who}/repo\n{value}\nAuthorization: Bearer x1234567\n",
                                               encoding="utf8")
    (raw / "result.json").write_text(json.dumps({"ok": True, "owner": who, "hf_token": "pw"}))
    (raw / "weights.bin").write_bytes(b"x")
    (raw / "worker.log").write_text("line\npartial", encoding="utf8")
    g.snapshot(raw, safe, (who, value), final=False)
    log = (safe / "nested" / "engine.log").read_text()
    assert who not in log and value not in log and "x1234567" not in log
    assert json.loads((safe / "result.json").read_text())["owner"] == "[redacted]"
    assert not (safe / "weights.bin").exists() and (safe / "worker.log").read_text() == "line\n"


def test_an_expired_attempt_never_spawns(monkeypatch, tmp_path):
    monkeypatch.setattr(g.subprocess, "Popen", lambda *a, **kw: pytest.fail("started after cutoff"))
    summary = g.supervise("pilot", tmp_path, -1, lambda: None)
    assert summary["status"] == "INCONCLUSIVE"


def test_a_container_killed_mid_run_keeps_its_progress_and_fails(monkeypatch, tmp_path):
    # A worker that dies with SIGKILL's status after writing progress: no result, so FAIL, progress kept.
    code = ("import os,pathlib,sys; p=pathlib.Path(os.environ['RIGTUNE_JOB_OUT']);"
            "(p/'progress.json').write_text('{\"stage\": \"default search\"}'); sys.exit(137)")
    monkeypatch.setattr(g, "worker_cmd", lambda *a: [sys.executable, "-c", code])
    result = g.supervise("pilot", tmp_path, 90, lambda: None)
    assert result["status"] == "FAIL" and "137" in result["summary"]
    assert json.loads((tmp_path / "progress.json").read_text())["stage"] == "default search"
    assert json.loads((tmp_path / "summary.json").read_text()) == result


def test_the_deadline_stops_a_stalled_worker_and_keeps_partial_results(monkeypatch, tmp_path):
    monkeypatch.setattr(g, "GRACE", 0)
    code = ("import os,time,pathlib; "
            "pathlib.Path(os.environ['RIGTUNE_JOB_OUT'],'progress.json').write_text('{}'); time.sleep(120)")
    monkeypatch.setattr(g, "worker_cmd", lambda *a: [sys.executable, "-c", code])
    result = g.supervise("pilot", tmp_path, 2, lambda: None)
    assert result["status"] == "INCONCLUSIVE" and (tmp_path / "progress.json").exists()


def test_a_saved_result_must_agree_with_the_exit_code_and_is_scrubbed(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "dummy-secret")
    code = ("import json,os,pathlib; p=pathlib.Path(os.environ['RIGTUNE_JOB_OUT'],'result.json');"
            "p.write_text(json.dumps(dict(status='PASS',summary='dummy-secret')))")
    for rc in (0, 2):
        out = tmp_path / str(rc)
        out.mkdir()
        monkeypatch.setattr(g, "worker_cmd", lambda *a, rc=rc: [sys.executable, "-c", code + f";exit({rc})"])
        result = g.supervise("pilot", out, 90, lambda: None)
        assert result["status"] == ("PASS" if rc == 0 else "FAIL") and "dummy-secret" not in str(result)


def test_the_token_reaches_the_worker_for_downloads(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "dummy-secret")
    code = "import os,sys; sys.exit(0 if os.environ.get('HF_TOKEN')=='dummy-secret' else 3)"
    monkeypatch.setattr(g, "worker_cmd", lambda *a: [sys.executable, "-c", code])
    # Public model and dataset: the token only lifts download rate limits, and is scrubbed from everything saved.
    assert g.supervise("pilot", tmp_path, 90, lambda: None)["summary"] != "worker exited 3, see scanned logs"


def _fake_modal(registered, uploads, fetched="READY", calls=None):
    calls = [] if calls is None else calls

    class Image:
        def __getattr__(self, attr):
            def add(*args, **kwargs):
                if attr == "add_local_file":
                    uploads.append(Path(args[0]).name)
                return self
            return add

    class App:
        def __init__(self, *_):
            pass

        def function(self, **kw):
            def register(fn):
                registered.append((kw, fn))

                def remote(*a):
                    calls.append(("remote", fn.__name__))
                    return {"status": fetched, "summary": "fetch result"}

                def spawn(*a):
                    calls.append(("spawn", fn.__name__))
                    return SimpleNamespace(object_id="fc-123")

                return SimpleNamespace(remote=remote, spawn=spawn)
            return register

        def run(self, detach=False):
            calls.append(("run", detach))
            return nullcontext()

    return SimpleNamespace(App=App, Volume=Image(), Image=Image(), Secret=Image())


@pytest.mark.parametrize("kind", ["pilot", "moe"])
def test_launch_fetches_on_a_cpu_then_starts_one_capped_gpu_detached(monkeypatch, kind):
    registered, uploads, calls = [], [], []
    monkeypatch.setitem(sys.modules, "modal", _fake_modal(registered, uploads, calls=calls))
    result = g.launch(kind, g.PLANS[kind].hours, "fake")
    (cpu, fetch_fn), (gpu, run_fn) = registered
    assert "gpu" not in cpu and cpu["timeout"] == g.FETCH_S and cpu["retries"] == 0 and fetch_fn is g.fetch
    assert gpu["gpu"] == "RTX-PRO-6000" and gpu["timeout"] == g.PLANS[kind].seconds(g.PLANS[kind].hours)
    assert gpu["retries"] == 0 and run_fn is g.execute and "secrets" in gpu and not gpu.get("serialized")
    assert calls == [("run", True), ("remote", "fetch"), ("spawn", "execute")]
    assert result["status"] == "SUBMITTED" and result["call"] == "fc-123"
    assert {"gpu08.py", "modal_pilot08.py", "modal_moe08.py", "pilot08_labels.py",
            "pilot08_system.txt"} <= set(uploads)
    assert not any(name.endswith(".jsonl") for name in uploads)  # no report text is ever uploaded


def test_a_failed_fetch_never_starts_the_gpu(monkeypatch):
    registered, uploads, calls = [], [], []
    monkeypatch.setitem(sys.modules, "modal", _fake_modal(registered, uploads, fetched="FAIL", calls=calls))
    result = g.launch("pilot", g.PLANS["pilot"].hours, "fake")
    assert ("spawn", "execute") not in calls and result["status"] == "FAIL"


def test_the_fetch_and_the_start_up_allowance_are_in_the_worst_case():
    assert g.fetch_cost() == pytest.approx(1800 * (2 * .0000131 + 8 * .00000222))
    assert round(g.fetch_cost(), 2) == .08
    assert round(g.worst_case("pilot", g.PLANS["pilot"].hours), 2) == round(.0791 + 8700 * .00135716, 2) == 11.89
    assert round(g.worst_case("moe", 47 / 60), 2) == round(.0791 + 3420 * .00135716, 2) == 4.72


def test_a_moved_hub_revision_stops_before_anything_paid(monkeypatch, capsys):
    from benchmarks import modal_pilot08 as mp

    monkeypatch.setattr(g, "running_apps", lambda name: [])
    monkeypatch.setattr(mp, "precheck", lambda: "the model's Hub revision moved")
    monkeypatch.setattr(g, "launch", lambda *a: pytest.fail("launched with a moved revision"))
    assert g.main("pilot", None, ["--execute"]) == 1
    assert "NOT STARTED" in capsys.readouterr().out


def test_a_submitted_run_exits_zero_and_says_how_to_pull_and_stop_it(monkeypatch, capsys):
    from benchmarks import modal_pilot08 as mp

    monkeypatch.setattr(mp, "precheck", lambda: None)
    monkeypatch.setattr(g, "running_apps", lambda name: [])
    monkeypatch.setattr(g, "launch", lambda *a: {"status": "SUBMITTED", "call": "fc-1", "summary": "detached"})
    assert g.main("pilot", None, ["--execute"]) == 0
    out = capsys.readouterr().out
    assert "modal volume get" in out and "modal app stop" in out and "worst case" in out


@pytest.mark.parametrize("kind,fault,ok", [("pilot", "telemetry", True), ("pilot", "overrun", True),
                                           ("pilot", "table", False),
                                           ("moe", "table", True), ("moe", "telemetry", False)])
def test_each_run_offers_only_the_faults_its_stand_ins_rehearse(monkeypatch, kind, fault, ok):
    monkeypatch.setitem(sys.modules, "modal", None)
    if ok:
        assert g.main(kind, lambda job: {"status": "PASS", "summary": job.fault}, ["--dry-run", "--fault", fault]) == 0
    else:
        with pytest.raises(SystemExit) as err:
            g.main(kind, None, ["--dry-run", "--fault", fault])
        assert err.value.code == 2


def test_the_runs_clock_starts_in_the_container_not_at_submission(monkeypatch, tmp_path):
    seen = {}

    class Volume:
        @staticmethod
        def from_name(name):
            return SimpleNamespace(commit=lambda: None)

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Volume=Volume))
    monkeypatch.setattr(g, "Path", lambda *a: tmp_path / "vol" if a == ("/vol/runs",) else Path(*a))
    monkeypatch.setattr(g.os, "chdir", lambda path: None)
    monkeypatch.setattr(g, "supervise", lambda kind, out, seconds, commit: seen.setdefault("s", seconds) and {})
    g.execute("pilot", "f", 7500)
    assert 7499 < seen["s"] <= 7500  # the whole cap, however long the queue and container start took


def test_spawn_passes_the_cap_in_seconds_not_a_laptop_deadline(monkeypatch):
    registered, uploads, calls = [], [], []
    fake = _fake_modal(registered, uploads, calls=calls)
    args = []
    real_app = fake.App

    class App(real_app):
        def function(self, **kw):
            register = super().function(**kw)

            def wrap(fn):
                handle = register(fn)
                spawn = handle.spawn
                handle.spawn = lambda *a: (args.append(a), spawn(*a))[1]
                return handle
            return wrap

    fake.App = App
    monkeypatch.setitem(sys.modules, "modal", fake)
    g.launch("pilot", g.PLANS["pilot"].hours, "x")
    (kind, folder, seconds, submitted), = args
    assert (kind, folder, seconds) == ("pilot", "x", g.PLANS["pilot"].seconds(g.PLANS["pilot"].hours))
    assert abs(submitted - g.time.time()) < 60


def _apps(monkeypatch, stdout, code=0):
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=code, stdout=stdout))


@pytest.mark.parametrize("stdout,code,expected", [
    ('[{"App ID": "ap-1", "Description": "rigtune-08-pilot", "State": "ephemeral (detached)"}]', 0, ["ap-1"]),
    ('[{"App ID": "ap-1", "Description": "rigtune-08-pilot", "State": "stopped"}]', 0, []),
    ('[{"App ID": "ap-2", "Description": "rigtune-08-moe", "State": "ephemeral"}]', 0, []),
    ("not json", 0, None), ("", 1, None), ("[]", 0, []),
    # rows, but the name column was renamed: the check cannot tell, so it refuses
    ('[{"App ID": "ap-1", "App Name": "rigtune-08-pilot", "State": "ephemeral"}]', 0, None)])
def test_running_apps_reads_the_modal_app_list(monkeypatch, stdout, code, expected):
    _apps(monkeypatch, stdout, code)
    assert g.running_apps("rigtune-08-pilot") == expected


@pytest.mark.parametrize("running,needle", [(["ap-1"], "already running"), (None, "could not list")])
def test_a_run_already_going_or_an_unreadable_app_list_starts_nothing(monkeypatch, capsys, running, needle):
    from benchmarks import modal_pilot08 as mp

    monkeypatch.setattr(mp, "precheck", lambda: None)
    monkeypatch.setattr(g, "running_apps", lambda name: running)
    monkeypatch.setattr(g, "launch", lambda *a: pytest.fail("launched while another run may be going"))
    assert g.main("pilot", None, ["--execute"]) == 1
    out = capsys.readouterr().out
    assert "NOT STARTED" in out and needle in out


def test_a_failure_after_the_launch_began_says_how_to_stop_the_run(monkeypatch, capsys):
    from benchmarks import modal_pilot08 as mp

    monkeypatch.setattr(mp, "precheck", lambda: None)
    monkeypatch.setattr(g, "running_apps", lambda name: [])

    def boom(*a):
        raise RuntimeError("lost the connection after spawning")

    monkeypatch.setattr(g, "launch", boom)
    assert g.main("pilot", None, ["--execute"]) == 1
    assert "modal app stop" in capsys.readouterr().out


def test_rigtunes_kernel_cache_never_reaches_the_volume(tmp_path):
    raw, safe = tmp_path / "raw", tmp_path / "safe"
    (raw / "home" / "kernel-cache" / "triton").mkdir(parents=True)
    (raw / "home" / "kernel-cache" / "autotune.json").write_text("{}")
    (raw / "home" / "kernel-cache" / "triton" / "k.json").write_text("{}")
    (raw / "result.json").write_text("{}")
    g.snapshot(raw, safe, (), final=True)
    assert (safe / "result.json").exists() and not (safe / "home" / "kernel-cache").exists()


def test_a_file_cut_short_is_skipped_and_named_never_a_failure(tmp_path):
    raw, safe = tmp_path / "raw", tmp_path / "safe"
    raw.mkdir()
    (raw / "result.json").write_text('{"status": "PASS", "summary": "ok"}')
    (raw / "ledger.json").write_text('{"cut short')  # a worker killed mid-write
    g.snapshot(raw, safe, (), final=True)
    assert json.loads((safe / "result.json").read_text())["status"] == "PASS"
    assert json.loads((safe / "snapshot-skipped.json").read_text())["skipped"] == ["ledger.json"]
    assert not list(safe.glob("*.part"))


def test_a_gpu_run_that_starts_over_an_hour_after_submission_does_nothing(monkeypatch, tmp_path):
    class Volume:
        @staticmethod
        def from_name(name):
            return SimpleNamespace(commit=lambda: None)

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Volume=Volume))
    monkeypatch.setattr(g, "Path", lambda *a: tmp_path / "vol" if a == ("/vol/runs",) else Path(*a))
    monkeypatch.setattr(g.os, "chdir", lambda path: None)
    monkeypatch.setattr(g, "supervise", lambda *a: pytest.fail("ran a run nobody was waiting for"))
    result = g.execute("pilot", "late", 8100, g.time.time() - g.LATE_S - 60)
    assert result["status"] == "INCONCLUSIVE" and "after it was submitted" in result["summary"]
    assert json.loads((tmp_path / "vol" / "late" / "summary.json").read_text()) == result


def test_the_app_list_is_read_through_this_python(monkeypatch):
    seen = []
    monkeypatch.setattr(g.subprocess, "run", lambda argv, **k: seen.append(argv) or SimpleNamespace(returncode=0,
                                                                                                   stdout="[]"))
    assert g.running_apps("rigtune-08-pilot") == []
    assert seen == [[sys.executable, "-m", "modal", "app", "list", "--json"]]
