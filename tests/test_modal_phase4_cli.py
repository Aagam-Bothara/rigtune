"""Every command benchmarks/modal_phase4.py plans, parsed by the parser that will read it: typer's for rigtune, each
script's argparse for the benchmark scripts, and vLLM 0.33.0's own flag list (rigtune/data/conformance) for
`vllm serve`. A command that would be refused at its start costs a GPU start-up on the paid run; here it costs
nothing.

The rigtune commands use flags main gained in December (--queue-order, --traffic-mix, ...): on a tree without them,
the parse test is skipped and says so, and the image check refuses to build."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LEVELS = (8, 32, 64)
# Sessions per measurement's trace, as benchmarks/phase4_facts.py works them out for these levels.
NEEDS = {"finish:64": 640, "plain:8": 32, "plain:64": 256, "finish:8,32,64": 1920}
SHAREGPT_NEEDS = {"plain:8": 192, "plain:64": 1536, "plain:8,32,64": 4608}  # phase4_facts --dataset sharegpt


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _serve_options():
    from typer.main import get_command

    from rigtune.cli import app

    return {opt for param in get_command(app).commands["serve"].params for opt in param.opts}


def test_the_image_check_refuses_a_rigtune_without_the_runs_flags():
    """The check INSTALL runs, run here with this tree's rigtune: it passes only where every flag is there."""
    phase4 = _load("modal_phase4")
    q = subprocess.run([sys.executable, "-c", phase4.SERVE_FLAGS_CHECK], cwd=ROOT, capture_output=True, text=True,
                       timeout=120)
    missing = [f for f in phase4.REQUIRED_SERVE_FLAGS if f not in _serve_options()]
    if missing:
        assert q.returncode != 0 and all(f in q.stderr for f in missing) and "build the image" in q.stderr
    else:
        assert q.returncode == 0 and "every flag the run needs" in q.stdout
    if phase4.modal is not None:  # the image's install script runs it, filled in
        assert phase4.SERVE_FLAGS_CHECK.strip() in phase4.INSTALL and "\nSERVE_FLAGS_CHECK\n" not in phase4.INSTALL


def _parse_rigtune(argv):
    from typer.main import get_command

    from rigtune.cli import app

    group = get_command(app)
    sub = group.commands[argv[1]]
    sub.make_context(argv[1], list(argv[2:]))  # parses and checks every option, runs nothing


class _Parsed(Exception):
    pass


def _parse_script(argv, monkeypatch):
    name = Path(argv[1]).stem
    mod = _load(name)
    if hasattr(mod, "parse"):  # its own parse, with the checks it makes beyond argparse's
        mod.parse(list(argv[2:]))
        return
    original = argparse.ArgumentParser.parse_args

    def parse_then_stop(self, args=None, namespace=None):
        original(self, args, namespace)  # SystemExit on an argument it does not take
        raise _Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_then_stop)
    with pytest.raises(_Parsed):
        mod.main(list(argv[2:]))
    monkeypatch.undo()


def _vllm_flags():
    record = json.loads((ROOT / "rigtune" / "data" / "conformance" / "vllm-0.33.0.json").read_text(encoding="utf-8"))
    return set(record[0]["probe"]["flags"])


def test_every_planned_command_parses_with_the_real_parsers(tmp_path, monkeypatch):
    phase4 = _load("modal_phase4")
    missing = [f for f in phase4.REQUIRED_SERVE_FLAGS if f not in _serve_options()]
    if missing:
        pytest.skip(f"this tree's rigtune serve has no {', '.join(missing)}: the planned commands parse only on a "
                    "tree with main's December flags (the branch merged onto main)")
    out = tmp_path / "run"
    out.mkdir()
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"layout": "auto"}), encoding="utf-8")
    vllm_flags = _vllm_flags()
    sharegpt = phase4.Params(dataset="sharegpt", smoke=True, trust_remote_code=True, vllm_image="qwen4",
                             sched_traces=0, sleep_tp="", switch_cycles=0, layout_mixes="")
    plans = [phase4.build_plan(phase4.Params(), py=sys.executable, out=str(out), levels=LEVELS, needs=NEEDS),
             phase4.build_plan(phase4.Params(profile=str(profile)), py=sys.executable, out=str(out), levels=LEVELS, needs=NEEDS),
             phase4.build_plan(sharegpt, py=sys.executable, out=str(out), levels=LEVELS, needs=SHAREGPT_NEEDS)]
    for steps in plans:
        for s in steps:
            if s.creates:  # options that must name an existing file find one
                Path(s.creates).write_text("", encoding="utf-8")
    seen = set()
    for steps in plans:
        for s in steps:
            for cmd in [s.cmd, s.server, s.flood] + [c for _, _, c in s.measures]:
                if not cmd:
                    continue
                cmd = [str(profile) if x == phase4.PROFILE else x for x in cmd]
                if cmd[0] == "rigtune":
                    _parse_rigtune(cmd)
                elif cmd[:2] == ["vllm", "serve"]:
                    unknown = [x for x in cmd if x.startswith("--") and x not in vllm_flags]
                    assert not unknown, f"vLLM 0.33.0 has no {unknown}: {cmd}"
                else:
                    assert cmd[0] == sys.executable, cmd
                    _parse_script(cmd, monkeypatch)
                seen.add(cmd[1] if cmd[0] != sys.executable else Path(cmd[1]).name)
    assert {"serve", "recalibrate", "measure_endpoint.py", "background_flood.py", "sleep_wake_check.py",
            "switch_check.py", "make_agent_trace.py", "make_sharegpt_sessions.py"} <= seen


def test_a_command_the_parsers_refuse_is_caught(tmp_path, monkeypatch):
    """The test above would fail on a flag a parser does not take, not pass over it."""
    if "--queue-order" not in _serve_options():
        pytest.skip("this tree's rigtune serve has no --queue-order (the branch is not yet merged onto main)")
    # click's UsageError, from click itself or from the copy typer 0.29 ships as typer._click: matched by name, so
    # the test holds on both
    with pytest.raises(Exception) as refused:
        _parse_rigtune(["rigtune", "serve", "m", "--queue-order", "fifo", "--no-such-flag"])
    assert "UsageError" in [c.__name__ for c in type(refused.value).__mro__], refused.value
    with pytest.raises(SystemExit):
        _parse_script([sys.executable, str(ROOT / "benchmarks" / "measure_endpoint.py"), "--no-such-flag"],
                      monkeypatch)
    assert "--no-such-flag" not in _vllm_flags()


def test_params_json_records_the_code_each_start_ran(tmp_path):
    phase4 = _load("modal_phase4")
    from tests.test_modal_phase4_run import FakeOps

    p = phase4.Params(sched_traces=1, contenders="stock-tp", layout_mixes="", sleep_tp="", switch_cycles=0)
    out = tmp_path / "runs" / p.name
    phase4.Runner(p, out, FakeOps(out), source="abc1234").run()
    phase4.Runner(p, out, FakeOps(out), source="abc1234-dirty").run()  # resumed from a changed tree: not refused
    recorded = json.loads((out / "params.json").read_text(encoding="utf-8"))
    assert recorded["sources"] == ["abc1234", "abc1234-dirty"] and recorded["max_in_flight"] == p.max_in_flight
    assert phase4.source_version(ROOT)  # this checkout's, or why it could not be read
