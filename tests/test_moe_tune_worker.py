"""The tuning worker from the parent's side, with stand-in worker scripts: answers parsed and checked, refusals and
malformed answers stop it, and the deadline stops a worker that hangs. The real worker refuses cleanly where it
cannot run (no CUDA, no vLLM) - on this machine, the test suite's own Python."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time

import pytest

from rigtune import moe_tune as tu

ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
SPEC = {"E": 128, "N": 704, "K": 2816, "topk": 8, "dtype": "fp8_w8a8", "block_shape": None, "activation": "gelu"}


def _script(tmp_path, body: str) -> str:
    path = tmp_path / "fake_worker.py"
    path.write_text("import json, sys, time\n" + textwrap.dedent(body))
    return str(path)


GOOD = """
for line in sys.stdin:
    req = json.loads(line)
    if "spec" in req:
        print("some library banner")
        print(json.dumps({"software": {"torch": "2.14", "triton": "3.5", "cuda": "13.0", "device": "X"}}), flush=True)
    elif "defaults" in req:
        print(json.dumps({"defaults": {str(m): ROW for m in req["defaults"]}}), flush=True)
    elif "row" in req:
        n = len(req["candidates"])
        print(json.dumps({"row": req["row"], "control_s": 1e-3, "times": [5e-4] + [None] * (n - 1)}), flush=True)
""".replace("ROW", repr(ROW))


def test_a_worker_is_asked_for_defaults_and_rows(tmp_path):
    w = tu.WorkerClient(sys.executable, SPEC, time.monotonic() + 60, script=_script(tmp_path, GOOD))
    try:
        assert w.software["device"] == "X"
        assert w.defaults([1, 2]) == {1: ROW, 2: ROW}
        base, times = w.measure(4, ROW, [ROW, ROW, ROW])
        assert base == 1e-3 and times == [5e-4, None, None]
    finally:
        w.close()
    assert w._proc.poll() is not None


def test_a_refusal_is_an_error_and_the_worker_is_stopped(tmp_path):
    script = _script(tmp_path, 'sys.stdin.readline(); print(json.dumps({"refused": "no GPU"}), flush=True); '
                               'time.sleep(60)\n')
    with pytest.raises(tu.WorkerError, match="no GPU"):
        tu.WorkerClient(sys.executable, SPEC, time.monotonic() + 30, script=script)


def test_a_hanging_worker_is_stopped_at_the_deadline(tmp_path):
    script = _script(tmp_path, "sys.stdin.readline(); time.sleep(120)\n")
    started = time.monotonic()
    with pytest.raises(tu.WorkerDeadline, match="deadline"):
        tu.WorkerClient(sys.executable, SPEC, time.monotonic() + 2, script=script)
    assert time.monotonic() - started < 20


def test_a_malformed_row_answer_stops_it(tmp_path):
    bad = GOOD.replace('[5e-4] + [None] * (n - 1)', '[5e-4]')
    w = tu.WorkerClient(sys.executable, SPEC, time.monotonic() + 60, script=_script(tmp_path, bad))
    with pytest.raises(tu.WorkerError, match="answered row") as exc:
        w.measure(4, ROW, [ROW, ROW])
    assert not isinstance(exc.value, tu.WorkerDeadline)  # a bad answer is a failure, not the deadline
    assert w._proc.poll() is not None


def test_an_invalid_default_row_is_refused(tmp_path):
    bad = GOOD.replace('{str(m): ' + repr(ROW), '{str(m): dict(' + repr(ROW) + ', evil=1)')
    w = tu.WorkerClient(sys.executable, SPEC, time.monotonic() + 60, script=_script(tmp_path, bad))
    try:
        with pytest.raises(ValueError, match="unknown setting"):
            w.defaults([1])
    finally:
        w.close()


def test_the_real_worker_refuses_cleanly_without_a_gpu_or_vllm():
    try:
        import torch  # noqa: F401
        has_cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        has_cuda = False
    if has_cuda:
        pytest.skip("a CUDA GPU is visible: the refusal path is not this machine's")
    out = subprocess.run([sys.executable, tu.WORKER], input=json.dumps({"spec": SPEC}) + "\n",
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 2 and "refused" in json.loads(out.stdout.strip().splitlines()[-1])


def test_a_refusal_mid_session_names_its_reason(tmp_path):
    bad = GOOD.replace('print(json.dumps({"row": req["row"]', 'print(json.dumps({"refused": "bad tile"})); '
                       'print(json.dumps({"row": req["row"]')
    w = tu.WorkerClient(sys.executable, SPEC, time.monotonic() + 60, script=_script(tmp_path, bad))
    with pytest.raises(tu.WorkerError, match="bad tile"):
        w.measure(4, ROW, [ROW])
    assert w._proc.poll() is not None


def test_the_worker_runs_from_a_private_copy_so_rigtune_modules_shadow_nothing(tmp_path):
    from pathlib import Path

    reporting = GOOD.replace('"device": "X"', '"device": sys.path[0]')
    script = _script(tmp_path, reporting)
    w = tu.WorkerClient(sys.executable, SPEC, time.monotonic() + 60, script=script)
    ran_from = Path(w.software["device"])
    try:
        assert ran_from != Path(script).parent and ran_from != Path(tu.WORKER).parent
        assert sorted(p.name for p in ran_from.iterdir()) == [Path(script).name]  # nothing beside it to import
    finally:
        w.close()
    assert not ran_from.exists()


def test_a_worker_that_cannot_start_leaves_no_folder_behind(tmp_path, monkeypatch):
    import tempfile
    from pathlib import Path

    made = []
    real = tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kw: made.append(real(**kw)) or made[-1])
    with pytest.raises(OSError):
        tu.WorkerClient(str(tmp_path / "no-such-python"), SPEC, time.monotonic() + 30, script=_script(tmp_path, GOOD))
    assert made and not Path(made[0]).exists()


def test_a_worker_whose_copy_fails_leaves_no_folder_behind(tmp_path, monkeypatch):
    import shutil
    import tempfile
    from pathlib import Path

    made = []
    real = tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kw: made.append(real(**kw)) or made[-1])
    monkeypatch.setattr(shutil, "copyfile", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        tu.WorkerClient(sys.executable, SPEC, time.monotonic() + 30, script=_script(tmp_path, GOOD))
    assert made and not Path(made[0]).exists()
