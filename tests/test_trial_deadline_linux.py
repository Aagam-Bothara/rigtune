"""Linux integration checks for a capped launch and its load generators. No inference engine needed."""

import ctypes
import multiprocessing as mp
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

from rigtune.backends.base import LaunchSpec, LlmtraceHooks, Process
from rigtune.calibrate import deadline, measure
from rigtune.calibrate.workload import Workload

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux process groups, waitid and SIGALRM")


@pytest.fixture
def free_alarm():
    if not deadline.deadline_supported():
        pytest.skip("caller owns alarm or child handling")
    yield
    assert deadline.deadline_supported()  # both handlers, the timer and the unblocked alarm


def test_exited_leader_retires_its_live_worker(free_alarm, tmp_path):
    # Adopt our orphan so a container's PID 1 need not reap it for the group to disappear.
    prctl = ctypes.CDLL(None).prctl
    previous = ctypes.c_int()
    assert prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # PR_GET_CHILD_SUBREAPER
    assert prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    path = tmp_path / "worker"
    code = """import subprocess, sys, pathlib
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(45)"])
pathlib.Path(sys.argv[1]).write_text(str(worker.pid))
"""
    proc = Process(LaunchSpec([sys.executable, "-c", code, str(path)]), 1, "")
    try:
        with deadline.trial_deadline(time.monotonic() + 15):
            proc.start()
            group = proc.pid
            # Observe the exit without taking the leader away from Process.alive().
            assert os.waitid(os.P_PID, group, os.WEXITED | os.WNOWAIT).si_status == 0
            worker = int(path.read_text())
            try:
                assert os.getpgid(worker) == group
                assert os.waitpid(worker, os.WNOHANG) == (0, 0)
                assert not proc.alive()
                end = time.monotonic() + 3
                pid = status = 0
                while time.monotonic() < end:
                    pid, status = os.waitpid(worker, os.WNOHANG)
                    if pid:
                        break
                    time.sleep(.01)
                assert pid == worker and os.waitstatus_to_exitcode(status) == -signal.SIGKILL
                with pytest.raises(ProcessLookupError):
                    os.killpg(group, 0)
            finally:
                # A broken retire() must not leave the child behind, even on test failure.
                try:
                    if os.waitpid(worker, os.WNOHANG) == (0, 0):
                        os.kill(worker, signal.SIGKILL)
                        os.waitpid(worker, 0)
                except ChildProcessError:
                    pass
    finally:
        assert prctl(36, previous.value, 0, 0, 0) == 0


def test_deadline_reaps_three_spawn_clients_with_64_requests_in_flight(free_alarm):
    clients = []
    existing = set(mp.active_children())

    def capture():
        clients.extend(set(mp.active_children()) - existing)

    # Keep the server independent of the engine group. Killing the engine must not
    # release blocked clients by closing their sockets.
    sockets = []
    full = threading.Event()
    stopped = threading.Event()

    def hang():
        while not stopped.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            sockets.append(conn)
            conn.settimeout(5)
            if not conn.recv(1):
                return
            if len(sockets) == 64:
                full.set()
                return

    wl = Workload(prompts=["hello world"] * 128, n_prompts=128, concurrencies=(64,))
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(128)
        server.settimeout(.2)
        port = server.getsockname()[1]
        proc = Process(LaunchSpec([sys.executable, "-c", "import time; time.sleep(45)"]), port, "")
        thread = threading.Thread(target=hang, daemon=True)
        thread.start()
        try:
            end = time.monotonic() + 20
            with pytest.raises(deadline.TrialExpired), deadline.trial_deadline(end):
                proc.start()
                measure._drive_clients(f"http://127.0.0.1:{port}", LlmtraceHooks(), wl, 64, 600,
                                       clients=3, on_go=capture)
            assert time.monotonic() < end + 1
            assert full.is_set() and len(clients) == 3
            assert all(p.name.startswith("SpawnProcess-") for p in clients)
            # An is_alive() or active_children() call here could reap a zombie and hide a bug.
            assert not [p.pid for p in [proc, *clients] if Path(f"/proc/{p.pid}").exists()]
        finally:
            stopped.set()
            for p in clients:
                if p.is_alive():
                    p.kill()
                p.join(timeout=2)
            thread.join(timeout=6)
            for conn in sockets:
                conn.close()
            if not proc.gone():
                proc.stop(grace=0)
