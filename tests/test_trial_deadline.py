"""Deterministic Linux timer/engine stand-ins, plus a native process check on Linux."""

import signal
import sys
import time
from types import SimpleNamespace

import pytest

from rigtune.backends import base
from rigtune.backends.base import LaunchSpec, Process
from rigtune.calibrate import deadline


@pytest.fixture
def alarm(monkeypatch):
    class Signals:
        SIGALRM, ITIMER_REAL, SIG_DFL, SIG_BLOCK = 14, 0, 0, 0
        SIGKILL, SIG_UNBLOCK, SIGCHLD = 9, 1, 17
        handler = SIG_DFL
        timer = (0, 0)
        blocked = set()
        now = 100.0
        killed = []
        alive = True
        during_spawn = False
        stuck = False

        def getsignal(self, sig):
            return self.handler

        def signal(self, sig, handler):
            previous, self.handler = self.handler, handler
            return previous

        def setitimer(self, which, delay, interval=0):
            self.timer = (delay, interval)

        def getitimer(self, which):
            return self.timer

        def pthread_sigmask(self, how, mask):
            old = self.blocked.copy()
            if how == self.SIG_UNBLOCK:
                self.blocked.difference_update(mask)
            return old

        def sleep(self, delay):
            self.now += delay

        def fire(self):
            self.sleep(self.timer[0])
            self.handler(14, None)

        def popen(self, *args, **kwargs):
            if self.during_spawn:
                self.fire()
            return SimpleNamespace(pid=9876, poll=lambda: None if self.alive else -9)

        def killpg(self, pid, sig):
            assert pid == 9876
            if not self.alive:
                raise ProcessLookupError
            if sig:
                assert sig == self.SIGKILL
                self.killed.append(pid)
                self.alive = self.stuck

    clock = Signals()
    for module in (base, deadline):
        monkeypatch.setattr(module, "sys", SimpleNamespace(platform="linux"))
        monkeypatch.setattr(module, "signal", clock)
        os = SimpleNamespace(killpg=clock.killpg, environ={}, P_PID=1, WEXITED=2, WNOHANG=4, WNOWAIT=8,
                             waitid=lambda *a: None if clock.alive else object())
        monkeypatch.setattr(module, "os", os)
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=clock.sleep))
    monkeypatch.setattr(base, "subprocess", SimpleNamespace(Popen=clock.popen, DEVNULL=-3, STDOUT=-2))
    return clock


def engine():
    return Process(LaunchSpec(["stand-in"]), 1, "")


@pytest.mark.parametrize("action", ["stop", "health", "returncode"])
def test_watchdog_cannot_kill_a_reused_group_after_reaping(alarm, action):
    with pytest.raises(deadline.TrialExpired):
        with deadline.trial_deadline(115):
            proc = engine().start()
            alarm.alive = False
            if action == "stop":
                proc.stop()
            elif action == "health":
                assert not proc.alive()
            else:
                assert proc.returncode() == -9
            alarm.alive = True  # unrelated process group now owns the old numeric PID
            deadline._current.get().expire()
            assert not alarm.killed and alarm.alive
            alarm.alive = False


def test_guard_kills_orphans_before_the_leader_can_be_reaped(monkeypatch, alarm):
    events = []

    def waitid(*args):
        return object()

    def killpg(pid, sig):
        if not sig:
            raise ProcessLookupError
        events.append("kill")

    monkeypatch.setattr(base.os, "waitid", waitid)
    monkeypatch.setattr(base.os, "killpg", killpg)
    monkeypatch.setattr(deadline.os, "killpg", killpg)
    with deadline.trial_deadline(115):
        proc = engine().start()
        proc._proc.poll = lambda: events.append("reap") or -9
        assert not proc.alive()
        assert events == ["kill", "reap"]


def test_guard_refuses_a_caller_that_can_reap_the_leader_early(alarm, monkeypatch):
    for disposition in (1, object()):  # SIG_IGN or a custom child handler
        monkeypatch.setattr(alarm, "getsignal", lambda sig: disposition if sig == 17 else alarm.handler)
        assert not deadline.deadline_supported()
        with pytest.raises(deadline.TrialExpired):
            with deadline.trial_deadline(115):
                pytest.fail("auto-reaping can release the leader's PID while the watchdog still owns it")


def test_unused_deadline_never_takes_a_timer(alarm):
    alarm.handler = object()
    with deadline.trial_deadline(None):
        assert not deadline.deadline_supported()
    assert alarm.timer == (0, 0)


def test_reserve_and_restore_after_normal_return(alarm):
    assert deadline.deadline_supported()
    with deadline.trial_deadline(115):
        assert alarm.timer[0] == 15 - deadline.CLEANUP_S and alarm.timer[1] > 0
        assert not deadline.deadline_supported()
        with pytest.raises(deadline.TrialExpired):
            with deadline.trial_deadline(115):
                pytest.fail("nested guard replaced its caller's timer")
    assert alarm.handler == alarm.SIG_DFL and alarm.timer == (0, 0) and not alarm.blocked


@pytest.mark.parametrize("case", ["platform", "blocked", "owned", "busy", "short", "nan"])
def test_unavailable_or_insufficient_cap_refuses_before_launch(alarm, case):
    if case == "platform":
        deadline.sys.platform = "win32"
    if case == "blocked":
        alarm.blocked.add(alarm.SIGALRM)
    if case == "owned":
        alarm.handler = object()
    if case == "busy":
        alarm.timer = (3, 0)
    original = (alarm.handler, alarm.timer)
    cap = {"nan": float("nan"), "short": 100 + deadline.CLEANUP_S}.get(case, 115)
    with pytest.raises(deadline.TrialExpired):
        with deadline.trial_deadline(cap):
            pytest.fail("should never launch")
    assert (alarm.handler, alarm.timer) == original


@pytest.mark.parametrize("where", ["spawn", "measure", "swallowed", "late", "stop"])
def test_alarm_never_returns_a_winner_or_loses_a_group(alarm, where):
    alarm.during_spawn = where == "spawn"
    with pytest.raises(deadline.TrialExpired):
        with deadline.trial_deadline(115):
            engine().start()
            if where == "late":
                alarm.now = 116  # a blocking native call returned before Python delivered the alarm
            elif where == "swallowed":
                try:
                    alarm.fire()
                except BaseException:
                    pass
            else:
                try:
                    alarm.fire()
                except Exception:
                    pytest.fail("normal trial failure handling swallowed the deadline")
                finally:
                    if where == "stop":
                        assert alarm.killed
                        alarm.handler(14, None)  # second alarm interrupts slow cleanup
                pytest.fail("the alarm should abort work")
    assert alarm.killed and not alarm.alive
    assert deadline.deadline_supported()


def test_stuck_group_cannot_extend_the_cap(alarm):
    alarm.stuck = True
    with pytest.raises(deadline.TrialExpired):
        with deadline.trial_deadline(115):
            engine().start()
            alarm.fire()
    assert alarm.killed and alarm.now <= 115
    assert deadline.deadline_supported()


@pytest.mark.parametrize("change", ["cancel", "replace", "block"])
def test_borrowed_timer_during_grading_rejects_result(alarm, change):
    with pytest.raises(deadline.TrialExpired):
        with deadline.trial_deadline(115):
            engine().start()
            if change == "cancel":
                alarm.timer = (0, 0)
            elif change == "replace":
                alarm.handler = object()
            else:
                alarm.blocked.add(alarm.SIGALRM)
    assert alarm.killed and not alarm.alive
    assert alarm.handler == alarm.SIG_DFL and alarm.timer == (0, 0) and not alarm.blocked


def test_watchdog_can_kill_before_python_delivers_alarm(monkeypatch, alarm):
    class Watchdog:
        def __init__(self, delay, callback):
            assert delay == 10
            self.callback = callback

        def start(self):
            alarm.expire = self.callback

        def cancel(self):
            alarm.expire = None

    monkeypatch.setattr(deadline.threading, "Timer", Watchdog)
    with pytest.raises(deadline.TrialExpired):
        with deadline.trial_deadline(115):
            engine().start()
            alarm.expire()
            assert alarm.killed and not alarm.alive
    assert alarm.expire is None


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux process groups and real SIGALRM")
def test_linux_interrupts_stalled_trial_and_reaps_private_process(monkeypatch):
    if not deadline.deadline_supported():
        pytest.skip("caller owns alarm")
    monkeypatch.setattr(deadline, "CLEANUP_S", 1.0)
    before = signal.getsignal(signal.SIGALRM)
    proc = Process(LaunchSpec([sys.executable, "-c", "import time; time.sleep(5)"]), 1, "")
    start = time.monotonic()
    try:
        with pytest.raises(deadline.TrialExpired):
            with deadline.trial_deadline(start + 1.5):
                proc.start()
                time.sleep(5)
        assert proc.pid is not None and proc.gone()
        assert time.monotonic() - start < 2.5
        assert signal.getsignal(signal.SIGALRM) == before
    finally:
        if not proc.gone():
            proc.stop(grace=0)


@pytest.mark.parametrize("where", ["starting", "hard_spawn", "receiving", "cleanup_entry"])
def test_64_user_expiry_reaps_started_clients_before_leaving_level(monkeypatch, alarm, where):
    import multiprocessing as mp

    from rigtune.calibrate import measure as m
    from rigtune.calibrate.workload import Workload

    events = []
    pipes = []

    class Pipe:
        def __init__(self):
            pipes.append(self)

        def get(self, timeout):
            if self is pipes[-1]:
                alarm.fire()
            return 0

        def close(self):
            events.append("closed")

    class Worker:
        pid = None

        def __init__(self, **kwargs):
            self.index = kwargs["args"][0]
            self.live = False

        def start(self):
            self.live = True
            if self.index == 1 and where == "starting":
                alarm.fire()  # inside start, before the new handle becomes visible
            if self.index == 1 and where == "hard_spawn":
                alarm.now = 115  # a slow spawn crossed even the cleanup reserve before publishing its PID
                alarm.handler(14, None)
            self.pid = self.index + 1

        def is_alive(self):
            return self.live

        def kill(self):
            self.live = False
            events.append(("kill", self.index))

        def join(self, timeout):
            assert timeout <= 115 - alarm.now and not self.live
            events.append(("join", self.index))

    if where == "cleanup_entry":
        cleanup = deadline.client_cleanup
        repeated = []

        def repeat_alarm(*args, **kwargs):
            # Another alarm on the way into finally, before protection becomes active.
            if deadline._current.get().expired and not repeated:
                repeated.append(True)
                alarm.handler(14, None)
            return cleanup(*args, **kwargs)

        monkeypatch.setattr(m, "client_cleanup", repeat_alarm)
        monkeypatch.setattr(deadline, "client_cleanup", repeat_alarm)

    ctx = SimpleNamespace(Process=Worker, Queue=Pipe, Event=lambda: SimpleNamespace(set=lambda: None))
    monkeypatch.setattr(mp, "get_context", lambda *a: ctx)
    wl = Workload(prompts=["test"] * 128, n_prompts=128, concurrencies=(64,))
    with pytest.raises(deadline.TrialExpired), deadline.trial_deadline(115):
        m._drive_clients("http://fake", base.LlmtraceHooks(), wl, 64, 60, clients=3)
    if where == "cleanup_entry":
        assert repeated
    count = 2 if where in ("starting", "hard_spawn") else 3
    assert events == [(op, i) for op in ("kill", "join") for i in range(count)] + ["closed", "closed"]


def test_expiry_closes_sample_window_and_watch_despite_a_second_alarm(monkeypatch, alarm):
    from rigtune.calibrate import measure as m
    from rigtune.calibrate.workload import Workload

    closed = []

    class Window:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            alarm.fire()

        def __exit__(self, *a):
            alarm.handler(14, None)
            closed.append("telemetry")

    watch = SimpleNamespace(start=lambda: None, stop=lambda: closed.append("watch"))
    monkeypatch.setattr(m, "Telemetry", Window)
    monkeypatch.setattr(m, "CacheWatch", lambda *a: watch)
    monkeypatch.setattr(m, "_level_workload", lambda wl, *a: wl)
    wl = Workload(prompts=["test"], n_prompts=1, concurrencies=(1,), overload=True)
    with pytest.raises(deadline.TrialExpired), deadline.trial_deadline(115):
        m._measure_level("http://fake", base.LlmtraceHooks(), wl, 0, 1, None, 1, 5, False,
                         None, lambda *a: False, 0, lambda *a: None, None, 0)
    assert closed == ["telemetry", "watch"]


@pytest.mark.parametrize("interrupt", ["telemetry", "watch"])
def test_alarm_during_sampler_start_keeps_the_shutdown_handle(monkeypatch, alarm, interrupt):
    from rigtune.calibrate import measure as m
    from rigtune.calibrate.workload import Workload

    live = set()

    class Sampler:
        def __init__(self, name):
            self.name = name
            self.handle = None

        def start(self):
            live.add(self.name)
            if self.name == interrupt:
                alarm.fire()  # sampler started before its handle was assigned
            self.handle = self.name

        def stop(self):
            live.discard(self.handle)

        __enter__ = start

        def __exit__(self, *args):
            self.stop()

    monkeypatch.setattr(m, "Telemetry", lambda *a, **k: Sampler("telemetry"))
    monkeypatch.setattr(m, "CacheWatch", lambda *a: Sampler("watch"))
    monkeypatch.setattr(m, "_level_workload", lambda wl, *a: wl)
    wl = Workload(prompts=["test"], n_prompts=1, concurrencies=(1,), overload=True)
    with pytest.raises(deadline.TrialExpired), deadline.trial_deadline(115):
        m._measure_level("http://fake", base.LlmtraceHooks(), wl, 0, 1, None, 1, 5, False,
                         None, lambda *a: False, 0, lambda *a: None, None, 0)
    assert not live
