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
        SIGKILL, SIG_UNBLOCK = 9, 1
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
        monkeypatch.setattr(module, "os", SimpleNamespace(killpg=clock.killpg, environ={}))
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=clock.sleep))
    monkeypatch.setattr(base, "subprocess", SimpleNamespace(Popen=clock.popen, DEVNULL=-3, STDOUT=-2))
    return clock


def engine():
    return Process(LaunchSpec(["stand-in"]), 1, "")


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
