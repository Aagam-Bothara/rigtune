"""Wall-clock guard for one private Linux calibration engine and its workers."""

from __future__ import annotations

import math
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator

from rigtune.backends.base import Process, _trial_launch

CLEANUP_S = 5.0


class TrialExpired(BaseException):
    """Must pass through trial, health and grading handlers for ordinary exceptions."""


def deadline_supported() -> bool:
    """Never borrow an alarm from a caller, another trial or a grading library."""
    return (sys.platform == "linux" and threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
            and signal.getitimer(signal.ITIMER_REAL) == (0, 0)
            and signal.SIGALRM not in signal.pthread_sigmask(signal.SIG_BLOCK, set()))


class _Guard:
    def __init__(self, deadline: float):
        self.deadline = deadline
        self.cutoff = deadline - CLEANUP_S
        self.proc: Process | None = None
        self.starting = False
        self.expired = False
        self.closed = False

    @contextmanager
    def launch(self, proc: Process) -> Iterator[None]:
        # Defer the exception inside Popen until the process group has an owner.
        if self.proc is not None or self.expired or time.monotonic() >= self.cutoff:
            raise TrialExpired("capped trial cannot launch another engine")
        self.proc = proc
        self.starting = True
        try:
            yield
        finally:
            self.starting = False
            if self.expired or time.monotonic() >= self.cutoff:
                raise TrialExpired("engine launch exhausted its trial budget")

    def kill(self) -> None:
        # Linux Process.start creates a new session. No waiting or Popen locks
        # here: the alarm can interrupt the process's own wait/stop.
        if self.proc is not None and self.proc.pid is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass  # already gone, or unverified: checked at exit

    def expire(self) -> None:
        if not self.closed:
            self.expired = True
            self.kill()

    def alarm(self, signum, frame) -> None:
        if not self.closed:
            self.expire()
            if not self.starting:
                raise TrialExpired("trial ran into its cleanup reserve")

    def reap(self) -> None:
        if self.proc is None:
            return
        self.proc.close_log()
        if self.proc.gone():
            return
        self.kill()
        end = min(self.deadline, time.monotonic() + CLEANUP_S)
        while not self.proc.gone():
            left = end - time.monotonic()
            if left <= 0:
                raise TrialExpired("engine group exit unverified at deadline")
            time.sleep(min(0.02, left))


@contextmanager
def trial_deadline(absolute_deadline: float | None) -> Iterator[None]:
    """Enforce a monotonic cap including shutdown. An uncapped trial owns no timers."""
    if absolute_deadline is None:
        yield
        return
    if not deadline_supported():
        raise TrialExpired("capped trials require the Linux main thread with a free, unblocked SIGALRM")
    guard = _Guard(absolute_deadline)
    delay = guard.cutoff - time.monotonic()
    if not math.isfinite(delay) or delay <= 0:
        raise TrialExpired("insufficient time for trial cleanup")
    # The watchdog can kill the private group even when Python's main thread
    # delays signal handling in a native call. Only the main thread reaps it.
    watchdog = threading.Timer(delay, guard.expire)
    watchdog.daemon = True
    old = signal.signal(signal.SIGALRM, guard.alarm)
    token = _trial_launch.set(guard.launch)
    try:
        watchdog.start()
        delay = guard.cutoff - time.monotonic()
        if delay <= 0:
            raise TrialExpired("trial exhausted before launch")
        # Reinterrupt slow finally blocks (ordinary stop can wait 25 seconds).
        signal.setitimer(signal.ITIMER_REAL, delay, min(1.0, CLEANUP_S / 2))
        yield
    finally:
        guard.closed = True
        running = signal.getitimer(signal.ITIMER_REAL)[0] > 0
        signal.setitimer(signal.ITIMER_REAL, 0)
        # Restore the incoming unblocked mask before the default disposition:
        # any pending alarm must reach our closed handler.
        mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
        intact = running and signal.SIGALRM not in mask
        handler = signal.signal(signal.SIGALRM, old)
        watchdog.cancel()
        _trial_launch.reset(token)
        guard.reap()
    # A callback may have swallowed the exception, replaced the alarm or
    # returned from blocking code after the cutoff but before signal delivery.
    if not intact or guard.expired or handler != guard.alarm or time.monotonic() >= guard.cutoff:
        raise TrialExpired("capped trial did not finish within the protected work window")
