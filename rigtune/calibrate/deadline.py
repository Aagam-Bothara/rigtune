"""Wall-clock guard for one private Linux calibration engine and its workers."""

from __future__ import annotations

import math
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator

from rigtune.backends.base import Process, _trial_launch

CLEANUP_S = 5.0


class TrialExpired(BaseException):
    """Must pass through trial, health and grading handlers for ordinary exceptions."""


def deadline_supported() -> bool:
    """Never borrow an alarm from a caller, another trial or a grading library."""
    return (sys.platform == "linux" and threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
            # WNOWAIT can only pin our child while no other handler reaps it.
            and signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL
            and signal.getitimer(signal.ITIMER_REAL) == (0, 0)
            and signal.SIGALRM not in signal.pthread_sigmask(signal.SIG_BLOCK, set()))


class _Guard:
    def __init__(self, deadline: float):
        self.deadline = deadline
        self.cutoff = deadline - CLEANUP_S
        self.proc: Process | None = None
        self.close_clients: Callable[[Callable[[], float]], None] | None = None
        self.starting = False
        self.protected = 0
        self.expired = False
        self.closed = False
        self._lock = threading.RLock()
        self._retired = False

    @contextmanager
    def launch(self, proc: Process) -> Iterator[None]:
        # Defer the exception inside Popen until the process group has an owner.
        if self.proc is not None or self.expired or time.monotonic() >= self.cutoff:
            raise TrialExpired("capped trial cannot launch another engine")
        self.proc = proc
        proc.before_reap = self.retire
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
        with self._lock:
            if not self._retired and self.proc is not None and self.proc.pid is not None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except OSError:
                    pass  # already gone, or unverified: checked at exit

    def retire(self, owned: bool) -> None:
        # Serialize even with an in-progress watchdog. Never hold this lock
        # across a process wait. SIGALRM can interrupt our own main thread.
        with self._lock:
            if owned:
                self.kill()
            self._retired = True

    def expire(self) -> None:
        if not self.closed:
            self.expired = True
            self.kill()

    def alarm(self, signum, frame) -> None:
        if not self.closed:
            self.expire()
            if not self.starting and (not self.protected or time.monotonic() >= self.deadline):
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


_current: ContextVar[_Guard | None] = ContextVar("trial_guard", default=None)


@contextmanager
def client_cleanup(*, spawning: bool = False) -> Iterator[Callable[[], float]]:
    """Finish acquiring client handles and closing samplers under one shared deadline.

    The engine is killed at the usual cutoff. Defer the repeating exception only
    through the cleanup reserve. As with engine launch, a spawn must first
    publish its PID, even if the deadline passed inside the system call.
    """
    guard = _current.get()
    if guard is None:
        yield lambda: CLEANUP_S
        return
    guard.protected += 1
    try:
        if spawning:
            guard.starting = True
            if guard.expired or time.monotonic() >= guard.cutoff:
                raise TrialExpired("no time to start another load generator")
        yield lambda: max(0., guard.deadline - time.monotonic())
    finally:
        if spawning:
            guard.starting = False
        guard.protected -= 1
    if guard.expired or time.monotonic() >= guard.cutoff:
        raise TrialExpired("trial exhausted while acquiring or closing client resources")


@contextmanager
def client_group(close: Callable[[Callable[[], float]], None]) -> Iterator[None]:
    """Register cleanup before any spawn. A repeat alarm can interrupt entry into finally."""
    guard = _current.get()
    if guard is not None:
        guard.close_clients = close
    try:
        yield
    finally:
        with client_cleanup() as remaining:
            close(remaining)
            if guard is not None:
                guard.close_clients = None


@contextmanager
def trial_deadline(absolute_deadline: float | None) -> Iterator[None]:
    """Enforce a monotonic cap including shutdown. An uncapped trial owns no timers."""
    if absolute_deadline is None:
        yield
        return
    if not deadline_supported():
        raise TrialExpired("capped trials require the Linux main thread with a free, unblocked SIGALRM "
                           "and default SIGCHLD handling")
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
    current = _current.set(guard)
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
        _current.reset(current)
        _trial_launch.reset(token)
        try:
            if guard.close_clients is not None:  # interrupted before cleanup finished, now disarmed
                guard.close_clients(lambda: max(0., guard.deadline - time.monotonic()))
        finally:
            guard.reap()
    # A callback may have swallowed the exception, replaced the alarm or
    # returned from blocking code after the cutoff but before signal delivery.
    if not intact or guard.expired or handler != guard.alarm or time.monotonic() >= guard.cutoff:
        raise TrialExpired("capped trial did not finish within the protected work window")
