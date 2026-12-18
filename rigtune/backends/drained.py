"""Shorter shutdown experiment for a private SGLang 0.5.23 calibration process."""

import time

import httpx

from rigtune.backends.base import LlmtraceHooks, Process


def _idle(proc: Process, hooks: LlmtraceHooks) -> bool:
    with httpx.Client(base_url=f"http://127.0.0.1:{proc.port}", headers=hooks.headers,
                      trust_env=False, timeout=1.0) as client:
        snapshot = client.get("/v1/loads")
        if snapshot.status_code != 200:
            return False
        data = snapshot.json()
        loads = data.get("loads")
        if data.get("version") != "0.5.23" or not isinstance(loads, list) or len(loads) != 1:
            return False
        rank = loads[0]
        fields = ("dp_rank", "num_running_reqs", "num_waiting_reqs")
        queues = ("waiting", "grammar", "paused", "retracted", "prealloc_ready")
        counts = [rank.get(k) for k in fields] + [rank["queues"].get(k) for k in queues]
        if any(type(n) is not int or n != 0 for n in counts):
            return False

        # /v1/loads reads shared memory. Recheck synchronously after all measurements:
        # scheduler.py:5337,5518 flushes only when fully idle (including overlap and
        # cache transfers). This resets counters, so never use it between levels.
        ack = client.post("/flush_cache")
        return ack.status_code == 200 and ack.content.startswith(b"Cache flushed.\n")


def stop_drained(proc: Process, hooks: LlmtraceHooks) -> bool | None:
    """Stop once, after the last client finishes. None means ordinary shutdown.
    A short stop reports whether the whole process group disappeared. GPU memory
    release still needs an independent check by the caller.
    """
    short = False
    try:
        short = proc.alive() and _idle(proc, hooks) and proc.alive()
    except Exception:
        # Missing/malformed stats or an unavailable admin route: keep normal grace.
        pass
    finally:
        if short:
            proc.stop(grace=2.0)
        else:
            proc.stop()
    if not short:
        return None
    # stop() waits for the leader only. Give any signalled workers time to exit.
    for _ in range(20):
        if proc.gone():
            return True
        time.sleep(0.1)
    return proc.gone()
