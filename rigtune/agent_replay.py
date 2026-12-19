"""Time whole recorded tasks through the same proxy and admission queue as serve."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Optional, Sequence

import httpx

from rigtune.calibrate.datasets import Session
from rigtune.serve.limits import ServingLimits, ServingMiddleware
from rigtune.serve.proxy import create_app


Outcome = float | str | None  # elapsed seconds, a fixed failure category, or unfinished


class Timings(list[Outcome]):
    """A failed load generator can invalidate the comparison without changing the judged denominator."""

    filler_error: Optional[str] = None


def _failure(response: httpx.Response, queued: bool) -> Optional[str]:
    """Only return fixed labels or an HTTP status. Engine messages can quote the user's prompt."""
    if response.status_code != 200:
        if queued and response.status_code == 429:
            try:
                if response.json()["error"]["type"] == "serving_limit_error":
                    return "queue refused"
            except (ValueError, TypeError, KeyError):
                pass
        return f"HTTP {response.status_code}"
    try:
        choice = response.json()["choices"][0]
        if choice["finish_reason"] == "length":
            return "token limit"
        if choice["finish_reason"] not in ("stop", "tool_calls", "function_call"):
            return "generation error"
        message = choice["message"]
        if isinstance(message, dict) and any(message.get(k) for k in ("content", "tool_calls", "function_call")):
            return None
        return "empty"
    except (ValueError, TypeError, KeyError, IndexError):
        return "invalid reply"


async def replay(base_url: str, model: str, sessions: Sequence[Session], users: int, limits: ServingLimits, *,
                 deadline: float, max_tokens: int) -> Timings:
    """Keep one task per agent until the fixed list finishes. Only the list contributes scores.

    Refill from the list in order, then cycle through copies under fresh salts. Drain any outstanding
    filler requests before the next setting so a slow filler cannot steal capacity from its rival.
    """
    if users < 1 or len(sessions) < users:
        raise ValueError("need at least one task per agent")
    if time.monotonic() >= deadline:
        return Timings()

    app = create_app(base_url)
    if limits.active:
        app.add_middleware(ServingMiddleware, limits=limits)
    salt = uuid.uuid4().hex
    times = Timings()
    draining = False

    async def run(session: Session, key: str, started: float) -> Outcome:
        messages = [{"role": "system", "content": session.system}] if session.system else []
        for step in session.steps:
            if draining or time.monotonic() >= deadline:
                return None
            if step.messages is not None:
                messages = [{"role": role, "content": text} for role, text in step.messages]
            else:
                messages.append({"role": "user", "content": step.user})
            try:
                reply = await client.post("/v1/chat/completions", json={
                    "model": model, "messages": messages, "temperature": 0, "stream": False,
                    "max_tokens": step.max_tokens or max_tokens, "cache_salt": key,
                })
            except httpx.HTTPError:
                return "transport error"
            if failure := _failure(reply, limits.active):
                return failure
            if step.answer is not None:
                messages.append({"role": "assistant", "content": step.answer})
        ended = time.monotonic()
        return ended - started if ended <= deadline else None

    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://proxy"
    ) as client:
        pending = {}
        finished = 0
        fillers = 0
        warmup = sessions[0].steps[0].primer
        try:
            while (remaining := deadline - time.monotonic()) > 0:
                draining = finished == len(sessions)
                while not draining and len(pending) < users:
                    index = len(times)
                    if index < len(sessions):
                        times.append(None)  # cancellation still counts as a start
                        session, key = sessions[index], salt
                    elif warmup:
                        break
                    else:
                        cycle, offset = divmod(fillers, len(sessions))
                        session, key = sessions[offset], f"{salt}-filler-{cycle}"
                        fillers += 1
                    task = asyncio.create_task(run(session, key, time.monotonic()))
                    pending[task] = index
                if not pending:
                    break
                done, _ = await asyncio.wait(pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    index = pending.pop(task)
                    elapsed = task.result()
                    if index < len(sessions):
                        times[index] = elapsed
                        finished += 1
                    elif not draining and isinstance(elapsed, str):
                        times.filler_error = elapsed
        finally:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
    return times
