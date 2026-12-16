"""Time whole recorded tasks through the same proxy and admission queue as serve."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import List, Optional, Sequence

import httpx

from rigtune.calibrate.datasets import Session
from rigtune.serve.limits import ServingLimits, ServingMiddleware
from rigtune.serve.proxy import create_app


def _answered(response: httpx.Response) -> bool:
    """A 200 can still mean an empty answer, a generation error or a token limit cut."""
    if response.status_code != 200:
        return False
    try:
        choice = response.json()["choices"][0]
        message = choice["message"]
        return (choice["finish_reason"] in ("stop", "tool_calls", "function_call")
                and isinstance(message, dict)
                and any(message.get(key) for key in ("content", "tool_calls", "function_call")))
    except (ValueError, TypeError, KeyError, IndexError):
        return False


async def replay(base_url: str, model: str, sessions: Sequence[Session], users: int, limits: ServingLimits, *,
                 deadline: float, max_tokens: int) -> List[Optional[float]]:
    """Seconds per started task in arrival order. A refusal, failure or unfinished task contributes None.

    Each wave starts together and drains before the next. The engine's speed cannot select the next task,
    and only requests in this trial can reuse each other's prefixes.
    """
    if users < 1 or len(sessions) % users:
        raise ValueError("each wave needs one task per user")
    if time.monotonic() >= deadline:
        return []

    app = create_app(base_url)
    if limits.active:
        app.add_middleware(ServingMiddleware, limits=limits)
    salt = uuid.uuid4().hex
    times: List[Optional[float]] = []

    async def run(index: int, session: Session, started: float) -> None:
        messages = [{"role": "system", "content": session.system}] if session.system else []
        for step in session.steps:
            if time.monotonic() >= deadline:
                return
            if step.messages is not None:
                messages = [{"role": role, "content": text} for role, text in step.messages]
            else:
                messages.append({"role": "user", "content": step.user})
            try:
                reply = await client.post("/v1/chat/completions", json={
                    "model": model, "messages": messages, "temperature": 0, "stream": False,
                    "max_tokens": step.max_tokens or max_tokens, "cache_salt": salt,
                })
            except httpx.HTTPError:
                return
            if not _answered(reply):
                return
            if step.answer is not None:
                messages.append({"role": "assistant", "content": step.answer})
        ended = time.monotonic()
        if ended <= deadline:
            times[index] = ended - started

    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://proxy"
    ) as client:
        for offset in range(0, len(sessions), users):
            started = time.monotonic()
            if started >= deadline:
                break
            # Reserve every place before dispatch, so a timeout keeps both completions and misses.
            times.extend([None] * users)
            wave = asyncio.gather(*(run(i, sessions[i], started) for i in range(offset, offset + users)))
            try:
                await asyncio.wait_for(wave, deadline - started)
            except asyncio.TimeoutError:
                break
    return times
