"""Fixed open-loop arrivals for the standalone admission-cap comparison."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure
from rigtune.calibrate.measure import RequestOutcome
from rigtune.calibrate.tokens import TokenCounter


@dataclass(frozen=True)
class Prompt:
    at_s: float
    text: str = field(repr=False)
    max_tokens: int


def _number(value) -> bool:
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _validate(trace: Sequence[Prompt]) -> None:
    if not trace:
        raise ValueError("empty admission trace")
    previous = 0.
    for i, row in enumerate(trace, 1):
        if (not isinstance(row, Prompt) or not _number(row.at_s) or row.at_s < previous
                or (i == 1 and row.at_s != 0) or type(row.max_tokens) is not int or row.max_tokens < 1
                or not isinstance(row.text, str) or not row.text.strip() or "\0" in row.text):
            raise ValueError(f"invalid admission trace record on line {i}")
        try:
            row.text.encode("utf-8")
        except UnicodeError:
            raise ValueError(f"invalid UTF-8 prompt on line {i}") from None
        previous = row.at_s


def _unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate key")
    return row


def read_trace(path: Path) -> list[Prompt]:
    """Read one {at_s, prompt, max_tokens} per line. Keep ties in file order and preserve whitespace."""
    trace = []
    with path.open("rb") as source:
        for i, line in enumerate(source, 1):
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
                if not isinstance(row, dict) or row.keys() != {"at_s", "prompt", "max_tokens"}:
                    raise ValueError
                trace.append(Prompt(row["at_s"], row["prompt"], row["max_tokens"]))
            except (ValueError, RecursionError):
                raise ValueError(f"expected at_s, prompt and max_tokens on trace line {i}") from None
    _validate(trace)
    return trace


def drive(base_url: str, hooks: LlmtraceHooks, trace: Sequence[Prompt],
          timeout: float) -> tuple[float, list[RequestOutcome]]:
    """Replay fixed-length completions. Return perf_counter origin and outcomes in trace order."""
    rows = tuple(trace)
    _validate(rows)
    if not _number(timeout) or timeout <= 0:
        raise ValueError("request timeout must be positive and finite")

    async def replay():
        url = base_url.rstrip("/") + hooks.completions_path
        counter = TokenCounter()  # No tokenizer fallback. The comparison needs engine-reported counts.
        async with measure._client(len(rows), headers=hooks.headers) as client:

            async def one(row: Prompt) -> RequestOutcome:
                body = dict(model=hooks.model_name or "model", prompt=row.text, max_tokens=row.max_tokens,
                            temperature=0, ignore_eos=True, stream=True)
                if hooks.stream_usage:
                    body["stream_options"] = {"include_usage": True}
                try:
                    call = measure._one_request(client, url, body, timeout, counter)
                    result = await asyncio.wait_for(call, timeout)
                except Exception:  # A malformed reply may echo private input. Never log it or fabricate timings.
                    return RequestOutcome(ok=False, error="request failed")
                result.error = None if result.ok else "request failed"
                if result.finish_reason not in ("length", "stop"):
                    result.finish_reason = None
                return result

            # A single dispatcher preserves ties. Never wait for a completion to send the next request.
            pending = []
            origin = time.perf_counter()
            for row in rows:
                target = origin + row.at_s
                while (delay := target - time.perf_counter()) > 0:
                    await asyncio.sleep(delay)
                pending.append(asyncio.create_task(one(row)))
            return origin, await asyncio.gather(*pending)

    try:
        return asyncio.run(replay())
    except Exception:  # Client setup and teardown exceptions can contain headers or a private URL.
        raise ValueError("admission trace transport failed") from None
