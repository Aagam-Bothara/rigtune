"""The manual admission experiment must replay the same arrivals even when a request stalls."""

import asyncio
import json
import math
import time
from dataclasses import FrozenInstanceError

import httpx
import pytest

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure
from rigtune.calibrate.admission_trace import Prompt, drive, read_trace

PRIVATE = "SECRET-CONTENT"
ROW = dict(at_s=0, prompt=PRIVATE, max_tokens=8)


def test_preserve_text_and_tied_arrivals_but_hide_prompts(tmp_path):
    path = tmp_path / "trace"
    rows = [ROW, dict(ROW, prompt="  \n東京  ", max_tokens=12), dict(ROW, at_s=.25)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    trace = read_trace(path)
    assert trace == [Prompt(0, PRIVATE, 8), Prompt(0, "  \n東京  ", 12), Prompt(.25, PRIVATE, 8)]
    assert PRIVATE not in repr(trace)
    with pytest.raises(FrozenInstanceError):
        trace[0].at_s = .125


@pytest.mark.parametrize("line", [
    b"", b"\n", b"\xff", b"[]", b"{", b"null",
    b'{"at_s":0,"prompt":"SECRET-CONTENT","max_tokens":8,"max_tokens":9}',
    b'{"at_s":0,"prompt":"\\ud800","max_tokens":1}',
    *[json.dumps(dict(ROW, **change)).encode() for change in (
        dict(at_s=-1), dict(at_s=1), dict(at_s=math.nan), dict(at_s=math.inf),
        dict(at_s=False), dict(at_s="0"), dict(at_s=10**500), dict(max_tokens=0),
        dict(max_tokens=1.5), dict(max_tokens=True), dict(prompt=None), dict(prompt=" \n"),
        dict(prompt=["x"]), dict(prompt="a\0b"), dict(messages=[]), dict(ignore_eos=False),
    )],
])
def test_invalid_records_are_rejected_without_echoing_private_data(tmp_path, line):
    path = tmp_path / "trace"
    path.write_bytes(line)
    with pytest.raises(ValueError) as exc:
        read_trace(path)
    assert PRIVATE not in str(exc.value)


def test_decreasing_timestamp_fails_before_dispatch(tmp_path, monkeypatch):
    path = tmp_path / "trace"
    path.write_text("\n".join(json.dumps(dict(ROW, at_s=t)) for t in (0, 2, 1)), encoding="utf8")
    with pytest.raises(ValueError):
        read_trace(path)
    monkeypatch.setattr(measure, "_client", lambda *a, **k: pytest.fail("invalid trace reached client"))
    with pytest.raises(ValueError):
        drive("http://invalid", LlmtraceHooks(), [Prompt(t, PRIVATE, 8) for t in (0, 2, 1)], 1)


@pytest.mark.parametrize("timeout", [0, -1, math.nan, math.inf])
def test_no_unbounded_timeouts(monkeypatch, timeout):
    monkeypatch.setattr(measure, "_client", lambda *a, **k: pytest.fail("bad timeout reached client"))
    with pytest.raises(ValueError):
        drive("http://invalid", LlmtraceHooks(), [Prompt(0, PRIVATE, 8)], timeout)


def test_fixed_arrivals_and_caps_use_the_real_stream_reader_in_trace_order(monkeypatch, caplog):
    sent, finished = [], []
    last_started = asyncio.Event()
    trace = [Prompt(0, PRIVATE, 8), Prompt(.01, "second", 4), Prompt(.01, "third", 6)]

    async def respond(request):
        body = json.loads(request.content)
        sent.append((request.url.path, body))
        if body["prompt"] == PRIVATE:
            await asyncio.wait_for(last_started.wait(), timeout=1)
        elif body["prompt"] == "third":
            last_started.set()
        finished.append(body["prompt"])
        event = {"choices": [{"text": PRIVATE, "finish_reason": "length"}],
                 "usage": {"completion_tokens": body["max_tokens"]}}
        return httpx.Response(200, text="data: " + json.dumps(event) + "\n")

    def client(users, headers):
        assert users == 3 and headers == {"Authorization": PRIVATE}
        return httpx.AsyncClient(transport=httpx.MockTransport(respond))

    monkeypatch.setattr(measure, "_client", client)
    hooks = LlmtraceHooks(model_name="pinned", completions_path="/v1/custom", headers={"Authorization": PRIVATE})
    before = time.perf_counter()
    origin, outcomes = drive("http://trace.invalid/", hooks, trace, timeout=2)
    assert [o.tokens for o in outcomes] == [8, 4, 6]
    assert all(o.ok and o.token_source == "usage" and not o.text for o in outcomes)
    assert finished[-1] == PRIVATE
    for (url, body), prompt, outcome in zip(sent, trace, outcomes):
        assert url == "/v1/custom"
        assert body == dict(model="pinned", prompt=prompt.text, max_tokens=prompt.max_tokens, ignore_eos=True,
                            temperature=0, stream=True, stream_options={"include_usage": True})
        assert before <= origin and origin + prompt.at_s <= outcome.started_s <= time.perf_counter()
    assert PRIVATE not in repr(outcomes) + caplog.text


def test_untrusted_failure_content_and_malformed_stream_do_not_escape(monkeypatch, caplog):
    async def respond(request):
        if json.loads(request.content)["prompt"] == "first":
            return httpx.Response(400, text=PRIVATE)
        return httpx.Response(200, text='data: {"usage":{"completion_tokens":"SECRET-CONTENT"}}\n')

    monkeypatch.setattr(measure, "_client", lambda *a, **k: httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    _, outcomes = drive("http://trace.invalid", LlmtraceHooks(), [Prompt(0, x, 8) for x in ("first", PRIVATE)], 2)
    assert len(outcomes) == 2 and all(not o.ok for o in outcomes)
    assert outcomes[0].started_s is not None
    assert PRIVATE not in repr(outcomes) + caplog.text


def test_client_setup_failure_does_not_disclose_credentials(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError(PRIVATE)

    monkeypatch.setattr(measure, "_client", fail)
    with pytest.raises(ValueError) as error:
        drive("http://trace.invalid", LlmtraceHooks(), [Prompt(0, PRIVATE, 8)], 1)
    assert PRIVATE not in str(error.value)
