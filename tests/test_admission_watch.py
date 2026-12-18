"""An admission cap needs concurrent running and capacity-waiting evidence from one vLLM engine."""

from types import SimpleNamespace

import httpx
import pytest

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import pressure
from rigtune.calibrate.admission_watch import AdmissionWatch, active_override

# vLLM 0.33.0 v1/metrics/loggers.py:499,526-566,1146-1161. Prometheus
# exposes the two reason gauges alongside the total, even when both are zero.
POLL = """# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="org/test"} 8.0
vllm:num_requests_waiting{engine="0",model_name="org/test"} 3.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="org/test",reason="capacity"} 3.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="org/test",reason="deferred"} 0.0
"""


def watch():
    return AdmissionWatch("http://unused", LlmtraceHooks(metrics_path="/metrics", model_name="org/test"))


def scrape(observer, text, sent, answered):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=text))
    with httpx.Client(transport=transport) as observer._client:
        return pressure.Reading(sent, answered, observer._read())


def test_real_watch_uses_response_clock_and_one_scrape(monkeypatch):
    observer = watch()
    seen = []

    def respond(req):
        seen.append(req.url.path)
        if req.url.path == "/rigtune/cluster":
            return httpx.Response(404)
        return httpx.Response(200, text=POLL)

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    clock = iter((0, 1, 1.5, 1.75, 2, 3))
    monkeypatch.setattr(pressure, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(observer, "_poll", observer._take)
    observer.start()
    observer.stop()
    assert seen == ["/rigtune/cluster", "/metrics", "/metrics", "/metrics"]
    assert observer.samples(1, 2) == [(.75, 8, 3)]


def test_do_not_mix_polls_or_include_out_of_window_failures():
    observer = watch()
    second = POLL.replace("8.0", "2").replace("3.0", "9")
    observer._readings = [scrape(observer, "", 0, 1.1), scrape(observer, POLL, 1.5, 2),
                          scrape(observer, second, 2.25, 2.5), scrape(observer, "", 2.75, 3.5)]
    assert observer.samples(1, 3) == [(1, 8, 3), (1.5, 2, 9)]
    assert observer.samples(0, 4) == []
    assert observer.samples(0, float("inf")) == []


@pytest.mark.parametrize("bad", [
    "", POLL.splitlines()[1], POLL.replace("8.0", "NaN"), POLL.replace("8.0", "1.1"),
    POLL.replace("8.0", "-1"), POLL.replace("8.0", "1 extra"),
    POLL.replace("3.0", "4", 1), POLL.replace("3.0", "2").replace("0.0", "1").replace(" 2\n", " 3\n", 1),
    POLL.replace("deferred", "unknown"), POLL.replace('engine="0"', 'engine="1"', 1),
    POLL.replace('engine="0"', 'engine="1"'), POLL.replace("org/test", "other"),
    POLL.replace('engine="0",', ""), POLL.replace('engine="0",', 'engine="0",engine="0",'),
    POLL + POLL, POLL + POLL.replace('engine="0"', 'engine="1"'),
    "\n".join(POLL.splitlines()[:-1]),
])
def test_missing_malformed_mixed_or_deferred_invalidates_window(bad):
    observer = watch()
    observer._readings = [scrape(observer, POLL, 0, 1), scrape(observer, bad, 2, 3)]
    assert observer.samples(0, 3) == []


def test_inconsistent_timestamps_are_unknown():
    observer = watch()
    observer._readings = [scrape(observer, POLL, 1, 2), scrape(observer, POLL, 1.5, 2.5)]
    assert observer.samples(0, 3) == []


@pytest.mark.parametrize("method", ["dflash", "dspark"])
def test_real_draft_overrides_are_not_requested_caps(method):
    line = (f"The {method} draft pass needs 64 query tokens per request within "
            "max_num_batched_tokens=1024. Overriding max_num_active_seqs from 32 to 16.")
    assert active_override("WARNING [config.py] " + line)
    assert not active_override("INFO scheduler_config: max_num_active_seqs=32, max_num_seqs=64")


@pytest.mark.parametrize("warning", [
    "Overriding cudagraph_mode from FULL to PIECEWISE.",
    "not supported; setting cudagraph_mode=NONE because ...",
    "Truncating max_cudagraph_capture_size to 8",
    "cudagraph_capture_sizes specified in compilation_config [1,2] is overridden by config [1]",
    "Enforce eager set, disabling torch.compile and CUDAGraphs.",
])
def test_graph_overrides_also_invalidate_the_comparison(warning):
    assert active_override(warning)
