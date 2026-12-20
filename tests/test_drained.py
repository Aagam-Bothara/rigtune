"""An idle-looking SGLang snapshot alone cannot justify a shorter shutdown."""

import httpx
import pytest

from rigtune.backends import drained
from rigtune.backends.base import LlmtraceHooks


@pytest.fixture
def stats():
    return {"version": "0.5.23", "loads": [{
        "dp_rank": 0, "num_running_reqs": 0, "num_waiting_reqs": 0,
        "queues": {"waiting": 0, "grammar": 0, "paused": 0, "retracted": 0, "prealloc_ready": 0},
    }]}


@pytest.fixture
def experiment(monkeypatch, stats):
    client = httpx.Client

    class Engine:
        port = 1234
        stops = []
        requests = []
        replies = [False, True]
        flush = httpx.Response(200, text="Cache flushed.\nPlease check backend logs for more details.")
        failure = None
        running = True

        def alive(self):
            return self.running

        def stop(self, **kwargs):
            self.stops.append(kwargs)

        def gone(self):
            assert self.stops
            if len(self.replies) > 1:
                return self.replies.pop(0)
            return self.replies[0]

        def handle(self, req):
            self.requests.append((req.method, req.url.path))
            assert req.url.host == "127.0.0.1" and req.url.port == self.port
            if self.failure:
                raise self.failure
            if req.url.path == "/v1/loads":
                return httpx.Response(200, json=stats)
            return self.flush

        def run(self):
            return drained.stop_drained(self, LlmtraceHooks())

    engine = Engine()

    def local_client(**kwargs):
        assert kwargs["trust_env"] is False and 0 < kwargs["timeout"] <= 2
        return client(transport=httpx.MockTransport(engine.handle), **kwargs)

    monkeypatch.setattr(drained.httpx, "Client", local_client)
    monkeypatch.setattr(drained.time, "sleep", lambda _: None)
    return engine


@pytest.mark.parametrize("gone", [True, False])
def test_short_stop_requires_exit_of_whole_group(experiment, gone):
    experiment.replies = [False, gone]
    assert experiment.run() is gone
    assert experiment.requests == [("GET", "/v1/loads"), ("POST", "/flush_cache")]
    assert experiment.stops == [{"grace": 2.0}]


@pytest.mark.parametrize("update", [
    {"num_running_reqs": 1}, {"num_waiting_reqs": 1}, {"dp_rank": 1},
    {"num_running_reqs": False}, {"num_waiting_reqs": None}, {"queues": {}},
])
def test_busy_or_unknown_goes_through_normal_stop(experiment, stats, update):
    stats["loads"][0].update(update)
    assert experiment.run() is None
    assert experiment.requests == [("GET", "/v1/loads")] and experiment.stops == [{}]


@pytest.mark.parametrize("queue", ["waiting", "grammar", "paused", "retracted", "prealloc_ready"])
def test_any_queue_still_occupied_blocks_short_stop(experiment, stats, queue):
    stats["loads"][0]["queues"][queue] = 1
    assert experiment.run() is None
    assert experiment.requests == [("GET", "/v1/loads")] and experiment.stops == [{}]


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_extra_rank(experiment, stats, count):
    stats["loads"] *= count
    assert experiment.run() is None
    assert experiment.stops == [{}]


@pytest.mark.parametrize("response", [httpx.Response(400), httpx.Response(200, text="Unexpected")])
def test_stale_idle_snapshot_requires_live_confirmation(experiment, response):
    experiment.flush = response
    assert experiment.run() is None
    assert experiment.requests[-1] == ("POST", "/flush_cache") and experiment.stops == [{}]


def test_dead_process_is_not_probed(experiment):
    experiment.running = False
    assert experiment.run() is None
    assert not experiment.requests and experiment.stops == [{}]


def test_failed_probe_still_stops(experiment):
    experiment.failure = httpx.ReadTimeout("busy")
    assert experiment.run() is None
    assert experiment.stops == [{}]


def test_interrupt_still_stops_and_propagates(experiment):
    experiment.failure = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        experiment.run()
    assert experiment.stops == [{}]
