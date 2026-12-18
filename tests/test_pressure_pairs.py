"""Count simultaneous pressure on one engine independently of the original peak figures."""

import httpx
import pytest

from rigtune.calibrate.pressure import CacheWatch, Reading


def _at(t, cache, waiting, preempted=None):
    fields = {"cache_peak": {"0": cache}, "waiting_peak": {"0": waiting}}
    if preempted is not None:
        fields["preempted"] = {"0": preempted}
    return Reading(t, t + 1, fields)


def test_disjoint_peaks_cannot_trigger_a_cache_trial():
    watch = CacheWatch("http://unused", None)
    watch._readings = [_at(1, 1, 5), _at(3, .99, 0), _at(5, .4, 6), _at(7, .89999, 2), _at(10, .96, 3)]
    windows = [(3, 8)]
    assert watch.summary(windows) == {"cache_peak": .99, "waiting_peak": 6}
    assert watch.paired(windows) == {
        "samples": 3, "high_and_waiting": 0, "peak_cache": .99, "waiting_at_peak_cache": 0,
        "peak_waiting": 6, "cache_at_peak_waiting": .4,
    }


def test_vllm_series_for_one_engine_and_only_complete_polls_within_each_run():
    watch = CacheWatch("http://unused", "/metrics")

    def scrape(t, cache, waiting, count):
        label = '{engine="0",model_name="a,b"}'
        text = (f"vllm:kv_cache_usage_perc{label} {cache}\n"
                f"vllm:num_requests_waiting{label} {waiting}\n"
                f"vllm:num_preemptions_total{label} {count}\n")
        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=text))) as client:
            watch._client = client
            return Reading(t, t + 1, watch._read())

    watch._readings = [scrape(0, 1, 2, 7), scrape(2, .90, 1, 8), scrape(4, .96, 8, 8),
                       scrape(6, .95, 2, 8), scrape(8, .5, 0, 9), scrape(10, 1, 4, 10)]
    assert watch.paired([(2, 4.5), (7, 10)]) == {
        "samples": 2, "high_and_waiting": 1, "preempted": 3, "peak_cache": .9, "waiting_at_peak_cache": 1,
        "peak_waiting": 1, "cache_at_peak_waiting": .9,
    }
    assert watch.paired([(2, 4.5), (6, 6.5)]) == {}


@pytest.mark.parametrize("bad", [
    {},
    {"cache_peak": {"0": 1}},
    {"waiting_peak": {"0": 4}},
    {"cache_peak": {"0": 1}, "waiting_peak": {"1": 3}},
    {"cache_peak": {"0": 1, "1": .2}, "waiting_peak": {"0": 0, "1": 3}},
    {"cache_peak": {"0": 1.1}, "waiting_peak": {"0": 2}},
    {"cache_peak": {"0": .9}, "waiting_peak": {"0": .2}},
])
def test_missing_or_unusable_polls_leave_pairing_unknown(bad):
    watch = CacheWatch("http://unused", None)
    watch._readings = [_at(2, .9, 3), Reading(4, 5, bad)]
    assert watch.paired([(1, 7)]) == {}


def test_different_vllm_ranks_cannot_make_a_pair():
    watch = CacheWatch("http://unused", "/metrics")
    watch._readings = [Reading(2, 3, {
        "cache_peak": {'vllm:kv_cache_usage_perc{engine="0"}': 1},
        "waiting_peak": {'vllm:num_requests_waiting{engine="1"}': 3},
    })]
    assert watch.paired([(1, 4)]) == {}


@pytest.mark.parametrize("middle", [None, 0])
def test_interrupted_preemption_counter_cannot_supply_evidence(middle):
    watch = CacheWatch("http://unused", None)
    watch._readings = [_at(0, 0, 0, 5), _at(2, 1, 3, middle), _at(4, .5, 0, 6)]
    assert watch.paired([(1, 4)]) == {}


def test_record_occupancy_and_queue_at_the_same_instant_without_crossing_peaks():
    watch = CacheWatch("http://unused", None)
    watch._readings = [_at(0, 1, 400), _at(2, .90004, 2), _at(4, .9, 30), _at(6, .3, 60)]
    row = watch.paired([(2, 7)])
    assert (row["peak_cache"], row["waiting_at_peak_cache"]) == (.90004, 2)
    assert (row["peak_waiting"], row["cache_at_peak_waiting"]) == (60, .3)
    assert row["high_and_waiting"] == 2


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("old,rank,expected", [
    (".99", "0", .2), ("NaN", "0", .2), (".99", "1", None),
])
def test_vllm_prefers_current_cache_gauge_for_the_same_rank(reverse, old, rank, expected):
    lines = [
        'vllm:kv_cache_usage_perc{engine="0"} .2',
        f'vllm:gpu_cache_usage_perc{{engine="{rank}"}} {old}',
        'vllm:num_requests_waiting{engine="0"} 2',
    ]
    text = "\n".join(reversed(lines) if reverse else lines)
    watch = CacheWatch("http://unused", "/metrics")
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=text))) as client:
        watch._client = client
        watch._readings = [Reading(1, 2, watch._read())]
    paired = watch.paired([(0, 3)])
    if expected is None:  # Two engines, so one waiting count cannot tell us about both.
        assert paired == {}
    else:
        assert paired["samples"] == 1 and paired["high_and_waiting"] == 0
        assert paired["peak_cache"] == paired["cache_at_peak_waiting"] == expected
        assert watch.summary([(0, 3)])["cache_peak"] == expected
