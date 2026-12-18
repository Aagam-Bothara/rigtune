"""Prefix-cache counters that restart during a level (review item 10): a counter whose _created time changed, or that
went backwards, or hits above queries, measured nothing usable, so the level's hits stay unknown. An endpoint
rigtune did not start may serve other traffic too, and its report says so."""

from __future__ import annotations

import importlib

from rigtune.calibrate import measure as M
from rigtune.calibrate.objectives import Constraints
from rigtune.models import Config, TrialMetrics

C = importlib.import_module("rigtune.bench.compare")  # the package exports a function of that name
LABEL = 'engine="0"'


def _counters(queries, hits, created=1000.0, hits_created=None):
    return {(M.PREFIX_QUERIES, LABEL): queries, (M.PREFIX_HITS, LABEL): hits,
            (M.PREFIX_QUERIES + "_created", LABEL): created,
            (M.PREFIX_HITS + "_created", LABEL): created if hits_created is None else hits_created}


def _reuse(before, after):
    m = TrialMetrics()
    M._engine_reuse(m, before, after)
    return m.prefix_reuse, m.reuse_source


def test_counters_read_across_a_level_give_its_hits():
    assert _reuse(_counters(100.0, 20.0), _counters(1100.0, 820.0)) == (0.8, "metrics")


def test_a_counter_that_restarted_during_the_level_leaves_the_hits_unknown():
    assert _reuse(_counters(100.0, 20.0), _counters(1100.0, 820.0, created=2000.0)) == (None, "none")
    assert _reuse(_counters(100.0, 20.0), _counters(1100.0, 820.0, hits_created=2000.0)) == (None, "none")
    assert _reuse(_counters(5000.0, 4000.0), _counters(300.0, 200.0)) == (None, "none")  # went backwards
    assert _reuse(_counters(100.0, 20.0), _counters(200.0, 500.0)) == (None, "none")  # more hits than queries


def test_counters_without_created_times_are_read_as_before():
    plain = lambda q, h: {(M.PREFIX_QUERIES, LABEL): q, (M.PREFIX_HITS, LABEL): h}  # noqa: E731
    assert _reuse(plain(100.0, 20.0), plain(1100.0, 820.0)) == (0.8, "metrics")


def _row(label, backend):
    level = TrialMetrics(tok_s=10.0, concurrency=8, requests=8, output_tokens=16, duration_s=1.0, prefix_reuse=0.5,
                         reuse_source="metrics")
    row = C.ComparisonRow(label=label, runtime=backend, config=Config(backend=backend, quant="bf16"),
                          config_key=label, ok=True, metrics=level.model_copy(update={"by_concurrency": {"8": level}}))
    C._score_row(row, "throughput", Constraints())
    return row


def test_an_endpoints_hits_are_said_to_include_any_other_traffic_on_it():
    result = C.ComparisonResult(rigtune_version="x", hardware_hash="h", gpu="GPU", cpu="c", model_id="m",
                                objective="throughput", workload="classify-shared", workload_spec={},
                                ttft_ceiling_ms=5000, rows=[_row("rigtune", "vllm"), _row("theirs", "endpoint:theirs")])
    md = C.to_markdown(result)
    assert "theirs's prefix hits include any other traffic its endpoint served meanwhile" in md
    alone = result.model_copy(update={"rows": [_row("rigtune", "vllm")]})
    assert "other traffic" not in C.to_markdown(alone)
