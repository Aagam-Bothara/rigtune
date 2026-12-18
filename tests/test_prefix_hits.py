"""Measured prefix-cache hits on workloads whose prompts share a prefix (PLAN-0.8 part F): a flat level of such a
workload reads the engine's own prefix-cache counters around it, as session levels always have, and records the
share they report. Never estimated: an engine without the counters leaves it unknown."""

from __future__ import annotations

import importlib
import json

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure as M
from rigtune.calibrate.objectives import Constraints
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import Workload, get_workload
from rigtune.models import Config, TrialMetrics

C = importlib.import_module("rigtune.bench.compare")  # the package exports a function of that name


def test_a_shared_prefix_or_a_session_file_reads_the_engines_prefix_counters():
    assert M._reads_prefix_counters(get_workload("classify-shared"))
    assert M._reads_prefix_counters(get_workload("chat-system"))
    assert not M._reads_prefix_counters(get_workload("default"))
    assert M._reads_prefix_counters(Workload(name="s", sessions=True, source="file:x.jsonl"))


def _counters(queries, hits):
    return {(M.PREFIX_QUERIES, 'engine="0"'): queries, (M.PREFIX_HITS, 'engine="0"'): hits}


def test_a_flat_shared_prefix_level_records_the_hits_its_engine_counted(monkeypatch):
    readings = iter([_counters(1000.0, 200.0), _counters(11000.0, 8200.0)])
    monkeypatch.setattr(M, "_prefix_counters", lambda base_url, hooks: next(readings))

    async def fake_drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=0.1, tokens=2, token_source="usage")
                for _ in workload.prompts]

    monkeypatch.setattr(M, "_drive", fake_drive)
    wl = Workload(name="x", n_prompts=4, prefill_tokens=128, shared_prefix_tokens=96, decode_tokens=2,
                  concurrencies=(2,))
    m = M.run_trial("http://x", LlmtraceHooks(metrics_path="/metrics"), wl, warmup=False, counter=TokenCounter())
    level = m.by_concurrency["2"]
    assert (level.prefix_reuse, level.reuse_source) == (0.8, "metrics")


def test_without_the_counters_the_hits_stay_unknown(monkeypatch):
    monkeypatch.setattr(M, "_prefix_counters", lambda base_url, hooks: None)

    async def fake_drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        return [M.RequestOutcome(ok=True, ttft_s=0.05, duration_s=0.1, tokens=2, token_source="usage")
                for _ in workload.prompts]

    monkeypatch.setattr(M, "_drive", fake_drive)
    wl = Workload(name="x", n_prompts=4, prefill_tokens=128, shared_prefix_tokens=96, decode_tokens=2,
                  concurrencies=(2,))
    level = M.run_trial("http://x", LlmtraceHooks(), wl, warmup=False, counter=TokenCounter()).by_concurrency["2"]
    assert level.prefix_reuse is None and level.reuse_source == "none"


def _row(level):
    return C.ComparisonRow(label="rigtune", runtime="vllm", config=Config(backend="vllm", quant="bf16"),
                           config_key="k", ok=True, metrics=level.model_copy(update={"by_concurrency": {"8": level}}))


def test_a_comparison_records_and_shows_the_measured_hits_of_a_flat_level_only():
    hit = TrialMetrics(tok_s=10.0, concurrency=8, requests=8, output_tokens=16, duration_s=1.0,
                       prefix_reuse=0.82, reuse_source="metrics")
    row = _row(hit)
    C._score_row(row, "throughput", Constraints())
    assert (row.scored_prefix_reuse, row.scored_reuse_source) == (0.82, "metrics")
    result = C.ComparisonResult(rigtune_version="x", hardware_hash="h", gpu="GPU", cpu="c", model_id="m",
                                objective="throughput", workload="classify-shared", workload_spec={},
                                ttft_ceiling_ms=5000, rows=[row])
    md = C.to_markdown(result)
    assert "| prefix hits |" in md and "| 82% (metrics) |" in md
    unknown = _row(TrialMetrics(tok_s=10.0, concurrency=8, requests=8, output_tokens=16, duration_s=1.0))
    C._score_row(unknown, "throughput", Constraints())
    assert unknown.scored_prefix_reuse is None
    assert "scored_prefix_reuse" not in json.loads(unknown.model_dump_json())
    assert "prefix hits" not in C.to_markdown(result.model_copy(update={"rows": [unknown]}))
    # A session file's levels record their reuse in their own fields, and their report is unchanged.
    session = _row(hit.model_copy(update={"sessions": 4}))
    C._score_row(session, "throughput", Constraints())
    assert session.scored_prefix_reuse is None
