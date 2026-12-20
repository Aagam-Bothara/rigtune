"""The first cold pass of a shared-prefix workload, apart from primed throughput (PLAN-0.8 part F). The warm-up sends one
request per user at the busiest level before the shared prefix is cached; it was always thrown away, and is now
recorded on the trial (TrialMetrics.cold_pass) and shown beside the primed levels. It includes kernels compiling on
first use, and says so. Never scored."""

from __future__ import annotations

import importlib
import json

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure as M
from rigtune.calibrate.objectives import Constraints
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import Workload
from rigtune.models import Config, TrialMetrics

C = importlib.import_module("rigtune.bench.compare")  # the package exports a function of that name


def _fake(monkeypatch):
    calls = []

    async def fake_drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        cold = not calls
        calls.append(concurrency)
        return [M.RequestOutcome(ok=True, ttft_s=2.0 if cold else 0.05, duration_s=2.1 if cold else 0.1, tokens=2,
                                 token_source="usage") for _ in workload.prompts]

    monkeypatch.setattr(M, "_drive", fake_drive)
    return calls


def test_a_shared_prefix_trial_records_its_cold_first_pass_apart_from_its_levels(monkeypatch):
    calls = _fake(monkeypatch)
    wl = Workload(name="x", n_prompts=8, prefill_tokens=128, shared_prefix_tokens=96, decode_tokens=2,
                  concurrencies=(2, 4))
    m = M.run_trial("http://x", LlmtraceHooks(), wl, warmup=True, counter=TokenCounter(), first_start=True)
    assert calls[0] == 4  # the warm-up: one request per user at the busiest level
    cold = m.cold_pass
    assert cold["concurrency"] == 4 and cold["requests"] == 4 and cold["failed"] == 0
    assert cold["ttft_ms"] == 2000.0 and cold["ttft_p95_ms"] == 2000.0 and cold["wall_s"] >= 0
    assert cold["req_s"] is not None and cold["req_s"] > 0  # wall_s may round to 0.0 with an instant stand-in
    assert all(level.ttft_ms == 50.0 for level in m.by_concurrency.values())  # the levels are primed, as before
    assert json.loads(m.model_dump_json())["cold_pass"] == cold


def test_no_cold_pass_without_a_shared_prefix_or_a_warm_up(monkeypatch):
    _fake(monkeypatch)
    plain = Workload(name="x", n_prompts=8, prefill_tokens=128, decode_tokens=2, concurrencies=(2,))
    m = M.run_trial("http://x", LlmtraceHooks(), plain, warmup=True, counter=TokenCounter(), first_start=True)
    assert m.cold_pass == {} and "cold_pass" not in json.loads(m.model_dump_json())
    _fake(monkeypatch)
    shared = Workload(name="x", n_prompts=8, prefill_tokens=128, shared_prefix_tokens=96, decode_tokens=2,
                      concurrencies=(2,))
    assert M.run_trial("http://x", LlmtraceHooks(), shared, warmup=False, counter=TokenCounter(),
                       first_start=True).cold_pass == {}


def test_the_comparison_report_shows_each_rows_cold_pass_beside_its_primed_level():
    level = TrialMetrics(tok_s=16.0, concurrency=64, requests=128, output_tokens=256, duration_s=16.0,
                         ttft_ms=300.0, ttft_p95_ms=900.0)
    cold = {"concurrency": 64, "requests": 64, "failed": 0, "wall_s": 20.0, "req_s": 3.2, "ttft_ms": 9000.0,
            "ttft_p95_ms": 15000.0}
    row = C.ComparisonRow(label="rigtune", runtime="vllm", config=Config(backend="vllm", quant="bf16"),
                          config_key="k", ok=True,
                          metrics=level.model_copy(update={"by_concurrency": {"64": level}, "cold_pass": cold}))
    C._score_row(row, "throughput", Constraints())
    result = C.ComparisonResult(rigtune_version="x", hardware_hash="h", gpu="GPU", cpu="c", model_id="m",
                                objective="throughput", workload="classify-shared", workload_spec={},
                                ttft_ceiling_ms=5000, rows=[row])
    md = C.to_markdown(result)
    line = next(x for x in md.splitlines() if "cold first pass" in x)
    assert "rigtune: 64 requests at 64 users in 20.0 s (3.20 req/s), first token p95 15000 ms" in line
    assert "primed: 8.00 req/s at 64 users, first token p95 900 ms" in line
    plain = row.model_copy(update={"metrics": level.model_copy(update={"by_concurrency": {"64": level}})})
    assert "cold first pass" not in C.to_markdown(result.model_copy(update={"rows": [plain]}))
