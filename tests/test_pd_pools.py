"""Disaggregated pools (kP + mD): several prefill and decode engines, measured on 4+ GPUs and served as calibrated."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from rigtune import disagg as D
from rigtune.calibrate.workload import Workload
from rigtune.models import Config, DisaggSpec, TrialMetrics, TrialResult
from tests.conftest import make_hw
from tests.test_measure_and_proxy import _Server
from tests.test_phases import FakePDBackend, _decode_engine, _pd_spec, _prefill_engine


def _gpus(n: int):
    hw = make_hw("a100")
    for i in range(1, n):
        hw.gpus.append(hw.gpus[0].model_copy(update={"index": i, "uuid": f"GPU-{i}"}))
    return hw


def test_a_pool_spec_keys_and_writes_its_gpus_and_a_pair_reads_as_before():
    pair = _pd_spec()
    assert pair.prefill_pool == [0] and pair.decode_pool == [1]
    assert "prefill_gpus" not in json.loads(pair.model_dump_json())  # a pair is written as it always was
    pools = pair.model_copy(update={"prefill_gpus": [0], "decode_gpus": [1, 2, 3]})
    assert pools.key().startswith("pd[gpus0:") and "-> gpus1,2,3:" in pools.key()
    assert DisaggSpec.model_validate_json(pools.model_dump_json()).decode_pool == [1, 2, 3]


def test_pool_splits_need_four_gpus():
    assert D.pool_splits(2) == [] and D.pool_splits(3) == []
    assert D.pool_splits(4) == [1, 2, 3]
    assert D.pool_splits(6) == [1, 3, 5] and D.pool_splits(8) == [2, 4, 6]


def test_pool_candidates_spread_a_measured_pair_over_every_gpu(prepared_vllm):
    be = __import__("rigtune.backends", fromlist=["get_backend"]).get_backend("vllm")
    pair = DisaggSpec(prefill=Config(backend="vllm", quant="bf16", ctx=4096, batch=64),
                      decode=Config(backend="vllm", quant="bf16", ctx=4096, batch=256))
    pools = D.pool_candidates(_gpus(4), be, prepared_vllm, pair)
    assert [(p.prefill_pool, p.decode_pool) for p in pools] == [([0], [1, 2, 3]), ([0, 1], [2, 3]), ([0, 1, 2], [3])]
    assert all(p.prefill == pair.prefill and p.decode == pair.decode for p in pools)
    assert D.pool_candidates(_gpus(2), be, prepared_vllm, pair) == []


def test_the_router_picks_the_prefill_engine_by_prefix_and_the_decode_engine_by_load():
    pre_apps, dec_apps = [_prefill_engine(), _prefill_engine()], [_decode_engine(), _decode_engine()]
    servers = [_Server(a) for a in (*pre_apps, *dec_apps)]
    for s in servers:
        s.__enter__()
    try:
        app = D.create_pd_app([s.url for s in servers[:2]], [s.url for s in servers[2:]])
        with TestClient(app) as client:
            history = "x" * 6000
            for k in range(4):  # one conversation, turn after turn: its prefix stays on one prefill engine
                body = {"model": "m", "messages": [{"role": "user", "content": history}, {"role": "assistant",
                        "content": "a"}, {"role": "user", "content": f"turn {k}"}], "max_tokens": 2}
                assert client.post("/v1/chat/completions", json=body).status_code == 200
            assert sorted(len(a.state.seen) for a in pre_apps) == [0, 4]
            assert [len(a.state.seen) for a in dec_apps] == [2, 2]  # decode by load: idle engines alternate
            snap = client.get("/rigtune/cluster").json()
            assert len(snap["prefill"]) == 2 and len(snap["decode"]) == 2
            assert sum(r["chosen_where_prefix_expected_cached"] for r in snap["prefill"]) == 3
            assert all(r["in_flight"] == 0 for r in (*snap["prefill"], *snap["decode"]))
            health = client.get("/health").json()
            assert health["prefill"] == [s.url for s in servers[:2]] and len(health["decode"]) == 2
    finally:
        for s in servers:
            s.__exit__(None, None, None)


def test_a_pair_keeps_its_single_urls_in_health():
    pre_app, dec_app = _prefill_engine(), _decode_engine()
    with _Server(pre_app) as pre, _Server(dec_app) as dec:
        with TestClient(D.create_pd_app(pre.url, dec.url)) as client:
            h = client.get("/health").json()
            assert h["prefill"] == pre.url and h["decode"] == dec.url


def test_the_runner_launches_a_pool_and_measures_it_through_one_router(tmp_path):
    be = FakePDBackend()
    wl = Workload(n_prompts=4, prefill_tokens=8, decode_tokens=4, concurrencies=(2,))
    runner = D.DisaggTrialRunner(be, None, make_hw("cpu"), wl, log_dir=tmp_path, startup_timeout=15)
    pools = _pd_spec().model_copy(update={"prefill_gpus": [0], "decode_gpus": [1, 2]})
    res = runner.run(pools, "pd-pools")
    assert res.ok, res.error
    assert res.disagg.decode_pool == [1, 2] and res.metrics.output_tokens == 16
    assert be.pd_launches == ["prefill", "decode", "decode"]


def test_the_supervisor_keeps_a_pool_alive_and_reports_it(tmp_path):
    be = FakePDBackend()
    pools = _pd_spec().model_copy(update={"prefill_gpus": [0, 1], "decode_gpus": [2, 3]})
    sup = D.DisaggSupervisor(be, pools, None, log_dir=tmp_path, startup_timeout=15)
    sup.start()
    try:
        assert sup.healthy() and len(sup.prefill_urls) == 2 and len(sup.decode_urls) == 2
        st = sup.status()
        assert st["prefill"]["gpus"] == [0, 1] and st["decode"]["gpus"] == [2, 3] and len(st["decode"]["pids"]) == 2
        with TestClient(D.create_pd_app(lambda: sup.prefill_urls, lambda: sup.decode_urls)) as client:
            r = client.post("/v1/completions", json={"model": "fake", "prompt": "hi", "max_tokens": 3})
            assert r.status_code == 200
    finally:
        sup.stop()
    assert not sup.pair.alive()


class _PoolRunner:
    """Pairs at one speed, pools faster by their decode engines; records what it ran."""

    def __init__(self, tok_s: float):
        self.tok_s = tok_s
        self.calls = []

    def run(self, spec: DisaggSpec, stage: str) -> TrialResult:
        self.calls.append((stage, len(spec.prefill_pool), len(spec.decode_pool)))
        m = TrialMetrics(tok_s=self.tok_s * len(spec.decode_pool) * (1.05 if spec.decode.batch == 256 else 1.0),
                         ttft_ms=60, tpot_ms=6, requests=48, output_tokens=6000)
        return TrialResult(config=spec.decode, stage=stage, metrics=m, disagg=spec)


@pytest.fixture
def four_gpu_unified(no_network, spec, monkeypatch):
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    monkeypatch.setattr(D, "connector_available", lambda pkg: True)
    hw = _gpus(4)
    candidates, reg = select(hw, spec, force="vllm")
    base = calibrate(hw, spec, "throughput", prepare_and_plan(hw, spec, candidates, reg), reg, runner=FakeRunner())
    return hw, reg, base


def test_calibration_measures_pools_of_the_best_pair_on_four_gpus(four_gpu_unified, spec):
    hw, reg, base = four_gpu_unified
    runner = _PoolRunner(D._unified_reference(base).metrics.tok_s)
    p = D.calibrate_disaggregated(hw, spec, "throughput", base, reg, phases="disaggregated", runner=runner)
    pools = [c for c in runner.calls if c[0] == "pd-pools"]
    assert pools == [("pd-pools", 1, 3), ("pd-pools", 2, 2), ("pd-pools", 3, 1)]
    assert p.disagg is not None and p.disagg.decode_pool == [1, 2, 3] and p.disagg.prefill_pool == [0]
    assert p.disagg.decode.batch == 256  # the best pair's configurations
    assert any("1P+3D, 2P+2D, 3P+1D" in n for n in p.notes)


def test_measured_in_flight_counts_every_decode_engine(hw_a100, spec, prepared_vllm):
    from rigtune.serve.limits import measured_in_flight
    from tests.test_cache_and_pipeline import _profile

    profile = _profile(hw_a100, spec, prepared_vllm)
    profile.served_concurrency = None
    profile.disagg = _pd_spec(batch=8).model_copy(update={"decode_gpus": [1, 2, 3]})
    assert measured_in_flight(profile) == 24


def test_a_pool_pays_for_every_engine():
    from rigtune.calibrate.objectives import gpus_of

    pools = _pd_spec().model_copy(update={"prefill_gpus": [0], "decode_gpus": [1, 2, 3]})
    trial = TrialResult(config=pools.decode, stage="pd-pools", metrics=TrialMetrics(tok_s=1.0), disagg=pools)
    assert gpus_of(trial) == 4
    assert gpus_of(trial.model_copy(update={"disagg": _pd_spec()})) == 2


def test_the_router_frees_every_slot_whatever_goes_wrong():
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    failing = FastAPI()
    failing.add_api_route("/v1/completions", lambda: JSONResponse({"error": "no"}, status_code=500), methods=["POST"])
    with _Server(failing) as bad, _Server(_prefill_engine()) as pre, _Server(_decode_engine()) as dec:
        dead = "http://127.0.0.1:9"
        for prefills, decodes, code, prefilled in (
                ([bad.url, bad.url], [dec.url, dec.url], 500, False),  # the prefill refuses
                ([dead, dead], [dec.url, dec.url], 502, False),  # no prefill engine
                ([pre.url, pre.url], [dead, dead], 502, True)):  # no decode engine, after a good prefill
            app = D.create_pd_app(prefills, decodes, poll_s=None)  # what requests find, not a poll
            with TestClient(app) as client:
                assert client.post("/v1/completions", json={"prompt": "p" * 3000, "max_tokens": 2}).status_code == code
                snap = client.get("/rigtune/cluster").json()
                assert all(r["in_flight"] == 0 for r in (*snap["prefill"], *snap["decode"]))
                remembered = sum(r["prefix_blocks_remembered"] for r in snap["prefill"])
                assert (remembered > 0) is prefilled  # only a prefill that answered holds the prompt


def test_a_pool_has_no_decode_power_setting_and_its_engines_their_own_ports(tmp_path):
    from rigtune.power import PowerSetting

    seen = []

    class Recording(FakePDBackend):
        def disagg_launch_spec(self, cfg, model, port, role, kv_transfer_config, gpu_index, side_channel_port):
            seen.append((role, gpu_index, port, side_channel_port))
            return super().disagg_launch_spec(cfg, model, port, role, kv_transfer_config, gpu_index,
                                              side_channel_port)

    wl = Workload(n_prompts=2, prefill_tokens=8, decode_tokens=4, concurrencies=(1,))
    runner = D.DisaggTrialRunner(Recording(), None, make_hw("cpu"), wl, log_dir=tmp_path, startup_timeout=15,
                                 power_for_gpu=lambda i: None, power_settle_s=0)
    pools = _pd_spec().model_copy(update={"prefill_gpus": [0], "decode_gpus": [1, 2]})
    out = runner.sweep(pools, [PowerSetting(), PowerSetting(power_limit_w=245)], "pd-power")
    assert out[0].ok and not out[1].ok and "one decode engine" in out[1].error
    assert [(r, g) for r, g, _, _ in seen] == [("prefill", 0), ("decode", 1), ("decode", 2)]
    ports = [p for _, _, p, s in seen] + [s for _, _, _, s in seen]
    assert len(set(ports)) == 6  # an HTTP port and a KV side channel each, none shared


def test_calibration_skips_the_power_stage_for_a_pool_of_decode_engines(four_gpu_unified, spec):
    hw, reg, base = four_gpu_unified

    class Ctl:
        def capabilities(self):
            raise AssertionError("the power stage ran")

    runner = _PoolRunner(D._unified_reference(base).metrics.tok_s)
    p = D.calibrate_disaggregated(hw, spec, "throughput", base, reg, phases="disaggregated", runner=runner,
                                  power_mode="cap", power_controller=Ctl())
    assert p.disagg.decode_pool == [1, 2, 3]
    assert any("power stage skipped" in n and "pool" in n for n in p.notes)
    assert any(n.startswith("best pools (4 GPUs") for n in p.notes)


def test_a_connector_config_naming_an_engine_id_measures_no_pools(prepared_vllm):
    from rigtune.backends import get_backend

    pair = DisaggSpec(prefill=Config(backend="vllm", quant="bf16", ctx=4096, batch=64),
                      decode=Config(backend="vllm", quant="bf16", ctx=4096, batch=256),
                      kv_transfer_config={"kv_connector": "NixlConnector", "engine_id": "fixed"})
    assert D.pool_candidates(_gpus(4), get_backend("vllm"), prepared_vllm, pair) == []


def test_a_pool_and_its_pair_are_not_the_same_configuration_at_different_power():
    from rigtune.calibrate.objectives import _variant_key

    pair = _pd_spec()
    pools = pair.model_copy(update={"prefill_gpus": [0], "decode_gpus": [1, 2, 3]})
    as_trial = lambda s: TrialResult(config=s.decode, stage="pd", metrics=TrialMetrics(tok_s=1.0), disagg=s)  # noqa: E731
    assert _variant_key(as_trial(pair)) != _variant_key(as_trial(pools))
