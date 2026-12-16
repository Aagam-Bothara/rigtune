"""A host-RAM KV-cache tier for `--layout replicas`: one RAM cache per engine, with every budget check made for all
the engines of the machine together. Fakes only: no engine, no GPU."""

from __future__ import annotations

import json
import time

import pytest

import rigtune.backends.sglang as sg
import rigtune.backends.vllm as vl
import rigtune.memory as memmod
from rigtune import kvtier
from rigtune.backends import get_backend
from rigtune.layout import _replica_cfg
from rigtune.memory import host_tier_budget
from rigtune.models import Config, GiB, StartupCost
from tests.test_layout_by_level import _metrics
from tests.test_tpxdp import _gpus


@pytest.fixture
def engines(monkeypatch, tmp_home):
    monkeypatch.setattr(vl, "_offload_features", lambda: frozenset({"cpu", "hma", "shm"}))
    monkeypatch.setattr(vl, "_shm_free", lambda: 2000 * GiB)
    monkeypatch.setattr(sg, "_hicache_features", lambda: frozenset({"hicache", "file", "file_cap"}))
    monkeypatch.setattr(sg, "sglang_python", lambda: "python")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(memmod, "disk_tier_budget", lambda root: 1000 * GiB)
    monkeypatch.setattr(kvtier, "refusal", lambda *a, **k: None)  # a local disk, whatever this machine has
    return tmp_home


def _machine(free_gib, gpus=4):
    hw = _gpus(gpus)
    hw.cpu.ram_total_bytes = hw.cpu.ram_free_bytes = free_gib * GiB
    return hw


def _cfg(backend="vllm", **kw):
    fields = {"ctx": 8192, "batch": 64, "gpu_memory_utilization": 0.9 if backend == "vllm" else 0.88, **kw}
    return Config(backend=backend, quant="bf16", **fields)


# --------------------------------------------------------------------------- the budget, for all engines together


def _most(hw, backend, pm, engines, **kw):
    """The largest tier in GiB that `engines` engines may each have."""
    from rigtune.pipeline import tier_refusal

    be = get_backend(backend)
    return max((n for n in range(1, 400)
                if tier_refusal(hw, be, pm, _cfg(backend, kv_tier=f"host:{n}", **kw), engines=engines) is None),
               default=0)


@pytest.mark.parametrize("backend, reserve", [("vllm", 8), ("sglang", 10)])
def test_every_engines_tier_and_reserve_comes_out_of_the_same_ram(engines, prepared_vllm, backend, reserve):
    hw = _machine(400)
    one = host_tier_budget(hw, reserve * GiB) // GiB
    assert _most(hw, backend, prepared_vllm, 1) == min(399, one)
    four = host_tier_budget(hw, 4 * reserve * GiB)  # each engine's own host memory is beside its tier
    assert _most(hw, backend, prepared_vllm, 4) == four // 4 // GiB < one // 4


def test_dev_shm_holds_every_vllm_engines_tier(engines, prepared_vllm, monkeypatch):
    from rigtune.pipeline import tier_refusal

    monkeypatch.setattr(vl, "_shm_free", lambda: 100 * GiB)
    hw = _machine(1000)
    assert _most(hw, "vllm", prepared_vllm, 1) == 100 and _most(hw, "vllm", prepared_vllm, 4) == 25
    why = tier_refusal(hw, get_backend("vllm"), prepared_vllm, _cfg(kv_tier="host:26"), engines=4)
    assert why == ("the tiers of 4 engines take 104 GiB of host RAM together and 100 GiB of /dev/shm, where vLLM keeps "
                   "its CPU tier, is free")


def test_sglangs_second_pool_is_counted_on_every_engine(engines, prepared_vllm):
    hw = _machine(400)
    eagle = {"spec_decode": "eagle3:lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B:3"}
    room = host_tier_budget(hw, 4 * 10 * GiB)
    assert _most(hw, "sglang", prepared_vllm, 4, **eagle) == room // 8 // GiB


def test_replicas_get_no_disk_tier(engines, prepared_vllm):
    from rigtune.pipeline import tier_refusal

    hw, be, cfg = _machine(400), get_backend("sglang"), _cfg("sglang", kv_tier="host:8+disk:60")
    assert tier_refusal(hw, be, prepared_vllm, cfg) is None
    assert "host RAM only" in tier_refusal(hw, be, prepared_vllm, cfg, engines=2)


# --------------------------------------------------------------------------- launching and serving


class _Proc:
    def __init__(self, port):
        self.port, self.pid, self.stopped = port, 4242, False

    def wait_ready(self, timeout=0):
        return True

    def alive(self):
        return not self.stopped

    def stop(self):
        self.stopped = True


@pytest.fixture
def served(engines, monkeypatch):
    """Engines launched as stand-ins that take their tier's RAM (and /dev/shm) while they run, on a machine with
    `ram["free"]` GiB free to begin with; `ram["probed"]` counts the looks at it."""
    import rigtune.hardware as hwmod
    import rigtune.serve.supervisor as sup
    from rigtune.models import CPUInfo

    ram, launched = {"free": 200, "probed": 0}, []

    def flag(args, name):
        return args[args.index(name) + 1] if name in args else None

    def held():
        return sum(gib for gib, p in launched if p is not None and p.alive())

    def probe():
        ram["probed"] += 1
        return CPUInfo(ram_total_bytes=1000 * GiB, ram_free_bytes=(ram["free"] - held()) * GiB)

    class Process(_Proc):
        def __init__(self, spec, port, url, log_path=None):
            super().__init__(port)
            self.spec = spec
            transfer = flag(spec.args, "--kv-transfer-config")
            gib = (json.loads(transfer)["kv_connector_extra_config"]["cpu_bytes_to_use"] / GiB if transfer
                   else int(flag(spec.args, "--hicache-size") or 0) * 1e9 / GiB)
            launched.append((gib, self))

        def start(self):
            return self

    monkeypatch.setattr(hwmod, "probe_cpu", probe)
    monkeypatch.setattr(sup, "Process", Process)
    monkeypatch.setattr(sup.Supervisor, "_startup_record", lambda self, process: StartupCost())
    monkeypatch.setattr(sup.Supervisor, "healthy", lambda self: self.process.alive())
    return ram, launched


def _supervisor(pm, cfg, gpus=(0, 1, 2, 3)):
    from rigtune.layout import ReplicaSupervisor

    return ReplicaSupervisor(get_backend(cfg.backend), cfg, pm, list(gpus), health_interval=0.01)


def test_each_replica_is_launched_with_the_tier_and_a_tensor_parallel_one_without(engines, prepared_vllm):
    be = get_backend("vllm")
    spec = be.replica_launch_spec(_cfg(kv_tier="host:40"), prepared_vllm, 8100, 1)
    config = json.loads(spec.args[spec.args.index("--kv-transfer-config") + 1])
    assert config["kv_connector_extra_config"]["cpu_bytes_to_use"] == 40 * GiB  # this engine's own, not a share
    assert spec.env["CUDA_VISIBLE_DEVICES"] == "1"
    assert "--kv-transfer-config" not in be.replica_launch_spec(_cfg(kv_tier="host:40", tp=2), prepared_vllm, 8100,
                                                               [0, 1]).args
    assert _replica_cfg(_cfg(kv_tier="host:40")).kv_tier == "host:40"
    assert _replica_cfg(_cfg(kv_tier="host:40", tp=2)).kv_tier is None


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_replicas_whose_tiers_fit_together_are_served_with_them(served, prepared_vllm, backend):
    ram, launched = served  # 200 GiB free: 4 x 30 fits, and the fourth engine starts with 110 GiB of it left
    sup = _supervisor(prepared_vllm, _cfg(backend, kv_tier="host:30"))
    sup.start()
    assert ram["probed"] == 1 and len(launched) == 4 and all(gib > 29 for gib, _ in launched)
    assert [r["kv_tier"] for r in sup.status()["replicas"]] == [{"tier": "host:30", "warning": None}] * 4
    sup.stop()


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_tiers_that_no_longer_fit_together_are_left_out_of_every_engine(served, prepared_vllm, backend, caplog):
    ram, launched = served
    ram["free"] = 130  # one engine's 30 GiB fits many times over; four engines' 120 do not
    sup = _supervisor(prepared_vllm, _cfg(backend, kv_tier="host:30"))
    sup.start()
    assert ram["probed"] == 1 and [gib for gib, _ in launched] == [0, 0, 0, 0]
    warnings = {r["kv_tier"]["warning"] for r in sup.status()["replicas"]}
    assert len(warnings) == 1 and all(r["kv_tier"]["tier"] is None for r in sup.status()["replicas"])
    warning = warnings.pop()
    assert warning.startswith("serving without the host:30 KV-cache tier calibrated: the tiers of 4 engines take 120 GiB")
    assert caplog.text.count("serving without the host:30") == 1  # said once, not once an engine
    sup.stop()


def test_an_engine_that_restarts_keeps_its_tier_whatever_ram_its_siblings_hold(served, prepared_vllm):
    ram, launched = served
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram["free"] = 60  # checked now, as if for one engine or for all, the tier would not fit
    launched[1][1].stopped = True  # the second engine dies
    for _ in range(500):
        if len(launched) == 5:
            break
        time.sleep(0.02)
    assert len(launched) == 5 and launched[4][0] == 30 and launched[4][1].port == launched[1][1].port
    assert ram["probed"] == 1 and all(s.cfg.kv_tier == "host:30" for s in sup.supervisors)
    sup.stop()


def test_replicas_without_a_tier_never_look_at_the_host(served, prepared_vllm):
    ram, launched = served
    for cfg in (_cfg(), _cfg(tp=2, kv_tier="host:30")):  # an old profile's tier never reaches a tp engine
        sup = _supervisor(prepared_vllm, cfg)
        sup.start()
        assert ram["probed"] == 0 and all("kv_tier" not in r for r in sup.status()["replicas"])
        sup.stop()
    assert len(launched) == 4 + 2 and all(gib == 0 for gib, _ in launched)


class _Balancer:
    """Stands in for the replicas' load balancer process."""

    def __init__(self, *a, **k):
        self.url = "http://127.0.0.1:1"

    def start(self):
        return self

    def stop(self):
        pass


def _layout_trial(monkeypatch, pm, cfg, gpus=(0, 1, 2, 3), logs=(), **kw):
    """One replicas trial whose engines logged `logs`: (its result, the hooks it was measured with)."""
    import rigtune.layout as layout
    from rigtune.calibrate.workload import get_workload

    seen = []

    class Engine(_Proc):
        def __init__(self, port, log):
            super().__init__(port)
            self.log = log

        def tail_log(self, lines):
            return self.log

    def launch(backend, cfg, model, used, log_dir, timeout):
        return layout.ReplicaSet([Engine(8000 + g, logs[g] if logs else "") for g in used]), None

    monkeypatch.setattr(layout, "launch_replicas", launch)
    monkeypatch.setattr(layout, "ProcessServer", _Balancer)
    monkeypatch.setattr(layout, "run_trial", lambda url, hooks, *a, **k: seen.append(hooks) or _metrics({8: 100}))
    runner = layout.LayoutTrialRunner(get_backend(cfg.backend), pm, _machine(400), get_workload("chat"), **kw)
    monkeypatch.setattr(runner.memory_floor, "wait", lambda *a: 0)
    return runner.run_replicas(cfg, list(gpus), "layout"), seen[0]


def test_a_tier_trial_of_replicas_reports_where_cached_tokens_came_from(engines, prepared_vllm, monkeypatch):
    monkeypatch.setattr(sg, "_tier_details_flag", lambda: True)
    res, hooks = _layout_trial(monkeypatch, prepared_vllm, _cfg("sglang", kv_tier="host:30"))
    assert res.config.kv_tier == "host:30" and res.replicas == 4
    assert hooks.tier_report and hooks.tier_details_field == "return_cached_tokens_details"
    _, plain = _layout_trial(monkeypatch, prepared_vllm, _cfg("sglang"))
    assert not plain.tier_report and plain.tier_details_field is None
