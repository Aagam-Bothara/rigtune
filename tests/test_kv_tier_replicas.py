"""A host-RAM KV-cache tier for `--layout replicas`: one RAM cache per engine, with every budget check made for all
the engines of the machine together. Fakes only: no engine, no GPU."""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import rigtune.backends.sglang as sg
import rigtune.backends.vllm as vl
import rigtune.memory as memmod
from rigtune import kvtier
from rigtune.backends import get_backend
from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure
from rigtune.calibrate.datasets import Session, Step
from rigtune.calibrate.objectives import Constraints
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import TURN_OVERHEAD, Workload
from rigtune.layout import _replica_cfg
from rigtune.memlog import MeasuredMemory
from rigtune.memory import host_tier_budget
from rigtune.models import Config, GiB, MemoryObservation, StartupCost, TrialMetrics, TrialResult
from rigtune.pipeline import tier_variants_fn
from tests.test_kv_tier_gate import SAME_WIDTH
from tests.test_layout_by_level import _LevelRunner, _metrics, _with_reference
from tests.test_session_replay import _Server, gated_engine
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


def test_sglangs_second_pool_is_counted_on_every_engine(engines, prepared_vllm, monkeypatch):
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: SAME_WIDTH)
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
        self.port, self.pid, self.stopped, self.ready, self._taken = port, 4242, False, True, False

    @property
    def taken(self):
        """Whether it has allocated its pool: when a test says so, and no later than when it is ready."""
        return self._taken or self.ready

    @taken.setter
    def taken(self, value):
        self._taken = value

    def wait_ready(self, timeout=0):
        while not self.ready and not self.stopped:
            time.sleep(0.005)
        return not self.stopped

    def alive(self):
        return not self.stopped

    def tail_log(self, lines=40):
        return ""

    def stop(self):
        self.stopped = True


@pytest.fixture
def served(engines, monkeypatch):
    """Engines launched as stand-ins that take their tier's RAM (and /dev/shm) from when they allocate it (`taken`:
    part way through a start, as the engines do, and at the latest when ready) until they have stopped and the kernel
    let go of it (`ram["late"]` more looks at the host), on a machine with `ram["free"]` GiB free, and `ram["shm"]` of
    /dev/shm, to begin with. `ram["probed"]` counts the looks at it; engines start at once unless `ram["slow"]`."""
    import rigtune.hardware as hwmod
    import rigtune.serve.supervisor as sup
    from rigtune.models import CPUInfo

    ram, launched = {"free": 200, "shm": 2000, "probed": 0, "late": 0, "slow": False}, []

    def flag(args, name):
        return args[args.index(name) + 1] if name in args else None

    def holds(p):
        if p.alive():
            return p.taken
        if not p.taken:
            return False  # it died before it took anything
        p.gone_at = getattr(p, "gone_at", None) or ram["probed"]  # the look that first found it stopped
        return ram["probed"] < p.gone_at + ram["late"]

    def held():
        return sum(gib for gib, p in launched if holds(p))

    def probe():
        ram["probed"] += 1
        return CPUInfo(ram_total_bytes=1000 * GiB, ram_free_bytes=int(max(0, ram["free"] - held()) * GiB))

    monkeypatch.setattr(vl, "_shm_free", lambda: int(max(0, ram["shm"] - held()) * GiB))
    monkeypatch.setattr(sup, "TIER_RELEASE_WAIT_S", 0.3, raising=False)
    monkeypatch.setattr(sup, "TIER_RELEASE_POLL_S", 0.01, raising=False)
    monkeypatch.setattr(sup, "TIER_SETTLE_S", 0.2, raising=False)

    class Process(_Proc):
        def __init__(self, spec, port, url, log_path=None):
            super().__init__(port)
            self.spec = spec
            transfer = flag(spec.args, "--kv-transfer-config")
            gib = (json.loads(transfer)["kv_connector_extra_config"]["cpu_bytes_to_use"] / GiB if transfer
                   else int(flag(spec.args, "--hicache-size") or 0) * 1e9 / GiB)
            self.ready = not ram["slow"]
            launched.append((gib, self))

        def start(self):
            return self

        def gone(self):  # two looks before its memory is back: the kernel's tidying up follows the last process
            return not self.alive() and (not holds(self) or ram["probed"] >= self.gone_at + ram["late"] - 2)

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


def _until(what):
    for _ in range(1000):
        if what():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


@pytest.mark.parametrize("free, shm, kept", [
    (170, 2000, True),  # 170 - 3 x 30 running: its own 30 and 8 GiB beside it fit, though four more would not
    (100, 2000, False),  # the review's case: 10 GiB left, where 30 were calibrated
    (200, 95, False)])  # and 5 GiB of /dev/shm
def test_an_engine_that_restarts_looks_at_what_is_free_now(served, prepared_vllm, free, shm, kept):
    ram, launched = served
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update(free=free, shm=shm)
    launched[1][1].stopped = True  # the second engine dies
    _until(lambda: len(launched) == 5 and sup.supervisors[1].status()["ready"])
    assert launched[4][0] == (30 if kept else 0) and launched[4][1].port == launched[1][1].port
    replicas = [r["kv_tier"] for r in sup.status()["replicas"]]
    untouched = {"tier": "host:30", "warning": None}
    assert [replicas[i] for i in (0, 2, 3)] == [untouched] * 3  # that replica alone
    if kept:
        assert replicas[1] == untouched
    else:
        assert replicas[1]["tier"] is None
        assert replicas[1]["warning"].startswith("serving without the host:30 KV-cache tier calibrated: the tier takes "
                                                 "30 GiB of host RAM")
    sup.stop()


def _dead(sup, launched, *which):
    """Replicas that died and were cleaned up, before they look for room again. Their watches are kept out of it."""
    for i in which:
        launched[i][1].stopped = True
    return [sup.supervisors[i] for i in which]


@pytest.fixture
def unwatched(served, monkeypatch):
    import rigtune.serve.supervisor as sup

    monkeypatch.setattr(sup.Supervisor, "_watch", lambda self: None)
    return served


def test_the_old_processs_memory_is_waited_for_and_not_for_ever(unwatched, prepared_vllm):
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update(free=150, late=5)  # the kernel gives a killed engine's memory back late: five looks from now
    [two] = _dead(sup, launched, 1)
    two._claim_tier()
    assert two.cfg.kv_tier == "host:30" and 5 <= ram["probed"] <= 8
    ram["late"] = 10**9  # and here never
    [three] = _dead(sup, launched, 2)
    started = time.monotonic()
    three._claim_tier()
    assert three.cfg.kv_tier is None and 0.3 <= time.monotonic() - started < 5
    sup.stop()


def test_engines_that_restart_together_do_not_both_count_the_same_ram(unwatched, prepared_vllm, monkeypatch):
    import rigtune.hardware as hwmod

    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update(free=130, slow=True)  # 70 GiB beside the two that run: one tier of 30 with its 8 GiB, not two
    two, three = _dead(sup, launched, 1, 2)
    both, probe = threading.Barrier(2), hwmod.probe_cpu

    def look():  # held until both look at once, which the lock never lets them
        cpu = probe()
        with contextlib.suppress(threading.BrokenBarrierError):
            both.wait(0.2)
        return cpu

    monkeypatch.setattr(hwmod, "probe_cpu", look)
    claims = [threading.Thread(daemon=True, target=s._claim_tier) for s in (two, three)]
    for c in claims:
        c.start()
    for c in claims:
        c.join(10)
    assert sorted([two.cfg.kv_tier or "", three.cfg.kv_tier or ""]) == ["", "host:30"]
    out = two if two.cfg.kv_tier is None else three
    assert "the tiers of 2 engines take 60 GiB" in out.tier_warning
    sup.stop()


def test_engines_that_restart_together_both_keep_tiers_that_fit(unwatched, prepared_vllm):
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram["free"] = 170
    for s in _dead(sup, launched, 1, 2):  # the first to ask holds nothing yet when the second does
        s._claim_tier()
        assert s.cfg.kv_tier == "host:30"
    sup.stop()


def test_ram_a_restart_claimed_is_free_for_the_next_once_it_is_ready_or_has_failed(unwatched, prepared_vllm):
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram["free"] = 170
    [two] = _dead(sup, launched, 1)
    two._claim_tier()
    assert two._launch() and launched[-1][0] == 30
    [three] = _dead(sup, launched, 2)  # 80 GiB free: 30 and 8 for it, and the second engine's are no longer ahead of it
    ram["free"] = 140
    three._claim_tier()
    assert three.cfg.kv_tier == "host:30"
    ram["slow"] = True
    failing = threading.Thread(daemon=True, target=lambda: pytest.raises(RuntimeError, three._launch))
    failing.start()
    _until(lambda: len(launched) == 6)
    launched[-1][1].stopped = True  # dies while starting
    failing.join(10)
    ram["slow"] = False
    [four] = _dead(sup, launched, 3)
    four._claim_tier()
    assert four.cfg.kv_tier == "host:30"
    sup.stop()


def test_a_restart_during_the_first_start_leaves_room_for_the_engines_still_to_come(unwatched, prepared_vllm):
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    ram["slow"] = True
    starting = threading.Thread(daemon=True, target=sup.start)
    starting.start()
    _until(lambda: len(launched) == 1)
    launched[0][1].ready = True
    _until(lambda: len(launched) == 2)  # the second loads; two more come after it
    ram["free"] = 120  # a tier of 30 and its 8 GiB would fit now; with the three to come it does not
    [one] = _dead(sup, launched, 0)
    one._claim_tier()
    assert one.cfg.kv_tier is None and "the tiers of 4 engines take 120 GiB" in one.tier_warning
    ram["slow"] = False
    while starting.is_alive():
        for _, p in list(launched):
            p.ready = True
        time.sleep(0.01)
    assert [gib for gib, _ in launched] == [30] * 4
    sup.stop()


def test_stopping_the_server_ends_the_wait_for_memory(unwatched, prepared_vllm, monkeypatch):
    import rigtune.serve.supervisor as supmod

    monkeypatch.setattr(supmod, "TIER_RELEASE_WAIT_S", 60.0)
    monkeypatch.setattr(supmod, "TIER_RELEASE_POLL_S", 30.0)
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram["free"] = 0
    [two] = _dead(sup, launched, 1)
    waiting = threading.Thread(daemon=True, target=two._claim_tier)
    waiting.start()
    _until(lambda: ram["probed"] >= 2)
    sup.stop()
    waiting.join(5)
    assert not waiting.is_alive() and not two._launch()


def test_one_engine_restart_rechecks_host_memory(served, prepared_vllm):
    """A single-engine server also rechecks free RAM on restart and drops its tier when it no longer fits."""
    from rigtune.serve.supervisor import Supervisor

    ram, _ = served
    s = Supervisor(get_backend("vllm"), _cfg(kv_tier="host:30"), prepared_vllm)
    s._claim_tier()
    assert ram["probed"] == 1 and s.cfg.kv_tier == "host:30"
    ram["free"] = 10
    s._claim_tier()
    assert s.cfg.kv_tier is None and "takes 30 GiB of host RAM" in s.tier_warning


def _restarting(replica, launched):
    """A dead replica restarting in a thread, as its watch would: (the thread, its new process once it has one)."""
    before = len(launched)

    def restart():
        replica._claim_tier()
        with contextlib.suppress(RuntimeError):  # a launch the test lets die
            replica._launch()

    thread = threading.Thread(daemon=True, target=restart)
    thread.start()
    return thread, lambda: launched[before][1] if len(launched) > before else None


@pytest.mark.parametrize("backend, tier, free, shm", [
    # The review's cases. RAM: 105 GiB beside the two that run; the first to restart takes 40 and leaves 65, room for
    # one more tier and its reserve (0.9 x 65 - 8 = 50.5) and not for two (0.9 x 65 - 16 = 42.5 < 80).
    ("vllm", 40, 185, 2000),
    # /dev/shm: 84 GiB beside the two that run; the first takes 38 and leaves 46: one more, not two.
    ("vllm", 38, 400, 160),
    ("sglang", 40, 185, 2000)])
def test_a_sibling_that_holds_its_pool_while_it_finishes_starting_is_not_counted_twice(
        unwatched, prepared_vllm, backend, tier, free, shm):
    """vLLM 0.33.0 makes and fills its /dev/shm region when it sets up the KV cache (v1/engine/core.py line 372;
    v1/worker/gpu_model_runner.py lines 7052-7054), before it captures CUDA graphs and warms up (core.py line 389), so
    it holds its tier for the rest of a start that can outlast any wait for memory. SGLang 0.5.23 builds its host pool
    after the graphs (srt/managers/scheduler.py lines 568 and 575), a shorter while before it is ready."""
    ram, launched = unwatched
    ram.update(free=4 * (tier + 10) + 60)
    sup = _supervisor(prepared_vllm, _cfg(backend, kv_tier=f"host:{tier}"))
    sup.start()
    ram.update(free=free, shm=shm, slow=True)
    two, three = _dead(sup, launched, 2, 3)
    starting_two, process_two = _restarting(two, launched)
    _until(lambda: process_two() is not None)
    process_two().taken = True  # its pool is allocated; graph capture and warm-up go on
    starting_three, process_three = _restarting(three, launched)
    time.sleep(0.6)  # twice the wait for a dead engine's memory
    assert starting_three.is_alive() and process_three() is None and three.cfg.kv_tier == f"host:{tier}"
    process_two().ready = True
    _until(lambda: process_three() is not None)
    process_three().ready = True
    starting_two.join(5), starting_three.join(5)
    assert [gib > tier - 3 for gib, p in launched if p.alive()] == [True] * 4  # all four with their tiers
    sup.stop()


def test_a_sibling_that_has_not_taken_its_pool_yet_keeps_the_ram_it_claimed(unwatched, prepared_vllm):
    """Both engines load their weights first, and SGLang captures its graphs too, before the pool: for that long what
    is free still holds the sibling's tier, and a second restart must not take it as its own."""
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update(free=130, slow=True)  # 70 GiB beside the two that run: one tier of 30 and its 8 GiB, not two
    two, three = _dead(sup, launched, 1, 2)
    starting_two, process_two = _restarting(two, launched)
    _until(lambda: process_two() is not None)  # loading: nothing taken yet, and 70 GiB look free
    starting_three, process_three = _restarting(three, launched)
    time.sleep(0.6)
    assert starting_three.is_alive() and process_three() is None  # neither claimed nor given up: it cannot tell yet
    process_two().ready = True  # pool and all: 40 GiB are left
    _until(lambda: process_three() is not None)
    process_three().ready = True
    starting_two.join(5), starting_three.join(5)
    assert two.cfg.kv_tier == "host:30" and three.cfg.kv_tier is None
    # Said of itself alone, or of both where it looked in the instant before the sibling was marked ready.
    assert ("the tier takes 30 GiB of host RAM and 28 GiB of host RAM is free" in three.tier_warning
            or "the tiers of 2 engines take 60 GiB of host RAM together and 20 GiB" in three.tier_warning)
    assert sum(gib for gib, p in launched if p.alive()) == 90  # three tiers in 130 GiB, never four
    sup.stop()


def test_a_sibling_whose_start_fails_gives_its_claim_back(unwatched, prepared_vllm):
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update(free=130, slow=True)
    two, three = _dead(sup, launched, 1, 2)
    starting_two, process_two = _restarting(two, launched)
    _until(lambda: process_two() is not None)
    starting_three, process_three = _restarting(three, launched)
    time.sleep(0.4)
    process_two().stopped = True  # it dies while loading
    _until(lambda: process_three() is not None)
    process_three().ready = True
    starting_two.join(5), starting_three.join(5)
    assert three.cfg.kv_tier == "host:30" and not sup.tier_room.starting and not sup.tier_room.launching
    sup.stop()


def test_the_wait_for_a_starting_sibling_ends_with_its_start_at_the_latest(unwatched, prepared_vllm):
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update(free=130, slow=True)
    two, three = _dead(sup, launched, 1, 2)
    starting_two, process_two = _restarting(two, launched)
    _until(lambda: process_two() is not None)
    three.startup_timeout = 0.5  # as long as any engine is given to start
    began = time.monotonic()
    three._claim_tier()
    assert 0.5 <= time.monotonic() - began < 5 and three.cfg.kv_tier is None
    assert "the tiers of 2 engines take 60 GiB" in three.tier_warning
    sup.stop()
    starting_two.join(5)


@pytest.mark.parametrize("ended_by", ["a stop", "the siblings"])
def test_a_wait_for_a_sibling_ends_when_it_is_ready_or_this_replica_is_stopped_not_at_the_next_look(
        unwatched, prepared_vllm, monkeypatch, ended_by):
    import rigtune.serve.supervisor as supmod

    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update(free=130, slow=True)  # 100 GiB beside the one that runs: two tiers and their reserves, not three
    one, two, three = _dead(sup, launched, 1, 2, 3)
    starting_one, process_one = _restarting(one, launched)
    _until(lambda: process_one() is not None)
    starting_two, process_two = _restarting(two, launched)
    _until(lambda: process_two() is not None)
    monkeypatch.setattr(supmod, "TIER_RELEASE_POLL_S", 30.0)  # the next look is far off
    waiting = threading.Thread(daemon=True, target=three._claim_tier)
    waiting.start()
    time.sleep(0.3)
    assert waiting.is_alive()
    process_one().ready = True  # a sibling is ready: the others are told
    time.sleep(0.5)
    assert waiting.is_alive() and three.cfg.kv_tier == "host:30"  # it looked again, and still cannot tell
    began = time.monotonic()
    if ended_by == "a stop":
        three.stop()  # this replica alone: its siblings go on starting
        waiting.join(5)
        assert not waiting.is_alive() and time.monotonic() - began < 2 and three.tier_warning is None
        assert process_two().alive() and three not in sup.tier_room.starting
    process_two().ready = True
    starting_one.join(5), starting_two.join(5)
    if ended_by == "the siblings":  # both up, 40 GiB left: it can tell now, and need not wait for the next look
        waiting.join(5)
        assert not waiting.is_alive() and time.monotonic() - began < 2
        assert three.cfg.kv_tier is None and "the tier takes 30 GiB" in three.tier_warning
    sup.stop()


def test_stopping_the_server_ends_the_wait_for_a_starting_sibling(unwatched, prepared_vllm):
    ram, launched = unwatched
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update(free=130, slow=True)
    two, three = _dead(sup, launched, 1, 2)
    starting_two, process_two = _restarting(two, launched)
    _until(lambda: process_two() is not None)
    starting_three, process_three = _restarting(three, launched)
    time.sleep(0.2)
    sup.stop()
    starting_two.join(5), starting_three.join(5)
    assert not starting_three.is_alive() and three.tier_warning is None
    assert not any(p.alive() for _, p in launched)  # whatever it still launched on the way down was stopped with it


@pytest.mark.parametrize("stopped_by", [KeyboardInterrupt, RuntimeError])
def test_an_engine_interrupted_while_it_starts_is_stopped_too(served, prepared_vllm, monkeypatch, stopped_by):
    """Ctrl+C mostly arrives while an engine loads, which takes minutes: that engine's process is running, and its
    supervisor has not come back from start()."""
    ram, launched = served
    ram["slow"] = True
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"), gpus=(0, 1, 2))
    waited = []

    def wait_ready(self, timeout=0):
        waited.append(self)
        if len(waited) == 2:  # the first is up; the second is loading
            raise stopped_by("while the second engine loads")
        return True

    monkeypatch.setattr(_Proc, "wait_ready", wait_ready)
    with pytest.raises(stopped_by):
        sup.start()
    assert len(launched) == 2 and all(p.stopped for _, p in launched)  # the third never began
    assert not sup.tier_room.starting and not sup.tier_room.launching
    assert all(s._stop.is_set() for s in sup.supervisors)  # none of them restarts anything later


def test_replica_supervisor_stops_started_engines_on_keyboard_interrupt(served, prepared_vllm, monkeypatch):
    ram, launched = served
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"), gpus=(0, 1))
    real_start = sup.supervisors[1].start
    monkeypatch.setattr(sup.supervisors[1], "start", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        sup.start()
    assert launched[0][1].stopped and not sup.tier_room.starting
    monkeypatch.setattr(sup.supervisors[1], "start", real_start)


@pytest.fixture
def patient(unwatched, monkeypatch):
    """A long wait for a dead engine's memory (5 s), so a test can tell whether it was sat through."""
    import rigtune.serve.supervisor as supmod

    monkeypatch.setattr(supmod, "TIER_RELEASE_WAIT_S", 5.0)
    return unwatched


def _claims(replica):
    began = time.monotonic()
    replica._claim_tier()
    return time.monotonic() - began


@pytest.mark.parametrize("short_of", ["free", "shm"])
def test_a_shortage_that_is_not_the_old_processs_memory_is_not_waited_out(patient, prepared_vllm, short_of):
    """Once the engine that died and its children are gone, their memory is back: what is still missing then is
    someone else's, and no wait brings it."""
    ram, launched = patient
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram[short_of] = 100  # 10 GiB beside the three that run
    [one] = _dead(sup, launched, 1)
    assert _claims(one) < 1 and one.cfg.kv_tier is None and "the tier takes 30 GiB" in one.tier_warning
    sup.stop()


@pytest.mark.parametrize("short_of, free", [("free", 150), ("shm", 125)])
def test_memory_the_old_process_still_holds_is_waited_for_in_dev_shm_too(patient, prepared_vllm, short_of, free):
    """vLLM pins its /dev/shm region for the GPU (0.33.0 v1/kv_offload/cpu/gpu_worker.py lines 203-262, 816), as
    SGLang pins its pool, and a killed process's pinned pages come back late."""
    ram, launched = patient
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram.update({short_of: free, "late": 5})  # 30 GiB too little until the old engine's 30 are back, five looks on
    [one] = _dead(sup, launched, 1)
    assert _claims(one) < 2 and one.cfg.kv_tier == "host:30" and one.tier_warning is None
    sup.stop()


def test_what_no_wait_can_change_is_not_waited_for(patient, prepared_vllm, monkeypatch):
    import rigtune.hardware as hwmod

    ram, launched = patient
    sup = _supervisor(prepared_vllm, _cfg(kv_tier="host:30"))
    sup.start()
    ram["late"] = 10**9  # the old engines' memory never comes back: any wait would be the whole 5 s
    one, two, three = _dead(sup, launched, 1, 2, 3)
    be = one.backend
    with monkeypatch.context() as m:
        m.setattr(be, "tier_refusal", lambda cfg, model: "this engine build has no tier")
        assert _claims(one) < 1 and one.tier_warning.endswith("this engine build has no tier")  # the engine's own
    with monkeypatch.context() as m:  # a second model's size: not known
        m.setattr(be, "tier_host_need", lambda cfg, model, host: (_ for _ in ()).throw(ValueError("draft: unknown")))
        assert _claims(two) < 1 and "could not be checked (draft: unknown)" in two.tier_warning
    monkeypatch.setattr(hwmod, "probe_cpu", lambda: (_ for _ in ()).throw(RuntimeError("no /proc/meminfo")))
    assert _claims(three) < 1 and "could not be checked (no /proc/meminfo)" in three.tier_warning
    assert not sup.tier_room.lock.locked()


def test_a_restart_reads_each_config_once_and_not_with_the_room_locked(patient, prepared_vllm, monkeypatch):
    ram, launched = patient
    read = []
    pm = prepared_vllm.model_copy(update={"backend": "sglang", "hf_paths": {"w8a8": "org/model-quantized.w8a8"}})
    cfg = _cfg("sglang", kv_tier="host:30", spec_decode="draft:org/second:3").model_copy(update={"quant": "w8a8"})
    sup = _supervisor(pm, cfg)

    def config(repo, revision, hub_off, path=None):
        read.append((repo, sup.tier_room.lock.locked()))
        return SAME_WIDTH if repo == "org/second" else {"quantization_config": {"quant_method": "compressed-tensors"}}

    monkeypatch.setattr(sg, "checkpoint_config", config)
    ram["free"] = 400
    sup.start()
    del read[:]
    # A tier of 30 and as much again for the draft, 60 GiB: 58 are free beside the four pools of 28 the stand-ins
    # hold, and 86 once the dead one's is back, three looks on.
    ram.update(free=170, late=3)
    [one] = _dead(sup, launched, 1)
    one._claim_tier()
    assert one.cfg.kv_tier == "host:30" and ram["probed"] >= 4
    assert sorted(read) == [("org/model-quantized.w8a8", False), ("org/second", False)]  # the Hub may be asked here
    sup.stop()


def test_the_old_engine_is_gone_when_nothing_of_its_process_group_is_left(monkeypatch):
    """A killed engine's children hold its pool: vLLM's engine core, SGLang's scheduler. They are signalled with the
    server (Process.stop) and may outlive it."""
    import rigtune.backends.base as base

    class Server:
        pid, code = 4242, None

        def poll(self):
            return self.code

    left = {4242: True}

    def killpg(pgid, sig):
        assert sig == 0
        if not left[pgid]:
            raise ProcessLookupError
        if left[pgid] == "another user's":
            raise PermissionError

    monkeypatch.setattr(base.sys, "platform", "linux")
    monkeypatch.setattr(base.os, "killpg", killpg, raising=False)
    p = base.Process(base.LaunchSpec(args=["engine"]), 8000, "http://127.0.0.1:8000/health")
    assert p.gone()  # never started
    p._proc = Server()
    assert not p.gone()  # running
    Server.code = -9
    assert not p.gone()  # the server is dead, a child is not
    left[4242] = "another user's"
    assert not p.gone()  # something is there
    left[4242] = False
    assert p.gone()
    monkeypatch.setattr(base.sys, "platform", "win32")  # no process groups: the server itself
    left[4242] = True
    assert p.gone()
    Server.code = None
    assert not p.gone()


def test_a_replica_that_restarts_gets_no_disk_tier_either(unwatched, prepared_vllm):
    from rigtune.serve.supervisor import Supervisor, TierRoom

    pm = prepared_vllm.model_copy(update={"backend": "sglang"})
    replica = Supervisor(get_backend("sglang"), _cfg("sglang", kv_tier="host:8+disk:60"), pm, gpu_index=1,
                         tier_room=TierRoom())
    replica._claim_tier()
    assert replica.cfg.kv_tier is None and "host RAM only" in replica.tier_warning and unwatched[0]["probed"] == 0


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


def _layout_trial(monkeypatch, pm, cfg, gpus=(0, 1, 2, 3), logs=(), tail=None, **kw):
    """One replicas trial whose engines logged `logs`: (its result, the hooks it was measured with)."""
    import rigtune.layout as layout
    from rigtune.calibrate.workload import get_workload

    seen = []

    class Engine(_Proc):
        def __init__(self, port, log):
            super().__init__(port)
            self.log = log

        def tail_log(self, lines):
            return self.log if tail is None else tail(self, lines)

    def launch(backend, cfg, model, used, log_dir, timeout):
        return layout.ReplicaSet([Engine(8000 + g, logs[g] if logs else "") for g in used]), None

    monkeypatch.setattr(layout, "launch_replicas", launch)
    monkeypatch.setattr(layout, "ProcessServer", _Balancer)
    monkeypatch.setattr(layout, "run_trial", lambda url, hooks, *a, **k: seen.append((hooks, k)) or _metrics({8: 100}))
    runner = layout.LayoutTrialRunner(get_backend(cfg.backend), pm, _machine(400), get_workload("chat"), **kw)
    monkeypatch.setattr(runner.memory_floor, "wait", lambda *a: 0)
    res = runner.run_replicas(cfg, list(gpus), "layout")
    hooks, asked = seen[0]
    assert asked["clients"] == layout.GENERATORS_PER_REPLICA * len(gpus)  # what all_generators scales by
    return res, hooks


def test_a_tier_trial_of_replicas_reports_where_cached_tokens_came_from(engines, prepared_vllm, monkeypatch):
    monkeypatch.setattr(sg, "_tier_details_flag", lambda: True)
    res, hooks = _layout_trial(monkeypatch, prepared_vllm, _cfg("sglang", kv_tier="host:30"))
    assert res.config.kv_tier == "host:30" and res.replicas == 4
    assert hooks.tier_report and hooks.tier_details_field == "return_cached_tokens_details"
    _, plain = _layout_trial(monkeypatch, prepared_vllm, _cfg("sglang"))
    assert not plain.tier_report and plain.tier_details_field is None


# --------------------------------------------------------------------------- when a tier is tried, and how large

PER_TOKEN = 2 * 28 * 8 * 128 * 2  # Llama 3.2 3B in bf16: 114,688 B a token
POOL = 10 * GiB  # each engine's GPU pool, as it logged it


def _sessions(system="", n=256, pool=64, users=64, **kw):
    """A session file's workload: `n` one-question sessions, `pool` of them live at a level of `users`."""
    sessions = [Session(id=f"s{i}", system=system, steps=(Step(user=f"question {i}"),) * 3) for i in range(n)]
    return Workload(sessions=True, source="file:unused", session_list=sessions, n_prompts=n, session_pool=pool,
                    prompts=[s.first_turn for s in sessions], fitted=True, concurrencies=(users,), **kw)


def _leader(tokens, replicas=4, cfg=None, pool_mb=POOL / 2**20, users=64, live=64):
    """A replicas trial of a level whose live sessions held `tokens` between them, recorded as measure.py does: one
    load-generator process's share (two processes an engine)."""
    processes = min(2 * replicas, users)
    m = TrialMetrics(tok_s=1000.0, ttft_ms=100.0, ttft_p95_ms=150.0, tpot_ms=20.0, requests=48, output_tokens=4800,
                     concurrency=users, working_set_tokens=tokens // processes, effective_pool=live / processes,
                     prefix_reuse=0.5, reuse_expected=0.8)
    memory = MemoryObservation(measured=MeasuredMemory(kv_mb=pool_mb)) if pool_mb else None
    return TrialResult(config=cfg or _cfg(), stage="layout", metrics=m, replicas=replicas, memory=memory)


def _tier(hw, pm, leader, workload=None, counter=None):
    """(the tier tried, the note) for a replicas leader."""
    c = leader.config
    fn = tier_variants_fn(hw, {c.backend: get_backend(c.backend)}, SimpleNamespace(prepared={c.backend: pm}),
                          "throughput", Constraints(), workload or _sessions(), counter)
    out, note = fn(leader)
    assert len(out) <= 1 and all(v.model_copy(update={"kv_tier": None}) == c for v in out)
    return (out[0].kv_tier if out else None), note


def test_the_working_set_is_split_over_the_engines_and_set_against_each_ones_pool(engines, prepared_vllm):
    tier, note = _tier(_machine(400), prepared_vllm, _leader(400_000))  # 10.7 GiB an engine: 1.07x its pool
    assert tier == "host:13"  # 1.25x, as for one engine
    assert note == ("KV-cache tier tried on 4 vllm replicas (host:13 on each, 52 GiB in all): working set 100,000 tokens "
                    "on each engine (10.7 GiB, 16 sessions) is 1.07x its GPU pool (10.0 GiB, measured), reuse 0.50 of "
                    "0.80 expected")
    tier, note = _tier(_machine(400), prepared_vllm, _leader(200_000))  # half the load
    assert tier is None and note.startswith("no KV-cache tier tried on 4 vllm replicas: working set 50,000 tokens on "
                                            "each engine (5.3 GiB, 16 sessions) is 0.53x its GPU pool")
    assert _tier(_machine(400), prepared_vllm, _leader(200_000, replicas=2))[0] == "host:13"  # two engines share it


def test_a_conversation_is_never_split_between_engines(engines, prepared_vllm):
    _, note = _tier(_machine(400), prepared_vllm, _leader(5 * 60_000, users=5, live=5), _sessions(pool=5, users=5))
    assert "working set 120,000 tokens on each engine (12.8 GiB, 2 sessions)" in note  # five over four engines


def test_a_shared_system_prompt_is_held_once_by_each_engine(engines, prepared_vllm):
    preamble = " ".join(["policy"] * 40_000)
    words = TokenCounter(encode=lambda s: len(s.split()), name="words")
    once = 40_000 + TURN_OVERHEAD
    recorded = 64 * once + 400_000  # every live session's last prompt and answer, preamble included
    tier, note = _tier(_machine(400), prepared_vllm, _leader(recorded), _sessions(preamble), words)
    assert f"working set {once + 100_000:,} tokens on each engine" in note
    assert f"a {once:,}-token shared prefix held by each" in note
    assert tier == f"host:{math.floor(1.25 * (once + 100_000) * PER_TOKEN / GiB)}"


def test_a_tier_that_cannot_hold_every_live_conversation_is_not_tried(engines, prepared_vllm, monkeypatch):
    room = {"gib": 88}
    monkeypatch.setattr(memmod, "host_tier_budget", lambda hw, reserve=0: room["gib"] * GiB)
    tier, _ = _tier(_machine(400), prepared_vllm, _leader(800_000))  # 21.4 GiB an engine
    assert tier == "host:22"  # under 1.25x, and still all of it; a machine with less would hold part of it
    room["gib"] = 87
    tier, note = _tier(_machine(400), prepared_vllm, _leader(800_000))
    assert tier is None and note.endswith(
        "; holding all of it on 4 engines takes 88 GiB of host RAM and 87 GiB of host RAM is free for it, and a tier that "
        "holds only part of it gained nothing in simulation")
    monkeypatch.setattr(vl, "_shm_free", lambda: 20 * GiB)
    assert "takes 88 GiB of host RAM and 20 GiB of /dev/shm, where vLLM keeps its CPU tier, is free" in _tier(
        _machine(400), prepared_vllm, _leader(800_000))[1]


def test_a_tier_is_never_under_one_and_a_fifth_of_the_pool(engines, prepared_vllm, monkeypatch):
    monkeypatch.setattr(memmod, "host_tier_budget", lambda hw, reserve=0: 48 * GiB)
    assert _tier(_machine(400), prepared_vllm, _leader(400_000))[0] == "host:12"  # 11 would hold the 10.7 GiB
    monkeypatch.setattr(memmod, "host_tier_budget", lambda hw, reserve=0: 47 * GiB)
    tier, note = _tier(_machine(400), prepared_vllm, _leader(400_000))
    assert tier is None and "takes 48 GiB of host RAM and 47 GiB" in note


def test_sglangs_second_pool_is_counted_in_the_size_and_in_what_it_would_take(engines, prepared_vllm, monkeypatch):
    pm = prepared_vllm.model_copy(update={"backend": "sglang"})
    cfg = _cfg("sglang", spec_decode="eagle3:lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B:3")
    monkeypatch.setattr(sg, "second_model_config", lambda repo, model: SAME_WIDTH)
    monkeypatch.setattr(memmod, "host_tier_budget", lambda hw, reserve=0: 176 * GiB)
    tier, note = _tier(_machine(400), pm, _leader(800_000, cfg=cfg))
    assert tier == "host:22" and "(host:22 on each, 176 GiB in all)" in note
    monkeypatch.setattr(memmod, "host_tier_budget", lambda hw, reserve=0: 175 * GiB)
    tier, note = _tier(_machine(400), pm, _leader(800_000, cfg=cfg))
    assert tier is None and "takes 176 GiB of host RAM" in note


@pytest.mark.parametrize("free_gib", [1000, 50])
def test_a_tier_that_only_mirrors_the_pools_is_not_tried_however_much_ram_there_is(engines, prepared_vllm, free_gib):
    tier, note = _tier(_machine(free_gib), prepared_vllm, _leader(340_000))  # 0.91x: 1.25x of it is 1.13x the pool
    assert tier is None and note.endswith("1.25x the working set (11.3 GiB) is under 1.2x the GPU pool, and a tier that "
                                          "small only mirrors the pool")


def test_a_small_tier_is_rounded_to_hold_the_whole_working_set(engines, prepared_vllm):
    tier, _ = _tier(_machine(400), prepared_vllm, _leader(4 * 13_000, pool_mb=1024))  # 1.39 GiB; 1.25x is 1.74
    assert tier == "host:2"  # whole GiB: 1 would not hold it


def test_replicas_never_get_a_disk_point(engines, prepared_vllm, monkeypatch):
    pm = prepared_vllm.model_copy(update={"backend": "sglang"})
    monkeypatch.setattr(memmod, "host_tier_budget", lambda hw, reserve=0: 30 * GiB)
    tier, note = _tier(_machine(400), pm, _leader(400_000, cfg=_cfg("sglang")))
    assert tier is None and "disk" not in note


def test_the_whole_levels_sessions_are_counted_from_one_load_generators(tmp_path):
    """The load generators of a replicas trial each replay sessions of their own, and a level records the largest
    one's working set (measure._metrics_from). Real processes against a fake server: what was recorded, scaled, is
    the level's. Should measure.py come to record the whole level, this fails, and the scaling must go."""
    from rigtune.layout import GENERATORS_PER_REPLICA, all_generators

    wl = _sessions(n=60, pool=13, users=5, level_turns=16)
    with _Server(gated_engine(1, 1)) as s:
        out, wall = measure._drive_clients(s.url, LlmtraceHooks(model_name="m"), wl, 5, 30.0,
                                           clients=2 * GENERATORS_PER_REPLICA)
    sent = [o for o in out if o.skipped is None]
    m = measure._metrics_from(out, wall, 5)
    assert m.working_set_tokens == max(o.working_set for o in sent) > 0 and m.effective_pool <= 5
    assert m.working_set_sessions == max((o.working_set, o.holding) for o in sent)[1] > 0  # from the processes too
    assert max(o.live for o in sent) == 5  # 13 live sessions dealt to four processes of 2, 1, 1 and 1 users
    assert 5 * all_generators(wl, 5, replicas=2) == pytest.approx(13)


def test_the_share_of_one_load_generator_follows_the_split():
    from rigtune.layout import all_generators

    assert all_generators(_sessions(pool=64), 64, replicas=4) == 8  # eight processes alike
    assert all_generators(_sessions(pool=0), 4, replicas=4) == 4  # never more processes than users
    assert all_generators(_sessions(pool=0), 12, replicas=4) == 6  # 2, 2, 2, 2, 1, 1, 1, 1
    explicit = _sessions(pool=26, history="explicit")  # at most 8 live sessions a user: 17 and 9 come to 16 and 8
    assert all_generators(explicit, 3, replicas=1) == 24 / 16
    assert all_generators(_sessions(n=10, pool=64), 8, replicas=3) == 10 / 3  # ten sessions, dealt 3, 3, 1, 1, 1, 1


@pytest.mark.parametrize("logged, pool", [([18.0, 17.5, 18.0, 18.1], 17.5), ([18.0, None, 18.0, 18.0], 18.0),
                                          ([None] * 4, None)])
def test_a_replicas_trial_reads_its_smallest_engines_pool(engines, prepared_vllm, monkeypatch, logged, pool):
    logs = [f"INFO Available KV cache memory: {g:.2f} GiB\n" if g else "" for g in logged]
    res, _ = _layout_trial(monkeypatch, prepared_vllm, _cfg(), logs=logs, read_pools=True)
    assert (res.memory.measured.kv_mb / 1024 if res.memory else None) == pool
    assert res.memory is None or res.memory.predicted is None  # not a row of `rigtune memory-report`
    res, _ = _layout_trial(monkeypatch, prepared_vllm, _cfg(), logs=logs)
    assert res.memory is None  # read for --kv-tier auto only


# --------------------------------------------------------------------------- the one extra trial of --layout

@pytest.fixture
def four_gpus(no_network, spec):
    """A single-GPU calibration on a 4-GPU machine: what --layout starts from."""
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    hw = _gpus(4)
    candidates, reg = select(hw, spec, force="vllm")
    return hw, reg, calibrate(hw, spec, "throughput", prepare_and_plan(hw, spec, candidates, reg), reg,
                              runner=FakeRunner())


FAST = {(1, 4): {8: 900, 64: 3000}, (2, 2): {8: 700, 64: 2000}, (4, 1): {8: 800, 64: 1500}}


class _SessionRunner(_LevelRunner):
    """Every layout on a session file whose live conversations hold `tokens` at 64 users; a tier is worth `gain`."""

    def __init__(self, by_shape=FAST, tokens=800_000, gain=1.3, fail=False):
        super().__init__(by_shape)
        self.tokens, self.gain, self.fail, self.ran = tokens, gain, fail, []

    def _seen(self, res):
        cfg, shape = res.config, (res.config.tp, res.replicas)
        self.ran.append((shape, cfg.kv_tier))
        if cfg.kv_tier and self.fail:
            return TrialResult(config=cfg, stage="layout", metrics=TrialMetrics(), launched=False, replicas=4,
                               error="replicas failed to start: GPU 0 rc=1\nand a traceback")
        gain = self.gain if cfg.kv_tier else 1.0
        m = _metrics({users: t * gain for users, t in self.by_shape[shape].items()})
        for level in [m, *m.by_concurrency.values()]:
            processes = min(2 * res.replicas, level.concurrency)
            level.effective_pool = 64 / processes
            level.working_set_tokens = self.tokens // processes
        return res.model_copy(update={"metrics": m, "memory": MemoryObservation(
            measured=MeasuredMemory(kv_mb=POOL / 2**20))})

    def run_replicas(self, cfg, gpus, stage):
        return self._seen(super().run_replicas(cfg, gpus, stage))

    def run(self, cfg, stage):
        return self._seen(super().run(cfg, stage))

    @property
    def tiers(self):
        return [tier for _, tier in self.ran if tier is not None]


def _layouts(four_gpus, runner, kv_tier="auto", layout="auto", free_gib=1000, tune_trials=0, ref=None, pick=None):
    from rigtune.layout import calibrate_layout

    hw, reg, base = four_gpus
    hw = hw.model_copy(deep=True)
    hw.cpu.ram_total_bytes = hw.cpu.ram_free_bytes = free_gib * GiB
    base = _with_reference(base, ref or {8: 400, 64: 900})
    base.config = base.config.model_copy(update=pick or {})
    return calibrate_layout(hw, "throughput", base, reg, layout, workload=_sessions(), replica_runner=runner,
                            tp_runner=runner, tune_trials=tune_trials, kv_tier=kv_tier)


def _about_tiers(p):
    return [n for n in p.notes if "KV-cache tier" in n or "--kv-tier" in n]


@pytest.mark.parametrize("layout", ["replicas", "auto"])
def test_the_replicas_the_pick_would_serve_get_one_trial_with_a_tier(engines, four_gpus, layout):
    runner = _SessionRunner()
    p = _layouts(four_gpus, runner, layout=layout)
    assert runner.ran[-1] == ((1, 4), "host:26") and runner.tiers == ["host:26"]  # 1.25 x 21.4 GiB, once, and last
    assert p.replicas == 4 and p.config.kv_tier == "host:26" and p.config.tp == 1
    transfer = json.loads(p.launch_args[p.launch_args.index("--kv-transfer-config") + 1])
    assert transfer["kv_connector_extra_config"]["cpu_bytes_to_use"] == 26 * GiB
    [note] = _about_tiers(p)
    assert note.startswith("KV-cache tier tried on 4 vllm replicas (host:26 on each, 104 GiB in all): working set")
    assert note.endswith("; it measured better and is served")
    assert p.calibration_trials == four_gpus[2].calibration_trials + len(runner.ran)
    without = next(r for r in p.calibration_table if r.replicas == 4 and r.config.tp == 1 and r.config.kv_tier is None)
    assert p.config == without.config.model_copy(update={"kv_tier": "host:26"})  # nothing else changes


@pytest.mark.parametrize("tune_trials", [0, 4])
@pytest.mark.parametrize("gain", [1.02, 1.0, 0.9])
def test_a_tier_that_does_not_measure_better_is_not_served(engines, four_gpus, gain, tune_trials):
    runner = _SessionRunner(gain=gain)
    p = _layouts(four_gpus, runner, tune_trials=tune_trials)
    assert len(runner.tiers) == 1 and p.replicas == 4 and p.config.kv_tier is None
    assert "--kv-transfer-config" not in p.launch_args
    [note] = [n for n in _about_tiers(p) if n.startswith("KV-cache tier tried")]
    assert note.endswith("; it did not win (a tier must measure better by more than the noise), so none is served")


def test_a_tier_trial_that_fails_is_said_and_not_served(engines, four_gpus):
    runner = _SessionRunner(fail=True)
    p = _layouts(four_gpus, runner)
    assert len(runner.tiers) == 1 and p.replicas == 4 and p.config.kv_tier is None
    assert _about_tiers(p)[0].endswith("; it failed (replicas failed to start: GPU 0 rc=1), so none is served")


@pytest.mark.parametrize("by_shape, ref, served", [
    ({**FAST, (4, 1): {8: 2000, 64: 6000}}, None, "tp=4"),
    ({**FAST, (2, 2): {8: 2000, 64: 6000}}, None, "2 replicas of tp=2"),
    (FAST, {8: 9000, 64: 9000}, "one GPU")])
def test_only_replicas_of_one_gpu_engines_get_a_tier(engines, four_gpus, by_shape, ref, served):
    runner = _SessionRunner(by_shape)
    p = _layouts(four_gpus, runner, ref=ref)
    assert runner.tiers == [] and p.config.kv_tier is None
    assert _about_tiers(p) == [f"no KV-cache tier tried: {served} would be served, and under --layout a tier is tried on "
                               "replicas of one-GPU engines only"]


def test_no_trial_is_spent_where_the_pools_hold_the_load_or_ram_cannot(engines, four_gpus):
    runner = _SessionRunner(tokens=200_000)
    p = _layouts(four_gpus, runner)
    assert runner.tiers == [] and "is 0.53x its GPU pool" in _about_tiers(p)[0]
    runner = _SessionRunner()
    p = _layouts(four_gpus, runner, free_gib=120)  # 22 GiB an engine, and 8 GiB for each beside it
    assert runner.tiers == [] and "holding all of it on 4 engines takes 88 GiB of host RAM" in _about_tiers(p)[0]


def test_the_single_gpu_picks_own_tier_never_reaches_a_layout(engines, four_gpus):
    for kv_tier, tiers in (("off", []), ("auto", ["host:26"])):
        runner = _SessionRunner()
        p = _layouts(four_gpus, runner, kv_tier=kv_tier, pick={"kv_tier": "host:40"})
        assert runner.tiers == tiers and p.config.kv_tier == (tiers[0] if tiers else None)
        assert any("without the single-GPU pick's KV-cache tier (host:40)" in n for n in p.notes)


@pytest.mark.parametrize("layout, kv_tier", [("auto", "off"), ("replicas", "off"), ("tp", "off"), ("tp", "auto")])
def test_without_the_option_or_under_tp_nothing_changes(engines, four_gpus, layout, kv_tier):
    runner = _SessionRunner()
    p = _layouts(four_gpus, runner, kv_tier=kv_tier, layout=layout)
    assert runner.tiers == [] and _about_tiers(p) == [] and "tier" not in p.options


@pytest.mark.parametrize("kv_tier", ["auto", "off"])
def test_the_engines_pools_are_read_for_the_option_only(engines, four_gpus, monkeypatch, kv_tier):
    import rigtune.layout as layout

    made = []

    def runner(backend, model, hw, workload, **kw):
        made.append(kw)
        return _SessionRunner()

    monkeypatch.setattr(layout, "LayoutTrialRunner", runner)
    _layouts(four_gpus, None, kv_tier=kv_tier, layout="replicas")
    assert made == [{"log_dir": None, **({"read_pools": True} if kv_tier == "auto" else {})}]


def test_labels_tell_a_tier_trial_from_its_twin(engines, four_gpus):
    from rigtune.layout import layout_label

    p = _layouts(four_gpus, _SessionRunner(), layout="replicas")
    rows = [r for r in p.calibration_table if r.replicas == 4]
    assert [layout_label(r, rows) for r in rows] == ["4 replicas, KV-cache tier none", "4 replicas, KV-cache tier host:26"]


def _resolved(monkeypatch, spec, base, layout, notes):
    """pipeline._resolve_layout with its calibrations stubbed: (the profile, the options of the single-GPU search,
    what calibrate_layout was asked)."""
    import rigtune.layout
    import rigtune.pipeline as pl

    asked = {}

    def resolve(*a, options=None, **k):
        asked["single"] = options.kv_tier
        return base

    def layouts(hw, objective, base, *a, **k):
        asked["layout"] = k.get("kv_tier")
        return base.model_copy(update={"notes": list(notes), "options": {"layout": layout}})

    monkeypatch.setattr(pl, "resolve_profile", resolve)
    monkeypatch.setattr(pl, "select", lambda *a, **k: ([], {}))
    monkeypatch.setattr(rigtune.layout, "calibrate_layout", layouts)
    monkeypatch.setattr(pl.profile_cache, "load", lambda *a, **k: None)
    monkeypatch.setattr(pl.profile_cache, "save", lambda p, requested=None: None)
    p = pl._resolve_layout(spec, "throughput", None, True, _sessions(), None, None, _machine(400), None, "off",
                           pl.SearchOptions(kv_tier="auto"), layout)
    return p, asked


def test_the_layout_stage_is_asked_for_the_tier_and_the_single_gpu_search_is_not(engines, monkeypatch, spec, four_gpus):
    said = "KV-cache tier tried on 4 vllm replicas (host:26 on each, 104 GiB in all): ..."
    p, asked = _resolved(monkeypatch, spec, four_gpus[2], "auto", [said])
    assert asked == {"single": "off", "layout": "auto"} and p.options == {"layout": "auto", "tier": "auto"}
    assert _about_tiers(p) == [said]  # not also that none was tried
    for layout, notes in (("tp", []), ("auto", ["--layout auto: multi-GPU layouts need two NVIDIA GPUs"])):
        p, _ = _resolved(monkeypatch, spec, four_gpus[2], layout, notes)
        assert p.notes[-1] == (f"--kv-tier auto was not tried under --layout {layout}: a KV-cache tier's host RAM is "
                               "budgeted for one engine on one GPU")


@pytest.mark.parametrize("layout", ["replicas", "tp"])
def test_bench_asks_the_layout_stage_for_the_tier_too(engines, monkeypatch, four_gpus, tmp_path, layout):
    import rigtune.hardware
    import rigtune.layout
    import rigtune.pipeline as pl
    from rigtune import cli
    from tests.test_session_replay import _file

    asked, saved, logs = {}, [], {}

    def calibrate(*a, options=None, **k):
        asked["single"] = options.kv_tier
        return four_gpus[2]

    def layouts(hw, objective, base, reg, layout, **k):
        asked["layout"], logs[layout] = k.get("kv_tier"), k.get("log_dir")
        return base.model_copy(update={"options": {"layout": layout}})

    plan = SimpleNamespace(all_feasible=[], total_considered=0)
    monkeypatch.setattr(rigtune.hardware, "probe", lambda: _machine(400))
    monkeypatch.setattr(pl, "select", lambda *a, **k: (["vllm"], {}))
    monkeypatch.setattr(pl, "prepare_and_plan", lambda *a, **k: plan)
    monkeypatch.setattr(pl, "calibrate", calibrate)
    monkeypatch.setattr(rigtune.layout, "calibrate_layout", layouts)
    monkeypatch.setattr("rigtune.cache.save", lambda p, requested=None: saved.append(p))
    r = CliRunner().invoke(cli.app, ["bench", "x/y", "--workload-file", str(_file(tmp_path)), "--sessions", "--kv-tier",
                                     "auto", "--layout", layout, "--save"])
    assert r.exit_code == 0, r.output
    assert (logs[layout] is not None) == (layout == "replicas")  # the engines' logs, where their pools are read
    warned = "--kv-tier auto is not tried under --layout" in " ".join(r.output.split())
    if layout == "tp":  # as before: nothing is tried, and the profile keeps its name
        assert asked == {"single": "off", "layout": "off"} and warned and "tier" not in saved[0].options
    else:  # cached under the name `rigtune serve --kv-tier auto` looks it up by
        assert asked == {"single": "off", "layout": "auto"} and not warned and saved[0].options["tier"] == "auto"
        assert "--kv-tier auto was not tried under --layout replicas" in saved[0].notes[-1]  # the stub said nothing


@pytest.mark.parametrize("broken", [KeyboardInterrupt, OSError])
def test_engines_never_outlive_a_pool_that_could_not_be_read(engines, prepared_vllm, monkeypatch, broken):
    import rigtune.layout as layout

    stopped, read = [], []
    monkeypatch.setattr(layout.ReplicaSet, "stop", lambda self: stopped.append(len(self.processes)))

    def tail(self, lines):
        read.append(self.port)
        raise broken

    with pytest.raises(KeyboardInterrupt) if broken is KeyboardInterrupt else contextlib.nullcontext():
        res, _ = _layout_trial(monkeypatch, prepared_vllm, _cfg(), read_pools=True, tail=tail)
        assert res.ok and res.memory is None  # the trial is measured; only the pool is not known
    assert read and stopped == [4]


def test_a_pool_the_log_garbles_is_not_known(engines, prepared_vllm, monkeypatch):
    logs = ["Available KV cache memory: 1.2.3 GiB", *["Available KV cache memory: 18.0 GiB"] * 3]
    res, _ = _layout_trial(monkeypatch, prepared_vllm, _cfg(), logs=logs, read_pools=True)
    assert res.ok and res.memory.measured.kv_mb == 18 * 1024  # the others', as where one engine logged none


# ---- an interrupted launch


@pytest.mark.parametrize("when", ["second start", "waiting"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
def test_engines_started_before_an_interrupt_are_stopped(monkeypatch, when, error):
    """launch_replicas returns the engines to its caller, who then stops them; interrupted, it must do so itself."""
    from rigtune import layout

    started, stopped = [], []

    class Process:
        def __init__(self, spec, port, url, log_path=None):
            self.port = port

        def start(self):
            started.append(self)  # the process exists, and the interrupt comes before start() returns
            if when == "second start" and len(started) == 2:
                raise error()
            return self

        def wait_ready(self, timeout):
            raise error()

        def stop(self):
            stopped.append(self)

    monkeypatch.setattr(layout, "Process", Process)
    backend = SimpleNamespace(health_path="/health", replica_launch_spec=lambda *a: None)
    with pytest.raises(error):
        layout.launch_replicas(backend, Config(backend="vllm", quant="bf16", ctx=4096, batch=8), None, [0, 1])
    assert len(started) == 2 and stopped == started
