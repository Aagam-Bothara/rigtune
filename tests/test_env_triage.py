"""The doctor before and at a launch: wait for the last engine's memory to come back, and put a start-up failure on
the machine (not the configuration) only where the kernel killed a process for memory while the engine started."""

from __future__ import annotations

import pytest

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import doctor
from rigtune.calibrate.search import ENV_KILLED, ENV_SETTLE_S, SubprocessTrialRunner, failure_kind
from rigtune.calibrate.workload import Workload
from rigtune.memcal import _is_oom
from rigtune.models import Config, TrialMetrics, TrialResult
from tests.test_text_only import _DeadBackend


def _readings(*values):
    """per_gpu_used_mb returning each of `values` (MiB on GPU 0) in turn, the last for ever after."""
    it = iter(values)
    last = [None]

    def read(gpu_ids):
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return None if last[0] is None else {0: last[0]}
    return read


def test_a_launch_waits_until_the_gpu_is_back_near_the_lowest_it_has_read():
    slept = []
    floor = doctor.MemoryFloor()
    assert floor.wait([0], slept.append, read=_readings(600.0)) == 0  # the first reading: the desktop's 600 MiB
    # The last engine still exiting: 30 GiB in use, then 9, then back to 900 (within 512 MiB of the floor).
    assert floor.wait([0], slept.append, read=_readings(30_000.0, 9_000.0, 900.0)) == 2.0
    assert slept == [1.0, 1.0] and floor.floors == {0: 600.0}


def test_the_wait_is_capped_and_a_gpu_nvml_cannot_read_never_waits():
    slept = []
    floor = doctor.MemoryFloor(floors={0: 600.0})
    assert floor.wait([0], slept.append, read=_readings(30_000.0)) == doctor.MEMORY_WAIT_S
    assert len(slept) == doctor.MEMORY_WAIT_S and floor.floors == {0: 30_000.0}  # held for good: the new floor
    assert floor.wait([0], slept.append, read=_readings(30_000.0)) == 0  # one wait for it, not one per launch
    assert doctor.MemoryFloor().wait([0], slept.append, read=lambda ids: None) == 0.0


def test_kills_are_counted_only_between_readings_from_one_place():
    a = doctor.HostCounters(t=0.0, source="cgroup", oom_kills=2)
    assert doctor.oom_kills_between(a, doctor.HostCounters(t=1.0, source="cgroup", oom_kills=3)) == 1
    assert doctor.oom_kills_between(a, doctor.HostCounters(t=1.0, source="system", oom_kills=9)) == 0
    assert doctor.oom_kills_between(a, doctor.HostCounters(t=1.0, source="cgroup")) == 0
    assert doctor.oom_kills_between(a, doctor.HostCounters(t=1.0, source="cgroup", oom_kills=1)) == 0


OOM_LOG = "INFO loading\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"


class _GpuDeadBackend(_DeadBackend):
    def workload_hooks(self, hw, model) -> LlmtraceHooks:
        return LlmtraceHooks(gpu_ids=[0])


def _run(monkeypatch, log, kills_before, kills_after, backend=_DeadBackend):
    readings = iter([doctor.HostCounters(t=0.0, source="cgroup", oom_kills=kills_before),
                     doctor.HostCounters(t=1.0, source="cgroup", oom_kills=kills_after)])
    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: next(readings))
    runner = SubprocessTrialRunner(backends={"vllm": backend(log)}, models={"vllm": None}, hw=None,
                                   workload=Workload())
    runner.sleep = lambda s: None
    return runner, runner.run(Config(backend="vllm", quant="bf16", gpu_memory_utilization=0.9), "quant")


def test_a_start_up_the_kernel_killed_for_memory_is_the_machines(monkeypatch):
    _, res = _run(monkeypatch, OOM_LOG, kills_before=4, kills_after=5)
    assert res.failure_kind == "env_killed" and not res.launched
    assert res.error.startswith(f"{ENV_KILLED}: the kernel killed 1 process(es) for memory while the engine started")
    # Nothing a rule that blames the configuration reads: not the memory plan, not a refusal, not a start failure.
    assert "out of memory" not in res.error.splitlines()[0] and "failed to start" not in res.error
    stripped = res.model_copy(update={"failure_kind": None})
    assert failure_kind(stripped) == "env_killed" and not _is_oom(res.error)


def test_without_a_kill_the_same_failure_is_the_configurations_as_before(monkeypatch):
    _, res = _run(monkeypatch, OOM_LOG, kills_before=4, kills_after=4)
    assert res.failure_kind == "oom_startup" and res.error.startswith("out of memory at start-up")


def test_a_launch_reads_the_gpus_memory_first(monkeypatch):
    slept = []
    monkeypatch.setattr(doctor, "per_gpu_used_mb", _readings(600.0, 20_000.0, 700.0))
    runner = SubprocessTrialRunner(backends={"vllm": _GpuDeadBackend(OOM_LOG)}, models={"vllm": None}, hw=None,
                                   workload=Workload())
    runner.sleep = slept.append
    cfg = Config(backend="vllm", quant="bf16", gpu_memory_utilization=0.9)
    runner.run(cfg, "quant")  # its floor: 600 MiB
    runner.run(cfg, "quant")  # 20 GB still held by the last engine: waits until 700
    assert slept == [1.0]


class _OnceKilled:
    """A runner whose first launch of each configuration the machine kills."""

    def __init__(self, kill_again=False):
        self.calls = []
        self.kill_again = kill_again

    def run(self, cfg, stage):
        self.calls.append(cfg.key())
        if self.calls.count(cfg.key()) == 1 or self.kill_again:
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), launched=False,
                               failure_kind="env_killed", error=f"{ENV_KILLED}: the kernel killed 1 process(es) for memory")
        return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(tok_s=10.0, requests=4, output_tokens=40))


def _search(runner):
    from rigtune.calibrate.search import StagedSearch

    s = StagedSearch(runner=runner, objective="throughput", variant_stages=[])
    slept = []
    s.sleep = slept.append
    return s, slept


def test_the_search_runs_a_killed_launch_once_more_and_blames_nothing(monkeypatch):
    runner = _OnceKilled()
    search, slept = _search(runner)
    cfg = Config(backend="vllm", quant="bf16")
    res = search._run(cfg, "quant")
    assert res.ok and runner.calls == [cfg.key(), cfg.key()] and slept == [ENV_SETTLE_S]
    assert [r.failure_kind for r in search.results] == ["env_killed", None]
    assert any("run again" in n for n in search.notes)
    assert not (search._quant_blocked or search._pair_blocked or search._method_blocked or search._spec_blocked
                or search._head_blocked or search._headroom_retried)


def test_a_launch_killed_twice_is_kept_as_the_machines_and_not_run_a_third_time():
    runner = _OnceKilled(kill_again=True)
    search, slept = _search(runner)
    cfg = Config(backend="vllm", quant="bf16")
    res = search._run(cfg, "quant")
    assert res.failure_kind == "env_killed" and len(runner.calls) == 2 and slept == [ENV_SETTLE_S]
    assert search._run(cfg, "quant") is res and len(runner.calls) == 2  # done: not launched again
    assert not search._quant_blocked and not search._headroom_retried


@pytest.mark.parametrize("text", [f"{ENV_KILLED}: x", ""])
def test_the_kind_is_read_back_from_older_records(text):
    res = TrialResult(config=Config(backend="vllm", quant="bf16"), stage="x", metrics=TrialMetrics(), launched=False,
                      error=text or None)
    assert (failure_kind(res) == "env_killed") == bool(text)


def test_a_layout_and_a_phases_launch_wait_over_every_gpu_they_use(monkeypatch):
    import rigtune.disagg as D
    import rigtune.layout as L
    from tests.conftest import make_hw
    from tests.test_phases import FakePDBackend, _pd_spec
    from tests.test_supervisor import FakeBackend

    asked = []

    def read(gpu_ids):
        asked.append(list(gpu_ids))
        return None

    monkeypatch.setattr(doctor, "per_gpu_used_mb", read)
    monkeypatch.setattr(L, "launch_replicas", lambda *a, **k: (None, "stop here"))
    runner = L.LayoutTrialRunner(FakeBackend(), None, make_hw("cpu"), Workload())
    runner.run_replicas(Config(backend="fake", quant="none", ctx=128, batch=1, tp=2), [0, 1, 2, 3], "layout")
    monkeypatch.setattr(D, "launch_pair", lambda *a, **k: (None, "stop here"))
    spec = _pd_spec()
    D.DisaggTrialRunner(FakePDBackend(), None, make_hw("cpu"), Workload()).run(spec, "pd")
    assert asked == [[0, 1, 2, 3], [*spec.prefill_pool, *spec.decode_pool]]


def test_every_runner_shares_the_one_floor_so_a_new_stage_waits_for_the_last_ones_engine(monkeypatch):
    import rigtune.layout as L
    from tests.conftest import make_hw
    from tests.test_supervisor import FakeBackend

    slept = []
    monkeypatch.setattr(doctor, "per_gpu_used_mb", _readings(600.0, 20_000.0, 700.0))
    first = SubprocessTrialRunner(backends={"vllm": _GpuDeadBackend(OOM_LOG)}, models={"vllm": None}, hw=None,
                                  workload=Workload())
    first.sleep = slept.append
    first.run(Config(backend="vllm", quant="bf16", gpu_memory_utilization=0.9), "quant")  # the floor: 600 MiB
    monkeypatch.setattr(L, "launch_replicas", lambda *a, **k: (None, "stop here"))
    layouts = L.LayoutTrialRunner(FakeBackend(), None, make_hw("cpu"), Workload())
    layouts.sleep = slept.append
    layouts.run_replicas(Config(backend="fake", quant="none", ctx=128, batch=1), [0], "layout")
    assert layouts.memory_floor is first.memory_floor and slept == [1.0]  # waited for the first runner's engine


def test_a_power_sweep_waits_before_its_launch_too(monkeypatch):
    from rigtune.power import PowerSetting

    slept = []
    monkeypatch.setattr(doctor, "per_gpu_used_mb", _readings(600.0, 20_000.0, 700.0))
    runner = SubprocessTrialRunner(backends={"vllm": _GpuDeadBackend(OOM_LOG)}, models={"vllm": None}, hw=None,
                                   workload=Workload())
    runner.sleep = slept.append
    cfg = Config(backend="vllm", quant="bf16", gpu_memory_utilization=0.9)
    runner.run(cfg, "quant")
    runner.sweep(cfg, [PowerSetting()], "power")
    assert slept == [1.0]


@pytest.mark.parametrize("update", [{"kv_tier": "cpu"}, {"extra": {"cpu_offload_gb": 8}},
                                    {"extra": {"swap_space": 16}}])
def test_a_config_that_holds_host_memory_of_its_own_is_never_put_on_the_machine(monkeypatch, update):
    readings = iter([doctor.HostCounters(t=0.0, source="cgroup", oom_kills=4),
                     doctor.HostCounters(t=1.0, source="cgroup", oom_kills=5)])
    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: next(readings))
    runner = SubprocessTrialRunner(backends={"vllm": _DeadBackend(OOM_LOG)}, models={"vllm": None}, hw=None,
                                   workload=Workload())
    cfg = Config(backend="vllm", quant="bf16", gpu_memory_utilization=0.9).model_copy(update=update)
    assert doctor.holds_host_memory(cfg)
    assert runner.run(cfg, "quant").failure_kind != "env_killed"


DRAFT_LOG = "INFO loading the draft model\nfailed to start the draft worker\nRuntimeError: engine core died\n"


class _KilledPair:
    """A runner whose draft-pair launches the machine kills, with a tail that reads like a pair's own failure."""

    def __init__(self):
        self.calls = 0

    def run(self, cfg, stage):
        self.calls += 1
        return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), launched=False,
                           failure_kind="env_killed",
                           error=f"{ENV_KILLED}: the kernel killed 1 process(es) for memory while the engine started "
                                 f"(rc=-9)\n{DRAFT_LOG}")


def test_a_pair_the_machine_killed_twice_is_not_blocked_whatever_its_log_tail_says():
    from rigtune.calibrate.search import StagedSearch

    runner = _KilledPair()
    s = StagedSearch(runner=runner, objective="throughput", variant_stages=[], block_failed_pairs=True)
    s.sleep = lambda x: None
    cfg = Config(backend="vllm", quant="bf16", gpu_memory_utilization=0.9, spec_decode="draft:org/draft:4")
    res = s._run(cfg, "spec")
    assert res.failure_kind == "env_killed" and runner.calls == 2
    assert not s._pair_blocked and not s._method_blocked and not s._spec_blocked and not s._headroom_retried
    other = cfg.model_copy(update={"batch": cfg.batch * 2})  # the same pair at another batch: still launched
    s._run(other, "spec")
    assert runner.calls == 4


def test_a_confirm_run_the_machine_killed_is_run_once_more():
    from rigtune.calibrate.search import StagedSearch

    runner = _OnceKilled()
    s = StagedSearch(runner=runner, objective="throughput", variant_stages=[])
    slept = []
    s.sleep = slept.append
    cfg = Config(backend="vllm", quant="bf16")
    res = s._remeasure(cfg)
    assert res.ok and runner.calls == [cfg.key(), cfg.key()] and slept == [ENV_SETTLE_S]


def test_with_the_budget_spent_a_killed_launch_is_not_run_again(monkeypatch):
    from rigtune.calibrate.search import StagedSearch

    runner = _OnceKilled()
    s = StagedSearch(runner=runner, objective="throughput", variant_stages=[])
    s.sleep = lambda x: None
    monkeypatch.setattr(s, "_over_budget", lambda: len(runner.calls) > 0)
    res = s._once_more(Config(backend="vllm", quant="bf16"), "quant",
                       runner.run(Config(backend="vllm", quant="bf16"), "quant"))
    assert res.failure_kind == "env_killed" and len(runner.calls) == 1


def test_explain_reads_the_seed_from_its_run_that_started():
    from rigtune.explain import seed_trial
    from rigtune.models import Profile

    cfg = Config(backend="vllm", quant="bf16")
    killed = TrialResult(config=cfg, stage="quant", metrics=TrialMetrics(), launched=False, failure_kind="env_killed")
    started = TrialResult(config=cfg, stage="quant", metrics=TrialMetrics(tok_s=10.0, requests=4, output_tokens=40))
    p = Profile.model_construct(calibration_table=[killed, started], notes=[f"seed measured as {cfg.key()}"])
    assert seed_trial(p) is started
