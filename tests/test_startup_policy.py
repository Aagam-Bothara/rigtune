"""A startup experiment acts on one launch only. No changes to recipes or serve."""

import pytest

from rigtune.backends import base
from rigtune.calibrate import doctor, search
from rigtune.calibrate.workload import Workload
from tests.test_failure_kind import _Live
from tests.test_startup_record import CFG, GOOD


@pytest.fixture
def setup(monkeypatch, hw_a100, prepared_vllm):
    seen = []

    class Backend(base.BaseBackend):
        name = "vllm"

        def launch_spec(self, *args):
            return base.LaunchSpec(["engine"])

    def start(proc):
        seen.append(proc.spec)
        return _Live()

    def build(name, mode):
        hw_a100.backends[name].version = {"sglang": "0.5.23", "vllm": "0.33.0"}[name]
        prepared_vllm.backend = name
        monkeypatch.setenv("RIGTUNE_STARTUP_TRIAL", mode)
        backend = Backend()
        backend.name = name
        runner = search.SubprocessTrialRunner({name: backend}, {name: prepared_vllm}, hw_a100, Workload())
        runner.memory_floor = doctor.MemoryFloor()
        return runner, CFG.model_copy(update={"backend": name})

    monkeypatch.setattr(doctor, "per_gpu_used_mb", lambda ids: {0: 512})
    monkeypatch.setattr(search, "device_used_mb", lambda ids: None)
    monkeypatch.setattr(search, "run_trial", lambda *a, **kw: GOOD)
    monkeypatch.setattr(base.Process, "start", start)
    monkeypatch.delenv("RIGTUNE_TRIAL_TIMING", raising=False)
    return build, seen


@pytest.mark.parametrize("mode", ["prefetch", "fork", "offline"])
def test_only_one_change_per_timed_attempt(setup, monkeypatch, mode):
    from rigtune.backends import startup_policy as policy

    build, seen = setup
    monkeypatch.setattr(policy, "linux", lambda: True)
    monkeypatch.setattr(policy, "apply_prefetch", lambda spec, *a: spec.args.append("P"))
    monkeypatch.setattr(policy, "apply_offline", lambda spec, *a: spec.runtime_env.update(HF_HUB_OFFLINE="1"))
    monkeypatch.setattr(policy, "apply_fork",
                        lambda spec, *a: spec.runtime_env.update(VLLM_WORKER_MULTIPROC_METHOD="fork"))
    runner, cfg = build("vllm", mode)
    one = runner.run(cfg, "batch")
    assert one.ok and one.timing is not None
    assert one.timing.startup_trial == (None if mode == "offline" else mode)
    result = runner.run(cfg, "batch")
    assert result.timing.startup_trial == mode and result.timing.released
    assert seen[-1].args == (["engine", "P"] if mode == "prefetch" else ["engine"])
    assert seen[-1].runtime_env == {
        "fork": {"VLLM_WORKER_MULTIPROC_METHOD": "fork"}, "offline": {"HF_HUB_OFFLINE": "1"}, "prefetch": {}
    }[mode]
    assert seen[-1].env == {}
    assert "startup_trial" not in result.model_dump_json()
    runner.backends["vllm"].launch(cfg, runner.models["vllm"], 1)
    assert seen[-1] == base.LaunchSpec(["engine"])


def test_unsuitable_launch_keeps_normal_command(setup, monkeypatch):
    from rigtune.backends import startup_policy as policy

    build, seen = setup
    monkeypatch.setattr(policy, "linux", lambda: True)
    monkeypatch.setattr(policy, "apply_prefetch", lambda spec, *a: spec.args.append("P"))
    runner, cfg = build("vllm", "prefetch")
    for stage, change in [("layout", {}), ("compare:cmd", {}), ("batch", {"extra": {"--foo": True}}),
                          ("batch", {"tp": 2}), ("batch", {"fixed_parallel": True})]:
        runner.run(cfg.model_copy(update=change), stage)
        assert seen[-1].args == ["engine"]
    runner.hw.backends["vllm"].version = None
    runner.run(cfg, "batch")
    assert seen[-1].args == ["engine"]
    monkeypatch.setattr(policy, "linux", lambda: False)
    runner, cfg = build("vllm", "prefetch")
    runner.run(cfg, "batch")
    assert seen[-1].args == ["engine"]


@pytest.mark.parametrize("exited,released", [(True, True), (True, False), (False, True), (True, None)])
def test_short_stop_must_prove_exit_and_release(setup, monkeypatch, exited, released):
    from rigtune.backends import startup_policy as policy

    build, seen = setup
    monkeypatch.setattr(policy, "linux", lambda: True)
    monkeypatch.setattr(policy, "stop_drained", lambda proc, hooks: exited)
    monkeypatch.setattr(doctor, "wait_for_release", lambda *args: released)
    runner, cfg = build("sglang", "drain")
    result = runner.run(cfg, "batch")
    assert result.timing.startup_trial == "drain"
    assert result.timing.group_exited is exited and result.timing.released is released
    assert result.ok and result.failure_kind is None
    info = result.model_dump()["startup_experiment"]
    assert info == {"name": "drain", "status": "measured" if exited and released else "unverified"}


@pytest.mark.parametrize("mode", ["fork", "offline", "prefetch"])
def test_failed_start_belongs_to_experiment_in_ledger_and_profile(
        setup, monkeypatch, hw_a100, spec, tmp_path, mode):
    from rigtune import ledger
    from rigtune.backends import startup_policy as policy
    from rigtune.models import TrialResult
    from tests.test_startup_record import _ledger

    build, seen = setup
    monkeypatch.setattr(policy, "linux", lambda: True)
    monkeypatch.setattr(policy, "apply_" + mode, lambda spec, *a: spec.runtime_env.update(EXPERIMENT="1"))
    runner, cfg = build("vllm", mode)
    if mode == "offline":
        assert runner.run(cfg, "batch").ok
    monkeypatch.setattr(_Live, "wait_ready", lambda self, timeout: False)
    monkeypatch.setattr(_Live, "tail_log", lambda *a: "CUDA out of memory")
    result = runner.run(cfg, "batch")
    assert not result.ok and search.failure_kind(result) == "startup_experiment"
    assert "out of memory" not in result.error and mode in result.error
    book = _ledger(hw_a100, spec, tmp_path)
    book.trial(result, 12)
    row = next(ledger.read(book.path))
    stored = TrialResult.model_validate_json(result.model_dump_json())
    assert row["outcome"]["kind"] == search.failure_kind(stored) == "startup_experiment"
    assert row["trial"]["startup_experiment"] == {"name": mode, "status": "failed"}
    assert stored.startup_experiment.name == mode
    monkeypatch.setattr(_Live, "wait_ready", lambda self, timeout: True)
    assert runner.run(cfg, "batch").ok
    assert "EXPERIMENT" not in seen[-1].runtime_env


def test_engine_override_is_not_counted_as_a_fork_measurement(setup, monkeypatch):
    from rigtune.backends import startup_policy as policy

    build, _ = setup
    monkeypatch.setattr(policy, "linux", lambda: True)
    monkeypatch.setattr(policy, "apply_fork", lambda spec, *args: spec.runtime_env.update(EXPERIMENT="fork"))
    log = "Overriding VLLM_WORKER_MULTIPROC_METHOD to 'spawn'. PRIVATE"
    monkeypatch.setattr(_Live, "tail_log", lambda *a: log)
    runner, cfg = build("vllm", "fork")
    result = runner.run(cfg, "batch")
    assert result.ok and result.timing.startup_trial is None
    assert result.model_dump()["startup_experiment"] == {"name": "fork", "status": "overridden"}
    assert "PRIVATE" not in result.model_dump_json()
    assert runner.run(cfg, "batch").startup_experiment is None


@pytest.mark.parametrize("cause", ["env_killed", "deadline"])
def test_external_start_failure_preserves_retry_and_experiment(setup, monkeypatch, cause):
    from contextlib import nullcontext

    from rigtune.backends import startup_policy as policy
    from rigtune.calibrate import deadline

    build, seen = setup
    monkeypatch.setattr(policy, "linux", lambda: True)
    monkeypatch.setattr(policy, "apply_prefetch", lambda spec, *a: spec.args.append("P"))
    runner, cfg = build("vllm", "prefetch")

    def interrupted(self, timeout):
        if cause == "deadline":
            raise deadline.TrialExpired()
        return False

    monkeypatch.setattr(_Live, "wait_ready", interrupted)
    monkeypatch.setattr(doctor, "oom_kills_between", lambda *a: 1)
    monkeypatch.setattr(deadline, "trial_deadline", lambda _: nullcontext())
    if cause == "deadline":
        runner.deadline = 100
        runner.require_load = True
    result = runner.run(cfg, "batch")
    assert not result.ok
    if cause == "env_killed":
        assert search.failure_kind(result) == "env_killed" and result.error.startswith(search.ENV_KILLED)
    else:
        assert search.failure_kind(result) == "crashed" and "deadline expired" in result.error
    assert result.startup_experiment.status == "unverified"
    monkeypatch.setattr(_Live, "wait_ready", lambda self, timeout: True)
    if cause == "env_killed":
        staged = search.StagedSearch("throughput", runner, sleep=lambda _: None)
        assert staged._once_more(cfg, "batch", result).ok
    else:
        runner.deadline = None
        runner.require_load = False
        assert runner.run(cfg, "batch").ok
    assert [spec.args for spec in seen] == [["engine", "P"], ["engine", "P"]]
