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
    assert result.ok is bool(exited and released)
