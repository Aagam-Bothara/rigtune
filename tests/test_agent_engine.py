"""Agent measurements must use the saved server once, even on interruption or failure."""

from types import SimpleNamespace

import pytest

from rigtune import agent_engine as engine
from rigtune.backends import sglang, vllm
from rigtune.models import Config, DisaggSpec, Profile


@pytest.fixture
def pick(hw_a100, prepared_vllm):
    hw_a100.backends["vllm"].version = "0.33.0"
    hw_a100.backends["sglang"].version = "0.5.23"
    return Profile(
        rigtune_version="0.6.1", hardware_hash="machine", hardware=hw_a100, model_id=prepared_vllm.spec.hf_id,
        objective="throughput", backend="vllm", backend_version="0.33.0", prepared=prepared_vllm,
        config=Config(backend="vllm", quant="bf16", ctx=4096, batch=8), launch_args=["stale"],
    )


@pytest.fixture
def run(tmp_path, tmp_home, monkeypatch, pick):
    state = SimpleNamespace(now=10.0, events=[], fail=None)
    path = tmp_path / "my profile.json"

    class FakeProcess:
        def __init__(self, spec, port, health_url, log_path):
            state.events.append("created")
            state.spec, state.port, state.health = spec, port, health_url

        def start(self):
            state.events.append("started")
            if state.fail == "interrupt":
                raise KeyboardInterrupt
            if state.fail == "start":
                raise OSError("private details")
            if state.fail == "stage":
                from rigtune.backends.base import LaunchPrepError

                raise LaunchPrepError("staging the MoE kernel table failed (PermissionError)")
            state.now += 20 if state.fail == "slow_start" else 2
            return self

        def wait_ready(self, timeout):
            state.events.append(("wait", timeout))
            if state.fail == "late":
                state.now += timeout + 1
            return state.fail != "died"

        def stop(self):
            state.events.append("stopped")

    def launch():
        path.write_text(pick.model_dump_json(), encoding="utf-8")
        return engine.agent_engine(pick.model_id, path, 30.0)

    state.launch = launch
    monkeypatch.setattr(engine, "monotonic", lambda: state.now)
    monkeypatch.setattr(engine, "probe", lambda: pick.hardware)
    monkeypatch.setattr(engine, "Process", FakeProcess)
    monkeypatch.setattr(engine, "free_port", lambda: 17341)
    monkeypatch.setattr(vllm, "vllm_serve_head", lambda repo: ["vllm", "serve", repo])
    monkeypatch.setattr(vllm, "kernel_cache_env", lambda: {})
    monkeypatch.setattr(sglang, "sglang_python", lambda: "python")
    for backend in (vllm, sglang):
        monkeypatch.setattr(backend, "feature", lambda name: True)
        monkeypatch.setattr(backend, "engine_gpu_indices", lambda tp: list(range(tp)))
        monkeypatch.setattr(backend, "nvlink_between", lambda group: True)
    return state


@pytest.mark.parametrize("backend,flag", [
    ("vllm", "--enable-prompt-tokens-details"), ("sglang", "--enable-cache-report"),
])
def test_launches_the_profile_once_with_its_served_name_and_reuse_settings(run, pick, backend, flag):
    pick.backend = pick.config.backend = pick.prepared.backend = backend
    pick.backend_version = pick.hardware.backend_version(backend)
    pick.prepared.hf_paths["bf16"] = "other/weights"
    pick.prepared.spec.revision = "b" * 40
    pick.config.tp = 2
    pick.hardware.gpus.append(pick.hardware.gpu.model_copy(update={"index": 1}))
    if backend == "vllm":
        pick.workload_spec = {"sessions": True}
    else:
        pick.options = {"reuse": "on"}
    with run.launch() as (url, profile):
        served = profile.prepared.spec.hf_id
        assert url == "http://127.0.0.1:17341" and run.health == url + "/health"
        args = run.spec.args
        assert "other/weights" in args and args[args.index("--served-model-name") + 1] == served == pick.model_id
        assert args[args.index("--revision") + 1] == "b" * 40 and flag in args
        assert args[args.index("--tensor-parallel-size" if backend == "vllm" else "--tp-size") + 1] == "2"
        assert args[args.index("--port") + 1] == str(run.port)
        assert run.events == ["created", "started", ("wait", 18.0)]
    assert run.events[-1] == "stopped"


@pytest.mark.parametrize("case,reason", [
    ("replicas", "one engine"), ("disagg", "one engine"), ("missing", "prepared"), ("tier", "tier"),
    ("power_limit_w", "power"), ("sm_clock_mhz", "power"), ("extra", "extra"), ("trust", "trust_remote_code"),
    ("wrong_prepared", "backend"), ("version", "0.33.0"), ("hardware", "not installed"), ("engine", "backend"),
    ("other", "model"),
    ("suffix", "suffix"), ("ngram", "ngram"),
])
def test_unsafe_or_incompatible_profiles_never_start(run, pick, case, reason):
    if case == "replicas":
        pick.replicas = 2
    elif case == "disagg":
        pick.disagg = DisaggSpec(prefill=pick.config, decode=pick.config)
    elif case == "missing":
        pick.prepared = None
    elif case == "tier":
        pick.config.kv_tier = "host:4"
    elif case in ("power_limit_w", "sm_clock_mhz"):
        setattr(pick.config, case, 300)
    elif case == "extra":
        pick.config.extra = {"kv_transfer_config": "{}"}
    elif case == "trust":
        pick.prepared.spec.trust_remote_code = True
    elif case == "version":
        pick.backend_version = pick.hardware.backends["vllm"].version = "0.29.0"
    elif case == "hardware":
        pick.hardware.backends["vllm"].available = False
    elif case == "engine":
        pick.config.backend = "sglang"
    elif case == "wrong_prepared":
        pick.prepared.backend = "sglang"
    elif case == "other":
        pick.model_id = "another/model"
    else:
        if case == "ngram":
            pick.backend = pick.prepared.backend = pick.config.backend = "sglang"
            pick.backend_version = "0.5.23"
        pick.config.spec_decode = case + ":4"
    with pytest.raises(ValueError, match=reason), run.launch():
        pytest.fail("unsupported profile served")
    assert not run.events


def test_wrong_model_and_invalid_profile_are_refused_without_showing_contents(run, pick, tmp_path):
    path = tmp_path / "p.json"
    path.write_text(pick.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="model"), engine.agent_engine("different/model", path, 30):
        pytest.fail()
    path.write_text('{"model_id": "private details"}', encoding="utf-8")
    with pytest.raises(ValueError, match="profile") as error, engine.agent_engine(pick.model_id, path, 30):
        pytest.fail()
    assert "private details" not in str(error.value)
    assert not run.events


@pytest.mark.parametrize("when,exception", [
    ("interrupt", KeyboardInterrupt), ("start", ValueError), ("died", ValueError),
    ("late", TimeoutError), ("slow_start", TimeoutError),
    ("trial", KeyboardInterrupt),
])
def test_start_and_trial_failures_release_the_only_process(run, when, exception):
    run.fail = when
    with pytest.raises(exception) as error, run.launch():
        if when == "trial":
            raise KeyboardInterrupt
        pytest.fail("engine was not ready in budget")
    assert "private details" not in str(error.value)
    assert run.events.count("started") == 1 and run.events[-1] == "stopped"


def test_an_expired_budget_never_starts_an_engine(run):
    run.now = 30
    with pytest.raises(TimeoutError), run.launch():
        pytest.fail()
    assert "started" not in run.events


def test_default_pick_does_not_force_engine_reporting(run):
    with run.launch():
        assert "--enable-prompt-tokens-details" not in run.spec.args


def test_no_free_port_is_a_safe_launch_error(run, monkeypatch):
    def occupied():
        raise OSError("private details")

    monkeypatch.setattr(engine, "free_port", occupied)
    with pytest.raises(ValueError, match="port") as error, run.launch():
        pytest.fail()
    assert "private details" not in str(error.value)
    assert not run.events


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_keep_agent_tool_and_reasoning_flags(run, pick, backend):
    pick.backend = pick.config.backend = pick.prepared.backend = backend
    pick.backend_version = pick.hardware.backend_version(backend)
    pick.config.extra = {"tool_call_parser": "hermes" if backend == "vllm" else "qwen",
                         "reasoning_parser": "qwen3"}
    if backend == "vllm":
        pick.config.extra["enable_auto_tool_choice"] = True
    with run.launch():
        args = run.spec.args
        assert args[args.index("--tool-call-parser") + 1] == pick.config.extra["tool_call_parser"]
        assert args[args.index("--reasoning-parser") + 1] == "qwen3"
        assert ("--enable-auto-tool-choice" in args) == (backend == "vllm")


@pytest.mark.parametrize("backend,flags", [
    ("vllm", "kv-transfer-config kv_offloading_size ec-transfer-config kv_trans speculative_config uds headless grpc"),
    ("sglang", "enable_hicache enable-hica hicache_storage_backend enable_lmcache enable-flexkv grpc-mode "
               "unified-cache-external-linker-config speculative_algorithm radix-cache-backend fastapi_root_path"),
])
def test_refuse_sharing_and_server_overrides_by_name_only(run, pick, backend, flags):
    pick.backend = pick.config.backend = pick.prepared.backend = backend
    pick.backend_version = pick.hardware.backend_version(backend)
    for name in flags.split() + ["port", "hos", "served-model-name", "tool_server", "ssl_ciphers"]:
        pick.config.extra = {name: "NEVER_SHOW"}
        with pytest.raises(ValueError) as err, run.launch():
            pytest.fail("unsafe profile started")
        assert "--" + name.replace("_", "-") in str(err.value)
        assert "NEVER_SHOW" not in str(err.value)
    assert run.events == []


@pytest.mark.parametrize("during_trial", [True, False])
def test_interrupt_while_stopping_retries_cleanup_then_propagates(run, monkeypatch, during_trial):
    original = engine.Process.stop
    attempts = []

    def impatient(proc):
        attempts.append(proc)
        if len(attempts) == 1:
            raise KeyboardInterrupt
        original(proc)

    monkeypatch.setattr(engine.Process, "stop", impatient)
    with pytest.raises(KeyboardInterrupt), run.launch():
        if during_trial:
            raise KeyboardInterrupt
    assert len(attempts) == 2 and attempts[0] is attempts[1]
    assert run.events.count("started") == 1 and run.events[-1] == "stopped"


def test_a_staging_failure_is_named_not_blamed_on_the_engine(run):
    run.fail = "stage"
    with pytest.raises(ValueError) as error, run.launch():
        pytest.fail("engine was not ready in budget")
    said = str(error.value)
    assert "MoE kernel table" in said and "PermissionError" in said and "engine installation" not in said
    assert run.events.count("started") == 1 and run.events[-1] == "stopped"
