"""vLLM launches with its caches in rigtune's kernel cache (backends/vllm.py kernel_cache_env): Triton's, vLLM's own
compile and AOT caches (VLLM_CACHE_ROOT) and FlashInfer's (FLASHINFER_WORKSPACE_BASE).

The directories are set at launch only (LaunchSpec.runtime_env): never in the recorded launch environment, so no
local path reaches a profile or a verdict, and never over a variable the caller set.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from rigtune import paths
from rigtune.backends import get_backend
from rigtune.backends.base import LaunchSpec, Process
from rigtune.models import Config

CFG = Config(backend="vllm", quant="bf16", ctx=4096, batch=64)
NAMES = ("TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "FLASHINFER_WORKSPACE_BASE")


def _want(tmp_path: Path) -> dict:
    base = tmp_path / "kernel-cache"  # conftest points RIGTUNE_KERNEL_CACHE here
    return {"TRITON_CACHE_DIR": str(base / "triton"), "VLLM_CACHE_ROOT": str(base / "vllm"),
            "FLASHINFER_WORKSPACE_BASE": str(base / "flashinfer")}


def _child_env(spec: LaunchSpec, tmp_path: Path, name: str = "TRITON_CACHE_DIR") -> str:
    """What a process started from `spec` sees in `name` ("" when unset)."""
    out = tmp_path / "seen.txt"
    code = f"import os, sys; open(sys.argv[1], 'w').write(os.environ.get({name!r}, ''))"
    probe = LaunchSpec(args=[sys.executable, "-c", code, str(out)], env=spec.env, runtime_env=spec.runtime_env)
    proc = Process(probe, port=1, health_url="http://127.0.0.1:1/health").start()
    proc._proc.wait(timeout=60)
    return out.read_text()


def test_vllm_launch_sets_its_caches_at_launch_only(prepared_vllm, tmp_path):
    spec = get_backend("vllm").launch_spec(CFG, prepared_vllm, 1)
    assert spec.runtime_env == _want(tmp_path)
    assert not set(NAMES) & set(spec.env)
    assert not any("kernel-cache" in a for a in spec.args)


@pytest.mark.parametrize("name", NAMES)
def test_the_launch_creates_each_directory_and_the_engine_sees_it(prepared_vllm, tmp_path, monkeypatch, name):
    for n in NAMES:
        monkeypatch.delenv(n, raising=False)
    spec = get_backend("vllm").launch_spec(CFG, prepared_vllm, 1)
    assert _child_env(spec, tmp_path, name) == spec.runtime_env[name]
    assert Path(spec.runtime_env[name]).is_dir()


def test_a_vllm_cache_root_the_caller_set_wins_and_the_others_stay(prepared_vllm, tmp_path, monkeypatch):
    for n in NAMES:
        monkeypatch.delenv(n, raising=False)
    mine = str(tmp_path / "my-own-vllm-cache")
    monkeypatch.setenv("VLLM_CACHE_ROOT", mine)
    spec = get_backend("vllm").launch_spec(CFG, prepared_vllm, 1)
    assert _child_env(spec, tmp_path, "VLLM_CACHE_ROOT") == mine
    assert not Path(spec.runtime_env["VLLM_CACHE_ROOT"]).exists()  # rigtune's was not even created
    assert _child_env(spec, tmp_path, "TRITON_CACHE_DIR") == spec.runtime_env["TRITON_CACHE_DIR"]


def test_a_triton_cache_dir_the_caller_set_wins(prepared_vllm, tmp_path, monkeypatch):
    mine = str(tmp_path / "my-own-triton")
    monkeypatch.setenv("TRITON_CACHE_DIR", mine)
    spec = get_backend("vllm").launch_spec(CFG, prepared_vllm, 1)
    assert _child_env(spec, tmp_path) == mine
    assert not Path(spec.runtime_env["TRITON_CACHE_DIR"]).exists()  # rigtune's was not even created


def test_a_directory_that_cannot_be_created_is_left_to_the_engine(tmp_path, monkeypatch):
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    blocker = tmp_path / "a-file"
    blocker.write_text("not a directory")
    spec = LaunchSpec(args=[], runtime_env={"TRITON_CACHE_DIR": str(blocker / "triton")})
    assert _child_env(spec, tmp_path) == ""


@pytest.mark.parametrize("value", ["off", "OFF", "0", "false", "no", "none", "disabled"])
def test_rigtune_kernel_cache_off_sets_nothing(prepared_vllm, monkeypatch, value):
    monkeypatch.setenv("RIGTUNE_KERNEL_CACHE", value)
    assert paths.kernel_cache_dir() is None
    assert get_backend("vllm").launch_spec(CFG, prepared_vllm, 1).runtime_env == {}


def test_the_default_is_under_rigtune_home(tmp_path, monkeypatch):
    monkeypatch.delenv("RIGTUNE_KERNEL_CACHE", raising=False)
    monkeypatch.delenv("POLYSERVE_KERNEL_CACHE", raising=False)
    monkeypatch.setenv("RIGTUNE_HOME", str(tmp_path / "home"))
    assert paths.kernel_cache_dir() == tmp_path / "home" / "kernel-cache"


def test_replica_and_phase_launches_keep_them(prepared_vllm, tmp_path):
    be = get_backend("vllm")
    assert be.replica_launch_spec(CFG, prepared_vllm, 1, 0).runtime_env == _want(tmp_path)
    assert be.disagg_launch_spec(CFG, prepared_vllm, 1, "prefill", {}, 0, 5600).runtime_env == _want(tmp_path)


def test_sglang_launches_are_unchanged(no_network, prepared_vllm):
    from rigtune.models import PreparedModel

    model = PreparedModel(spec=prepared_vllm.spec, backend="sglang", arch=prepared_vllm.arch,
                          hf_path=prepared_vllm.hf_path, weights_bytes=prepared_vllm.weights_bytes)
    spec = get_backend("sglang").launch_spec(Config(backend="sglang", quant="bf16"), model, 1)
    assert spec.runtime_env == {} and not set(NAMES) & set(spec.env)


def test_cache_root_diagnostics_cover_overrides_empty_dirs_and_portable_redaction(prepared_vllm, tmp_path, monkeypatch):
    """Part J0: passive cache diagnostics inspect every root separately without creating dirs or leaking paths."""
    from rigtune.backends.startup_diag import inspect_cache_roots

    for var in (
        "TRITON_CACHE_DIR",
        "VLLM_CACHE_ROOT",
        "TORCHINDUCTOR_CACHE_DIR",
        "FLASHINFER_WORKSPACE_BASE",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
        "DG_JIT_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "SGLANG_CACHE_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    empty_triton = tmp_path / "user-empty-triton"
    empty_triton.mkdir()
    ext_dg = tmp_path / "external-deepgemm"
    ext_dg.mkdir()
    (ext_dg / "kernel.cubin").write_bytes(b"data")

    env = {"TRITON_CACHE_DIR": str(empty_triton), "DG_JIT_CACHE_DIR": str(ext_dg)}
    spec = get_backend("vllm").launch_spec(CFG, prepared_vllm, 1)

    report = inspect_cache_roots("vllm", env=env, launch_runtime_env=spec.runtime_env)
    by_name = {r.name: r for r in report.roots}

    # Every required cache component is inspected separately.
    assert {"triton", "inductor_aot", "flashinfer_jit", "flashinfer_autotune", "deep_gemm", "cutedsl"} <= set(by_name)
    # User overrides win and are reported as uncaptured external roots.
    assert by_name["triton"].scope == "user_override"
    assert by_name["triton"].exists is True
    assert by_name["triton"].populated is False  # empty directory is never treated as populated
    assert by_name["deep_gemm"].scope == "user_override"
    assert by_name["deep_gemm"].populated is True
    assert by_name["inductor_aot"].scope == "rigtune_managed"
    assert by_name["flashinfer_jit"].scope == "rigtune_managed"
    # Non-existent managed dirs must NEVER be created by the passive probe.
    assert not Path(spec.runtime_env["VLLM_CACHE_ROOT"]).exists()
    assert "triton" in report.uncaptured_external_roots
    assert "deep_gemm" in report.uncaptured_external_roots
    assert "cutedsl" in report.uncaptured_external_roots

    # Portable view redacts every local filesystem path.
    portable = report.to_portable_dict()
    dumped = str(portable)
    assert str(tmp_path) not in dumped
    assert "user-empty-triton" not in dumped
    assert "external-deepgemm" not in dumped


def test_sglang_cache_root_diagnostics_group_under_sglang_cache_dir(tmp_path):
    """Part J0: SGLang groups Triton, Inductor, FlashInfer, DeepGEMM and CuTe AOT under SGLANG_CACHE_DIR."""
    from rigtune.backends.startup_diag import inspect_cache_roots

    sgl_dir = tmp_path / "custom-sglang-cache"
    report = inspect_cache_roots("sglang", env={"SGLANG_CACHE_DIR": str(sgl_dir)}, launch_runtime_env={})
    by_name = {r.name: r for r in report.roots}
    assert by_name["triton"].scope == "user_override"
    assert by_name["deep_gemm"].scope == "user_override"
    assert by_name["cutedsl"].scope == "user_override"
    assert not sgl_dir.exists()  # strictly read-only


def test_checkpoint_and_mount_resolution_only_when_model_known(tmp_path):
    """Part J0: checkpoint type and mount filesystem resolve only when a model path is known."""
    from rigtune.backends.startup_diag import inspect_loaders

    ckpt = tmp_path / "qwen-ckpt"
    ckpt.mkdir()
    (ckpt / "model-00001-of-00002.safetensors").write_bytes(b"")
    mounts = f"10.0.0.5:/models {ckpt.as_posix()} nfs4 ro,relatime 0 0\n"

    diag_none = inspect_loaders("vllm", facts=None, python=None, model_path=None)
    assert diag_none.checkpoint_type is None
    assert diag_none.mount_fs is None

    diag_known = inspect_loaders("vllm", facts=None, python=None, model_path=ckpt, mounts_text=mounts)
    assert diag_known.checkpoint_type == "safetensors"
    assert diag_known.mount_fs == "nfs4"
    assert diag_known.remote_mount_hint is True
    # Portable dict keeps paths private.
    assert str(tmp_path) not in str(diag_known.to_portable_dict())


def test_probe_engines_json_includes_passive_startup_diagnostics(hw_a100, tmp_path, monkeypatch):
    """Part J0: `rigtune probe --engines --json` includes portable passive cache and loader diagnostics."""
    import json
    from typer.testing import CliRunner

    import rigtune.cli as climod
    import rigtune.hardware as hwmod

    monkeypatch.setenv("RIGTUNE_ENGINE_PROBE", "off")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "secret-triton-path"))
    monkeypatch.setattr(hwmod, "probe", lambda: hw_a100)
    monkeypatch.setattr(climod, "_engine_facts", lambda refresh: {"vllm": None, "sglang": None})
    monkeypatch.setattr(climod, "_feature_reports", lambda: {"vllm": {}, "sglang": {}})

    res = CliRunner().invoke(climod.app, ["probe", "--engines", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert "startup_diagnostics" in data
    assert set(data["startup_diagnostics"]) == {"vllm", "sglang"}
    assert "triton" in data["startup_diagnostics"]["vllm"]["caches"]["uncaptured_external_roots"]
    # No local path leaks in the JSON output.
    assert "secret-triton-path" not in json.dumps(data["startup_diagnostics"])



def test_log_diagnostics_distinguish_confirmed_hit_miss_and_no_hit_evidence(tmp_path):
    """Part J0: engine logs confirm hits/misses; a warm directory or warm-up interval never proves a hit."""
    from rigtune.backends.startup_diag import inspect_cache_roots, parse_startup_diagnostics

    warm_triton = tmp_path / "warm-triton-dir"
    warm_triton.mkdir()
    (warm_triton / "cached.ptx").write_bytes(b"ptx")
    caches = inspect_cache_roots("vllm", env={"TRITON_CACHE_DIR": str(warm_triton)}, launch_runtime_env={})

    # 1. Warm directory + warm-up interval only -> NO confirmed hit (must stay unknown).
    warmup_only_log = (
        "(EngineCore pid=42) Model loading took 12.50 GiB memory and 29.80 seconds\n"
        "(EngineCore pid=42) Initial profiling/warmup run took 23.40 s\n"
        "(EngineCore pid=42) Graph capturing finished in 8 secs, took 1.10 GiB\n"
    )
    diag_unknown = parse_startup_diagnostics(
        "vllm",
        warmup_only_log,
        cache_roots=caches,
        startup_s=90.0,
        first_answer_s=91.4,
    )
    assert diag_unknown.aot_compile == "unknown"
    assert diag_unknown.confirmed_hits == []
    assert "aot_compile" in diag_unknown.unknowns
    assert diag_unknown.warmup_profile_s == pytest.approx(23.4)
    assert diag_unknown.time_to_ready_s == pytest.approx(90.0)
    assert diag_unknown.time_to_first_useful_answer_s == pytest.approx(91.4)
    assert any("warm directory" in n.lower() or "populated" in n.lower() for n in diag_unknown.notes)

    # 2. Engine-confirmed AOT cache hit + portable path privacy.
    hit_log = (
        "(EngineCore pid=42) Model loading took 12.50 GiB memory and 8.10 seconds\n"
        "(EngineCore pid=42) Directly load AOT compilation from path /home/alice/private_cache/vllm/aot_123\n"
        "(EngineCore pid=42) torch.compile took 0.54 s in total\n"
    )
    diag_hit = parse_startup_diagnostics("vllm", hit_log, cache_roots=caches, startup_s=40.0, first_answer_s=41.2)
    assert diag_hit.aot_compile == "hit"
    assert "aot_compile" in diag_hit.confirmed_hits
    assert "aot_compile" not in diag_hit.confirmed_misses
    portable = diag_hit.to_portable_dict()
    assert "/home/alice" not in str(portable)
    assert "warm-triton-dir" not in str(portable)

    # 3. Engine-confirmed cold compile miss.
    miss_log = (
        "(EngineCore pid=42) Compiling a graph for compile range (1, 2048) takes 18.50 s\n"
        "(EngineCore pid=42) torch.compile took 41.20 s in total\n"
    )
    diag_miss = parse_startup_diagnostics("vllm", miss_log, cache_roots=caches)
    assert diag_miss.aot_compile == "miss"
    assert "aot_compile" in diag_miss.confirmed_misses
    assert diag_miss.compile_s == pytest.approx(41.2)


def test_log_diagnostics_keep_io_backend_unknown_for_loader_name_alone():
    """Part J0: a loader name (e.g. InstantTensor) never proves direct vs buffered I/O without log evidence."""
    from rigtune.backends.startup_diag import parse_startup_diagnostics

    it_log = (
        "Loading safetensors using InstantTensor loader: 100%|##########|\n"
        "Model loading took 16.00 GiB memory and 4.20 seconds\n"
    )
    diag = parse_startup_diagnostics("vllm", it_log)
    assert diag.weight_loader == "instanttensor"
    assert diag.io_backend == "unknown"
    assert "io_backend" in diag.unknowns
    assert diag.weights_s == pytest.approx(4.2)

    # Explicit direct I/O evidence in log is recorded; buffered I/O likewise.
    direct_log = it_log + "InstantTensor backend selected: DirectIO (O_DIRECT)\n"
    assert parse_startup_diagnostics("vllm", direct_log).io_backend == "direct"
    buffered_log = it_log + "InstantTensor falling back to buffered IO\n"
    assert parse_startup_diagnostics("vllm", buffered_log).io_backend == "buffered"



def test_log_diagnostics_never_marks_vllm_flashinfer_cache_banner_as_hit():
    """Finding 3: vLLM 0.33 logs 'Using FlashInfer autotune cache file/managed' on every start, hit or miss."""
    from rigtune.backends.startup_diag import parse_startup_diagnostics

    for banner in (
        "Using FlashInfer autotune cache file: /tmp/cache/autotune_configs.json. Pass --disable-flashinfer-autotune to skip autotuning.\n",
        "Using FlashInfer managed autotune cache (root=flashinfer default). Pass --disable-flashinfer-autotune to skip autotuning.\n",
    ):
        diag = parse_startup_diagnostics("vllm", banner)
        assert diag.flashinfer_autotune == "unknown"
        assert "flashinfer_autotune" not in diag.confirmed_hits
        assert "flashinfer_autotune" in diag.unknowns



def test_instanttensor_install_error_is_not_labelled_as_instanttensor_loader():
    """Nit 8: 'Please install instanttensor...' ImportError must leave weight_loader='unknown'."""
    from rigtune.backends.startup_diag import parse_startup_diagnostics

    err_log = (
        "ImportError: Please install instanttensor via `pip install vllm[instanttensor]`\n"
    )
    diag = parse_startup_diagnostics("vllm", err_log)
    assert diag.weight_loader == "unknown"


def test_flashinfer_autotune_v1_inherits_managed_vllm_cache_root(prepared_vllm, monkeypatch):
    """Nit 9: legacy v1 FlashInfer autotune sits under rigtune-managed VLLM_CACHE_ROOT; v2 managed store stays external."""
    from rigtune.backends.startup_diag import inspect_cache_roots

    for var in ("VLLM_CACHE_ROOT", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    spec = get_backend("vllm").launch_spec(CFG, prepared_vllm, 1)
    report = inspect_cache_roots("vllm", env={}, launch_runtime_env=spec.runtime_env)
    by_name = {r.name: r for r in report.roots}
    assert by_name["flashinfer_autotune"].scope == "rigtune_managed"
    assert "flashinfer_autotune" not in report.uncaptured_external_roots
    assert by_name["flashinfer_autotune_v2"].scope == "external_uncaptured"
    assert "flashinfer_autotune_v2" in report.uncaptured_external_roots



@pytest.mark.parametrize(
    "loader_name,flag_val",
    [
        ("fastsafetensors", "fastsafetensors"),
        ("modelexpress", "modelexpress"),
        ("runai_streamer", "runai_streamer"),
        ("instanttensor", "instanttensor"),
        ("ipc_cache", "ipc_cache"),
        ("safetensors", "safetensors"),
    ],
)
def test_log_diagnostics_recognises_vllm_load_format_lines_without_progress_bar(loader_name, flag_val):
    """Re-check #1: vLLM 0.33 names non-default loaders via engine init and non-default args lines."""
    from rigtune.backends.startup_diag import parse_startup_diagnostics

    init_line = f"Initializing a V1 LLM engine (v0.33.0) with config: model='Qwen/Qwen3-8B', load_format={flag_val}, dtype=torch.bfloat16\n"
    args_line = f"non-default args: {{'model_tag': 'Qwen/Qwen3-8B', 'load_format': '{flag_val}'}}\n"

    assert parse_startup_diagnostics("vllm", init_line).weight_loader == loader_name
    assert parse_startup_diagnostics("vllm", args_line).weight_loader == loader_name
