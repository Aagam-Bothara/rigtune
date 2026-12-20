"""`moecfg=<digest>`: a stored MoE table set as a kernel setting. vLLM 0.33 only; staged into a private
VLLM_TUNED_CONFIG_FOLDER at launch (runtime_env, never recorded); refused where it cannot be measured."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rigtune import kernels
from rigtune import moe_tables as mt
from rigtune.models import Config

SERVER = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
FACTS = SimpleNamespace(version="0.33.0", flags={"--compilation-config": {}}, kernel={
    "pass_fields": [], "attention_backends": [], "opt_levels": [], "cudagraph_modes": [], "compilation_modes": [],
    "compilation_fields": []})


def test_moecfg_is_a_digest_and_no_longer_reserved():
    assert "moecfg" not in kernels.RESERVED and "moe" in kernels.RESERVED
    assert kernels.canonical("moecfg=0123456789abcdef") == "moecfg=0123456789abcdef"
    for bad in ("moecfg=abc", "moecfg=0123456789ABCDEF", "moecfg=0123456789abcdeg", "moecfg=../../etc/passwd0"):
        with pytest.raises(ValueError):
            kernels.parse(bad)
    cfg = Config(backend="vllm", quant="bf16", kernels="moecfg=0123456789abcdef")
    assert cfg.key().endswith("/kern=moecfg=0123456789abcdef")


def test_it_renders_no_argument_and_is_never_the_default():
    settings = kernels.parse("moecfg=0123456789abcdef")
    assert kernels.vllm_args(settings) == ([], None)
    assert kernels.vllm_same_as_default(settings, "0.33.0") is None


def test_only_the_vllm_release_it_was_read_in():
    settings = kernels.parse("moecfg=0123456789abcdef")
    assert kernels.vllm_unconfirmed(settings, FACTS) is None
    old = SimpleNamespace(**{**FACTS.__dict__, "version": "0.29.0"})
    assert "0.33" in kernels.vllm_unconfirmed(settings, old)
    assert kernels.vllm_unconfirmed(settings, None) == kernels.NOT_ASKED
    assert "SGLang has no kernel setting moecfg" in kernels.sglang_unconfirmed(settings, SimpleNamespace(flags={}))


@pytest.fixture
def stored(tmp_home):
    return mt.save({SERVER: {"1": ROW}}, {SERVER: "tuned"})


def _vllm(monkeypatch):
    from rigtune.backends import vllm as v

    monkeypatch.setattr(v, "_engine_facts", lambda: FACTS)
    return v


def test_refused_when_the_set_is_not_on_this_machine(monkeypatch, tmp_home, prepared_vllm):
    v = _vllm(monkeypatch)
    cfg = Config(backend="vllm", quant="bf16", kernels="moecfg=0123456789abcdef")
    assert "not stored on this machine" in v.VllmBackend().config_refusal(cfg, prepared_vllm)


def test_refused_when_the_user_points_vllm_at_their_own_folder(monkeypatch, stored, prepared_vllm):
    v = _vllm(monkeypatch)
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", "/opt/my-tables")
    cfg = Config(backend="vllm", quant="bf16", kernels=f"moecfg={stored}")
    assert "VLLM_TUNED_CONFIG_FOLDER" in v.VllmBackend().config_refusal(cfg, prepared_vllm)


def test_launch_stages_the_set_and_records_nothing_local(monkeypatch, stored, prepared_vllm):
    v = _vllm(monkeypatch)
    monkeypatch.delenv("VLLM_TUNED_CONFIG_FOLDER", raising=False)
    cfg = Config(backend="vllm", quant="bf16", kernels=f"moecfg={stored}")
    assert v.VllmBackend().config_refusal(cfg, prepared_vllm) is None
    spec = v.VllmBackend().launch_spec(cfg, prepared_vllm, 8000)
    folder = spec.runtime_env[mt.ENV]
    assert folder == str(mt.store_dir() / "staged" / stored)
    assert mt.ENV not in spec.env and not any(stored in a for a in spec.args)


def test_a_launch_without_it_is_unchanged(monkeypatch, prepared_vllm):
    v = _vllm(monkeypatch)
    spec = v.VllmBackend().launch_spec(Config(backend="vllm", quant="bf16"), prepared_vllm, 8000)
    assert mt.ENV not in spec.runtime_env and mt.ENV not in spec.env


class _Spawned(Exception):
    pass


@pytest.fixture
def spawn_sees(monkeypatch):
    """subprocess.Popen as Process.start calls it, recording whether the staged folder held its table then."""
    from rigtune.backends import base

    seen = []

    def popen(args, **kw):
        seen.append(sorted(p.name for p in seen_folder[0].iterdir()) if seen_folder[0].exists() else None)
        raise _Spawned()
    seen_folder = [None]
    monkeypatch.setattr(base.subprocess, "Popen", popen)
    return seen, seen_folder


def _staged_cfg(monkeypatch, stored, spawn_sees):
    import shutil

    _vllm(monkeypatch)
    monkeypatch.delenv("VLLM_TUNED_CONFIG_FOLDER", raising=False)
    folder = mt.store_dir() / "staged" / stored
    shutil.rmtree(folder, ignore_errors=True)
    spawn_sees[1][0] = folder
    return Config(backend="vllm", quant="bf16", kernels=f"moecfg={stored}"), folder


def test_rendering_a_launch_writes_nothing(monkeypatch, stored, prepared_vllm, spawn_sees):
    v = _vllm(monkeypatch)
    cfg, folder = _staged_cfg(monkeypatch, stored, spawn_sees)
    for spec in (v.VllmBackend().launch_spec(cfg, prepared_vllm, 8000),
                 v.VllmBackend().replica_launch_spec(cfg, prepared_vllm, 8000, 0),
                 v.VllmBackend().disagg_launch_spec(cfg, prepared_vllm, 8000, "prefill", {}, 0, 9000)):
        assert spec.runtime_env[mt.ENV] == str(folder) and spec.prestart
    assert not folder.exists()  # a command shown is not a launch


def test_a_single_engine_launch_stages_before_spawning(monkeypatch, stored, prepared_vllm, spawn_sees):
    v = _vllm(monkeypatch)
    cfg, _ = _staged_cfg(monkeypatch, stored, spawn_sees)
    with pytest.raises(_Spawned):
        v.VllmBackend().launch(cfg, prepared_vllm, 8000)
    assert spawn_sees[0] == [[SERVER]]


def test_replicas_stage_before_spawning(monkeypatch, stored, prepared_vllm, spawn_sees):
    from rigtune import layout

    v = _vllm(monkeypatch)
    cfg, _ = _staged_cfg(monkeypatch, stored, spawn_sees)
    with pytest.raises(_Spawned):
        layout.launch_replicas(v.VllmBackend(), cfg, prepared_vllm, [0, 1])
    assert spawn_sees[0] and spawn_sees[0][0] == [SERVER]


def test_a_served_replica_stages_before_spawning(monkeypatch, stored, prepared_vllm, spawn_sees):
    from rigtune.serve.supervisor import Supervisor

    v = _vllm(monkeypatch)
    cfg, _ = _staged_cfg(monkeypatch, stored, spawn_sees)
    sup = Supervisor(v.VllmBackend(), cfg, prepared_vllm, port=8000, gpu_index=1)
    try:
        sup._launch()
    except _Spawned:
        pass
    assert spawn_sees[0] == [[SERVER]]


def test_split_prefill_and_decode_stage_before_spawning(monkeypatch, stored, prepared_vllm, spawn_sees):
    from rigtune import disagg
    from rigtune.models import DisaggSpec

    v = _vllm(monkeypatch)
    cfg, _ = _staged_cfg(monkeypatch, stored, spawn_sees)
    spec = DisaggSpec(prefill=cfg, decode=cfg, prefill_pool=[0], decode_pool=[1], kv_transfer_config={})
    with pytest.raises(_Spawned):
        disagg.launch_pair(v.VllmBackend(), spec, prepared_vllm)
    assert spawn_sees[0] and spawn_sees[0][0] == [SERVER]


def test_the_shown_environment_names_the_tables_folder(monkeypatch, stored, prepared_vllm):
    from rigtune import moe_tables

    line = moe_tables.shown_env(f"moecfg={stored}")
    assert line is not None and line[0] == mt.ENV and line[1].endswith(stored)
    assert "rigtune serve" in moe_tables.shown_note(f"moecfg={stored}")
    assert moe_tables.shown_env("cg=FULL") is None and moe_tables.shown_env(None) is None


def test_a_shown_pick_names_its_tables_folder(monkeypatch, stored, spec, prepared_vllm):
    from rich.console import Console

    from rigtune import cli
    from tests.conftest import make_hw
    from tests.test_cache_and_pipeline import _profile

    p = _profile(make_hw("a100"), spec, prepared_vllm)
    p = p.model_copy(update={"config": p.config.model_copy(update={"kernels": f"moecfg={stored}"})})
    out = Console(record=True, width=400)
    monkeypatch.setattr(cli, "console", out)
    cli._print_profile(p)
    text = out.export_text()
    assert f"{mt.ENV}={mt.store_dir() / 'staged' / stored}" in text and "rigtune serve" in text
    plain = _profile(make_hw("a100"), spec, prepared_vllm)
    out = Console(record=True, width=400)
    monkeypatch.setattr(cli, "console", out)
    cli._print_profile(plain)
    assert mt.ENV not in out.export_text()


def test_compare_records_the_tables_folder_it_launched_with(monkeypatch, stored, prepared_vllm):
    import importlib

    bc = importlib.import_module("rigtune.bench.compare")  # the package binds the function to this name

    env = bc.launch_env_shown(Config(backend="vllm", quant="bf16", kernels=f"moecfg={stored}"), {"A": "1"})
    assert env == {"A": "1", mt.ENV: str(mt.store_dir() / "staged" / stored)}
    assert bc.launch_env_shown(Config(backend="vllm", quant="bf16"), {"A": "1"}) == {"A": "1"}


def test_a_failed_staging_step_is_a_launch_prep_error_and_spawns_nothing(monkeypatch, spawn_sees):
    from rigtune.backends.base import LaunchPrepError, LaunchSpec, Process

    def boom():
        raise PermissionError("C:/private/path is read-only")
    spec = LaunchSpec(args=["vllm"], prestart=[boom])
    with pytest.raises(LaunchPrepError) as exc:
        Process(spec, 8000, "http://127.0.0.1:8000/health").start()
    assert isinstance(exc.value, OSError) and "PermissionError" in str(exc.value)
    assert spawn_sees[0] == []
