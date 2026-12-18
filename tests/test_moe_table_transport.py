"""A pick that stages an MoE table (kernels `moecfg`) travels only in a bundle, as a bounded, typed, data-only record:
a sibling card's shipped table by name and digest, rebuilt from the importing machine's own vLLM; a tuned table as
checked rows. The Hub's schema 1 refuses such a pick, and a profile whose table is not on this machine is refused."""

from __future__ import annotations

import io
import json
import tarfile

import pytest

from rigtune import bundle as bd
from rigtune import moe_tables as mt
from rigtune.cache import portable_problems
from tests.conftest import make_hw
from tests.test_cache_and_pipeline import _profile

SERVER = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"
WORKSTATION = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition,dtype=fp8_w8a8.json"
A100 = "E=128,N=704,device_name=NVIDIA_A100-SXM4-80GB,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
SHIPPED = {"1": ROW, "64": dict(ROW, BLOCK_SIZE_M=64), "triton_version": "3.4.0"}


@pytest.fixture
def vllm_configs(tmp_path, monkeypatch):
    configs = tmp_path / "vllm" / "fused_moe" / "configs"
    configs.mkdir(parents=True)
    (configs / WORKSTATION).write_text(json.dumps(SHIPPED))
    monkeypatch.setattr(mt, "shipped_dir", lambda: configs)
    return configs


def _with_table(profile, dig):
    return profile.model_copy(update={"config": profile.config.model_copy(update={"kernels": f"moecfg={dig}"})})


@pytest.fixture
def a100_profile(spec, prepared_vllm):
    return _profile(make_hw("a100"), spec, prepared_vllm)


def _move_home(monkeypatch, tmp_path, name):
    monkeypatch.setenv("RIGTUNE_HOME", str(tmp_path / name))


def _tampered(tmp_path, record):
    dig = record["set"]
    src = tmp_path / "b.tar"
    out = tmp_path / "t.tar"
    with tarfile.open(src) as tar, tarfile.open(out, "w") as new:
        for m in tar.getmembers():
            data = tar.extractfile(m).read()
            if m.name == bd.MOE_TABLES:
                data = json.dumps(record).encode()
                m.size = len(data)
            new.addfile(m, io.BytesIO(data))
    return out, dig


def test_a_profile_whose_table_is_not_here_is_refused_by_serve_profile(tmp_home, a100_profile):
    refuse, _ = portable_problems(_with_table(a100_profile, "0" * 16), make_hw("a100"))
    assert any("MoE kernel table" in r and "bundle" in r for r in refuse)
    dig = mt.save({A100: {"1": ROW}}, {})
    refuse, _ = portable_problems(_with_table(a100_profile, dig), make_hw("a100"))
    assert not any("MoE kernel table" in r for r in refuse)
