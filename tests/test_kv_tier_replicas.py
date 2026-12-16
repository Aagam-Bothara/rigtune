"""A host-RAM KV-cache tier for `--layout replicas`: one RAM cache per engine, with every budget check made for all
the engines of the machine together. Fakes only: no engine, no GPU."""

from __future__ import annotations

import pytest

import rigtune.backends.sglang as sg
import rigtune.backends.vllm as vl
import rigtune.memory as memmod
from rigtune import kvtier
from rigtune.backends import get_backend
from rigtune.memory import host_tier_budget
from rigtune.models import Config, GiB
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
