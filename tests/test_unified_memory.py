"""A GPU with no memory of its own (GB10 / DGX Spark, Jetson): the driver does not report device memory, so rigtune
reads the system's, as vLLM does, and says so."""

import subprocess
import sys
import types

import pytest

from rigtune import hardware

GiB = 1 << 30


class NVMLError(Exception):
    def __init__(self, value):
        super().__init__(value)
        self.value = value


class NotSupported(NVMLError):
    def __init__(self, msg=""):
        super().__init__(3)  # NVML_ERROR_NOT_SUPPORTED


def _fake_nvml(memory_supported: bool):
    nv = types.ModuleType("pynvml")
    nv.nvmlInit = nv.nvmlShutdown = lambda: None
    nv.nvmlSystemGetDriverVersion = lambda: "580.95"
    nv.nvmlSystemGetCudaDriverVersion_v2 = lambda: 13000
    nv.nvmlDeviceGetCount = lambda: 1
    nv.nvmlDeviceGetHandleByIndex = lambda i: i
    nv.nvmlDeviceGetName = lambda h: "NVIDIA GB10" if not memory_supported else "NVIDIA H100 80GB HBM3"
    nv.nvmlDeviceGetCudaComputeCapability = lambda h: (12, 1) if not memory_supported else (9, 0)
    nv.nvmlDeviceGetUUID = lambda h: "GPU-1234"

    def mem(h):
        if not memory_supported:
            raise NotSupported("Not Supported")
        return types.SimpleNamespace(total=80 * GiB, free=79 * GiB)

    nv.nvmlDeviceGetMemoryInfo = mem
    return nv


@pytest.fixture
def system_memory(monkeypatch):
    monkeypatch.setattr(hardware.psutil, "virtual_memory",
                        lambda: types.SimpleNamespace(total=119 * GiB, available=100 * GiB))


def test_a_gb10_is_probed_with_the_system_s_memory(monkeypatch, system_memory):
    monkeypatch.setitem(sys.modules, "pynvml", _fake_nvml(memory_supported=False))
    [g] = hardware._probe_gpus_pynvml()
    assert (g.name, g.compute_capability) == ("NVIDIA GB10", (12, 1))
    assert (g.vram_total_bytes, g.vram_free_bytes, g.unified_memory) == (119 * GiB, 100 * GiB, True)


def test_a_card_with_its_own_memory_is_read_as_before(monkeypatch, system_memory):
    monkeypatch.setitem(sys.modules, "pynvml", _fake_nvml(memory_supported=True))
    [g] = hardware._probe_gpus_pynvml()
    assert (g.vram_total_bytes, g.vram_free_bytes, g.unified_memory) == (80 * GiB, 79 * GiB, False)


def test_nvidia_smi_s_not_available_memory_reads_as_unified(monkeypatch, system_memory):
    out = "0, NVIDIA GB10, [N/A], [N/A], 580.95, 12.1\n1, NVIDIA L4, 23034, 22000, 580.95, 8.9\n"
    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hardware.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out, stderr=""))
    gb10, l4 = hardware._probe_gpus_nvidia_smi()
    assert (gb10.vram_total_bytes, gb10.vram_free_bytes, gb10.unified_memory) == (119 * GiB, 100 * GiB, True)
    assert (l4.vram_total_bytes, l4.unified_memory) == (23034 * 1024 * 1024, False)


def test_the_probe_says_the_memory_is_shared(monkeypatch, system_memory):
    from typer.testing import CliRunner

    from rigtune.cli import app
    from rigtune.models import GPUInfo
    from tests.conftest import make_hw

    hw = make_hw("a100")
    hw.gpus = [GPUInfo(vendor="nvidia", name="NVIDIA GB10", compute_capability=(12, 1), vram_total_bytes=119 * GiB,
                       vram_free_bytes=100 * GiB, unified_memory=True)]
    monkeypatch.setattr("rigtune.hardware.probe", lambda *a, **k: hw)
    result = CliRunner().invoke(app, ["probe"])
    assert "unified memory" in result.output, result.output


def test_no_cpu_kv_tier_on_a_gpu_that_shares_the_system_s_memory():
    # The engine's KV cache is in system memory already: a host tier sized from free RAM would count it twice
    # (review, 28 Nov: a 119 GiB GB10 at memory 0.90 still admitted an ~85 GiB tier with ~5 GiB left).
    from rigtune.backends.base import BaseBackend
    from rigtune.models import Config, GPUInfo
    from rigtune.pipeline import tier_refusal
    from tests.conftest import make_hw

    class Engine(BaseBackend):  # an engine that would take the tier: only rigtune's own refusal is left
        name = "vllm"

        def tier_refusal(self, c, pm):
            return None

        def tier_host_need(self, c, pm, host_bytes):
            return host_bytes

    hw = make_hw("a100").model_copy(update={"cpu": make_hw("a100").cpu.model_copy(update={"ram_free_bytes": 200 * GiB})})
    cfg = Config(backend="vllm", quant="bf16", batch=64, gpu_memory_utilization=0.9, kv_tier="host:40")
    be = Engine.__new__(Engine)
    assert tier_refusal(hw, be, None, cfg) is None  # a card of its own: the tier fits in host RAM
    gb10 = hw.model_copy(update={"gpus": [GPUInfo(vendor="nvidia", name="NVIDIA GB10", compute_capability=(12, 1),
                                                  vram_total_bytes=119 * GiB, vram_free_bytes=112 * GiB,
                                                  unified_memory=True)]})
    assert "shares the system's" in tier_refusal(gb10, be, None, cfg)


@pytest.mark.parametrize("fraction, fits", [(0.95, False), (0.90, True), (0.80, True)])
def test_a_memory_fraction_that_reserves_more_than_is_free_is_not_planned(prepared_vllm, fraction, fits):
    # The engine reserves fraction x total at start-up and refuses to start with less free. On a GB10 total is the
    # system's memory and free its available memory, always less: 0.95 of 119 GiB is 113 GiB, with 108 free.
    from rigtune.backends.vllm import VllmBackend
    from rigtune.memory import estimate
    from rigtune.models import Config, GPUInfo
    from tests.conftest import make_hw

    hw = make_hw("a100")
    hw.gpus = [GPUInfo(vendor="nvidia", name="NVIDIA GB10", compute_capability=(12, 1), vram_total_bytes=119 * GiB,
                       vram_free_bytes=108 * GiB, unified_memory=True)]
    cfg = Config(backend="vllm", quant="bf16", ctx=4096, batch=16, gpu_memory_utilization=fraction)
    assert estimate(hw, prepared_vllm, cfg, VllmBackend().memory_model(hw)).feasible is fits
    # A card of its own, almost all free, plans every fraction as before.
    a100 = make_hw("a100")
    assert estimate(a100, prepared_vllm, cfg, VllmBackend().memory_model(a100)).feasible


def test_a_failing_card_is_not_taken_for_one_with_no_memory_of_its_own(monkeypatch, system_memory):
    nv = _fake_nvml(memory_supported=True)

    def lost(h):
        raise NVMLError(15)  # NVML_ERROR_GPU_IS_LOST

    nv.nvmlDeviceGetMemoryInfo = lost
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    with pytest.raises(NVMLError):
        hardware._probe_gpus_pynvml()
