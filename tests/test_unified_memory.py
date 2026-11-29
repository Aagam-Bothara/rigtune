"""A GPU with no memory of its own (GB10 / DGX Spark, Jetson): the driver does not report device memory, so rigtune
reads the system's, as vLLM does, and says so."""

import subprocess
import sys
import types

import pytest

from rigtune import hardware

GiB = 1 << 30


class NotSupported(Exception):
    pass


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
