from __future__ import annotations

import os
from typing import Dict

import pytest

# GitHub Actions sets GITHUB_ACTIONS, and Typer then forces colour into every error box it draws: the escape codes
# split "--history" into "-" and "-history", so tests that look for a flag in the output passed on every machine
# but CI. Typer reads its switch once, when imported, so it is set before anything imports Typer, and the setting
# it derived is overridden in case something did.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"
import typer.rich_utils  # noqa: E402

typer.rich_utils.FORCE_TERMINAL = False

from rigtune.models import (  # noqa: E402
    ArchInfo,
    BackendAvailability,
    CPUInfo,
    GiB,
    GPUInfo,
    HardwareDescriptor,
    ModelSpec,
    PreparedModel,
)

# Llama-3.2-3B-Instruct config.json (the numbers that matter for planning).
LLAMA_3B_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 3072,
    "intermediate_size": 8192,
    "num_hidden_layers": 28,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
}


def _backends(**avail: bool) -> Dict[str, BackendAvailability]:
    names = ("vllm", "sglang", "llamacpp-cuda", "llamacpp-cpu", "vllm-cpu")
    out = {}
    for n in names:
        a = avail.get(n.replace("-", "_"), False)
        out[n] = BackendAvailability(name=n, available=a, version=("1.0" if a else None))
    return out


def make_hw(kind: str) -> HardwareDescriptor:
    cpu = CPUInfo(
        model_name="Test CPU", physical_cores=8, logical_cores=16, avx2=True, avx512=(kind == "cpu-avx512"),
        ram_total_bytes=64 * GiB, ram_free_bytes=48 * GiB, arch="x86_64",
    )
    if kind == "a100":
        gpus = [GPUInfo(vendor="nvidia", name="NVIDIA A100-SXM4-80GB", compute_capability=(8, 0),
                        vram_total_bytes=80 * GiB, vram_free_bytes=79 * GiB)]
        backends = _backends(vllm=True, sglang=True, llamacpp_cuda=True, llamacpp_cpu=True)
    elif kind == "rtx4090":
        gpus = [GPUInfo(vendor="nvidia", name="NVIDIA GeForce RTX 4090", compute_capability=(8, 9),
                        vram_total_bytes=24 * GiB, vram_free_bytes=23 * GiB)]
        backends = _backends(vllm=True, sglang=True, llamacpp_cuda=True, llamacpp_cpu=True)
    elif kind == "gtx1080":
        gpus = [GPUInfo(vendor="nvidia", name="NVIDIA GeForce GTX 1080", compute_capability=(6, 1),
                        vram_total_bytes=8 * GiB, vram_free_bytes=7 * GiB)]
        backends = _backends(vllm=True, llamacpp_cuda=True, llamacpp_cpu=True)  # vllm installed but unusable
    elif kind in ("cpu", "cpu-avx512"):
        gpus = []
        backends = _backends(llamacpp_cpu=True, vllm_cpu=(kind == "cpu-avx512"))
    else:
        raise ValueError(kind)
    return HardwareDescriptor(os="Linux test", python="3.12", gpus=gpus, cpu=cpu, backends=backends)


@pytest.fixture
def hw_a100():
    return make_hw("a100")


@pytest.fixture
def hw_rtx4090():
    return make_hw("rtx4090")


@pytest.fixture
def hw_gtx1080():
    return make_hw("gtx1080")


@pytest.fixture
def hw_cpu():
    return make_hw("cpu")


@pytest.fixture
def hw_cpu_avx512():
    return make_hw("cpu-avx512")


@pytest.fixture
def llama3b_arch() -> ArchInfo:
    from rigtune.hfconfig import arch_from_config

    return arch_from_config(LLAMA_3B_CONFIG)


@pytest.fixture
def spec() -> ModelSpec:
    return ModelSpec(hf_id="meta-llama/Llama-3.2-3B-Instruct")


@pytest.fixture
def prepared_vllm(spec, llama3b_arch) -> PreparedModel:
    p = llama3b_arch.num_params
    return PreparedModel(spec=spec, backend="vllm", arch=llama3b_arch, hf_path=spec.hf_id,
                         weights_bytes={"bf16": p * 2, "fp8": p})


@pytest.fixture
def prepared_llamacpp(spec, llama3b_arch) -> PreparedModel:
    from rigtune.gguf import GGUF_QUANTS, estimate_gguf_bytes

    p = llama3b_arch.num_params
    return PreparedModel(
        spec=spec, backend="llamacpp-cuda", arch=llama3b_arch,
        gguf_paths={q: f"/models/llama-{q}.gguf" for q in GGUF_QUANTS},
        weights_bytes={q: estimate_gguf_bytes(p, q) for q in GGUF_QUANTS},
    )


@pytest.fixture
def no_network(monkeypatch, llama3b_arch):
    """Backends read HF configs via load_arch; pin it so tests never touch the hub."""
    import rigtune.backends.llamacpp as lc
    import rigtune.backends.sglang as sg
    import rigtune.backends.vllm as vl
    import rigtune.backends.vllm_cpu as vc

    for mod in (lc, sg, vl, vc):
        monkeypatch.setattr(mod, "load_arch", lambda spec, token=None: llama3b_arch)
    monkeypatch.setattr(vl, "vllm_registry_archs", lambda: None)
    monkeypatch.setattr(sg, "sglang_registry_archs", lambda: None)
    monkeypatch.setattr(lc, "search_hub_gguf", lambda spec, quants, **kw: {})
    monkeypatch.setattr(lc, "llama_server_binary", lambda: "/usr/local/bin/llama-server")
    import rigtune.quantized as qz

    monkeypatch.setattr(qz, "find_prequantized_repos", lambda spec, **kw: {})
    import rigtune.speculative as sp

    monkeypatch.setattr(sp, "find_eagle3_head", lambda spec, arch, **kw: None)  # second models (--speculative all)
    monkeypatch.setattr(sp, "repo_bytes", lambda repo, token=None: None)
    import rigtune.introspect as ins

    monkeypatch.setattr(ins, "inspect_model", lambda spec, **kw: ins.ModelFacts())  # a checkpoint's own MTP head
    yield


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGTUNE_HOME", str(tmp_path / "home"))
    yield tmp_path / "home"


@pytest.fixture(autouse=True)
def _isolated_pair_records(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGTUNE_PAIRS", str(tmp_path / "pairs"))


@pytest.fixture(autouse=True)
def _isolated_head_searches(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGTUNE_HEADS", str(tmp_path / "heads"))


@pytest.fixture(autouse=True)
def _no_head_search(request, monkeypatch):
    """Under --speculative all every model is searched for drafters on the Hub (rigtune.headsearch), which tests never
    reach: every test sees a search that found nothing, as a model rigtune lists no head for saw before the search
    existed. Tests of the search itself are marked real_head_search and pass a fake Hub."""
    if request.node.get_closest_marker("real_head_search"):
        return
    import rigtune.headsearch as hs

    monkeypatch.setattr(hs, "kept_or_search", lambda target_id, revision, seeds=(), **kw: (
        hs.Search(target=target_id, revision=revision, day="test"), []))


def pytest_configure(config):
    config.addinivalue_line("markers", "real_host: read the host's own pressure counters "
                                       "(rigtune.calibrate.doctor.read_host), not the quiet host every other test sees")


@pytest.fixture(autouse=True)
def _quiet_host(request, monkeypatch):
    """Every measured level reads the host's pressure counters (calibrate/doctor.py), which on a busy CI machine would
    put a test's level in doubt: every test sees a host that read nothing. Tests of the reader are marked real_host."""
    if request.node.get_closest_marker("real_host"):
        return
    from rigtune.calibrate import doctor

    monkeypatch.setattr(doctor, "read_host", lambda *a, **k: doctor.HostCounters(t=0.0))
    monkeypatch.setattr(doctor, "per_gpu_used_mb", lambda gpu_ids: None)  # a launch never waits on a real GPU


@pytest.fixture(autouse=True)
def _fresh_memory_floor(monkeypatch):
    """The process's one memory floor (doctor.shared_floor), fresh for every test: no test inherits another's."""
    from rigtune.calibrate import doctor

    monkeypatch.setattr(doctor, "_SHARED_FLOOR", doctor.MemoryFloor())


@pytest.fixture(autouse=True)
def _isolated_kernel_cache(tmp_path, monkeypatch):
    """A vLLM launch sets TRITON_CACHE_DIR under rigtune's kernel cache: never the developer's own, in a test."""
    monkeypatch.setenv("RIGTUNE_KERNEL_CACHE", str(tmp_path / "kernel-cache"))


@pytest.fixture(autouse=True)
def _no_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # whatever the shell says: a test never reaches the Hub


@pytest.fixture(autouse=True)
def _no_trial_ledger(monkeypatch):
    """The trial ledger is on by default for calibrations that launch engines, and some tests drive calibrate()
    through the real runner with only the engine faked: without this, every run of the suite appended their trials
    to the developer's own ~/.rigtune/ledger. A test of the ledger turns it back on itself (delenv), under a home
    of its own."""
    monkeypatch.setenv("RIGTUNE_LEDGER", "off")


@pytest.fixture
def ledger_on(monkeypatch, tmp_home):
    """The trial ledger as a calibration has it by default, under a temporary home: <tmp_home>/ledger."""
    monkeypatch.delenv("RIGTUNE_LEDGER", raising=False)
    monkeypatch.delenv("POLYSERVE_LEDGER", raising=False)
    yield tmp_home / "ledger"


def _real_ledger() -> Dict[str, int]:
    """Every file under the ledger of the home this suite was started in, with its size."""
    from rigtune import ledger, paths

    roots = {paths.home() / "ledger"}
    if ledger.root() is not None:
        roots.add(ledger.root())
    return {str(p): p.stat().st_size for r in roots if r.is_dir() for p in r.rglob("*") if p.is_file()}


def pytest_sessionstart(session):
    if not hasattr(session.config, "workerinput"):  # the controller, or a run without xdist
        session.config._real_ledger = _real_ledger()


def pytest_sessionfinish(session, exitstatus):
    """Fail the run if any test wrote to the real home's trial ledger."""
    before = getattr(session.config, "_real_ledger", None)
    if before is None:
        return
    after = _real_ledger()
    if after != before:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        tr = session.config.pluginmanager.get_plugin("terminalreporter")
        msg = f"FAILED: a test wrote to the real trial ledger ({len(changed)} files): {changed[:3]}"
        tr.write_line(msg, red=True) if tr is not None else print(msg)
        session.exitstatus = 1


@pytest.fixture(autouse=True)
def _no_engine_probe(monkeypatch):
    """Never ask an installed engine what it offers (rigtune.backends.facts): tests see the engine through fakes. A
    test of the probe, or of what its answers change, turns it on itself."""
    monkeypatch.setenv("RIGTUNE_ENGINE_PROBE", "off")


@pytest.fixture(autouse=True)
def _no_model_revision(monkeypatch):
    """A profile's model commit comes from this machine's Hugging Face cache, or the Hub: neither in tests. A test of
    the revision check sets these itself; tests/test_cache_hardening.py tests the readers on a cache of its own."""
    monkeypatch.setattr("rigtune.pipeline.resolve_revision", lambda spec: None)
    monkeypatch.setattr("rigtune.cache.snapshot_revision", lambda spec: None)
