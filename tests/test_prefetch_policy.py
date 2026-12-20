"""Network storage and twice the actual checkpoint footprint, including online quantization."""

from types import SimpleNamespace

import pytest

from rigtune.backends.base import LaunchSpec
from rigtune.models import Config


@pytest.mark.parametrize("name,fs,ram,expected", [
    ("vllm", "nfs4", 200, []),  # already automatic
    ("vllm", "lustre", 200, []),
    ("vllm", "cifs", 200, ["--safetensors-load-strategy", "prefetch"]),
    ("vllm", "ceph", 199, []),
    ("vllm", "ext4", 3000, []),
    ("vllm", "", 200, []),
    ("sglang", "nfs", 200, ["--weight-loader-prefetch-checkpoints"]),
    ("sglang", "nfs", 199, []),
    ("sglang", "9p", 200, []),
])
def test_only_network_checkpoints_with_headroom(monkeypatch, tmp_path, prepared_vllm, name, fs, ram, expected):
    from rigtune.backends import prefetch

    model = prepared_vllm
    model.hf_path = str(tmp_path)
    model.backend = name
    model.weights_bytes = {"fp8": 45}
    (tmp_path / "first.safetensors").write_bytes(b"a" * 51)
    (tmp_path / "second.safetensors").write_bytes(b"b" * 49)
    mounts = [SimpleNamespace(mountpoint=str(tmp_path), fstype=fs),
              SimpleNamespace(mountpoint=str(tmp_path.parent), fstype="nfs4")]
    monkeypatch.setattr(prefetch.psutil, "disk_partitions", lambda all: mounts)
    monkeypatch.setattr(prefetch, "probe_cpu", lambda: SimpleNamespace(ram_free_bytes=ram))
    cfg = Config(backend=name, quant="fp8")
    spec = LaunchSpec(["engine", str(tmp_path)])
    prefetch.apply_prefetch(spec, cfg, model)
    assert spec.args[2:] == expected
    for key, value in [("spec_decode", "mtp:1"), ("kv_tier", "host:2"),
                       ("extra", {"--load-format": "dummy"}), ("tp", 2)]:
        base = LaunchSpec(["engine"])
        prefetch.apply_prefetch(base, cfg.model_copy(update={key: value}), model)
        assert base.args == ["engine"]
    mounts.clear()
    base = LaunchSpec(["engine"])
    prefetch.apply_prefetch(base, cfg, model)
    assert base.args == ["engine"]


def test_one_non_network_shard_disqualifies_the_set(tmp_path, prepared_vllm, monkeypatch):
    from rigtune.backends import prefetch

    prepared_vllm.hf_path = str(tmp_path)
    prepared_vllm.weights_bytes = {"bf16": 2}
    files = [tmp_path / (str(i) + ".safetensors") for i in range(2)]
    for f in files:
        f.write_bytes(b"x")
    mounts = [SimpleNamespace(mountpoint=str(tmp_path), fstype="cifs"),
              SimpleNamespace(mountpoint=str(files[1]), fstype="xfs")]
    monkeypatch.setattr(prefetch.psutil, "disk_partitions", lambda all: mounts)
    monkeypatch.setattr(prefetch, "probe_cpu", lambda: SimpleNamespace(ram_free_bytes=100))
    base = LaunchSpec(["engine"])
    prefetch.apply_prefetch(base, Config(backend="vllm", quant="bf16"), prepared_vllm)
    assert base.args == ["engine"]
