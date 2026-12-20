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


def test_a_tuned_table_travels_as_checked_rows(tmp_home, tmp_path, monkeypatch, a100_profile, vllm_configs):
    dig = mt.save({A100: {"1": ROW}}, {A100: "tuned"})
    profile = _with_table(a100_profile, dig)
    bd.export(profile, tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    with tarfile.open(tmp_path / "b.tar") as tar:
        record = json.loads(tar.extractfile(bd.MOE_TABLES).read())
    assert record == {"format": 1, "set": dig, "files": {A100: {"tuned": {"1": ROW}}}}
    _move_home(monkeypatch, tmp_path, "other")
    assert mt.load(dig) is None
    res = bd.import_(tmp_path / "b.tar", make_hw("a100"), cache_dir=tmp_path / "dst")
    assert res.refusals == [] and mt.load(dig)["files"] == {A100: {"1": ROW}}


def test_a_shipped_table_travels_by_name_and_digest_and_is_rebuilt_here(tmp_home, tmp_path, monkeypatch,
                                                                       a100_profile, vllm_configs):
    shipped = mt.validate_table(SHIPPED)
    rename = {"E=128,N=704,device_name=NVIDIA_A100-SXM4-80GB,dtype=fp8_w8a8.json": WORKSTATION}
    monkeypatch.setattr(mt, "SIBLINGS", {"NVIDIA_A100-SXM4-80GB": "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition"})
    dig = mt.save({A100: shipped}, {A100: f"shipped:{rename[A100]}"})
    bd.export(_with_table(a100_profile, dig), tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    with tarfile.open(tmp_path / "b.tar") as tar:
        record = json.loads(tar.extractfile(bd.MOE_TABLES).read())
    assert record["files"][A100] == {"shipped": WORKSTATION, "sha256": mt.table_sha256(shipped)}
    _move_home(monkeypatch, tmp_path, "other")
    res = bd.import_(tmp_path / "b.tar", make_hw("a100"), cache_dir=tmp_path / "dst")
    assert res.refusals == [] and mt.load(dig)["files"] == {A100: shipped}
    _move_home(monkeypatch, tmp_path, "third")
    (vllm_configs / WORKSTATION).write_text(json.dumps({"1": ROW}))  # this vLLM ships a different table
    res = bd.import_(tmp_path / "b.tar", make_hw("a100"), cache_dir=tmp_path / "dst2")
    assert res.refusals and "differs" in res.refusals[0] and mt.load(dig) is None


def test_a_profile_without_a_table_writes_the_same_bundle_as_before(tmp_path, a100_profile):
    bd.export(a100_profile, tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    with tarfile.open(tmp_path / "b.tar") as tar:
        assert set(tar.getnames()) == {bd.MANIFEST, bd.PROFILE}


def test_export_refuses_a_table_this_machine_does_not_have(tmp_home, tmp_path, a100_profile):
    with pytest.raises(bd.BundleError, match="not stored"):
        bd.export(_with_table(a100_profile, "0" * 16), tmp_path / "b.tar", cache_dir=tmp_path / "empty")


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


@pytest.mark.parametrize("change", [
    lambda r: r["files"][A100]["tuned"]["1"].update(num_warps=8),            # rows no longer match the set
    lambda r: r["files"][A100]["tuned"]["1"].update(evil=1),                 # an unknown setting
    lambda r: r.update(extra="x"),                                           # an unknown field
    lambda r: r.update(format=2),                                            # a newer format
    lambda r: r["files"].update({"../x.json": {"tuned": {"1": ROW}}}),       # not a table name
    lambda r: r["files"][A100].update(path="/etc/passwd"),                   # a path, never accepted
    lambda r: r["files"].update({f"E={i},N=1,device_name=NVIDIA_A100-SXM4-80GB.json": {"tuned": {"1": ROW}}
                                 for i in range(1, 40)}),                    # too many tables
])
def test_a_changed_record_is_refused_and_nothing_stored(tmp_home, tmp_path, monkeypatch, a100_profile, change):
    dig = mt.save({A100: {"1": ROW}}, {A100: "tuned"})
    bd.export(_with_table(a100_profile, dig), tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    with tarfile.open(tmp_path / "b.tar") as tar:
        record = json.loads(tar.extractfile(bd.MOE_TABLES).read())
    change(record)
    out, _ = _tampered(tmp_path, record)
    _move_home(monkeypatch, tmp_path, "other")
    try:  # a malformed record raises, a record that does not check out is refused; neither stores the set
        assert bd.import_(out, make_hw("a100"), cache_dir=tmp_path / "dst").refusals
    except bd.BundleError:
        pass
    assert mt.load(dig) is None and not (tmp_path / "dst").exists()


def test_a_table_for_another_card_is_refused(tmp_home, tmp_path, monkeypatch, a100_profile, vllm_configs):
    dig = mt.save({SERVER: {"1": ROW}}, {SERVER: "tuned"})
    bd.export(_with_table(a100_profile, dig), tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    _move_home(monkeypatch, tmp_path, "other")
    res = bd.import_(tmp_path / "b.tar", make_hw("a100"), cache_dir=tmp_path / "dst")
    assert res.refusals and "RTX_PRO_6000" in res.refusals[0] and mt.load(dig) is None


def test_a_profile_whose_table_is_not_here_is_refused_by_serve_profile(tmp_home, a100_profile):
    refuse, _ = portable_problems(_with_table(a100_profile, "0" * 16), make_hw("a100"))
    assert any("MoE kernel table" in r and "bundle" in r for r in refuse)
    dig = mt.save({A100: {"1": ROW}}, {})
    refuse, _ = portable_problems(_with_table(a100_profile, dig), make_hw("a100"))
    assert not any("MoE kernel table" in r for r in refuse)


def test_a_shipped_entry_may_name_only_the_listed_sibling(tmp_home, tmp_path, monkeypatch, a100_profile,
                                                          vllm_configs):
    shipped = mt.validate_table(SHIPPED)
    monkeypatch.setattr(mt, "SIBLINGS", {"NVIDIA_A100-SXM4-80GB": "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition"})
    dig = mt.save({A100: shipped}, {A100: f"shipped:{WORKSTATION}"})
    bd.export(_with_table(a100_profile, dig), tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    with tarfile.open(tmp_path / "b.tar") as tar:
        record = json.loads(tar.extractfile(bd.MOE_TABLES).read())
    other = "E=128,N=704,device_name=NVIDIA_H100,dtype=fp8_w8a8.json"
    (vllm_configs / other).write_text(json.dumps(SHIPPED))  # same rows, so the sha256 alone would pass
    record["files"][A100]["shipped"] = other
    out, _ = _tampered(tmp_path, record)
    _move_home(monkeypatch, tmp_path, "other")
    res = bd.import_(out, make_hw("a100"), cache_dir=tmp_path / "dst")
    assert res.refusals and "sibling" in res.refusals[0] and mt.load(dig) is None


@pytest.mark.parametrize("decoder", ["native", "recursion", "parsed"])
def test_a_record_nested_too_deep_is_refused_cleanly(tmp_home, tmp_path, monkeypatch, a100_profile, decoder):
    dig = mt.save({A100: {"1": ROW}}, {A100: "tuned"})
    bd.export(_with_table(a100_profile, dig), tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    deep = ("[" * 100_000 + "]" * 100_000).encode()
    out = tmp_path / "deep.tar"
    with tarfile.open(tmp_path / "b.tar") as tar, tarfile.open(out, "w") as new:
        for m in tar.getmembers():
            data = deep if m.name == bd.MOE_TABLES else tar.extractfile(m).read()
            m.size = len(data)
            new.addfile(m, io.BytesIO(data))
    _move_home(monkeypatch, tmp_path, "other")
    loads = json.loads
    if decoder != "native":
        def decode(data, *args, **kwargs):
            if data == deep:
                if decoder == "recursion":
                    raise RecursionError
                return []
            return loads(data, *args, **kwargs)

        monkeypatch.setattr(json, "loads", decode)
    message = {"native": "not JSON|does not match", "recursion": "not JSON", "parsed": "does not match"}[decoder]
    with pytest.raises(bd.BundleError, match=message):
        bd.import_(out, make_hw("a100"), cache_dir=tmp_path / "dst")
    assert mt.load(dig) is None and not (tmp_path / "dst").exists()


def test_a_machine_without_a_gpu_refuses_a_table(tmp_home, tmp_path, monkeypatch, a100_profile):
    dig = mt.save({A100: {"1": ROW}}, {A100: "tuned"})
    bd.export(_with_table(a100_profile, dig), tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    _move_home(monkeypatch, tmp_path, "other")
    cpu = make_hw("a100").model_copy(update={"gpus": []})
    res = bd.import_(tmp_path / "b.tar", cpu, cache_dir=tmp_path / "dst")
    assert any("no GPU" in r for r in res.refusals) and mt.load(dig) is None


def test_a_bundled_shipped_null_entry_is_refused_not_a_crash(tmp_home, tmp_path, monkeypatch, a100_profile):
    dig = mt.save({A100: {"1": ROW}}, {A100: "tuned"})
    bd.export(_with_table(a100_profile, dig), tmp_path / "b.tar", cache_dir=tmp_path / "empty")
    with tarfile.open(tmp_path / "b.tar") as tar:
        record = json.loads(tar.extractfile(bd.MOE_TABLES).read())
    record["files"][A100] = {"shipped": None, "sha256": "a" * 64}
    out, _ = _tampered(tmp_path, record)
    _move_home(monkeypatch, tmp_path, "other")
    res = bd.import_(out, make_hw("a100"), cache_dir=tmp_path / "dst")
    assert res.refusals and "sibling" in res.refusals[0]
