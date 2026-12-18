"""The MoE table store: names vLLM builds, the sibling-card list, checked tables, digests, staging and load evidence."""

from __future__ import annotations

import json

import pytest

from rigtune import moe_tables as mt

SERVER = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json"
WORKSTATION = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
TABLE = {"1": ROW, "64": dict(ROW, BLOCK_SIZE_M=64), "triton_version": "3.4.0"}


def test_names_vllm_builds_parse_and_others_do_not():
    n = mt.parse_name(SERVER)
    assert (n.experts, n.width, n.dtype, n.block_shape) == (128, 704, "fp8_w8a8", None)
    blocked = mt.parse_name("E=256,N=512,device_name=NVIDIA_H100,dtype=fp8_w8a8,block_shape=[128,128].json")
    assert blocked.block_shape == (128, 128) and blocked.device == "NVIDIA_H100"
    for bad in ("E=128,N=704.json", "../E=1,N=2,device_name=X.json", "E=1,N=2,device_name=a/b.json", "x.json"):
        assert mt.parse_name(bad) is None


def test_siblings_are_an_explicit_pair_both_ways():
    assert mt.sibling_name(SERVER) == WORKSTATION and mt.sibling_name(WORKSTATION) == SERVER
    assert mt.sibling_name("E=128,N=704,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json") is None
    max_q = "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Max-Q_Workstation_Edition,dtype=fp8_w8a8.json"
    assert mt.sibling_name(max_q) is None  # another power limit: not the same measurement


def test_a_table_is_checked_and_triton_version_dropped():
    assert mt.validate_table(TABLE) == {"1": ROW, "64": dict(ROW, BLOCK_SIZE_M=64)}


@pytest.mark.parametrize("bad", [
    [], {}, {"x": ROW}, {"0": ROW}, {"01": ROW}, {"1": "row"}, {"1": dict(ROW, BLOCK_SIZE_M=24)},
    {"1": dict(ROW, num_warps=64)}, {"1": dict(ROW, num_stages=0)}, {"1": dict(ROW, evil="rm -rf")},
    {"1": dict(ROW, num_warps=True)}, {"1": dict(ROW, num_warps=4.0)}, {"1": {"BLOCK_SIZE_M": 16}},
    {"1": ROW, "triton_version": 3}, {str(i + 1): ROW for i in range(mt.MAX_ROWS + 1)},
])
def test_anything_else_is_refused(bad):
    with pytest.raises(ValueError):
        mt.validate_table(bad)


def test_the_digest_is_the_content_in_one_spelling():
    reordered = {"64": dict(ROW, BLOCK_SIZE_M=64), "1": dict(reversed(list(ROW.items())))}
    assert mt.digest({SERVER: TABLE}) == mt.digest({SERVER: reordered})
    assert mt.digest({SERVER: TABLE}) != mt.digest({SERVER: {"1": ROW}})
    assert mt.digest({SERVER: TABLE}) != mt.digest({WORKSTATION: TABLE})
    with pytest.raises(ValueError):
        mt.digest({"not-a-table.json": TABLE})


def test_save_load_stage_round_trip(tmp_home):
    dig = mt.save({SERVER: TABLE}, {SERVER: f"shipped:{WORKSTATION}"})
    rec = mt.load(dig)
    assert rec["sources"] == {SERVER: f"shipped:{WORKSTATION}"} and list(rec["files"]) == [SERVER]
    folder = mt.stage(dig)
    assert folder == tmp_home / "moe-tables" / "staged" / dig
    assert [p.name for p in folder.iterdir()] == [SERVER]
    assert json.loads((folder / SERVER).read_text()) == mt.validate_table(TABLE)
    (folder / "E=1,N=2,device_name=X.json").write_text("{}")  # a stray file would be read by vLLM too
    mt.stage(dig)
    assert [p.name for p in folder.iterdir()] == [SERVER]


def test_a_changed_or_missing_record_is_refused(tmp_home):
    dig = mt.save({SERVER: TABLE}, {})
    assert mt.load("0" * mt.DIGEST_LEN) is None
    with pytest.raises(ValueError, match="not stored"):
        mt.stage("0" * mt.DIGEST_LEN)
    path = tmp_home / "moe-tables" / f"{dig}.json"
    rec = json.loads(path.read_text())
    rec["files"][SERVER]["1"]["num_warps"] = 8
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="digest"):
        mt.load(dig)
    for bad in ("../../etc", "ABCDEF0123456789", "123"):
        with pytest.raises(ValueError):
            mt.load(bad)


def test_loaded_needs_every_table_from_the_staged_folder(tmp_home):
    dig = mt.save({SERVER: TABLE}, {})
    staged = (tmp_home / "moe-tables" / "staged" / dig / SERVER).as_posix()
    assert mt.loaded(dig, [SERVER], [staged])
    assert not mt.loaded(dig, [SERVER], ["/usr/lib/vllm/fused_moe/configs/" + SERVER])  # vLLM's own, not ours
    assert not mt.loaded(dig, [SERVER], None) and not mt.loaded(dig, [SERVER], [])
    assert not mt.loaded(dig, [SERVER, WORKSTATION], [staged])


def test_sibling_tables_read_only_vllms_own_folder(tmp_path):
    configs = tmp_path / "vllm" / "fused_moe" / "configs"
    configs.mkdir(parents=True)
    (configs / WORKSTATION).write_text(json.dumps(TABLE))
    files, sources, why = mt.sibling_tables([str(configs / SERVER), str(configs / SERVER)])
    assert files == {SERVER: mt.validate_table(TABLE)} and sources == {SERVER: f"shipped:{WORKSTATION}"}
    assert why == []
    tuned = tmp_path / "tuned"
    tuned.mkdir()
    (tuned / WORKSTATION).write_text(json.dumps(TABLE))
    assert mt.sibling_tables([str(tuned / SERVER)]) == ({}, {}, [])  # a tuned folder is never a source


def test_sibling_tables_say_why_not(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    h100 = "E=128,N=704,device_name=NVIDIA_H100,dtype=fp8_w8a8.json"
    files, _, why = mt.sibling_tables([str(configs / h100), str(configs / SERVER)])
    assert files == {} and len(why) == 2 and "no sibling" in why[0] and "ships no table" in why[1]
    (configs / WORKSTATION).write_text(json.dumps({"1": dict(ROW, evil=1)}))
    files, _, why = mt.sibling_tables([str(configs / SERVER)])
    assert files == {} and "not usable" in why[0]


def _record(files):
    return {"format": 1, "set": mt.digest({n: e["tuned"] for n, e in files.items() if "tuned" in e})
            if all("tuned" in e for e in files.values()) else "0123456789abcdef", "files": files}


def test_a_record_is_checked_without_this_machines_vllm():
    tuned = _record({SERVER: {"tuned": {"1": ROW}}})
    assert mt.check_record(tuned) == tuned["files"]
    shipped = {"format": 1, "set": "0123456789abcdef", "files": {SERVER: {"shipped": WORKSTATION, "sha256": "a" * 64}}}
    assert mt.check_record(shipped) == shipped["files"]  # its digest is checked where it is rebuilt


@pytest.mark.parametrize("bad", [
    lambda r: r.update(extra=1),
    lambda r: r.update(format=2),
    lambda r: r.update(set="xyz"),
    lambda r: r.update(files={}),
    lambda r: r["files"][SERVER]["tuned"]["1"].update(num_warps=8),  # no longer the set's digest
    lambda r: r["files"][SERVER]["tuned"]["1"].update(evil=1),
    lambda r: r["files"].update({"x.json": {"tuned": {"1": ROW}}}),
    lambda r: r["files"].update({SERVER: {"shipped": "E=1,N=1,device_name=NVIDIA_H100.json", "sha256": "a" * 64}}),
    lambda r: r["files"].update({SERVER: {"shipped": WORKSTATION, "sha256": "not-hex"}}),
    lambda r: r["files"].update({SERVER: {"shipped": WORKSTATION, "sha256": "a" * 64, "path": "/etc"}}),
])
def test_a_bad_record_is_refused_by_shape_alone(bad):
    import copy

    r = copy.deepcopy(_record({SERVER: {"tuned": {"1": ROW}}}))
    bad(r)
    with pytest.raises(ValueError):
        mt.check_record(r)


def test_a_rebuilt_shipped_set_must_match_the_records_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(mt, "shipped_dir", lambda: tmp_path)
    (tmp_path / WORKSTATION).write_text(json.dumps(TABLE))
    entry = {"shipped": WORKSTATION, "sha256": mt.table_sha256(TABLE)}
    good = {"format": 1, "set": mt.digest({SERVER: TABLE}), "files": {SERVER: entry}}
    assert mt.check_transport(good, None)[0] == {SERVER: mt.validate_table(TABLE)}
    with pytest.raises(ValueError, match="do not match set"):
        mt.check_transport(dict(good, set="0123456789abcdef"), None)


def test_a_record_whose_format_is_true_is_refused():
    r = _record({SERVER: {"tuned": {"1": ROW}}})
    r["format"] = True  # equal to 1 in Python, and not the number 1
    with pytest.raises(ValueError, match="format"):
        mt.check_record(r)


def test_staging_leaves_directories_alone_and_writes_through_unique_temp_files(tmp_home):
    dig = mt.save({SERVER: TABLE}, {})
    folder = mt.store_dir() / "staged" / dig
    (folder / "a-directory").mkdir(parents=True)
    (folder / f".{SERVER}.abc123.tmp").write_text("another run's write, still in flight")
    (folder / "E=1,N=2,device_name=X.json").write_text("{}")  # a stray table: vLLM would read it
    assert mt.stage(dig) == folder
    names = sorted(p.name for p in folder.iterdir())
    assert names == sorted([SERVER, "a-directory", f".{SERVER}.abc123.tmp"]) and (folder / "a-directory").is_dir()


def test_a_relative_home_gives_absolute_store_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RIGTUNE_HOME", "rel-home")
    assert mt.store_dir().is_absolute() and mt.staged_dir("0123456789abcdef").is_absolute()
    assert mt.store_dir() == (tmp_path / "rel-home" / "moe-tables").resolve()


@pytest.mark.parametrize("shipped", [None, 7, ["x"]])
def test_a_shipped_entry_must_name_a_listed_sibling(shipped):
    h100 = "E=128,N=704,device_name=NVIDIA_H100,dtype=fp8_w8a8.json"  # a card with no listed sibling
    r = {"format": 1, "set": "0123456789abcdef", "files": {h100: {"shipped": shipped, "sha256": "a" * 64}}}
    with pytest.raises(ValueError, match="sibling"):
        mt.check_record(r)
    with pytest.raises(ValueError, match="sibling"):
        mt.check_transport(r, None)


def test_a_name_with_a_trailing_newline_is_not_a_table_name():
    assert mt.parse_name(SERVER + "\n") is None and mt.sibling_name(SERVER + "\n") is None


def test_a_pending_set_is_read_but_never_written(tmp_home):
    with mt.pending({SERVER: TABLE}, {SERVER: "tuned"}) as dig:
        assert mt.load(dig)["files"] == {SERVER: mt.validate_table(TABLE)}
        assert not (mt.store_dir() / f"{dig}.json").exists()
    assert mt.load(dig) is None
