"""Hub entries of schema 2: a pick that stages an MoE kernel table set carries it as the same checked, data-only
record a bundle uses. Only such a pick is schema 2; every other pick packs as schema 1, byte for byte as before, and
a rigtune that reads only schema 1 refuses a schema-2 entry by asking to be updated."""

from __future__ import annotations

import json

import pytest

from rigtune import moe_tables as mt
from rigtune.hub import entry as hub_entry
from rigtune.hub import HubError, config_of, pack, parse
from rigtune.hub.entry import HubSchemaVersionError
from tests.test_hub_entry import _profile

A100 = "E=128,N=704,device_name=NVIDIA_A100-SXM4-80GB,dtype=fp8_w8a8.json"
H100 = "E=128,N=704,device_name=NVIDIA_H100,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
SCHEMA1_KEYS = {"schema", "rigtune_version", "created_at", "title", "model", "hardware", "engine", "settings",
                "workload", "metrics", "accuracy", "artifacts"}


def _with_table(dig, **kw):
    return _profile(cfg_updates={"kernels": f"moecfg={dig}"}, **kw)


@pytest.fixture
def tuned(tmp_home):
    return mt.save({A100: {"1": ROW, "64": dict(ROW, BLOCK_SIZE_M=64)}}, {A100: "tuned"})


def test_a_pick_without_a_table_is_schema_1_as_before():
    raw = json.loads(pack(_profile()).to_json())
    assert raw["schema"] == 1 and set(raw) == SCHEMA1_KEYS


def test_a_pick_with_a_table_is_schema_2_and_round_trips(tuned):
    entry = pack(_with_table(tuned))
    data = entry.to_json()
    raw = json.loads(data)
    assert raw["schema"] == 2 and raw["moe_tables"] == mt.transport_record(tuned)
    again = parse(data)
    assert again.to_json() == data
    cfg, _ = config_of(again)
    assert cfg.kernels == f"moecfg={tuned}"


def test_a_schema_1_reader_asks_to_be_updated(tuned, monkeypatch):
    data = pack(_with_table(tuned)).to_json()
    monkeypatch.setattr(hub_entry, "SCHEMA_MAX", 1)  # what 0.7 reads: schema 1 and nothing newer
    with pytest.raises(HubSchemaVersionError, match="update rigtune"):
        parse(data)


def test_a_schema_newer_than_2_asks_to_be_updated(tuned):
    raw = json.loads(pack(_with_table(tuned)).to_json())
    raw["schema"] = 3
    with pytest.raises(HubSchemaVersionError, match="update rigtune"):
        parse(json.dumps(raw).encode())


def _mutated(tuned, change):
    raw = json.loads(pack(_with_table(tuned)).to_json())
    change(raw)
    return json.dumps(raw).encode()


@pytest.mark.parametrize("change", [
    lambda r: r.update(schema=1),                                             # a table in schema 1
    lambda r: r.pop("moe_tables"),                                            # schema 2 without its tables
    lambda r: r["moe_tables"].update(set="0123456789abcdef"),                 # tables for another set
    lambda r: r["settings"].update(kernels="moecfg=0123456789abcdef"),       # a pick staging another set
    lambda r: r["settings"].update(kernels="cg=FULL"),                        # tables the pick does not stage
    lambda r: r["moe_tables"]["files"][A100]["tuned"]["1"].update(num_warps=8),  # rows that no longer match
    lambda r: r["moe_tables"]["files"][A100]["tuned"]["1"].update(evil=1),    # an unknown setting
    lambda r: r["moe_tables"]["files"][A100].update(path="/etc/passwd"),      # a path
    lambda r: r["moe_tables"].update(command="rm -rf /"),                     # any other field
    lambda r: r["moe_tables"]["files"].update({H100: r["moe_tables"]["files"][A100]}),  # a table for another card
])
def test_anything_else_is_refused(tuned, change):
    with pytest.raises(HubError):
        parse(_mutated(tuned, change))


def test_a_table_for_another_card_than_the_entrys_is_refused(tmp_home):
    dig = mt.save({H100: {"1": ROW}}, {H100: "tuned"})
    with pytest.raises(HubError, match="H100"):
        pack(_with_table(dig))


def test_a_set_this_machine_does_not_have_cannot_be_shared(tmp_home):
    with pytest.raises(HubError, match="not stored"):
        pack(_with_table("0" * 16))


def test_replicas_with_a_table_are_not_shared(tuned):
    with pytest.raises(HubError, match="one engine"):
        pack(_with_table(tuned, replicas=2))


def test_a_schema_1_entry_naming_moecfg_is_refused(tuned):
    raw = json.loads(pack(_profile()).to_json())
    raw["settings"]["kernels"] = f"moecfg={tuned}"
    with pytest.raises(HubError, match="schema 2"):
        parse(json.dumps(raw).encode())


def test_a_shipped_null_entry_is_refused_not_a_crash(tuned):
    raw = json.loads(pack(_with_table(tuned)).to_json())
    raw["moe_tables"]["files"][A100] = {"shipped": None, "sha256": "a" * 64}
    with pytest.raises(HubError, match="sibling"):
        parse(json.dumps(raw).encode())
