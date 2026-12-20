"""A schema-2 pick says it carries an MoE kernel table wherever picks are shown: `rigtune hub search`, the facts of
`rigtune hub pull` and `rigtune pull`, the repository's index and card; its fit says no where the table cannot be
used. A repository of schema-1 picks is written byte for byte as before."""

from __future__ import annotations

import json

import pytest

from rigtune import moe_tables as mt
from rigtune.hub import FakeHub, search
from rigtune.hub.client import build_index, render_card_readme
from rigtune.hub.entry import table_kind
from rigtune.hub.fit import fit
from tests.test_hub_cli import SHA_MODEL, _entry, _hw

A100 = "E=128,N=704,device_name=NVIDIA_A100-SXM4-80GB,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}


def _tuned_entry(**more):
    files = {A100: {"tuned": {"1": ROW}}}
    record = {"format": 1, "set": mt.digest({A100: {"1": ROW}}), "files": files}
    return _entry(schema=2, moe_tables=record, settings={"kernels": f"moecfg={record['set']}"}, **more)


def test_the_kind_of_table_an_entry_carries():
    assert table_kind(_entry()) is None and table_kind(_tuned_entry()) == "tuned"
    shipped = {"format": 1, "set": "0123456789abcdef", "files": {
        "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8.json": {
            "shipped": "E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition,dtype=fp8_w8a8.json",
            "sha256": "a" * 64}}}
    rtx = _entry(schema=2, moe_tables=shipped, settings={"kernels": "moecfg=0123456789abcdef"},
                 hardware={"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "compute_capability": [12, 0]})
    assert table_kind(rtx) == "shipped"


def test_the_index_and_card_say_so_only_for_such_a_pick():
    plain = {"a100": _entry()}
    index = json.loads(build_index("Qwen/Qwen3-8B", plain))
    assert "moe_table" not in index["picks"]["a100"]
    both = {"a100": _entry(), "tuned": _tuned_entry()}
    index = json.loads(build_index("Qwen/Qwen3-8B", both))
    assert index["picks"]["tuned"]["moe_table"] == "tuned" and "moe_table" not in index["picks"]["a100"]
    card = render_card_readme("alice/r", "Qwen/Qwen3-8B", both).decode()
    assert "MoE table: tuned" in card and card.count("MoE table") == 1


def test_fit_says_no_for_a_table_this_card_cannot_use():
    hw = _hw()
    assert fit(_tuned_entry(), hw, {}).level != "no"
    other = hw.model_copy(deep=True)
    other.gpus = [g.model_copy(update={"name": "NVIDIA A100-SXM4-40GB"}) for g in other.gpus]
    got = fit(_tuned_entry(), other, {})
    assert got.level == "no" and any("MoE kernel table" in r for r in got.reasons)
    old = hw.model_copy(deep=True)
    old.backends["vllm"] = old.backends["vllm"].model_copy(update={"version": "0.29.0"})
    got = fit(_tuned_entry(engine={"version": "0.29.0"}), old, {"vllm": "0.29.0"})
    assert got.level == "no" and any("VLLM_TUNED_CONFIG_FOLDER" in r for r in got.reasons)


@pytest.fixture
def hub():
    h = FakeHub()
    h.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    return h


def test_search_shows_the_tuned_table(hub, monkeypatch):
    from typer.testing import CliRunner

    from rigtune.hub import push
    from rigtune.hub.cli import hub_app

    push(_tuned_entry(), "alice/rigtune-qwen:tuned", hub, public=True)
    assert [f.entry.moe_tables is not None for f in search("Qwen/Qwen3-8B", None, hub)] == [True]
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)
    monkeypatch.setattr("rigtune.hub.cli._probe_hardware", _hw)
    out = CliRunner().invoke(hub_app, ["search", "Qwen/Qwen3-8B", "--all-hardware"], env={"COLUMNS": "300"})
    assert out.exit_code == 0 and "tuned MoE table" in out.output
    pulled = CliRunner().invoke(hub_app, ["pull", "alice/rigtune-qwen:tuned"], env={"COLUMNS": "300"})
    assert "moe table: tuned" in pulled.output
