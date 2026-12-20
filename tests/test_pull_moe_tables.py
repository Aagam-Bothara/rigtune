"""`rigtune pull` of a schema-2 pick, one that stages an MoE kernel table: the table record is checked against this
machine (its card, the sibling rule for a shipped table, the set's digest, the model's MoE shape and the engine
release) and stored before anything launches; the pick is then measured with the staged table, and a pick whose
trial did not load it is not recommended. Anything this machine cannot use is refused, never dropped."""

from __future__ import annotations

import json

import pytest

from rigtune import moe_tables as mt
from rigtune import pulled
from rigtune.backends import facts as engine_facts
from rigtune.backends import vllm as vllm_mod
from rigtune.calibrate.objectives import Constraints
from rigtune.calibrate.search import KERNEL_REFUSED
from rigtune.models import TrialMetrics, TrialResult
from tests.test_pull import _check, _refused, world  # noqa: F401  (the world fixture)

A100 = "E=128,N=704,device_name=NVIDIA_A100-SXM4-80GB,dtype=fp8_w8a8.json"
H100 = "E=128,N=704,device_name=NVIDIA_H100,dtype=fp8_w8a8.json"
ROW = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4,
       "num_stages": 4}
TABLE = {"1": ROW, "64": dict(ROW, BLOCK_SIZE_M=64)}


def _facts(version="0.33.0"):
    return engine_facts.EngineFacts(engine="vllm", version=version, flags={"--compilation-config": {}}, kernel={
        "attention_backends": [], "cudagraph_modes": [], "compilation_modes": [], "compilation_fields": [],
        "opt_levels": [], "pass_fields": []})


def _record(files):
    return {"format": 1, "set": mt.digest({n: e["tuned"] for n, e in files.items()}), "files": files}


def _tables(record):
    return {"schema": 2, "moe_tables": record, "settings": {"kernels": f"moecfg={record['set']}"}}


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(vllm_mod, "_engine_facts", lambda: _facts())
    monkeypatch.delenv(mt.ENV, raising=False)


def test_a_tuned_table_is_checked_stored_and_launched(world, engine):  # noqa: F811
    record = _record({A100: {"tuned": TABLE}})
    assert mt.load(record["set"]) is None  # published elsewhere: not on this machine yet
    ready = _check(world, **_tables(record))
    assert mt.load(record["set"]) is None  # checked, not stored: only a pull that measures the pick stores it
    assert ready.profile.config.kernels == f"moecfg={record['set']}"
    pulled.store_tables(ready)
    assert mt.load(record["set"])["files"] == {A100: mt.validate_table(TABLE)}


def test_a_shipped_table_is_rebuilt_from_this_machines_vllm(world, engine, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mt, "SIBLINGS", {"NVIDIA_A100-SXM4-80GB": "NVIDIA_H100"})
    monkeypatch.setattr(mt, "shipped_dir", lambda: tmp_path)
    (tmp_path / H100).write_text(json.dumps(TABLE))
    record = {"format": 1, "set": mt.digest({A100: TABLE}),
              "files": {A100: {"shipped": H100, "sha256": mt.table_sha256(TABLE)}}}
    pulled.store_tables(_check(world, **_tables(record)))
    assert mt.load(record["set"])["sources"] == {A100: f"shipped:{H100}"}
    (tmp_path / H100).write_text(json.dumps({"1": ROW}))  # this vLLM ships something else under that name
    mt.store_dir().joinpath(f"{record['set']}.json").unlink()
    assert "differs" in _refused(world, **_tables(record))


def test_a_table_for_another_card_is_refused_with_its_reason(world, engine):  # noqa: F811
    from rigtune.hub import HubError

    world.hw.gpus = [g.model_copy(update={"name": "NVIDIA H100"}) for g in world.hw.gpus]
    record = _record({A100: {"tuned": TABLE}})
    with pytest.raises(HubError) as exc:  # the pick's fit already says no, before anything is prepared
        world.pulled(**_tables(record))
    assert "MoE kernel table is for NVIDIA_A100-SXM4-80GB" in str(exc.value) and "NVIDIA_H100" in str(exc.value)
    assert mt.load(record["set"]) is None


def test_pull_says_the_pick_carries_a_table(world, engine):  # noqa: F811
    record = _record({A100: {"tuned": TABLE}})
    assert any(line.startswith(f"moe table: tuned set {record['set']}")
               for line in pulled.facts(world.pulled(**_tables(record))))


def test_an_engine_release_without_the_tuned_folder_is_refused(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(vllm_mod, "_engine_facts", lambda: _facts("0.29.0"))
    assert "VLLM_TUNED_CONFIG_FOLDER" in _refused(world, **_tables(_record({A100: {"tuned": TABLE}})))


def test_a_table_for_another_moe_shape_is_refused(world, engine, monkeypatch):  # noqa: F811
    real = pulled._prepare

    def prepare(be, spec, hw, quant=None):
        pm = real(be, spec, hw, quant)
        return pm.model_copy(update={"arch": pm.arch.model_copy(update={"routed_experts": 64})})
    monkeypatch.setattr(pulled, "_prepare", prepare)
    said = _refused(world, **_tables(_record({A100: {"tuned": TABLE}})))
    assert "128 experts" in said and "64" in said


def test_a_pick_whose_trial_did_not_load_its_table_is_not_recommended(world, engine):  # noqa: F811
    record = _record({A100: {"tuned": TABLE}})
    ready = _check(world, **_tables(record))
    real = world.trial

    def trial(cfg, stage, replicas=1):  # what the real runner returns without the load line (search.moe_table_unloaded)
        if stage == "compare:rigtune":
            world.stages.append(stage)
            world.launched.append(cfg)
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), launched=True,
                               error=f"{KERNEL_REFUSED} (vLLM did not log loading MoE table set {record['set']})")
        return real(cfg, stage, replicas)
    world.trial = trial
    result = pulled.measure(ready, Constraints(), 1)
    assert any(c.kernels == f"moecfg={record['set']}" for c in world.launched)
    recommended, lines = pulled.outcome(ready, result, 1)
    assert not recommended and "did not run here" in lines[-1]


def test_a_published_shipped_null_entry_is_refused_by_pull_not_a_crash(world, engine):  # noqa: F811
    from rigtune.hub import HubError, pull
    from rigtune.hub.client import build_index, render_card_readme
    from tests.test_pull import MODEL, REPO

    record = _record({A100: {"tuned": TABLE}})
    good = world.pulled(**_tables(record)).entry
    raw = json.loads(good.to_json())
    raw["moe_tables"]["files"][A100] = {"shipped": None, "sha256": "a" * 64}
    world.hub.sealed = False
    world.hub.commit_files(REPO, {"picks/bad.json": json.dumps(raw).encode(),
                                  "index.json": build_index(MODEL, {"a100": good, "bad": good}),
                                  "README.md": render_card_readme(REPO, MODEL, {"a100": good})},
                           message="hostile", public=True, parent_commit=world.hub.resolve_commit(REPO, "main"))
    with pytest.raises(HubError, match="sibling"):
        pull(f"{REPO}:bad", world.hw, world.hub, allow_third_party_draft=True)


def test_a_refused_pick_leaves_no_table_behind(world, engine, monkeypatch):  # noqa: F811
    record = _record({A100: {"tuned": TABLE}})
    monkeypatch.setattr(pulled, "refusal", lambda *a, **k: "it does not fit here")
    assert "does not fit" in _refused(world, **_tables(record))
    assert mt.load(record["set"]) is None


def test_a_table_this_machine_had_already_is_kept_on_a_refusal(world, engine, monkeypatch):  # noqa: F811
    record = _record({A100: {"tuned": TABLE}})
    mt.save({A100: TABLE}, {A100: "tuned"})
    monkeypatch.setattr(pulled, "refusal", lambda *a, **k: "it does not fit here")
    _refused(world, **_tables(record))
    assert mt.load(record["set"]) is not None


def test_check_only_stores_nothing_and_a_measured_pick_keeps_its_table(world, engine):  # noqa: F811
    record = _record({A100: {"tuned": TABLE}})
    ref = world.publish(**_tables(record))
    out = world.invoke(ref, "--check-only")
    assert out.exit_code == 0, out.output
    assert mt.load(record["set"]) is None
    world.speeds["rigtune"] = [600.0, 600.0]  # slower than the stock set-up: not recommended
    out = world.invoke(ref)
    assert out.exit_code == 1 and "not recommended" in out.output
    assert mt.load(record["set"]) is not None  # stored when it was measured, and never removed: small and shared
