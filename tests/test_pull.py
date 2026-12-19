"""`rigtune pull`: a published set-up checked, then measured beside the user's own command, on fakes: no network, no
GPU, no Hugging Face account."""

from __future__ import annotations

import dataclasses
import importlib
import json
import re
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from rigtune import cache, cli, hardware, hfconfig, pairing, pulled
from rigtune.calibrate.workload import get_workload
from rigtune.hub import FakeHub, config_of, pull, push
from rigtune.hub.cli import hub_app
from rigtune.models import AnswerStats, Profile, TrialMetrics, TrialResult
from tests.test_hub_cli import SHA_DRAFT, SHA_MODEL, _entry, _hw

runner = CliRunner()
MODEL, REPO = "Qwen/Qwen3-8B", "alice/rigtune-qwen"
DRAFT = "Qwen/Qwen3-0.6B"
WIDE = {"COLUMNS": "400"}
GiB = 2**30


def _machine(gpus: int = 1, free: float = 79, ram_free: float = 200):
    hw = _hw()
    hw.gpus = [hw.gpus[0].model_copy(update={"index": i, "vram_free_bytes": int(free * GiB)}) for i in range(gpus)]
    hw.cpu.ram_free_bytes = int(ram_free * GiB)
    hw.backends["sglang"] = hw.backends["vllm"].model_copy(update={"name": "sglang", "version": "0.5.23"})
    return hw


class ReadOnlyHub(FakeHub):
    """Fails the test if anything is uploaded once `sealed`."""

    sealed = False

    def commit_files(self, *args, **kwargs):
        assert not self.sealed, "a pull or a search uploaded something"
        return super().commit_files(*args, **kwargs)


def _level(users: int, tok_s: float, **more) -> TrialMetrics:
    answers = AnswerStats(answers=16, mean_tokens=128, finish_reasons={"length": 16}, judged_for_repetition=16,
                          repeated_4gram_share=0.1)
    return TrialMetrics(**{"tok_s": tok_s, "ttft_ms": 100, "ttft_p95_ms": 142, "tpot_ms": 7.0, "requests": 16,
                           "output_tokens": 2048, "concurrency": users, "answers": answers, **more})


class World:
    """One machine, one Hub, and how fast each row runs: a list of tok/s per run, or the error every run ends in."""

    def __init__(self):
        self.hub, self.hw = ReadOnlyHub(), _machine()
        self.speeds = {"rigtune": [1136.0, 1140.0], "other": [651.0, 655.0]}
        self.more: dict = {}  # row -> fields of its levels
        self.stages, self.launched, self.built, self.downloads = [], [], [], []
        self.files = {MODEL: ["config.json", "tokenizer.json", "model.safetensors"],
                      DRAFT: ["config.json", "model.safetensors"]}
        self.fetched: dict = {}  # repository -> the files its download was held to

    def publish(self, ref: str = f"{REPO}:a100", **overrides):
        entry = _entry(**overrides)
        self.hub.sealed = False
        self.hub.register_model_commit(MODEL, SHA_MODEL)
        self.hub.register_model_commit(DRAFT, SHA_DRAFT)
        push(entry, ref, self.hub, public=True)
        self.hub.sealed = True
        return ref

    def pulled(self, **overrides):
        return pull(self.publish(**overrides), self.hw, self.hub, allow_third_party_draft=True)

    def trial(self, cfg, stage: str, replicas: int = 1) -> TrialResult:
        self.stages.append(stage)
        self.launched.append(cfg)
        row = "rigtune" if stage == "compare:rigtune" else "other"
        speed = self.speeds[row]
        if isinstance(speed, str):
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), launched=False, error=speed,
                               replicas=replicas)
        tok_s = speed[(self.stages.count(stage) - 1) % len(speed)]
        levels = {str(n): _level(n, tok_s * n / 8, **self.more.get(row, {})) for n in (1, 4, 8)}
        return TrialResult(config=cfg, stage=stage, replicas=replicas,
                           metrics=levels["8"].model_copy(update={"by_concurrency": levels}))

    def invoke(self, *args: str, env=None):
        return runner.invoke(cli.app, ["pull", *args], env=env or WIDE)


@pytest.fixture
def world(monkeypatch, no_network, tmp_home):
    import rigtune.layout as layout

    bc = importlib.import_module("rigtune.bench.compare")  # the package binds the function to this name

    w = World()

    class Runner:
        def __init__(self, *args, **kwargs):
            w.built.append(kwargs)

        def run(self, cfg, stage):
            return w.trial(cfg, stage)

        def run_replicas(self, cfg, gpus, stage):
            return w.trial(cfg, stage, replicas=len(gpus) // max(1, cfg.tp))

    monkeypatch.setattr(bc, "SubprocessTrialRunner", Runner)
    monkeypatch.setattr(layout, "LayoutTrialRunner", Runner)
    monkeypatch.setattr(bc, "ollama_tag_for", lambda hf_id: None)
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: w.hub)
    monkeypatch.setattr(hardware, "probe", lambda *a, **k: w.hw)

    def snapshot_download(repo, *, revision, allow_patterns):
        w.downloads.append((repo, revision))
        w.fetched[repo] = sorted(f for f in w.files[repo] if any(fnmatchcase(f, p) for p in allow_patterns))

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    monkeypatch.setattr(hfconfig, "hub_weights", lambda spec, token=None: (
        (None, None, dict.fromkeys(w.files[spec.hf_id], 1)) if spec.revision in (SHA_MODEL, SHA_DRAFT) else None))
    return w


def _check(world, against=None, workload="default", **overrides):
    return pulled.check(world.pulled(**overrides), world.hw, get_workload(workload), "balanced", against)


def _refused(world, against=None, workload="default", **overrides) -> str:
    with pytest.raises(pulled.PullRefused) as exc:
        _check(world, against, workload, **overrides)
    return str(exc.value)


def _draft_files(monkeypatch, sha=SHA_DRAFT, **fields):
    asked = []
    files = {"repo": DRAFT, "sha": sha, "config": {}, "size_bytes": 2 * GiB, "num_params": GiB, **fields}
    monkeypatch.setattr(pairing, "hub_off", lambda hub="on": False)
    monkeypatch.setattr(pairing, "read_files",
                        lambda repo, source="hub", *, revision=None: asked.append((repo, source, revision))
                        or pairing.PairFiles(**files))
    return asked


# --------------------------------------------------------------------------- before any launch


def test_a_pick_is_prepared_at_the_commit_it_pins_and_starts_nothing(world):
    ready = _check(world)
    assert ready.profile.prepared.spec.revision == SHA_MODEL and not ready.profile.prepared.spec.trust_remote_code
    args = ready.profile.launch_args
    assert args[args.index("--revision") + 1] == SHA_MODEL and "--trust-remote-code" not in args
    assert ready.profile.config == config_of(ready.pulled.entry)[0] and ready.profile.config.extra == {}
    assert ready.rival_label == "vllm-default" and not world.launched and not world.downloads


def test_a_draft_is_read_planned_and_launched_at_the_commit_the_pick_pins(world, monkeypatch):
    asked = _draft_files(monkeypatch)
    settings = {"spec_decode": f"draft:{DRAFT}:4", "spec_revision": SHA_DRAFT}
    ready = _check(world, settings=settings)
    assert asked == [(DRAFT, "hub", SHA_DRAFT)]
    args = ready.profile.launch_args
    launched = json.loads(args[args.index("--speculative-config") + 1])
    assert launched["model"] == DRAFT and launched["revision"] == SHA_DRAFT
    from rigtune.backends import get_backend
    from rigtune.memory import estimate

    def weights(r):
        mm = get_backend("vllm").memory_model(world.hw)
        return estimate(world.hw, r.profile.prepared, r.profile.config, mm).weights

    assert weights(ready) - weights(_check(world)) == 2 * GiB  # its 1 Gi parameters in bf16


def test_a_block_drafter_is_planned_by_its_own_config_at_that_commit(world, monkeypatch):
    config = {"block_size": 8, "num_key_value_heads": 8, "num_attention_heads": 32, "hidden_size": 4096,
              "head_dim": 128, "num_hidden_layers": 5}
    _draft_files(monkeypatch, config=config)
    settings = {"spec_decode": f"dflash:{DRAFT}:7", "spec_revision": SHA_DRAFT, "ctx": 8192}
    ready = _check(world, settings=settings)
    pm = ready.profile.prepared
    assert pm.spec_revisions == {DRAFT: SHA_DRAFT} and pm.spec_bytes[DRAFT] == 2 * GiB
    assert pm.spec_facts[DRAFT]["lookahead"] == 8
    assert "would let vLLM run only 32 of batch 64" in _refused(world, settings={**settings, "prefill_budget": 256})
    _draft_files(monkeypatch, config={})
    assert "states no block size" in _refused(world, settings=settings)


def test_a_draft_sglang_has_no_room_for_is_refused(world, monkeypatch):
    on_sglang = {"engine": {"name": "sglang", "version": "0.5.23"}}
    settings = {"spec_decode": f"draft:{DRAFT}:4", "spec_revision": SHA_DRAFT, "gpu_memory_utilization": 0.9}
    _draft_files(monkeypatch)
    assert _check(world, settings=settings, **on_sglang).profile.launch_args.count(SHA_DRAFT) == 1
    _draft_files(monkeypatch, size_bytes=12 * GiB)  # outside the 90% the engine reserves
    assert "leaves no room for its draft model" in _refused(world, settings=settings, **on_sglang)


def test_the_models_own_head_is_sized_at_the_pinned_commit(world, monkeypatch):
    import rigtune.introspect as ins

    asked = []
    head = ins.MtpHead(layers=1, config_key="mtp", tensors=9, bytes=GiB, shared_bytes=GiB)
    monkeypatch.setattr(ins, "inspect_model",
                        lambda spec, **kw: asked.append(spec.revision) or ins.ModelFacts(mtp=head))
    ready = _check(world, settings={"spec_decode": "mtp:2"})
    assert asked == [SHA_MODEL] and ready.profile.prepared.spec_bytes == {"mtp": GiB, "mtp_shared": GiB}


@pytest.mark.parametrize("fields, said", [({"sha": "c" * 40}, "not known"), ({"size_bytes": None}, "not known")])
def test_a_draft_that_cannot_be_read_at_its_commit_is_refused(world, monkeypatch, fields, said):
    _draft_files(monkeypatch, **fields)
    assert said in _refused(world, settings={"spec_decode": f"draft:{DRAFT}:4", "spec_revision": SHA_DRAFT})


def test_a_draft_the_hub_will_not_give_is_refused(world, monkeypatch):
    def gated(*a, **k):
        raise pairing.HubLookupError("gated")

    monkeypatch.setattr(pairing, "read_files", gated)
    assert "could not be read at commit bbbbbbbbbbbb (gated)" in _refused(
        world, settings={"spec_decode": f"draft:{DRAFT}:4", "spec_revision": SHA_DRAFT})


JUNK = ["tf_model.h5", "flax_model.msgpack", "model.onnx", "onnx/model.safetensors", "original/config.json", "all.zip",
        "pytorch_model.bin", "training_args.bin", "modeling_x.py", "model.gguf", "consolidated.00.pth", "README.md"]
NEEDED = ["chat_template.jinja", "config.json", "merges.txt", "model-00001-of-00002.safetensors",
          "model-00002-of-00002.safetensors", "model.safetensors.index.json", "tokenizer.model"]


@pytest.mark.parametrize("extra, against, got", [
    ([], None, NEEDED),
    # vLLM 0.33.0 loads a checkpoint's consolidated file where it has one (default_loader.py _prepare_weights)
    (["consolidated.safetensors"], None, ["consolidated.safetensors", *(f for f in NEEDED if "-of-" not in f)]),
    (["consolidated.safetensors"], f"sglang serve --model-path {MODEL}", ["consolidated.safetensors", *NEEDED]),
])
def test_only_what_the_engines_load_is_downloaded(world, extra, against, got):
    world.files[MODEL] = [*JUNK, *NEEDED, *extra]
    pulled.download(_check(world, against))
    assert world.fetched == {MODEL: sorted(got)} and world.downloads == [(MODEL, SHA_MODEL)]


def test_weights_that_can_run_code_are_refused(world, monkeypatch):
    world.files[MODEL] = ["config.json", "pytorch_model.bin", "onnx/model.safetensors"]
    assert f"{MODEL} has no safetensors weights at commit aaaaaaaaaaaa" in _refused(world)
    world.files = {MODEL: NEEDED, DRAFT: ["config.json", "pytorch_model.bin"]}
    _draft_files(monkeypatch)
    said = _refused(world, settings={"spec_decode": f"draft:{DRAFT}:4", "spec_revision": SHA_DRAFT})
    assert f"{DRAFT} has no safetensors weights at commit bbbbbbbbbbbb" in said
    world.files[MODEL] = []
    assert f"the files of {MODEL} at commit aaaaaaaaaaaa could not be listed" in _refused(world)


def test_a_local_folder_of_the_models_name_is_never_loaded_in_its_place(world, tmp_path, monkeypatch):
    (tmp_path / MODEL).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert f"a folder named {MODEL} here would be loaded" in _refused(world)


def test_a_model_that_needs_its_own_code_is_refused(world, monkeypatch):
    from rigtune.backends.vllm import VllmBackend

    monkeypatch.setattr(VllmBackend, "supports", lambda self, hw, spec: False)
    assert "never turns on a model repository's own code" in _refused(world)


def test_llama_cpp_picks_are_refused_for_their_unpinned_files(world):
    world.hw.backends["llamacpp-cuda"] = world.hw.backends["vllm"].model_copy(update={"name": "llamacpp-cuda"})
    said = _refused(world, engine={"name": "llamacpp-cuda"}, settings={"quant": "Q4_K_M", "ctx": 4096, "batch": 4})
    assert "cannot pin to a commit" in said


@pytest.mark.parametrize("free, settings, said", [
    (9, {"ctx": 32768}, "it does not fit GPU 0 (NVIDIA A100-SXM4-80GB): its weights take "),
    (40, {"gpu_memory_utilization": 0.9, "ctx": 4096, "batch": 16}, "it reserves more of GPU 0"),
    (79, {"ctx": 200_000, "batch": 1}, "its context of 200,000 tokens is past the model's own 131,072"),
    (79, {"quant": "ckpt-fp8"}, "cannot load this model at ckpt-fp8 here"),
    (79, {"kernels": "attn=TRITON_ATTN"}, "which kernel settings this engine takes"),
])
def test_what_a_launch_here_would_meet_is_refused_first(world, free, settings, said):
    world.hw = _machine(free=free)
    assert said in _refused(world, settings=settings)
    assert not world.launched


def _recorded():
    """Every recorded trial of one vLLM or SGLang engine on one GPU that ran, from the profiles in benchmarks/."""
    for path in sorted((Path(__file__).parent.parent / "benchmarks").rglob("*.json")):
        if "profile" not in str(path.relative_to(path.parents[2])):
            continue
        try:
            p = Profile.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for t in p.calibration_table:
            pm = p.prepared_all.get(t.config.backend) or (p.prepared if p.backend == t.config.backend else None)
            if (t.ok and pm is not None and t.replicas == t.config.tp == 1 and t.disagg is None
                    and t.config.backend in ("vllm", "sglang")):
                yield p.hardware, pm, t.config


def test_no_recorded_trial_that_ran_would_have_been_refused_for_memory():
    from rigtune.backends import get_backend

    trials = list(_recorded())
    assert len(trials) > 400
    refused = [(c.key(), why) for hw, pm, c in trials
               if (why := pulled._does_not_fit(hw, get_backend(c.backend), pm, c, 1))]
    assert refused == []


@pytest.mark.parametrize("engine", [{}, {"engine": {"name": "sglang", "version": "0.5.23"}}])
def test_a_cache_smaller_than_every_slot_full_is_not_refused(world, engine):
    """The engines make requests wait for a full cache; they refuse to start only without room for one."""
    ready = _check(world, settings={"ctx": 131072, "batch": 256, "gpu_memory_utilization": 0.9}, **engine)
    assert ready.profile.config.batch == 256
    world.hw = _machine(free=20)  # the weights fit, one request of 131,072 tokens beside them does not
    assert "one request of 131,072 tokens" in _refused(world, settings={"ctx": 131072, "batch": 256}, **engine)


def test_sglang_on_a_partly_used_gpu_is_not_refused_for_its_reservation(world):
    """It sizes its pool from what is free, where vLLM refuses to start (the case above)."""
    world.hw = _machine(free=40)
    settings = {"gpu_memory_utilization": 0.9, "ctx": 4096, "batch": 16}
    assert _check(world, settings=settings, engine={"name": "sglang", "version": "0.5.23"}).profile.backend == "sglang"


def test_a_prefill_budget_under_the_batch_is_refused(world):
    said = _refused(world, settings={"prefill_budget": 32}, engine={"name": "sglang", "version": "0.5.23"})
    assert said == "its prefill budget of 32 is under its batch of 64"


def test_the_prefill_budget_that_fails_sglang_on_a_small_gpu_is_refused(world):
    world.hw.gpus = [world.hw.gpus[0].model_copy(update={"vram_total_bytes": 24 * GiB, "vram_free_bytes": 23 * GiB})]
    settings = {"ctx": 4096, "batch": 16, "prefill_budget": 8192}
    sglang = {"engine": {"name": "sglang", "version": "0.5.23"}}
    said = _refused(world, settings=settings, **sglang)
    assert "runs out of memory at start-up with a prefill budget of 8192" in said
    assert _check(world, settings={**settings, "prefill_budget": 4096}, **sglang).profile.config.prefill_budget == 4096


def test_a_context_too_short_for_the_workload_is_refused(world):
    assert "too short for your workload" in _refused(world, workload="long-context", settings={"ctx": 4096})


def test_each_gpu_the_pick_would_run_on_must_hold_it(world):
    world.hw = _machine(gpus=2)
    overrides = {"settings": {"replicas": 2, "gpu_memory_utilization": 0.9}, "hardware": {"gpu_count": 2}}
    ready = _check(world, **overrides)
    assert (ready.profile.replicas, ready.profile.layout) == (2, "replicas")
    world.hw.gpus[1].vram_free_bytes = 20 * GiB
    assert "GPU 1" in _refused(world, **overrides)


def test_more_engines_than_the_gpus_present_are_refused(world):
    two = world.hw
    world.hw = _machine(gpus=2)
    found = world.pulled(settings={"replicas": 2}, hardware={"gpu_count": 2})
    with pytest.raises(pulled.PullRefused) as exc:  # on a machine that lost a GPU since the hub's own check of it
        pulled.check(found, two, get_workload("default"), "balanced", None)
    assert str(exc.value) == "it runs 2 engines of 1 GPU(s) each, and this machine has 1 NVIDIA GPU(s)"


def test_a_pick_for_more_gpus_is_passed_over_for_one_that_fits(world):
    """The one for two GPUs ranks first in every other way. Chosen, it could only be refused."""
    world.publish("alice/rigtune-qwen:two", settings={"replicas": 2}, hardware={"gpu_count": 2})
    world.hub.set_stats("alice/rigtune-qwen", downloads=10_000)
    world.publish("bob/rigtune-qwen:one", engine={"version": "0.32.0"})  # close, as one for two GPUs used to be
    assert world.hw.gpus[1:] == [] and pull(MODEL, world.hw, world.hub).repo == "bob/rigtune-qwen"


def test_the_ram_caches_of_all_its_engines_are_counted_together(world, monkeypatch):
    from rigtune.backends.vllm import VllmBackend

    monkeypatch.setattr(VllmBackend, "tier_refusal", lambda self, cfg, pm: None)
    monkeypatch.setattr(VllmBackend, "tier_host_cap", lambda self: None)
    world.hw = _machine(gpus=2, ram_free=160)
    tier = {"kv_tier": "host:80"}
    assert _check(world, settings=tier).profile.config.kv_tier == "host:80"  # one engine's fits
    said = _refused(world, settings={**tier, "replicas": 2}, hardware={"gpu_count": 2})
    assert "the tiers of 2 engines take 160 GiB of host RAM together" in said


@pytest.mark.parametrize("settings, gpus, said", [
    ({"tp": 4, "dcp": 2}, 4, "DCP"),  # a Llama-shaped model with 8 KV heads has no copies to split over 4 GPUs
    ({"tp": 4, "attn_dp": 2}, 4, "attention DP"),
    ({"tp": 2, "dcp": 2, "replicas": 2}, 4, "run as one engine"),
])
def test_a_split_this_model_cannot_take_is_refused(world, settings, gpus, said):
    world.hw = _machine(gpus=gpus)
    assert said in _refused(world, settings=settings, hardware={"gpu_count": gpus})


def test_a_split_this_model_takes_is_kept_as_published(world, monkeypatch, llama3b_arch):
    import rigtune.backends.vllm as vl

    few_heads = llama3b_arch.model_copy(update={"num_kv_heads": 2})
    monkeypatch.setattr(vl, "load_arch", lambda spec, token=None: few_heads)
    world.hw = _machine(gpus=4)
    split = {"settings": {"tp": 4, "dcp": 2}, "hardware": {"gpu_count": 4}}
    ready = _check(world, **split)
    assert (ready.profile.config.dcp, ready.profile.layout) == (2, "tp")
    assert ready.profile.split_vram_bytes == [80 * GiB] * 4  # what serving it later is checked against
    world.hw.gpus[3].vram_free_bytes = 2 * GiB
    assert "cannot verify fit on GPU 3" in _refused(world, **split)
    world.hw.gpus[3].vram_free_bytes = 79 * GiB
    world.hw.backends["vllm"] = world.hw.backends["vllm"].model_copy(update={"version": "0.34.0"})
    assert "DCP requires a verified engine version" in _refused(world, **split)


# --------------------------------------------------------------------------- the user's own command


def test_the_users_command_is_the_rival_on_the_same_commit(world):
    ready = _check(world, f"vllm serve {MODEL} --max-model-len 16384 --max-num-seqs 32 --api-key hunter2")
    assert (ready.rival.ctx, ready.rival.batch, ready.rival_name) == (16384, 32, "your command")
    assert "hunter2" not in str(ready)
    other = _check(world, f"python -m sglang.launch_server --model-path {MODEL} --context-length 16384")
    assert other.rival.backend == "sglang" and other.prepared["sglang"].spec.revision == SHA_MODEL


@pytest.mark.parametrize("command, said", [
    ("vllm serve org/other", f"--against serves org/other, and this pick serves {MODEL}"),
    (f"vllm serve {MODEL} --revision {'d' * 40}", "--against pins another commit of the model than the pick"),
])
def test_a_command_that_is_not_comparable_is_refused(world, command, said):
    assert said in _refused(world, command)


def test_a_command_for_an_engine_not_installed_is_refused(world):
    world.hw.backends["sglang"] = world.hw.backends["sglang"].model_copy(update={"available": False})
    assert "SGLang, which is not installed here" in _refused(world, f"sglang serve --model-path {MODEL}")


def test_a_command_is_read_before_the_hub_is_asked():
    assert pulled.against_problem(f"vllm serve {MODEL}") is None
    trusting = pulled.against_problem(f"vllm serve {MODEL} --trust-remote-code")
    assert "never runs a model repository's own code" in trusting
    assert pulled.against_problem("recipe") and "hunter2" not in pulled.against_problem("ollama run hunter2")


# --------------------------------------------------------------------------- measuring, and who won


def _measured(world, against=None, repeats=2, **overrides):
    from rigtune.calibrate.objectives import Constraints

    ready = _check(world, against, **overrides)
    cons = Constraints(ttft_ceiling_ms=500, tpot_ceiling_ms=100)
    result = pulled.measure(ready, cons, repeats)
    won, said = pulled.outcome(ready, result, repeats)
    return SimpleNamespace(ready=ready, cons=cons, result=result, won=won, said="\n".join(said))


def test_the_pick_and_the_stock_set_up_are_measured_in_turn_on_the_same_workload(world):
    got = _measured(world)
    assert world.stages == ["compare:rigtune", "compare:vllm-default", "compare:vllm-default", "compare:rigtune"]
    assert [r.label for r in got.result.rows] == ["rigtune", "vllm-default"]
    assert len(world.built) == 1 and world.built[0]["workload"] is got.ready.workload and world.built[0]["answers"]
    assert got.won and "recommended: the pick was faster than the stock vLLM set-up (+74.5%)" in got.said
    assert "the pick: 1136.0 tok/s at 8 users, first token p95 142 ms, 7.0 ms a token" in got.said
    assert "2 runs each are few" in got.said and "not graded" in got.said


def test_only_the_users_own_command_is_measured_beside_the_pick(world):
    got = _measured(world, f"vllm serve {MODEL} --max-model-len 16384 --max-num-seqs 32")
    assert set(world.stages) == {"compare:rigtune", "compare:yours"}
    assert {c.ctx for c in world.launched} == {32768, 16384}
    assert got.won and "faster than your command" in got.said


@pytest.mark.parametrize("pick, other, said", [
    ([651, 655], [1136, 1140], "the stock vLLM set-up was faster: the pick gave -42.7% tok/s. "),
    ([651, 660], [655, 659], "the stock vLLM set-up was faster: the pick gave -0.6% tok/s, within the noise"),
    ([700, 900], [651, 750], "no faster than the stock vLLM set-up by more than the noise between runs (+7.5%)"),
    ([660, 661], [651, 652], "no faster than the stock vLLM set-up by more than the noise between runs (+1.4%)"),
    ("CUDA out of memory\nmore", [651, 655], "the pick did not run here: CUDA out of memory. "),
])
def test_a_pick_that_does_not_clearly_win_is_not_recommended(world, pick, other, said):
    world.speeds = {"rigtune": pick, "other": other}
    got = _measured(world)
    assert not got.won and said in got.said and "Nothing was saved; keep what you serve with now" in got.said


def test_a_pick_over_the_limits_is_not_recommended_however_fast(world):
    world.more["rigtune"] = {"ttft_p95_ms": 900, "ttft_ms": 800}
    got = _measured(world)
    assert not got.won and "the pick met your limits in 0 of 2 runs" in got.said and "(over the limits)" in got.said


def _saved(got) -> Profile:
    path = pulled.save(got.ready, got.result, got.cons, 2, 1.0)
    return Profile.model_validate_json(path.read_text(encoding="utf-8"))


def _second_run_dies(world, monkeypatch, row: str) -> None:
    real = world.trial

    def flaky(cfg, stage, replicas=1):
        res = real(cfg, stage, replicas)
        if stage == row and world.stages.count(stage) == 2:
            return TrialResult(config=cfg, stage=stage, metrics=TrialMetrics(), launched=False, error="\x1b[2Jdied")
        return res

    monkeypatch.setattr(world, "trial", flaky)


def test_a_command_that_does_not_run_recommends_nothing(world):
    """A mistyped flag is passed to the engine, which refuses it: that says nothing of the pick."""
    world.speeds["other"] = "\x1b[2Junrecognized arguments: --gpu-memory-utilisation\nmore"
    got = _measured(world, f"vllm serve {MODEL}")
    assert not got.won and "not recommended: your command did not run here (" in got.said
    assert "--gpu-memory-utilisation), so there" in got.said and "correct the command" in got.said
    assert "Nothing was saved" in got.said and "\x1b" not in got.said


def test_a_pick_whose_stock_rival_does_not_run_here_is_recommended_with_nothing_to_compare(world):
    world.speeds["other"] = "\x1b[2Jcould not bind\nmore"
    got = _measured(world)
    assert got.won and "recommended: the stock vLLM set-up did not run here (" in got.said
    assert "could not bind), so there was nothing to compare the pick with" in got.said
    assert "\x1b" not in got.said and "keep" not in got.said
    saved = _saved(got)
    assert [t.stage for t in saved.calibration_table] == ["pull"] and "which did not run" in saved.notes[1]


def test_a_pick_that_alone_meets_the_limits_is_recommended(world):
    world.more["other"] = {"ttft_p95_ms": 900, "ttft_ms": 800}
    world.speeds["other"] = [2000.0, 2010.0]  # however fast it is past them
    got = _measured(world)
    assert got.won and "the pick is the only one that meets your limits: the stock vLLM set-up missed them" in got.said
    saved = _saved(got)
    assert "over the limits" in saved.notes[1]
    world.more["rigtune"] = {"answers": AnswerStats(answers=16, mean_tokens=20, finish_reasons={"stop": 16})}
    assert not _measured(world).won  # its answers became much shorter


def test_a_rival_that_failed_one_run_settles_nothing(world, monkeypatch):
    _second_run_dies(world, monkeypatch, "compare:vllm-default")
    got = _measured(world)
    assert not got.won and "the stock vLLM set-up failed 1 of its 2 runs (\\x1b[2Jdied)" in got.said
    assert "\x1b" not in got.said and "run this again with --repeats 3" in got.said


def test_one_failed_run_of_the_pick_is_enough_not_to_recommend_it(world, monkeypatch):
    _second_run_dies(world, monkeypatch, "compare:rigtune")
    got = _measured(world)
    assert not got.won and "the pick met your limits in 1 of 2 runs" in got.said and "1136.0, failed" in got.said


@pytest.mark.parametrize("against", [None, f"sglang serve --model-path {MODEL} --context-length 16384"])
def test_a_pick_that_answers_differently_is_not_recommended(world, against):
    looping = AnswerStats(answers=16, mean_tokens=128, finish_reasons={"length": 16}, judged_for_repetition=16,
                          looping_answers=12, repeated_4gram_share=0.9)
    world.more["rigtune"] = {"answers": looping}
    got = _measured(world, against)
    name = "your command" if against else "the stock vLLM set-up"
    assert not got.won and "look like loops" in got.said and f"on the same prompts as {name}" in got.said
    assert "vllm-default" not in got.said


def test_a_replicas_pick_is_measured_through_its_balancer_and_says_how_many_gpus(world):
    world.hw = _machine(gpus=2)
    got = _measured(world, settings={"replicas": 2}, hardware={"gpu_count": 2})
    assert "on 2 GPU(s)" in got.said.splitlines()[0] and "on 1 GPU(s)" in got.said.splitlines()[1]
    assert not got.won  # 568 tok/s a GPU against 651


@pytest.mark.parametrize("pick, won, said", [
    ([2800, 2820], True, "(+330.1%, and 700.0 tok/s a GPU on 4 GPUs against 651.0 on 1)"),
    ([700, 705], False, "faster than the stock vLLM set-up (+7.5%) only because it uses more GPUs: 175.0 tok/s a GPU "
                        "on 4 GPUs against 651.0 on 1"),
    ([2610, 2640], False, "only because it uses more GPUs: 652.5 tok/s a GPU on 4 GPUs against 651.0 on 1"),
])
def test_more_gpus_alone_never_win(world, pick, won, said):
    world.hw = _machine(gpus=4)
    world.speeds["rigtune"] = pick
    got = _measured(world, settings={"replicas": 4}, hardware={"gpu_count": 4})
    assert got.won is won and said in got.said


@pytest.mark.parametrize("settings, against, said", [
    ({"quant": "fp8"}, f"vllm serve {MODEL}", "in every run, at fp8, against your bf16; "),
    ({"quant": "fp8"}, None, "in every run, at fp8, against the stock vLLM set-up's bf16; "),
    ({"kv_dtype": "fp8"}, f"vllm serve {MODEL}", "in every run, with its KV cache at fp8, against your 16-bit one; "),
    ({"quant": "fp8", "kv_dtype": "fp8"}, f"vllm serve {MODEL} --quantization fp8",
     "in every run, with its KV cache at fp8, against your 16-bit one; "),
    ({}, f"vllm serve {MODEL} --quantization fp8 --kv-cache-dtype fp8", "in every run. "),
])
def test_a_lower_precision_is_named_beside_the_rivals(world, settings, against, said):
    gpu = {"name": "NVIDIA H100 80GB HBM3", "compute_capability": (9, 0)}
    world.hw.gpus = [world.hw.gpus[0].model_copy(update=gpu)]
    world.speeds = {"rigtune": [1136.0, 1140.0, 1138.0], "other": [651.0, 655.0, 653.0]}
    got = _measured(world, against, repeats=3, settings=settings,
                    hardware={"gpu_name": gpu["name"], "compute_capability": [9, 0]})
    assert got.won and said in got.said
    assert "ts answers were not graded: rigtune compare --check-answers does that" in got.said
    assert (" at fp8" in got.said) is bool(settings)


def test_precisions_are_ordered_by_their_bits():
    by_bits = {16: ["bf16", "fp16", "auto"], 8: ["fp8", "fp8_e5m2", "int8_per_token_head", "w8a8", "ckpt-fp8", "Q8_0"],
               4: ["awq", "gptq", "ckpt-nvfp4", "ckpt-mxfp4", "ckpt-w4a16", "Q4_K_M"], 32: ["fp32"]}
    assert [(q, b) for b, qs in by_bits.items() for q in qs if pulled._bits(q) != b] == []


def test_a_level_rigtune_doubts_is_said_with_the_numbers(world):
    world.more["other"] = {"client_bound": True}
    said = _measured(world).said
    assert "the stock vLLM set-up (over 2 run(s)): 6 level(s) paced by the load generator" in said


def test_the_estimate_is_said_for_the_runs_asked_for(world):
    ready = _check(world)
    said = pulled.estimate_line(ready, 2)
    assert said.startswith("4 runs, each an engine start and its requests: roughly 6 to 16 minutes")
    assert pulled.estimate_line(ready, 3).startswith("6 runs")


# --------------------------------------------------------------------------- keeping one that won


def test_a_winner_is_saved_with_what_was_measured_here_and_where_it_came_from(world):
    got = _measured(world)
    path = pulled.save(got.ready, got.result, got.cons, 2, 60.0)
    p, source = Profile.model_validate_json(path.read_text(encoding="utf-8")), got.ready.pulled
    assert p.hardware == world.hw and p.model_revision == SHA_MODEL and p.prepared.spec.revision == SHA_MODEL
    assert [(t.stage, t.metrics.tok_s) for t in p.calibration_table] == [("pull", 1136.0), ("baseline", 651.0)]
    assert p.served_concurrency == 8 and p.calibration_trials == 4
    assert p.notes[0] == f"pulled from {REPO}:a100@{source.commit}, sha256 {source.sha256}"
    assert "1136.0 tok/s against 651.0" in p.notes[1]
    assert p.workload_spec["ttft_ceiling_ms"] == 500 and p.calibration_constraints["ttft_ceiling_ms"] == 500
    assert cache.portable_problems(p, world.hw) == ([], [])
    assert pulled.serve_command(p, path).startswith(f"rigtune serve {MODEL} --profile ") and str(path) in (
        pulled.serve_command(p, path))


def test_a_saved_pull_never_takes_a_calibrated_profiles_place(world):
    from rigtune.calibrate.objectives import Constraints
    from rigtune.models import ModelSpec
    from rigtune.pipeline import SearchOptions

    got = _measured(world)
    options = SearchOptions().key("balanced", got.cons, got.ready.workload)
    for revision in (None, SHA_MODEL):
        calibrated = got.ready.profile.model_copy(deep=True)
        calibrated.options, calibrated.notes = options, ["calibrated"]
        calibrated.prepared.spec = ModelSpec(hf_id=MODEL, revision=revision)
        kept = cache.save(calibrated)
        before = kept.read_bytes()
        path = pulled.save(got.ready, got.result, Constraints(ttft_ceiling_ms=500, tpot_ceiling_ms=100), 2, 60.0)
        assert path != kept and kept.read_bytes() == before
        found = cache.load(world.hw, ModelSpec(hf_id=MODEL, revision=revision), "balanced", options=options)
        assert found is not None and found.notes == ["calibrated"]
        kept.unlink()
        assert cache.load(world.hw, ModelSpec(hf_id=MODEL, revision=revision), "balanced", options=options) is None


NAMED = [["profiles", "--trace", "qwen3-8b"], ["tradeoffs", "qwen3-8b"], ["explain", "qwen3-8b"],
         ["ledger", "verify", "qwen3-8b"], ["bundle", "export", "qwen3-8b", "--out", "OUT"]]


@pytest.fixture
def two_profiles(world):
    """A pulled profile, and a calibrated one that sorts after it."""
    got = _measured(world)
    path = pulled.save(got.ready, got.result, got.cons, 2, 60.0)
    other = got.ready.profile.model_copy(deep=True)
    other.options, other.notes = {"ttft": "p95"}, ["doctor: calibrated here"]
    other.calibration_table = [TrialResult(config=other.config, stage="grid", metrics=_level(8, 700))]
    return SimpleNamespace(pulled=path, calibrated=cache.save(other))


@pytest.mark.parametrize("args", NAMED, ids=lambda a: a[0])
def test_a_pulled_profile_is_never_found_by_name_beside_a_calibrated_one(two_profiles, tmp_path, monkeypatch, args):
    import rigtune.bundle as bundle
    import rigtune.explain as explain
    import rigtune.ledger as ledger
    import rigtune.searchview as searchview
    import rigtune.tradeoff as tradeoff

    used = []

    def took(p, *a, **k):
        used.append(p)
        raise ValueError("seen")

    assert two_profiles.pulled.name < two_profiles.calibrated.name
    monkeypatch.setattr(bundle, "export", took)
    monkeypatch.setattr(explain, "explain", took)
    monkeypatch.setattr(ledger, "verify", took)
    monkeypatch.setattr(cli, "_ledger_root", lambda: tmp_path)
    monkeypatch.setattr(tradeoff, "profile_constraints", took)
    monkeypatch.setattr(searchview.SearchView, "from_trials", lambda table, *a, **k: took(SimpleNamespace(
        options={t.stage: t for t in table})))
    res = runner.invoke(cli.app, [str(tmp_path / "x.tar") if a == "OUT" else a for a in args], env=WIDE)
    assert str(res.exception) == "seen", res.output
    assert len(used) == 1 and not {"pulled", "pull"} & set(used[0].options)


@pytest.mark.parametrize("args", NAMED, ids=lambda a: a[0])
def test_a_pulled_profile_alone_is_named_by_its_file_only(two_profiles, tmp_path, args):
    two_profiles.calibrated.unlink()
    res = runner.invoke(cli.app, [str(tmp_path / "x.tar") if a == "OUT" else a for a in args], env=WIDE)
    said = res.output.replace("\n", "")
    assert res.exit_code == 2 and not (tmp_path / "x.tar").exists()
    assert f"was not calibrated here: pulled from {REPO}:a100@" in said and str(two_profiles.pulled) in said


def test_exporting_a_pulled_pick_by_its_file_says_whose_it_is(two_profiles, tmp_path):
    for path, theirs in ((two_profiles.pulled, True), (two_profiles.calibrated, False)):
        out = str(tmp_path / f"{theirs}.tar")
        res = runner.invoke(cli.app, ["bundle", "export", str(path), "--out", out], env=WIDE)
        assert res.exit_code == 0, res.output
        assert (f"somebody else's published set-up, pulled from {REPO}:a100@" in res.output) is theirs


def test_pulled_profiles_are_told_apart_where_they_are_listed_and_explained(two_profiles):
    res = runner.invoke(cli.app, ["profiles"], env=WIDE)
    assert res.output.count("balanced (pulled)") == 1
    res = runner.invoke(cli.app, ["explain", str(two_profiles.pulled)], env=WIDE)
    assert res.exit_code == 0 and f"pulled from {REPO}:a100@" in res.output and "651.0" in res.output


# --------------------------------------------------------------------------- the commands


@pytest.mark.parametrize("args, stdin", [
    (["search", MODEL], None), (["search", "--limit", "1", "--all-hardware", MODEL], None),
    (["search", "--help"], None), (["search", "no/such"], None), (["search"], None), (["push", "--help"], None),
    (["push", "alice/mine:a100", "--profile", "PROFILE", "--title", "a title"], "n\n"),
    (["push", "alice/mine:a100", "--profile", "PROFILE", "--title=a title"], "y\n"),
    (["push", "alice/mine:a100", "--profile", "missing.json"], None)])
def test_search_and_push_are_the_hubs_own_commands(world, tmp_path, args, stdin):
    from tests.test_hub_cli import _profile

    world.publish()
    (tmp_path / "p.json").write_text(_profile().model_dump_json(), encoding="utf-8")
    args = [str(tmp_path / "p.json") if a == "PROFILE" else a for a in args]
    seen = []
    for app in (hub_app, cli.app):
        world.hub.sealed = args[0] == "search"
        world.hub.repos.pop("alice/mine", None)
        res = runner.invoke(app, args, input=stdin, env=WIDE, prog_name="rigtune")
        seen.append((res.exit_code, re.sub(r"commit/\w+", "commit/X", res.output), list(world.hub.repos)))
    assert seen[0] == seen[1]


def test_a_winning_pull_says_what_it_measured_saves_it_and_how_to_serve_it(world):
    res = world.invoke(world.publish())
    assert res.exit_code == 0, res.output
    path = next((cache.profiles_dir()).glob("*/*/*.json"))
    flat = res.output.replace("\n", "")
    assert flat.index("reported by alice") < flat.index("4 runs, each an engine start") < flat.index("recommended:")
    assert f"rigtune serve {MODEL} --profile" in flat and str(path) in flat
    assert "nothing is served until you run" in flat
    assert world.downloads == [(MODEL, SHA_MODEL)] and "pulled-" in path.name
    assert world.hub.sealed  # and nothing was uploaded


def test_the_saved_pick_is_what_rigtune_serve_takes(world, monkeypatch):
    import rigtune.serve as serve

    world.invoke(world.publish())
    path = next((cache.profiles_dir()).glob("*/*/*.json"))
    served = []

    class Stop(Exception):
        pass

    def supervisor(be, cfg, pm, **kw):
        served.append((cfg, pm.spec.revision))
        raise Stop

    monkeypatch.setattr(serve, "Supervisor", supervisor)
    res = runner.invoke(cli.app, ["serve", MODEL, "--profile", str(path)], env=WIDE)
    assert isinstance(res.exception, Stop), res.output
    assert served == [(world.launched[0], SHA_MODEL)] and "not served here" not in res.output


def test_a_losing_pull_saves_nothing_and_keeps_the_users_command(world):
    world.speeds = {"rigtune": [500.0, 505.0], "other": [651.0, 655.0]}
    res = world.invoke(world.publish(), "--against", f"vllm serve {MODEL} --max-model-len 16384 --hf-token hf_hunter2")
    assert res.exit_code == 1
    assert "not recommended: your command was faster" in res.output and "keep your command" in res.output
    assert not list(cache.profiles_dir().glob("*/*/*.json")) and "rigtune serve" not in res.output
    assert "hunter2" not in res.output


def test_a_refused_pull_launches_and_downloads_nothing(world):
    res = world.invoke(world.publish(settings={"replicas": 2}, hardware={"gpu_count": 2}))
    assert res.exit_code == 1 and "this machine has 1 GPU(s), too few to run it as published" in res.output
    assert not world.stages and not world.downloads


def test_check_only_stops_before_any_download_or_launch(world):
    res = world.invoke(world.publish(), "--check-only")
    assert res.exit_code == 0 and "passed every check" in res.output
    assert not world.stages and not world.downloads and not list(cache.profiles_dir().glob("*/*/*.json"))


def test_the_facts_are_those_the_hubs_own_pull_prints(world, monkeypatch, tmp_path):
    _draft_files(monkeypatch)
    world.publish(f"{REPO}:old", engine={"version": "0.32.0"})
    ref = world.publish(title="fast [bold]one[/bold]", settings={
        "spec_decode": f"draft:{DRAFT}:4", "spec_revision": SHA_DRAFT})
    for asked in (ref, MODEL):
        theirs = runner.invoke(hub_app, ["pull", asked, "--output", str(tmp_path / "a.json")], env=WIDE)
        mine = world.invoke(asked, "--check-only", "--output", str(tmp_path / "a.json"))
        assert theirs.exit_code == mine.exit_code == 0, mine.output
        *said, note = theirs.output.splitlines()
        assert note.startswith("Note: rigtune never serves") and said == mine.output.splitlines()[:len(said)]
    assert "fast [bold]one[/bold]" in mine.output


def test_picks_passed_over_are_said_as_the_hub_says_them(world):
    world.publish("mallory/rigtune-qwen:a100")
    world.publish("alice/rigtune-qwen:b200")
    found = pull(MODEL, world.hw, world.hub)
    said = pulled.facts(dataclasses.replace(found, skipped=(("x/y:z@1", "[red]not[/red] on main"),)))
    assert "skipped:  1 higher-ranked pick(s) passed over:" in said
    assert "           - x/y:z@1: [red]not[/red] on main" in said


@pytest.mark.parametrize("args, said", [
    (["--objective", "latency"], "decided on tokens per second"),
    (["--optimise", "ttft_p95_ms"], "decided on tokens per second"),
    (["--against", f"vllm serve {MODEL} --trust-remote-code"], "never runs a model repository's own code"),
    (["--repeats", "1"], "--repeats"),
    (["--workload", "nope"], "workload must be one of"),
])
def test_options_that_cannot_decide_a_pull_fail_before_the_hub_is_asked(world, monkeypatch, args, said):
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: pytest.fail("the Hub was asked"))
    res = world.invoke(f"{REPO}:a100", *args)
    assert res.exit_code == 2 and said in re.sub(r"[│\n ]+", " ", res.output)


def test_the_users_limits_decide_who_met_them(world):
    res = world.invoke(world.publish(), "--limit", "ttft_p95_ms<=100")
    assert res.exit_code == 1 and "the pick met your limits in 0 of 2 runs" in res.output


@pytest.mark.parametrize("args, ceiling", [(["--ttft-ceiling", "800"], 800),
                                           (["--optimise", "tok_s", "--limit", "tok_s>=10"], None)])
def test_the_saved_profile_holds_the_limits_it_won_under(world, args, ceiling):
    assert world.invoke(world.publish(), *args).exit_code == 0
    saved = Profile.model_validate_json(next(cache.profiles_dir().glob("*/*/*.json")).read_text(encoding="utf-8"))
    assert saved.workload_spec["ttft_ceiling_ms"] == ceiling and saved.calibration_constraints


def test_the_users_prompts_are_what_both_are_sent(world, tmp_path):
    prompts = tmp_path / "p.jsonl"
    prompts.write_text("".join(json.dumps({"prompt": f"question {i}"}) + "\n" for i in range(64)), encoding="utf-8")
    res = world.invoke(world.publish(), "--workload-file", str(prompts), "--repeats", "3")
    assert res.exit_code == 0, res.output
    assert world.built[0]["workload"].source.endswith("p.jsonl") and len(world.stages) == 6
    assert "--repeats 3 is firmer" not in res.output


@pytest.mark.parametrize("row", ["rigtune", "other"])
def test_an_engines_words_are_shown_without_control_codes_or_markup(world, row):
    world.speeds[row] = "\x1b[2Jpwned [bold]loud[/bold]"
    res = world.invoke(world.publish())
    assert "\x1b" not in res.output and "pwned [bold]loud[/bold]" in res.output


def test_a_hub_error_is_one_plain_line(world):
    res = world.invoke("nobody/none:tag")
    assert res.exit_code == 1 and "Traceback" not in res.output and "was not found" in res.output


def test_rigtune_starts_without_loading_the_hub():
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", "import sys, rigtune.cli; print('rigtune.hub' in sys.modules)"],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


def test_the_pick_is_measured_with_the_memory_fraction_it_is_served_with(world, monkeypatch):
    import rigtune.layout as L

    seen = []
    monkeypatch.setattr(L, "apply_replay_fraction", lambda profile, hw=None: seen.append(profile.config.key()))
    got = _measured(world)
    assert seen == [got.ready.profile.config.key()]
