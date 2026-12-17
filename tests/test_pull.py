"""`rigtune pull`: a published set-up checked, then measured beside the user's own command, on fakes: no network, no GPU,
no Hugging Face account."""

from __future__ import annotations

import importlib
import json

import pytest
from typer.testing import CliRunner

from rigtune import cli, hardware, pairing, pulled
from rigtune.calibrate.workload import get_workload
from rigtune.hub import FakeHub, config_of, pull, push
from rigtune.models import AnswerStats, TrialMetrics, TrialResult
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
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo, **kw: w.downloads.append((repo, kw["revision"])))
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
        return estimate(world.hw, r.profile.prepared, r.profile.config, get_backend("vllm").memory_model(world.hw)).weights

    assert weights(ready) - weights(_check(world)) == 2 * GiB  # its 1 Gi parameters in bf16


def test_a_block_drafter_is_planned_by_its_own_config_at_that_commit(world, monkeypatch):
    config = {"block_size": 8, "num_key_value_heads": 8, "num_attention_heads": 32, "hidden_size": 4096, "head_dim": 128,
              "num_hidden_layers": 5}
    _draft_files(monkeypatch, config=config)
    settings = {"spec_decode": f"dflash:{DRAFT}:7", "spec_revision": SHA_DRAFT, "ctx": 8192}
    ready = _check(world, settings=settings)
    pm = ready.profile.prepared
    assert pm.spec_revisions == {DRAFT: SHA_DRAFT} and pm.spec_bytes[DRAFT] == 2 * GiB
    assert pm.spec_facts[DRAFT]["lookahead"] == 8
    assert "would let vLLM run only 32 of batch 64" in _refused(world, settings={**settings, "prefill_budget": 256})
    _draft_files(monkeypatch, config={})
    assert "states no block size" in _refused(world, settings=settings)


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
    (79, {"ctx": 131072, "batch": 256}, "it does not fit GPU 0 (NVIDIA A100-SXM4-80GB): the plan needs "),
    (40, {"gpu_memory_utilization": 0.9, "ctx": 4096, "batch": 16}, "it reserves more of GPU 0"),
    (79, {"ctx": 200_000, "batch": 1}, "its context of 200,000 tokens is past the model's own 131,072"),
    (79, {"quant": "ckpt-fp8"}, "cannot load this model at ckpt-fp8 here"),
    (79, {"kernels": "attn=TRITON_ATTN"}, "which kernel settings this engine takes"),
])
def test_what_a_launch_here_would_meet_is_refused_first(world, free, settings, said):
    world.hw = _machine(free=free)
    assert said in _refused(world, settings=settings)
    assert not world.launched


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
    said = _refused(world, settings={"replicas": 2}, hardware={"gpu_count": 2})
    assert said == "it runs 2 engines of 1 GPU(s) each, and this machine has 1 NVIDIA GPU(s)"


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
    assert "never runs a model repository's own code" in pulled.against_problem(f"vllm serve {MODEL} --trust-remote-code")
    assert pulled.against_problem("recipe") and "hunter2" not in pulled.against_problem("ollama run hunter2")
