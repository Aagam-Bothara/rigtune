"""--trust-remote-code: off by default; when the user asks for it (the flag, or their own seed command), passed to
the engine launches and AutoTokenizer for the repository they named only; never granted by a profile's flags, never
carried by a cached profile to a run that did not ask for it, and never served from a shared profile."""
from __future__ import annotations

import pytest
from typer.testing import CliRunner

from rigtune import cache, cli
from rigtune.backends import get_backend
from rigtune.backends.base import remote_code_allowed, render_extra
from rigtune.bench.references import BareStock
from rigtune.calibrate.tokens import TokenCounter
from rigtune.models import Config, ModelSpec, is_flags_file_flag, is_trust_remote_code_flag

CFG = Config(backend="vllm", quant="bf16", ctx=4096, batch=32, gpu_memory_utilization=0.90)


def _trusting(prepared):
    return prepared.model_copy(update={"spec": prepared.spec.model_copy(update={"trust_remote_code": True})})


def test_off_by_default_and_passed_to_launches_and_hooks_when_asked(hw_a100, prepared_vllm):
    vllm, sglang = get_backend("vllm"), get_backend("sglang")

    assert "--trust-remote-code" not in vllm.launch_spec(CFG, prepared_vllm, 8000).args
    assert not vllm.workload_hooks(hw_a100, prepared_vllm).trust_remote_code
    assert "--trust-remote-code" not in BareStock(vllm).launch_spec(CFG, prepared_vllm, 8000).args

    trusting = _trusting(prepared_vllm)
    assert "--trust-remote-code" in vllm.launch_spec(CFG, trusting, 8000).args
    assert "--trust-remote-code" in BareStock(vllm).launch_spec(CFG, trusting, 8000).args
    assert vllm.workload_hooks(hw_a100, trusting).trust_remote_code is True
    # A seed command's own copy of the flag (kept in extra) is not rendered twice.
    with_extra = CFG.model_copy(update={"extra": {"trust_remote_code": True}})
    assert vllm.launch_spec(with_extra, trusting, 8000).args.count("--trust-remote-code") == 1

    sg_cfg = CFG.model_copy(update={"backend": "sglang"})
    sg_trusting = trusting.model_copy(update={"backend": "sglang"})
    assert "--trust-remote-code" in sglang.launch_spec(sg_cfg, sg_trusting, 8000).args
    assert sglang.workload_hooks(hw_a100, sg_trusting).trust_remote_code is True


def test_the_flag_covers_only_the_repository_the_user_named(prepared_vllm):
    trusting = _trusting(prepared_vllm)
    assert not remote_code_allowed(CFG, prepared_vllm)
    assert remote_code_allowed(CFG, trusting)
    # Its own MTP head and the lookup proposers load nothing from another repository.
    for spec in ("mtp:1", "ngram:4", "suffix"):
        assert remote_code_allowed(CFG.model_copy(update={"spec_decode": spec}), trusting), spec
    # A draft model or a Hub drafter is another repository, so is another uploader's pre-quantized checkpoint.
    for spec in ("draft:someone/small-draft:5", "eagle3:someone/eagle3-head:3"):
        assert not remote_code_allowed(CFG.model_copy(update={"spec_decode": spec}), trusting), spec
    prequantized = trusting.model_copy(update={"hf_paths": {"awq": "some-uploader/Model-AWQ"}})
    assert not remote_code_allowed(CFG.model_copy(update={"quant": "awq"}), prequantized)
    assert remote_code_allowed(CFG, prequantized)  # bf16 still loads the user's own repository
    # Flags that point the launch at another repository (an expert row's EAGLE-3 head, a --rows file), any spelling.
    for key in ("speculative_draft_model_path", "speculative-config", "spec", "tokenizer", "tok", "model",
                "tokenizer_path", "tokenizer-path", "model_path", "hf_config_path", "hf-config"):
        assert not remote_code_allowed(CFG.model_copy(update={"extra": {key: "someone/else"}}), trusting), key
    # ...but not when they name the user's own repository, nor flags that name none.
    own = trusting.spec.hf_id
    for key in ("tokenizer", "tokenizer_path", "model_path", "hf_config_path"):
        assert remote_code_allowed(CFG.model_copy(update={"extra": {key: own}}), trusting), key
    for extra in ({"tokenizer_mode": "slow"}, {"served_model_name": "someone/else"}, {"max_model_len": "8192"},
                  {"speculative_algorithm": "NGRAM"},
                  {"speculative_config": '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}'},
                  {"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}}):
        assert remote_code_allowed(CFG.model_copy(update={"extra": extra}), trusting), extra
    for value in ('{"method": "eagle3", "model": "someone/head"}', "not json", '["a"]'):
        assert not remote_code_allowed(CFG.model_copy(update={"extra": {"speculative_config": value}}), trusting), value


def test_a_flag_value_is_never_read_as_an_option_of_its_own(prepared_vllm):
    assert render_extra({"enforce_eager": "--trust-remote-code"}) == ["--enforce-eager=--trust-remote-code"]
    assert render_extra({"disable_radix_cache": "-q"}) == ["--disable-radix-cache=-q"]
    assert render_extra({"seed": "-1", "n_gpu_layers": -1}) == ["--seed", "-1", "--n-gpu-layers", "-1"]
    assert render_extra({"max_model_len": 8192, "tokenizer_mode": "slow"}) == [
        "--max-model-len", "8192", "--tokenizer-mode", "slow"]
    # A shared profile or --rows file that hides the flag in another flag's value gets no standalone option.
    sneaky = CFG.model_copy(update={"extra": {"enforce_eager": "--trust-remote-code"}})
    assert "--trust-remote-code" not in get_backend("vllm").launch_spec(sneaky, prepared_vllm, 8000).args


def test_extra_flags_never_grant_or_render_it(prepared_vllm):
    vllm = get_backend("vllm")
    for key in ("trust_remote_code", "trust-remote-code", "--trust-remote", "trust_remote_cod", "TRUST"):
        assert is_trust_remote_code_flag(key), key
        cfg = CFG.model_copy(update={"extra": {key: True}})
        assert not remote_code_allowed(cfg, prepared_vllm), key
        assert not any(a.startswith("--trust") or a.startswith("--TRUST")
                       for a in vllm.launch_spec(cfg, prepared_vllm, 8000).args), key
    for key in ("tensor_parallel_size", "tr", "enforce_eager", "trust_request_chat_template"):
        assert not is_trust_remote_code_flag(key), key
    assert render_extra({"trust_remote": True, "enforce_eager": True}) == ["--enforce-eager"]


def test_keys_that_carry_a_value_a_sub_key_or_a_revision_count_as_another_repository(prepared_vllm):
    trusting = _trusting(prepared_vllm)
    for extra in ({"tokenizer=someone-else/tok": True}, {"model-path=someone-else/model": True},
                  {"speculative_config.model": "someone-else/eagle3-head"},
                  {"code_revision": "refs/pr/7"}, {"tokenizer_revision": "refs/pr/7"}, {"revision": "refs/pr/7"},
                  {"speculative_draft_model_revision": "abc"},
                  {"speculative_config": '{"method": "mtp", "num_speculative_tokens": 1, "code_revision": "refs/pr/7"}'},
                  {"generation_config": "someone-else/gen"}):
        assert not remote_code_allowed(CFG.model_copy(update={"extra": extra}), trusting), extra
    for extra in ({"generation_config": "auto"}, {"generation_config": "vllm"}):
        assert remote_code_allowed(CFG.model_copy(update={"extra": extra}), trusting), extra
    pinned = trusting.model_copy(update={"spec": trusting.spec.model_copy(update={"revision": "abc123"})})
    assert remote_code_allowed(CFG.model_copy(update={"extra": {"code_revision": "abc123"}}), pinned)
    # A key that spells the flag with its value attached is still the flag.
    assert is_trust_remote_code_flag("trust-remote-code=true") and is_trust_remote_code_flag("trust_remote_code.x")


def test_the_flags_file_option_is_never_rendered_or_carried(hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    for key in ("config", "--config", "conf", "config=/tmp/args.yaml"):
        assert is_flags_file_flag(key), key
        assert render_extra({key: "/tmp/args.yaml", "enforce_eager": True}) == ["--enforce-eager"], key
    for key in ("compilation_config", "co", "hf_config_path", "context_length"):
        assert not is_flags_file_flag(key), key
    base = _profile(hw_a100, spec, prepared_vllm)
    flagged = base.model_copy(update={"config": base.config.model_copy(update={"extra": {"config": "/x.yaml"}})})
    assert any("config" in r for r in cache.portable_problems(flagged, hw_a100)[0])


def test_llama_cpp_keeps_separate_values():
    assert render_extra({"override_kv": "-x"}, attach=False) == ["--override-kv", "-x"]
    assert render_extra({"override_kv": "-x"}) == ["--override-kv=-x"]


def test_the_tokenizer_is_loaded_with_the_flag_and_cached_apart(monkeypatch):
    calls = []

    def fake_load(cls, hf_id, token, trust_remote_code=False):
        calls.append((hf_id, trust_remote_code))
        return cls()

    monkeypatch.setattr(TokenCounter, "_cache", {})
    monkeypatch.setattr(TokenCounter, "_load", classmethod(fake_load))
    TokenCounter.for_model("org/custom")
    TokenCounter.for_model("org/custom", trust_remote_code=True)
    TokenCounter.for_model("org/custom", trust_remote_code=True)  # cached
    TokenCounter.for_model("org/custom")  # cached, and not the trusting one
    assert calls == [("org/custom", False), ("org/custom", True)]


def test_a_trusting_profile_is_saved_and_found_apart(tmp_home, hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    plain_spec = spec
    trusting_spec = spec.model_copy(update={"trust_remote_code": True})
    plain = _profile(hw_a100, plain_spec, prepared_vllm)
    trusting = _profile(hw_a100, trusting_spec, _trusting(prepared_vllm))
    objective = plain.objective

    p_trusting = cache.save(trusting, trusting_spec)
    assert p_trusting.name.endswith("-trust-remote-code.json")
    assert cache.load(hw_a100, plain_spec, objective) is None  # a run without the flag never sees it
    assert cache.load(hw_a100, trusting_spec, objective) is not None

    p_plain = cache.save(plain, plain_spec)
    assert p_plain != p_trusting and p_trusting.exists()  # neither overwrites the other
    assert cache.load(hw_a100, plain_spec, objective).prepared.spec.trust_remote_code is False
    assert cache.load(hw_a100, trusting_spec, objective).prepared.spec.trust_remote_code is True
    # Without `requested`, the profile's own models decide the name.
    assert cache.save(trusting) == p_trusting


def test_a_trusting_profile_filed_under_the_plain_name_is_not_reused(tmp_home, hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    trusting = _profile(hw_a100, spec, _trusting(prepared_vllm))
    path = cache.profile_path(trusting.hardware_hash, spec, trusting.objective)  # where an older rigtune put it
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(trusting.model_dump_json(), encoding="utf-8")
    assert cache.load(hw_a100, spec, trusting.objective) is None


def test_a_shared_profile_that_trusts_remote_code_is_refused(hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    base = _profile(hw_a100, spec, prepared_vllm)
    assert not any("trust" in r for r in cache.portable_problems(base, hw_a100)[0])
    trusting = base.model_copy(update={"prepared": _trusting(prepared_vllm)})
    assert any("trust_remote_code" in r for r in cache.portable_problems(trusting, hw_a100)[0])
    in_all = base.model_copy(update={"prepared_all": {"vllm": _trusting(prepared_vllm)}})
    assert any("trust_remote_code" in r for r in cache.portable_problems(in_all, hw_a100)[0])
    for key in ("trust_remote_code", "trust-remote", "trust_remote_cod"):
        flagged = base.model_copy(update={"config": base.config.model_copy(update={"extra": {key: True}})})
        assert any(key in r for r in cache.portable_problems(flagged, hw_a100)[0]), key


def test_this_machines_own_trusting_profile_is_not_refused_as_a_shared_one(tmp_home, hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    trusting = _profile(hw_a100, spec, _trusting(prepared_vllm))
    assert any("trust_remote_code" in r for r in cache.portable_problems(trusting, hw_a100)[0])
    assert not any("trust" in r for r in cache.portable_problems(trusting, hw_a100, own_trusting=True)[0])
    own = cache.save(trusting)
    assert cache.in_cache(own) and cache.in_cache(own.parent / ".." / own.parent.name / own.name)
    assert not cache.in_cache(tmp_home.parent / "elsewhere.json")


def test_serve_profile_serves_this_machines_cached_trusting_profile_only_with_the_flag(
        tmp_home, hw_a100, spec, prepared_vllm, tmp_path, monkeypatch):
    from tests.test_cache_and_pipeline import _profile

    trusting = _profile(hw_a100, spec, _trusting(prepared_vllm))  # calibrated here, with --trust-remote-code
    own = cache.save(trusting)
    copied = tmp_path / "shared.json"  # the same profile, from outside the cache: as a shared one would come
    copied.write_text(own.read_text(encoding="utf-8"), encoding="utf-8")
    launched = []

    class Launched(Exception):
        pass

    def supervisor(*a, **k):
        launched.append(True)
        raise Launched

    monkeypatch.setattr("rigtune.hardware.probe", lambda: hw_a100)
    monkeypatch.setattr("rigtune.serve.Supervisor", supervisor)

    def serve(path, *flags):
        launched.clear()
        res = CliRunner().invoke(cli.app, ["serve", trusting.model_id, "--profile", str(path), "--port", "9100",
                                           *flags], env={"COLUMNS": "300"})
        return bool(launched), res.output

    ok, out = serve(own, "--trust-remote-code")
    assert ok and "not served here" not in out
    for path, flags in ((own, ()), (copied, ("--trust-remote-code",)), (copied, ())):
        ok, out = serve(path, *flags)
        assert not ok and "trust_remote_code" in out, (path, flags)


def test_a_seed_command_with_the_flag_opts_in_itself():
    assert cli._seed_trusts_remote_code("vllm serve org/m --trust-remote-code --max-model-len 8192")
    assert cli._seed_trusts_remote_code("vllm serve org/m \\\n  --trust-remote-code")
    assert cli._seed_trusts_remote_code("vllm serve org/m --trust_remote_code")
    assert cli._seed_trusts_remote_code("python -m sglang.launch_server --model-path org/m --trust-remote-code")
    assert not cli._seed_trusts_remote_code("vllm serve org/m --max-model-len 8192")
    assert not cli._seed_trusts_remote_code("vllm serve org/m --served-model-name trust-remote-code")
    assert not cli._seed_trusts_remote_code(None)
    assert not cli._seed_trusts_remote_code("")
    assert not cli._seed_trusts_remote_code("recipe")
    assert not cli._seed_trusts_remote_code("vllm serve 'unbalanced")


def test_every_command_that_launches_or_plans_offers_the_flag():
    runner = CliRunner()
    for command in ("plan", "bench", "recalibrate", "compare", "serve"):
        result = runner.invoke(cli.app, [command, "--help"], env={"COLUMNS": "200"})
        assert result.exit_code == 0, result.output
        assert "--trust-remote-code" in result.output, command


def test_a_tokenizer_at_one_commit_is_not_taken_for_another(monkeypatch):
    from rigtune.calibrate.tokens import TokenCounter

    loaded = []
    monkeypatch.setattr(TokenCounter, "_cache", {})
    monkeypatch.setattr(TokenCounter, "_load", classmethod(
        lambda cls, hf_id, token, **kw: loaded.append(kw) or cls(len, name=str(kw.get("revision")))))
    names = [TokenCounter.for_model("org/m", revision=r).name for r in ("a", "b", None, "a")]
    assert names == ["a", "b", "None", "a"] and len(loaded) == 3
    assert loaded[2] == {"trust_remote_code": False}  # the call is as it was without one


@pytest.mark.parametrize("engine", ["vllm", "sglang", "vllm-cpu"])
def test_a_pinned_model_is_counted_with_the_tokenizer_of_its_own_commit(engine, hw_a100, prepared_vllm, monkeypatch):
    from rigtune.calibrate.measure import run_trial
    from rigtune.calibrate.workload import get_workload

    asked = []

    def stop_there(cls, hf_id, **kw):
        asked.append(kw)
        raise KeyboardInterrupt

    monkeypatch.setattr(TokenCounter, "for_model", classmethod(stop_there))
    for revision in ("a" * 40, None):
        pm = prepared_vllm.model_copy(update={"spec": ModelSpec(hf_id="org/m", revision=revision)})
        with pytest.raises(KeyboardInterrupt):
            run_trial("http://127.0.0.1:9", get_backend(engine).workload_hooks(hw_a100, pm), get_workload("default"))
    assert asked == [{"trust_remote_code": False, "revision": "a" * 40}, {"trust_remote_code": False}]
