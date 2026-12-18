"""Restore an explicitly text-only pick only if vLLM can still launch the measured mode."""

import pytest

from rigtune.backends import vllm
from rigtune.models import Config, Profile


@pytest.fixture
def saved(hw_a100, prepared_vllm):
    prepared_vllm.arch.has_mm_config = True
    cfg = Config(backend="vllm", quant="bf16", text_only=True)
    profile = Profile(rigtune_version="0.8", hardware_hash="h", hardware=hw_a100, model_id=prepared_vllm.spec.hf_id,
                      objective="throughput", backend="vllm", backend_version="0.33.0", config=cfg,
                      prepared=prepared_vllm, options={"text_only": "on"},
                      launch_args=["vllm", "serve", prepared_vllm.spec.hf_id, "--language-model-only"])
    return Profile.model_validate_json(profile.model_dump_json())


def test_restore_checks_current_install_without_changing_the_pick(saved, monkeypatch):
    from rigtune.serve.supervisor import check_text_only_profile

    original = saved.model_dump_json()
    answers = iter([True, False])

    def installed(name):
        assert name == "language_model_only"
        return next(answers), "(asked in its own Python)"

    monkeypatch.setattr(vllm, "feature_answer", installed)
    check_text_only_profile(saved)
    with pytest.raises(ValueError, match="--language-model-only"):
        check_text_only_profile(saved)
    assert saved.model_dump_json() == original


@pytest.mark.parametrize("mode", ["automatic-retry", "off"])
def test_profiles_without_explicit_request_keep_the_old_path(saved, monkeypatch, mode):
    from rigtune.serve.supervisor import check_text_only_profile

    monkeypatch.setattr(vllm, "feature_answer", lambda *_: pytest.fail("unexpected probe"))
    saved.options.clear()
    if mode == "off":
        saved.config.text_only = False
        saved.launch_args.pop()
    check_text_only_profile(saved)


@pytest.mark.parametrize("case", [
    "sglang", "cpu", "other-engine", "wrong-model", "dense", "missing-prepared", "tp", "replicas", "phases",
    "wrong-config", "no-flag", "duplicate-flag", "negative-flag",
])
def test_inconsistent_explicit_pick_is_not_replayed(saved, monkeypatch, case):
    from rigtune.serve.supervisor import check_text_only_profile

    monkeypatch.setattr(vllm, "feature_answer", lambda *_: (True, "test"))
    if case in {"sglang", "cpu"}:
        saved.backend = saved.config.backend = saved.prepared.backend = "sglang" if case == "sglang" else "vllm-cpu"
    elif case == "other-engine":
        saved.config.backend = "sglang"
    elif case == "wrong-model":
        saved.prepared.backend = "sglang"
    elif case == "dense":
        saved.prepared.arch.has_mm_config = False
    elif case == "missing-prepared":
        saved.prepared = None
    elif case == "tp":
        saved.config.tp = 2
    elif case == "replicas":
        saved.replicas = 2
    elif case == "phases":
        saved.phases = "disaggregated"
    elif case == "wrong-config":
        saved.config.text_only = False
    elif case == "no-flag":
        saved.launch_args.pop()
    elif case == "duplicate-flag":
        saved.launch_args.append("--language-model-only")
    else:
        saved.launch_args.append("--no-language-model-only")
    with pytest.raises(ValueError, match="--text-only"):
        check_text_only_profile(saved)
