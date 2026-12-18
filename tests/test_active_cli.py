"""Only explicit, local, supported comparisons can start the private engine."""

import json

import pytest

from rigtune import hardware
from rigtune.backends import vllm
from rigtune.calibrate.admission import candidate
from rigtune.models import Profile
from tests.test_active_seqs import base, sample


@pytest.fixture
def explicit(tmp_home, tmp_path, hw_a100, prepared_vllm, monkeypatch):
    from benchmarks import active_seqs as exp

    hw_a100.backends["vllm"].version = "0.33.0"
    monkeypatch.setattr(hardware, "probe", lambda: hw_a100)
    monkeypatch.setattr(exp, "deadline_supported", lambda: True, raising=False)
    monkeypatch.setattr(vllm, "feature_answer", lambda k: (True, "mock") if k == "max_num_active_seqs" else (False, ""))
    prepared_vllm.spec.revision = "a" * 40
    cfg = base(gpu_memory_utilization=.9)
    command = vllm.VllmBackend().launch_spec(cfg, prepared_vllm, 0)
    profile = Profile(rigtune_version="0.8", hardware_hash=hardware.hardware_hash(hw_a100), hardware=hw_a100,
                      model_id=prepared_vllm.spec.hf_id, objective="throughput", backend="vllm",
                      backend_version="0.33.0", config=cfg, prepared=prepared_vllm, launch_args=command.args,
                      launch_env=command.env)
    path, trace = tmp_path / "pick.json", tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps({"prompt": "do not log this", "at_s": i, "max_tokens": 64}) + "\n"
                             for i in range(10)))
    args = ["--profile", str(path), "--trace", str(trace), "--ttft-ms", "500", "--tpot-ms", "22", "--budget", "500"]
    return profile, path, args


def test_manual_entry_point_uses_one_unchanged_trace_and_never_writes_the_pick(explicit, monkeypatch, capsys):
    from benchmarks import active_seqs as exp

    profile, path, args = explicit
    before = profile.model_dump_json()
    path.write_text(before)
    seen = []

    def measure(be, cfg, model, hooks, trace, end):
        seen.append((cfg, trace))
        return sample(tpot=18, running=6, waiting=1) if cfg.extra else sample()

    monkeypatch.setattr(exp, "measure", measure)
    assert exp.main(args) == 0
    output = capsys.readouterr().out
    assert "--max-num-active-seqs 6" in output and "do not log this" not in output
    capped = candidate(profile.config, sample(), 22)
    assert [c for c, _ in seen] == [profile.config, capped, capped, profile.config]
    assert all(trace is seen[0][1] for _, trace in seen)
    assert path.read_text() == before


@pytest.mark.parametrize("problem", ["extra", "unverified", "changed", "unsupported", "missing-cap", "bad-budget"])
def test_fail_before_the_control(explicit, problem, monkeypatch):
    from benchmarks import active_seqs as exp

    profile, path, args = explicit
    if problem == "extra":
        profile.config.extra = {"max_num_active_seqs": "1"}
    if problem == "unverified":
        profile.prepared.spec.revision = None
    if problem == "changed":
        profile.launch_args.append("--enforce-eager")
    if problem == "unsupported":
        monkeypatch.setattr(vllm, "feature_answer", lambda k: (False, "unavailable"))
    if problem == "missing-cap":
        args[-3] = "nan"
    if problem == "bad-budget":
        args[-1] = "inf"
    path.write_text(profile.model_dump_json())
    monkeypatch.setattr(exp, "measure", lambda *a: pytest.fail("launched"))
    assert exp.main(args) == 2
