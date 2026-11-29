"""vLLM's default batch per GPU, asked of the installed vLLM's own rule (probes/vllm_defaults.py) rather than rigtune's
copy of it, which fell behind when a release added the GB10 exception."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from rigtune.backends import facts
from rigtune.backends import vllm as vl
from tests.conftest import make_hw

GiB = 1 << 30
FAKE = Path(__file__).parent / "fake_engines" / "vllm_728ed0b"  # get_batch_defaults copied from vLLM main


@pytest.fixture
def probing(monkeypatch, tmp_home):
    monkeypatch.delenv("RIGTUNE_ENGINE_PROBE", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(FAKE))
    vl._asked_batch_defaults.cache_clear()
    yield
    vl._asked_batch_defaults.cache_clear()


@pytest.mark.parametrize("gib, name, cc, expected", [
    (119, "NVIDIA GB10", (12, 1), (256, 2048)),  # DGX Spark: the memory, not the compute
    (79.18, "NVIDIA H100 PCIe", (9, 0), (1024, 8192)),
    (80, "NVIDIA A100-SXM4-80GB", (8, 0), (256, 2048)),
    (179, "NVIDIA B200", (10, 0), (1024, 16384)),
    (22.5, "NVIDIA L4", (8, 9), (256, 2048)),
])
def test_vllm_s_own_rule_answers_for_this_gpu(probing, gib, name, cc, expected):
    got = facts.batch_defaults(sys.executable, FAKE / "vllm", int(gib * GiB), name, cc)
    assert (got["max_num_seqs"], got["max_num_batched_tokens"]) == expected


def test_the_answer_is_kept_per_install_and_gpu(probing):
    args = (sys.executable, FAKE / "vllm", 119 * GiB, "NVIDIA GB10", (12, 1))
    first = facts.batch_defaults(*args)

    def never(*a, **k):
        raise AssertionError("asked again")

    assert facts.batch_defaults(*args, run=never) == first
    other = facts.batch_defaults(sys.executable, FAKE / "vllm", 80 * GiB, "NVIDIA H100 80GB HBM3", (9, 0))
    assert other != first  # another GPU is asked for itself


def test_a_rule_the_probe_cannot_answer_leaves_rigtune_s_copy(probing, monkeypatch):
    import subprocess

    def moved(cmd, **kw):  # a release whose rule asks the platform something the probe does not answer
        out = 'RIGTUNE-PROBE {"key": "batch_defaults", "error": "AttributeError: the probe\'s platform does not answer x"}'
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    assert facts.batch_defaults(sys.executable, FAKE / "vllm", 119 * GiB, "NVIDIA GB10", (12, 1), run=moved) is None
    kept = list((facts.paths.home() / "engines").glob("vllm-defaults-*.json"))
    assert len(kept) == 1 and "does not answer" in json.loads(kept[0].read_text())["error"]
    for bad in ({"max_num_seqs": 0, "max_num_batched_tokens": 2048}, {"max_num_seqs": 256}, "256", None):
        assert facts._batch_value(bad) is None


def test_nothing_is_asked_with_probing_off_or_no_engine(tmp_home, monkeypatch):
    def never(*a, **k):
        raise AssertionError("ran")

    monkeypatch.setenv("RIGTUNE_ENGINE_PROBE", "off")
    assert facts.batch_defaults(sys.executable, FAKE / "vllm", GiB, "x", (9, 0), run=never) is None
    monkeypatch.delenv("RIGTUNE_ENGINE_PROBE")
    assert facts.batch_defaults(sys.executable, None, GiB, "x", (9, 0), run=never) is None
    assert facts.batch_defaults(sys.executable, FAKE / "vllm", GiB, "x", None, run=never) is None


def test_rigtune_uses_vllm_s_answer_and_its_own_copy_without_one(monkeypatch):
    hw = make_hw("a100")
    vl._asked_batch_defaults.cache_clear()
    monkeypatch.setattr(vl, "_asked_batch_defaults", lambda total, name, cc: {"max_num_seqs": 512,
                                                                              "max_num_batched_tokens": 4096})
    assert (vl.vllm_default_max_num_seqs(hw), vl.vllm_default_batched_tokens(hw)) == (512, 4096)
    monkeypatch.setattr(vl, "_asked_batch_defaults", lambda total, name, cc: None)
    assert (vl.vllm_default_max_num_seqs(hw), vl.vllm_default_batched_tokens(hw)) == (256, 2048)  # the A100 rule


def _fake_with(tmp_path, insert_after: str, line: str) -> Path:
    """A copy of the fake vLLM whose rule also asks `line` (indented as the line it follows)."""
    root = tmp_path / "vllm_changed"
    shutil.copytree(FAKE, root)
    rule = root / "vllm" / "engine" / "arg_utils.py"
    text = rule.read_text(encoding="utf-8")
    at = text.index(insert_after) + len(insert_after)
    indent = text[:text.index(insert_after)].rsplit("\n", 1)[1]
    rule.write_text(text[:at] + "\n" + indent + line + text[at:], encoding="utf-8")
    return root


def test_a_question_the_stand_in_cannot_answer_voids_the_answer(probing, monkeypatch, tmp_path):
    # The rule asks its platform inside a try that falls back to the smallest tier: an unanswered question would come
    # back as 256 / 2,048 for an H100, not as an error, and override rigtune's copy of the rule (review, 28 Nov).
    root = _fake_with(tmp_path, "is_gb10 = current_platform.is_device_capability((12, 1))",
                      "_ = current_platform.get_device_capability()")
    monkeypatch.setenv("PYTHONPATH", str(root))
    assert facts.batch_defaults(sys.executable, root / "vllm", 80 * GiB, "NVIDIA H100 80GB HBM3", (9, 0)) is None
    [kept] = (facts.paths.home() / "engines").glob("vllm-defaults-*.json")
    assert "get_device_capability" in json.loads(kept.read_text())["error"]
    # A question about the GPU's family is not a platform-kind question: not answered as no.
    root = _fake_with(tmp_path / "b", "is_gb10 = current_platform.is_device_capability((12, 1))",
                      "is_gb10 = current_platform.is_device_capability_family(120)")
    monkeypatch.setenv("PYTHONPATH", str(root))
    assert facts.batch_defaults(sys.executable, root / "vllm", 119 * GiB, "NVIDIA GB10", (12, 1)) is None


def test_another_release_s_answer_is_not_used(probing, tmp_path):
    root = tmp_path / "launched"
    shutil.copytree(FAKE, root)
    (root / "vllm-0.35.0.dev728.dist-info").rename(root / "vllm-0.36.0.dist-info")  # the package launched
    # The Python asked still imports the fake on PYTHONPATH (0.35.0.dev728): another install's rule.
    assert facts.batch_defaults(sys.executable, root / "vllm", 80 * GiB, "NVIDIA H100 80GB HBM3", (9, 0)) is None
    [kept] = (facts.paths.home() / "engines").glob("vllm-defaults-*.json")
    assert "0.36.0" in json.loads(kept.read_text())["error"]


def test_reprobe_asks_the_default_batch_again(probing):
    args = (sys.executable, FAKE / "vllm", 119 * GiB, "NVIDIA GB10", (12, 1))
    facts.batch_defaults(*args)
    assert list((facts.paths.home() / "engines").glob("vllm-defaults-*.json"))
    facts.forget("vllm", sys.executable, FAKE / "vllm")
    assert not list((facts.paths.home() / "engines").glob("vllm-defaults-*.json"))
