"""A workload file that uses the keys 0.8 reads (review items 6 and 7): its name carries a format suffix, so a profile
cached by 0.7, which ignored them, is never served for it; a file without them keeps its exact 0.7 name. A whole-number
cap written as a float is a cap. The context is planned for the largest answer any line allows."""

from __future__ import annotations

import hashlib
import json

import pytest

from rigtune.calibrate import datasets
from rigtune.calibrate.workload import workload_from_file


def _write(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


def _old_name(path, suffix=""):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
    return f"file-{path.stem}-{digest}{suffix}"


def _flat(n=12, **extra):
    return [{"prompt": f"question {k}", **extra} for k in range(n)]


def test_a_file_without_the_new_keys_keeps_its_0_7_name(tmp_path):
    path = _write(tmp_path / "plain.jsonl", _flat())
    assert workload_from_file(path).name == _old_name(path)
    assert workload_from_file(path, max_prompt_tokens=2000).name == _old_name(path, "-p2000")


@pytest.mark.parametrize("extra", [{"max_tokens": 2}, {"labels": ["A", "B"]}, {"deadline_ms": 900}])
def test_a_file_using_any_new_key_gets_the_format_suffix(tmp_path, extra):
    lines = _flat()
    lines[5].update(extra)
    path = _write(tmp_path / "new.jsonl", lines)
    assert workload_from_file(path).name == _old_name(path, "-f2")
    assert workload_from_file(path, max_prompt_tokens=2000).name == _old_name(path, "-p2000-f2")


def _session(k, **extra):
    return {"session": f"r{k}", "request": 1, **extra,
            "messages": [{"role": "system", "content": "Label it."}, {"role": "user", "content": f"report {k}"}]}


def test_a_session_file_gets_the_suffix_for_labels_or_deadlines_but_not_for_its_0_7_max_tokens(tmp_path):
    old = workload_from_file(_write(tmp_path / "old.jsonl", [_session(k, max_tokens=64) for k in range(6)]))
    assert not old.name.endswith("-f2")
    for extra in ({"labels": ["A"]}, {"deadline_ms": 500}):
        lines = [_session(k, max_tokens=64) for k in range(6)]
        lines[2].update(extra)
        assert workload_from_file(_write(tmp_path / "new.jsonl", lines)).name.endswith("-f2")


def test_a_whole_number_cap_written_as_a_float_is_a_cap(tmp_path):
    path = _write(tmp_path / "f.jsonl", [{"prompt": "q", "max_tokens": 256.0}, {"prompt": "r", "max_tokens": 2}])
    caps = [line.max_tokens for line in datasets.read_prompt_items(path)]
    assert caps == [256, 2] and all(type(c) is int for c in caps)
    for bad in (2.5, 0.0, 0, -3.0, "256", True, float("nan")):
        bad_path = tmp_path / "bad.jsonl"
        bad_path.write_text(json.dumps({"prompt": "ok"}) + "\n" + json.dumps({"prompt": "q", "max_tokens": bad}) + "\n",
                            encoding="utf-8")
        with pytest.raises(ValueError, match=r"bad\.jsonl:2: .*max_tokens"):
            datasets.read_prompt_file(bad_path)
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(json.dumps({"prompt": "q", "labels": "A"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"labels\.jsonl:1: .*labels"):
        datasets.read_prompt_file(labels_path)


def test_the_context_is_planned_for_the_largest_answer_any_line_allows(tmp_path):
    from rigtune.calibrate.workload import CTX_HEADROOM

    lines = _flat()
    lines[3]["max_tokens"] = 4000
    wl = workload_from_file(_write(tmp_path / "big.jsonl", lines))
    assert wl.decode_tokens == 512  # what a line without a cap is sent with, as before
    assert wl.min_ctx >= 4000 + CTX_HEADROOM  # room for the capped line's own prompt and answer
    small = workload_from_file(_write(tmp_path / "small.jsonl", _flat(max_tokens=2)))
    assert small.decode_tokens == 512 and small.answer_room is None
    session = workload_from_file(_write(tmp_path / "s.jsonl", [_session(k, max_tokens=3000) for k in range(6)]))
    assert session.decode_tokens == 512 and session.min_ctx >= 3000 + CTX_HEADROOM
