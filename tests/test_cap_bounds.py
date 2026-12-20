"""Answer caps no model could serve (review nit): a cap above any context a model has is refused with its line when the
file is read, and a capped line whose own prompt and cap outgrow the model being tuned is named in the refusal."""

from __future__ import annotations

import json

import pytest

from rigtune.calibrate import datasets
from rigtune.calibrate.workload import workload_from_file
from rigtune.pipeline import prepare_and_plan, select


def _write(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    datasets.pool.cache_clear()
    return path


@pytest.mark.parametrize("cap", [1e20, 10**9, datasets.MAX_ANSWER_TOKENS + 1])
def test_an_absurd_cap_is_refused_with_its_line(tmp_path, cap):
    path = _write(tmp_path / "bad.jsonl", [{"prompt": "ok"}, {"prompt": "classify", "max_tokens": cap}])
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: .*max_tokens.*at most"):
        datasets.read_prompt_file(path)
    session = _write(tmp_path / "s.jsonl", [{"session": "a", "request": 1, "max_tokens": cap,
                                              "messages": [{"role": "user", "content": "hi"}]}])
    with pytest.raises(ValueError, match="max_tokens.*at most"):
        datasets.read_sessions(session)


def test_the_largest_allowed_cap_is_read(tmp_path):
    path = _write(tmp_path / "ok.jsonl", [{"prompt": "q", "max_tokens": datasets.MAX_ANSWER_TOKENS}])
    assert datasets.read_prompt_items(path)[0].max_tokens == datasets.MAX_ANSWER_TOKENS


@pytest.mark.usefixtures("no_network")
def test_a_capped_line_the_model_cannot_hold_is_named_when_planning_refuses(tmp_path, hw_a100, spec):
    lines = [{"prompt": f"q{k}"} for k in range(6)] + [{"prompt": "summarise", "max_tokens": 900000}]
    wl = workload_from_file(_write(tmp_path / "big.jsonl", lines))
    assert wl.answer_room_from == "big.jsonl:7"
    candidates, reg = select(hw_a100, spec, force="vllm")
    planned = prepare_and_plan(hw_a100, spec, candidates, reg, workload=wl)
    assert "big.jsonl:7 caps its answer at 900000 tokens" in planned.errors["vllm"]


def test_a_session_request_is_named_the_same_way(tmp_path):
    lines = [{"session": f"s{k}", "request": 1, "max_tokens": 900000 if k == 3 else 8,
              "messages": [{"role": "user", "content": f"q{k}"}]} for k in range(6)]
    wl = workload_from_file(_write(tmp_path / "sessions.jsonl", lines))
    assert wl.answer_room_from == "sessions.jsonl, session 's3', request 1"
