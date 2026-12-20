"""The 0.8 pilot's classifier workload: a committed system prompt, a fixed label set and session lines built in the
container from public reports. No report text is committed and no network is used here."""

import json

import pytest

from benchmarks import pilot08_labels as pl
from rigtune.calibrate.workload import Workload, workload_from_file


def test_the_committed_system_prompt_is_the_generators_output():
    assert pl.SYSTEM_FILE.read_text(encoding="utf-8") == pl.system_prompt()


def test_the_system_prompt_is_about_ten_thousand_tokens_by_the_projects_rule_of_thumb():
    # Gemma 4's tokenizer read 9,932 tokens from 49,045 characters (17 Dec 2026, revision 24225d6); the container
    # measures it again and records the count. Prose runs about 4.9 characters a token.
    chars = len(pl.system_prompt())
    assert 46_000 <= chars <= 52_000


def test_labels_are_single_letters_named_in_the_prompt():
    text = pl.system_prompt()
    assert pl.LABELS == list("ABCDEFGH")
    for letter, (name, _) in pl.TOPICS.items():
        assert f"{letter}: {name}" in text
    assert "one letter" in text.lower()


class FakeTokenizer:
    """One token per character: enough to check cutting and counting."""

    class Enc:
        def __init__(self, text):
            self.ids = list(range(len(text)))
            self.offsets = [(i, i + 1) for i in range(len(text))]

    def encode(self, text, add_special_tokens=False):
        return self.Enc(text)


def _docs(n, length=3000):
    return [f"doc{i} " + "x" * length for i in range(n)]


def test_lines_are_one_request_sessions_with_labels_a_cap_and_the_shared_system_message():
    search, holdout = pl.build_lines(_docs(20), FakeTokenizer(), "SYSTEM", excerpt_tokens=100, holdout=5)
    assert len(search) == 15 and len(holdout) == 5
    for line in search + holdout:
        assert line["request"] == 1 and line["max_tokens"] == 2 and line["labels"] == pl.LABELS
        system, user = line["messages"]
        assert system == {"role": "system", "content": "SYSTEM"} and user["role"] == "user"
    assert len({line["session"] for line in search + holdout}) == 20


def test_search_and_holdout_never_share_a_report_and_the_split_is_fixed():
    a = pl.build_lines(_docs(30), FakeTokenizer(), "S", excerpt_tokens=50, holdout=10)
    b = pl.build_lines(_docs(30), FakeTokenizer(), "S", excerpt_tokens=50, holdout=10)
    assert a == b
    search, holdout = a
    seen = {line["messages"][1]["content"] for line in search}
    assert not seen & {line["messages"][1]["content"] for line in holdout}


def test_reports_shorter_than_the_excerpt_are_left_out_and_longer_ones_are_cut():
    docs = ["short", *_docs(4, length=500)]
    search, holdout = pl.build_lines(docs, FakeTokenizer(), "S", excerpt_tokens=100, holdout=1)
    assert len(search) + len(holdout) == 4
    body = search[0]["messages"][1]["content"]
    assert pl.QUESTION in body and len(body) <= 100 + len(pl.PREFACE) + len(pl.QUESTION) + 4


def test_rigtune_reads_the_lines_as_a_labelled_classifier_with_a_shared_system_prompt(tmp_path):
    search, _ = pl.build_lines(_docs(40), FakeTokenizer(), pl.system_prompt(), excerpt_tokens=200, holdout=5)
    path = tmp_path / "search.jsonl"
    pl.write_lines(path, search)
    w = workload_from_file(path, template=Workload(concurrencies=(8,), requests_per_slot=4))
    assert w.name.endswith("-f2") and w.sessions
    # One whole system message every request shares (measure._one_whole_system): rigtune primes it in the warm-up
    # and records that first pass as the cold pass.
    assert {line["messages"][0]["content"] for line in search} == {pl.system_prompt()}


def test_written_lines_hold_no_text_beyond_what_was_given(tmp_path):
    path = tmp_path / "x.jsonl"
    lines = [{"session": "r0", "request": 1, "messages": [], "labels": pl.LABELS, "max_tokens": 2}]
    pl.write_lines(path, lines)
    assert [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] == lines


@pytest.mark.parametrize("holdout", [0, 30])
def test_a_split_that_leaves_a_side_empty_is_refused(holdout):
    with pytest.raises(ValueError):
        pl.build_lines(_docs(30), FakeTokenizer(), "S", excerpt_tokens=50, holdout=holdout)
