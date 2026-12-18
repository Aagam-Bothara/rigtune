"""More wrapping an answer may come in (review nit): guillemets, the low double quote, an ellipsis and the full-width
full stop are stripped from the answer as the other wrapping and sentence characters are, never from a label."""

from __future__ import annotations

import pytest

from rigtune.calibrate import measure as M

LABELS = ("GAO", "CBO", "DOD")


@pytest.mark.parametrize("answer", ["\u00abGAO\u00bb", "\u201eCBO\u201c", "DOD\u2026", "GAO\uff0e", "\u00ab DOD \u00bb\uff0e"])
def test_the_further_wrapping_is_stripped_from_an_answer(answer):
    assert M.label_matches(answer, LABELS)


def test_a_label_is_still_matched_as_written():
    assert M.label_matches("\u2026", ("\u2026",))  # a label made of it matches itself
    assert not M.label_matches("GAO", ("GAO\u2026",))  # and is never stripped
