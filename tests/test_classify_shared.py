"""classify-shared: a classifier's traffic (PLAN-0.8 part F), one long system prompt every request shares, a distinct
user part each, and an answer of a label or two tokens. Prefill and the prefix cache decide it; decode barely
matters."""

from __future__ import annotations

from rigtune.calibrate.workload import WORKLOAD_NAMES, get_workload


def test_classify_shared_is_a_built_in_shape_of_long_shared_prompts_and_two_token_answers():
    assert "classify-shared" in WORKLOAD_NAMES
    wl = get_workload("classify-shared")
    assert (wl.prefill_tokens, wl.shared_prefix_tokens, wl.decode_tokens) == (12544, 10240, 2)
    assert wl.reuses_prefix and not wl.natural_stop  # synthetic: every answer is exactly two tokens
    assert max(wl.concurrencies) == 64
    assert wl.tpot_ceiling_ms is None  # one step after the first token: a per-token ceiling would judge nothing
    assert wl.n_prompts >= 4 * max(wl.concurrencies)  # every level keeps its users busy for a few rounds


def test_its_prompts_share_one_prefix_and_differ_after_it():
    wl = get_workload("classify-shared").ensure_prompts()
    assert wl.prefix_text and all(p.startswith(wl.prefix_text) for p in wl.prompts)
    tails = {p[len(wl.prefix_text):] for p in wl.prompts}
    assert len(tails) == len(wl.prompts)


def test_the_shared_shapes_before_it_are_unchanged():
    chat = get_workload("chat-system")
    rag = get_workload("rag-shared")
    assert (chat.prefill_tokens, chat.shared_prefix_tokens, chat.decode_tokens) == (2048, 1536, 128)
    assert (rag.prefill_tokens, rag.shared_prefix_tokens, rag.decode_tokens) == (6144, 5632, 64)
    assert WORKLOAD_NAMES.index("classify-shared") > WORKLOAD_NAMES.index("rag-shared")
