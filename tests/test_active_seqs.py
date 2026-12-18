"""I is a matched, explicitly requested open-loop comparison, outside StagedSearch."""

from types import SimpleNamespace

import pytest

from rigtune.calibrate.measure import RequestOutcome
from rigtune.models import Config


def sample(*, tpot=25, first=100, running=8, waiting=0, lag=0, decode=65, **changes):
    from rigtune.calibrate.admission import observe

    trace = [SimpleNamespace(at_s=i / 8, max_tokens=decode) for i in range(32)]
    outcomes = [RequestOutcome(ok=True, tokens=decode, started_s=100 + row.at_s + lag,
                               token_source="usage", ttft_s=first / 1000,
                               duration_s=(first + (decode - 1) * tpot) / 1000) for row in trace]
    polls = [(i / 4, running, waiting) for i in range(1, 16)]
    return observe(trace, 100, changes.get("outcomes", outcomes), changes.get("polls", polls))


def base(**changes):
    return Config(backend="vllm", batch=16, ctx=4096, quant="bf16").model_copy(update=changes)


def test_planned_arrivals_include_dispatch_and_engine_wait():
    row = sample(lag=.005)
    assert row.ttft_ms == pytest.approx(105)
    assert row.latency_ms == pytest.approx(1705)
    assert row.tpot_ms == pytest.approx(25)  # dispatch delay is not a decode token
    assert row.tok_s == pytest.approx(32 * 65 / (31 / 8 + 1.705))
    assert row.active == 8 and row.waiting_peak == 0


@pytest.mark.parametrize("kw", [{"polls": []}, {"polls": [(1, 8, 0), (1.5, 8, 0)]},
                                {"lag": .15}, {"outcomes": []}, {"decode": 1}, {"first": 2500}])
def test_no_ambiguous_or_prefill_bound_trace(kw):
    with pytest.raises(ValueError):
        sample(**kw)


@pytest.mark.parametrize("change", [{"batch": 7}, {"extra": {"max_num_active_seqs": 4}},
                                     {"spec_decode": "dflash:foo:5"}, {"backend": "sglang"}, {"tp": 2}])
def test_no_overrides_or_impossible_counts(change):
    from rigtune.calibrate.admission import candidate

    assert candidate(base(**change), sample(), 22) is None


@pytest.mark.parametrize("limit", [None, 0, float("nan"), 30])
def test_need_contention_under_an_explicit_limit(limit):
    from rigtune.calibrate.admission import candidate

    assert candidate(base(), sample(), limit) is None


def test_only_one_cap_below_sustained_running_count():
    from rigtune.calibrate.admission import candidate

    cfg = base()
    assert candidate(cfg, sample(), 21) == base(extra={"max_num_active_seqs": 6})
    assert candidate(cfg, sample(running=1), 21) is None
    assert candidate(cfg, sample(running=2), 21).extra["max_num_active_seqs"] == 1
    assert cfg.extra == {}


@pytest.mark.parametrize("change", [
    {"first": 520}, {"running": 5}, {"running": 7}, {"waiting": 0}, {"tpot": 23},
    {"polls": [(i / 4, 6, i) for i in range(1, 16)]},
    {"polls": [(i / 4, 6, 1) if i != 8 else (i / 4, 7, 0) for i in range(1, 16)]},
])
def test_no_credit_for_delay_unbound_or_overridden_cap(change):
    from rigtune.calibrate.admission import improves

    row = sample(**dict({"running": 6, "waiting": 2, "tpot": 20}, **change))
    assert not improves(sample(), row, 6, 22, 500)


def test_constraint_crossing_still_needs_a_clear_gain():
    from rigtune.calibrate.admission import improves

    assert improves(sample(), sample(tpot=19, running=6, waiting=1), 6, 22, 500)
    assert not improves(sample(tpot=22.1), sample(tpot=22, running=6, waiting=1), 6, 22, 500)


@pytest.mark.parametrize("tail,growing", [
    ([0, 1, 2, 3, 4], True),
    ([0, 1, 1, 2, 2], True),  # polling can see the same scheduler update twice
    ([1, 2, 2, 3, 2], False),  # a transient rise followed by recovery
    ([1, 2, 3, 3, 3], False),  # settled at a constant depth
])
def test_end_of_arrivals_can_veto_a_win_hidden_by_equal_half_medians(tail, growing):
    from rigtune.calibrate.admission import improves

    polls = [(i / 4, 6, q) for i, q in enumerate([tail[0]] * 10 + tail, 1)]
    limited = sample(tpot=18, polls=polls)
    assert limited.queued_at_peak >= 2
    assert limited.growing is growing
    assert improves(sample(), limited, 6, 22, 500) is not growing
