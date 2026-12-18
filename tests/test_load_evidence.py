"""Successful in-flight intervals define client load. Queueing inside the engine is a separate observation."""

import pytest

from rigtune.calibrate.measure import RequestOutcome


def _request(start, duration, **kwargs):
    return RequestOutcome(ok=True, started_s=start, duration_s=duration, **kwargs)


def test_overlapping_clients_are_time_weighted_and_ends_precede_equal_starts():
    from rigtune.calibrate.load_evidence import evidence

    # 0..1 and 9..10 are empty. One user at 1..2 and 8..9, two at 2..8.
    # Both first calls end when their replacements start. Arrival order does not matter.
    rows = [_request(105, 4), _request(101, 4), _request(105, 3), _request(102, 3)]
    got = evidence(2, rows, 100, 110)
    assert (got["requested"], got["attempted"], got["completed"], got["failed"]) == (2, 4, 4, 0)
    assert got["peak_overlap"] == 2
    assert got["mean_overlap"] == pytest.approx(1.4)
    assert got["time_at_target_s"] == pytest.approx(6)
    assert got["middle_fraction"] == pytest.approx(.75)
    assert got["valid"] is True


def test_thirty_two_requests_cannot_validate_sixty_four_users():
    from rigtune.calibrate.load_evidence import evidence

    got = evidence(64, [_request(0, 1) for _ in range(32)], 0, 1)
    assert got["peak_overlap"] == 32
    assert got["time_at_target_s"] == got["middle_fraction"] == 0
    assert got["valid"] is False


def test_peak_alone_cannot_prove_two_completed_requests_per_user():
    from rigtune.calibrate.load_evidence import evidence

    got = evidence(2, [_request(0, 1), _request(0, .5), _request(.5, .5)], 0, 1)
    assert got["peak_overlap"] == 2 and got["middle_fraction"] == 1
    assert got["valid"] is False


def test_failed_and_unsent_work_never_inflates_overlap():
    from rigtune.calibrate.load_evidence import evidence

    rows = [_request(0, 1, primer=True), _request(1, 1, filler=True), _request(2, 1), _request(3, 1),
            RequestOutcome(ok=False, started_s=0, duration_s=4), RequestOutcome(ok=False, skipped="cut")]
    got = evidence(2, rows, 0, 4)
    assert (got["attempted"], got["completed"], got["failed"]) == (5, 4, 1)
    assert got["peak_overlap"] == got["mean_overlap"] == 1
    assert got["valid"] is False


@pytest.mark.parametrize("users, valid", [(10, True), (11, False)])
def test_nine_tenths_overlap_for_half_the_middle_is_inclusive(users, valid):
    from rigtune.calibrate.load_evidence import evidence

    # Full load only in the first 10% of the window. Nine users occupy 1..5,
    # half of 1..9. For eleven requested users that takes at least ten.
    rows = [_request(0, 1) for _ in range(users)]
    rows += [_request(1, 2) for _ in range(9)] + [_request(3, 2) for _ in range(9)]
    got = evidence(users, rows, 0, 10)
    assert got["time_at_target_s"] == 1
    assert got["middle_fraction"] == (.5 if valid else 0)
    assert got["valid"] is valid


def test_a_stalled_client_reaches_the_peak_only_during_ramp_and_drain():
    from rigtune.calibrate.load_evidence import evidence

    rows = [_request(0, 1), _request(0, 1), _request(9, 1), _request(9, 1)]
    got = evidence(2, rows, 0, 10)
    assert got["peak_overlap"] == 2
    assert got["time_at_target_s"] == 2
    assert got["middle_fraction"] == 0
    assert got["valid"] is False


@pytest.mark.parametrize("start,duration", [(None, 1), (0, None), (0, 0), (0, -1), (0, float("inf")),
                                             (float("nan"), 1), (-1, 1), (1, 2)])
def test_missing_or_inconsistent_request_timing_leaves_load_unknown(start, duration):
    from rigtune.calibrate.load_evidence import evidence

    got = evidence(1, [_request(start, duration), _request(1, 1)], 0, 2)
    assert got["completed"] == 2
    for field in ("valid", "peak_overlap", "mean_overlap", "time_at_target_s", "middle_fraction"):
        assert got[field] is None


@pytest.mark.parametrize("start,end", [(None, 2), (0, None), (0, 0), (0, float("inf"))])
def test_no_usable_timing_window_is_unknown(start, end):
    from rigtune.calibrate.load_evidence import evidence

    assert evidence(1, [_request(0, 1), _request(1, 1)], start, end)["valid"] is None


def test_fraction_is_bounded_when_rounding_fractional_seconds():
    from rigtune.calibrate.load_evidence import evidence

    rows = [_request(0, .0175), _request(.0175, .0175)]
    assert evidence(1, rows, 0, .035)["middle_fraction"] == 1
