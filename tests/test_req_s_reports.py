"""req_s in what rigtune shows: the trade-off table under explain, comparison reports and verdicts (PLAN-0.8 part
E). Shown only where the goal names req_s, so every other report reads exactly as before."""

from __future__ import annotations

from rigtune.calibrate.objectives import CUSTOM, Constraints
from tests.test_req_s import _level, _trial


def test_the_trade_off_table_shows_req_s_only_for_a_goal_that_names_it():
    from rigtune.tradeoff import tradeoffs

    table = [_trial(16, _level(64, 100, 0, 50.0, 200)), _trial(32, _level(64, 150, 0, 50.0, 150))]
    named = tradeoffs(table, CUSTOM, Constraints(goal="max req_s"))
    assert ("req_s", "req/s", 2) in named.columns
    pick = named.rows[0]
    assert pick.point.values["req_s"] == 3.0 and pick.point.result.config.batch == 32
    assert any(r.why == "best req/s, limits ignored" for r in named.rows)
    limited = tradeoffs(table, CUSTOM, Constraints(goal="max tok_s; req_s>=1"))
    assert "req_s" in [c[0] for c in limited.columns]
    for objective, cons in (("throughput", Constraints()), ("balanced", Constraints(ttft_ceiling_ms=500.0)),
                            (CUSTOM, Constraints(goal="max tok_s"))):
        assert "req_s" not in [c[0] for c in tradeoffs(table, objective, cons).columns]
