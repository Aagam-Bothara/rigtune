"""req_s and labels at a fixed arrival rate (review item 9): completed requests per second at a fixed rate is the rate
itself, so a goal on req_s is refused with one; labels are judged on its arrivals as on closed-loop levels'."""

from __future__ import annotations

import asyncio

import pytest
from typer.testing import CliRunner

from rigtune import cli, goals
from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate import measure as M
from rigtune.calibrate.workload import Workload
from tests.test_cli import _unboxed

COMMON = dict(ttft_ceiling=None, ttft_percentile=95, tok_s_floor=None, tpot_ceiling=None, workload_ttft_ms=1000.0,
              workload_tpot_ms=None)


@pytest.mark.parametrize("objective,optimise,limits", [(None, "req_s", []), (None, "tok_s", ["req_s>=2"]),
                                                       ("efficiency", None, ["req_s>=2"])])
def test_a_goal_on_req_s_at_an_arrival_rate_is_refused_saying_why(objective, optimise, limits):
    with pytest.raises(goals.GoalError, match="req_s.*arrival rate"):
        goals.resolve(objective, optimise, limits, arrival_rate=2.0, **COMMON)
    goals.resolve(objective, optimise, limits, **COMMON)  # fine without a rate


def test_the_command_line_refuses_it_before_anything_is_probed(monkeypatch):
    import rigtune.hardware

    monkeypatch.setattr(rigtune.hardware, "probe", lambda: (_ for _ in ()).throw(AssertionError("probed")))
    r = CliRunner().invoke(cli.app, ["compare", "x/y", "--optimise", "req_s", "--arrival-rate", "2"])
    assert r.exit_code == 2 and "arrival rate" in _unboxed(r.output)


def test_labels_are_judged_on_open_loop_arrivals_and_their_text_is_not_kept(monkeypatch):
    replies = {"p0": "GAO", "p1": "nonsense", "p2": "CBO"}
    kept = []

    async def fake_one(client, url, body, timeout, counter, keep_text=False):
        kept.append(keep_text)
        return M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.1, tokens=1, token_source="usage",
                                text=replies[body["prompt"]] if keep_text else "")

    monkeypatch.setattr(M, "_one_request", fake_one)
    wl = Workload(name="f", source="file:x.jsonl", natural_stop=True, n_prompts=3, decode_tokens=512)
    from rigtune.calibrate.datasets import Prompt

    wl.prompts = [Prompt("p0", None, ("GAO", "CBO"), 500.0), Prompt("p1", None, ("GAO", "CBO")), "p2"]
    out, _, _ = asyncio.run(M._drive_open("http://x", LlmtraceHooks(), wl, [0.0, 0.0, 0.0], 0.0, 5.0))
    assert sorted(((o.label_ok, o.on_time) for o in out), key=str) == sorted(
        [(True, True), (False, None), (None, None)], key=str)
    assert kept.count(True) == 2 and all(o.text == "" for o in out)
