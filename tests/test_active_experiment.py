"""The admission experiment is called manually, never a search stage."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.test_active_seqs import base, sample


@pytest.mark.parametrize("control,limited,repeat,expected,chosen", [
    ({}, {}, {}, [None, 6, 6, None], True),
    ({"tpot": 18}, {}, {}, [None], False),
    ({}, {"running": 5}, {}, [None, 6], False),
    ({}, {}, {"tpot": 23}, [None, 6, 6, None], False),
])
def test_replays_only_one_cap_on_fresh_engines(control, limited, repeat, expected, chosen):
    from benchmarks.active_seqs import compare

    seen = []

    def run(cfg, end):
        assert end == 200
        cap = cfg.extra.get("max_num_active_seqs")
        seen.append(cap)
        if cap:
            return sample(**dict({"running": 6, "waiting": 1, "tpot": 19}, **(limited if len(seen) == 2 else repeat)))
        return sample(**control)

    picked = compare(base(), run, 22, 500, 200, clock=lambda: 0)
    assert seen == expected
    assert picked == (base(extra={"max_num_active_seqs": 6}) if chosen else None)


def test_hold_back_both_fresh_starts_or_keep_original():
    from benchmarks.active_seqs import compare

    called = []
    now = [0]

    def run(cfg, end):
        called.append(cfg)
        now[0] += 12
        return sample()

    assert compare(base(), run, 22, 500, 42, clock=lambda: now[0]) is None
    assert called == [base()]


@pytest.mark.parametrize("failure", ["override", "release", "drive", "startup", "none"])
def test_live_adapter_closes_on_every_failure_and_uses_trace_verbatim(monkeypatch, tmp_path, failure):
    from benchmarks import active_seqs as exp
    from rigtune.calibrate.measure import RequestOutcome

    trace = [SimpleNamespace(at_s=i / 8, text="secret", max_tokens=65) for i in range(32)]
    stopped = []

    class Proc:
        def wait_ready(self, timeout):
            return failure != "startup"

        def stop(self):
            stopped.append("engine")

        def gone(self):
            return True

        def launch_log(self):
            return "private engine log"

    class Watch:
        def __init__(self, *args):
            pass

        def start(self):
            pass

        def stop(self):
            stopped.append("watch")

        def samples(self, start, end):
            assert start == 100 and end == 100 + trace[-1].at_s
            return [(i / 4, 8, 0) for i in range(1, 16)]

    def drive(url, hooks, prompts, timeout):
        assert prompts is trace
        if failure == "drive":
            raise RuntimeError("private request")
        return 100, [RequestOutcome(ok=True, started_s=100 + p.at_s, ttft_s=.1, duration_s=1.7, tokens=65,
                                    token_source="usage") for p in trace]

    monkeypatch.setattr(exp, "AdmissionWatch", Watch)
    monkeypatch.setattr(exp, "active_override", lambda log: failure == "override")
    monkeypatch.setattr(exp, "drive", drive)
    monkeypatch.setattr(exp, "trial_deadline", lambda end: nullcontext())
    monkeypatch.setattr(exp.doctor, "per_gpu_used_mb", lambda ids: {0: 0})
    monkeypatch.setattr(exp.doctor, "wait_for_release", lambda *a: failure != "release")
    backend = SimpleNamespace(launch=lambda *a, **k: Proc())
    hooks = SimpleNamespace(gpu_ids=[0])
    with (pytest.raises(RuntimeError) if failure != "none" else nullcontext()):
        row = exp.measure(backend, base(), None, hooks, trace, 200)
        assert row.active == 8
    assert stopped == (["engine"] if failure == "startup" else ["watch", "engine"])
