"""benchmarks/sim_admission.py: the real admission queue on a simulated clock, under open-loop agent tasks."""
import importlib.util
import json
from pathlib import Path

from rigtune.serve import limits as L

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("sim_admission", ROOT / "benchmarks" / "sim_admission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _args(sim, *extra):
    return sim.parse(["--tasks", "300", "--slots", "16", "--mean-steps", "8", *extra])


def test_a_bonus_of_nothing_is_arrival_order_and_runs_repeat_exactly():
    sim = _script()
    a = _args(sim)
    fifo = sim.simulate("fifo", 0.0, 1.05, "fixed", a)
    none = sim.simulate("priority", 0.0, 1.05, "fixed", a)
    assert {k: v for k, v in fifo.items() if k not in ("order", "bonus_s")} == \
        {k: v for k, v in none.items() if k not in ("order", "bonus_s")}
    assert sim.simulate("fifo", 0.0, 1.05, "fixed", a) == fifo
    assert L.FOLLOWUP_BONUS_S == 10.0  # restored after a run


def test_follow_ups_first_trades_new_tasks_wait_for_follow_ups_wait_when_overloaded():
    sim = _script()
    a = _args(sim)
    fifo = sim.simulate("fifo", 0.0, 1.1, "fixed", a)
    first = sim.simulate("priority", 30.0, 1.1, "fixed", a)
    assert first["followup_wait_p95_s"] < fifo["followup_wait_p95_s"]
    assert first["new_task_wait_p95_s"] > fifo["new_task_wait_p95_s"]
    assert fifo["refused"] > 0  # overloaded: the room and the timeout were met


def test_the_grid_is_written(tmp_path):
    out = tmp_path / "sim.json"
    assert _script().main(["--tasks", "100", "--slots", "8", "--mean-steps", "4", "--loads", "0.9",
                           "--steps", "uniform", "--bonus", "10", "--out", str(out)]) == 0
    runs = json.loads(out.read_text(encoding="utf-8"))["runs"]
    assert [(r["order"], r["bonus_s"]) for r in runs] == [("fifo", None), ("priority", 10.0)]
    assert all(r["task_p50_s"] > 0 for r in runs)
