"""--traffic-mix: serve the layout for the mix of quiet and busy periods a deployment expects, among those a --layout
calibration measured and within the goal's limits at every level of the mix, without measuring again; and see the
choice in `rigtune explain`."""

from __future__ import annotations

import pytest

from rigtune.calibrate.objectives import Constraints, mix_scores, parse_traffic_mix
from rigtune.layout import choose_for_mix, repick_for_mix
from tests.test_layout_by_level import MEASURED, _calibrated, _trial
from tests.test_tpxdp import _gpus


@pytest.fixture
def machine(no_network, spec):
    """A single-GPU calibration on a 4-GPU machine, as tests/test_layout_by_level.py's four_gpus."""
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    hw = _gpus(4)
    candidates, reg = select(hw, spec, force="vllm")
    return hw, reg, calibrate(hw, spec, "throughput", prepare_and_plan(hw, spec, candidates, reg), reg,
                              runner=FakeRunner())


def test_a_mix_is_levels_and_weights_normalised():
    assert parse_traffic_mix("8=3, 64=1") == {8: 0.75, 64: 0.25}
    assert parse_traffic_mix("64=1,8=1") == {8: 0.5, 64: 0.5}  # in level order
    assert parse_traffic_mix("8=1e308,64=1e308") == {8: 0.5, 64: 0.5}  # no overflow
    for bad in ("8", "8=0", "0=1", "8=-1", "x=1", "8=nan", "8=1,8=2", "", "8=inf"):
        with pytest.raises(ValueError):
            parse_traffic_mix(bad)


# The 13 Dec calibration's numbers: tp=4 ahead by 30% at 8 users, two tp=2 replicas ahead at 64 (the 32-user figure
# is the batch-64 replicas trial's).
WIDE = {8: 861.5, 32: 2026.5, 64: 2586}
SPLIT = {8: 664.8, 32: 1976.7, 64: 2823}


def test_each_layout_is_scored_by_its_share_of_each_levels_best():
    wide, split = _trial(4, 1, WIDE), _trial(2, 2, SPLIT)
    quiet = mix_scores([wide, split], "throughput", Constraints(), {8: 1.0})
    assert [s.result for s in quiet] == [wide, split] and quiet[1].total == pytest.approx(664.8 / 861.5)
    busy = mix_scores([wide, split], "throughput", Constraints(), {64: 1.0})
    assert busy[0].result is split and busy[1].by_level == {64: pytest.approx(2586 / 2823)}
    even = mix_scores([wide, split], "throughput", Constraints(), parse_traffic_mix("8=1,64=1"))
    assert even[0].result is wide and all(s.feasible for s in even)
    assert even[0].total == pytest.approx(0.5 + 0.5 * 2586 / 2823)
    assert even[1].total == pytest.approx(0.5 * 664.8 / 861.5 + 0.5)


def test_a_metric_to_minimise_counts_the_other_way_and_zero_is_a_value():
    slow, quick = _trial(4, 1, {8: 800}), _trial(2, 2, {8: 600})
    slow.metrics.by_concurrency["8"].joules_per_token = 0.8
    quick.metrics.by_concurrency["8"].joules_per_token = 0.4
    scores = mix_scores([slow, quick], "efficiency", Constraints(), {8: 1.0})
    assert scores[0].result is quick and scores[1].total == pytest.approx(0.4 / 0.8)
    quick.metrics.by_concurrency["8"].joules_per_token = 0.0
    scores = mix_scores([slow, quick], "efficiency", Constraints(), {8: 1.0})
    assert scores[0].result is quick and scores[0].total == 1.0 and scores[1].total == 0.0


def test_the_fallback_is_decided_over_the_layouts_within_the_limits():
    wide, split = _trial(4, 1, {8: 860}), _trial(2, 2, {8: 650})  # no joules per token
    crawl = _trial(1, 4, {8: 100})  # below efficiency's floor of half the best tok/s, with a reading
    crawl.metrics.by_concurrency["8"].joules_per_token = 0.3
    by = {id(s.result): s for s in mix_scores([wide, split, crawl], "efficiency", Constraints(), {8: 1.0})}
    assert by[id(wide)].total == 1.0 and by[id(split)].total == pytest.approx(650 / 860)
    assert by[id(crawl)].total == 0.0 and not by[id(crawl)].feasible


def test_efficiency_falls_back_to_tok_s_only_where_no_layout_has_an_energy_reading():
    wide, split = _trial(4, 1, WIDE), _trial(2, 2, SPLIT)  # no joules per token measured
    scores = mix_scores([wide, split], "efficiency", Constraints(), {8: 1.0})
    assert scores[0].result is wide and scores[1].total == pytest.approx(664.8 / 861.5)
    split.metrics.by_concurrency["8"].joules_per_token = 0.5  # one reading: it ranks ahead, as rank_by_level ranks it
    scores = mix_scores([wide, split], "efficiency", Constraints(), {8: 1.0})
    assert scores[0].result is split and scores[1].total == 0.0


def test_a_layout_that_misses_the_limits_at_a_level_of_the_mix_ranks_behind_every_one_that_does_not():
    # wide answers its first token too slowly at 64 users for the balanced goal's 500 ms ceiling
    wide, split = _trial(4, 1, WIDE, ttft_p95={64: 900}), _trial(2, 2, SPLIT)
    scores = mix_scores([wide, split], "balanced", Constraints(), parse_traffic_mix("8=0.9,64=0.1"))
    assert [s.result for s in scores] == [split, wide]  # wide's higher total does not buy back the limit
    assert scores[1].total > scores[0].total and not scores[1].feasible and scores[1].missed == [64]
    # faster than any layout within the limits there, it still sets no best and earns nothing at that level
    fast = _trial(4, 1, {8: 861.5, 64: 3000}, ttft_p95={64: 900})
    by = {id(s.result): s for s in mix_scores([fast, split], "balanced", Constraints(), {64: 1.0})}
    assert by[id(split)].by_level[64] == 1.0 and by[id(fast)].by_level[64] == 0.0


def test_a_trial_without_a_level_of_the_mix_is_not_scored_rather_than_scored_nothing():
    wide, partial = _trial(4, 1, WIDE), _trial(1, 4, {64: 3200})
    scores = mix_scores([wide, partial], "throughput", Constraints(), parse_traffic_mix("8=1,64=1"))
    assert [s.result for s in scores] == [wide]  # partial never ran 8 users
    with pytest.raises(ValueError, match="levels measured: 8, 32, 64"):
        mix_scores([wide], "throughput", Constraints(), {16: 1.0})


def _launch(cfg):
    return ["vllm", "serve", "m", "--tensor-parallel-size", str(cfg.tp)]


def test_a_mostly_quiet_mix_serves_the_layout_fastest_for_few_users(machine):
    p = _calibrated(machine, MEASURED)
    assert (p.config.tp, p.replicas) == (2, 2)  # calibration serves the best over both levels weighed alike
    quiet = repick_for_mix(p, parse_traffic_mix("8=0.8,64=0.2"), _launch)
    assert (quiet.config.tp, quiet.replicas) == (4, 1)
    assert quiet.launch_args == _launch(quiet.config) and quiet.traffic_mix == {"8": 0.8, "64": 0.2}
    assert quiet.served_concurrency == 64  # the busiest level the new pick met the goal at
    note = quiet.notes[-1]
    assert note.startswith("traffic mix 8=0.8,64=0.2: serving tp=4") and "calibration's pick, 2 replicas" in note
    assert p.traffic_mix is None and (p.config.tp, p.replicas) == (2, 2)  # the calibrated profile is untouched
    busy = repick_for_mix(p, parse_traffic_mix("64=1"), _launch)  # a twin of the pick ties it: the pick stays
    assert (busy.config.key(), busy.replicas, busy.launch_args) == (p.config.key(), 2, p.launch_args)
    assert "calibration's pick" not in busy.notes[-1]


def test_the_served_concurrency_is_the_new_picks_own_and_a_fall_is_said(machine):
    # tp=4 answers its first token too slowly at 64 users for balanced's 500 ms ceiling
    p = _calibrated(machine, MEASURED, objective="balanced", ttft_by_shape={(4, 1): {64: 900}})
    p = p.model_copy(update={"objective": "balanced"})
    assert (p.config.tp, p.replicas, p.served_concurrency) == (2, 2, 64)
    quiet = repick_for_mix(p, parse_traffic_mix("8=1"), _launch)  # 64 users are no part of this mix
    assert (quiet.config.tp, quiet.replicas, quiet.served_concurrency) == (4, 1, 8)
    assert any("met the goal's limits up to 8 users, calibration's pick up to 64" in n for n in quiet.notes)
    mostly = repick_for_mix(p, parse_traffic_mix("8=0.9,64=0.1"), _launch)  # with 64 in the mix, tp=4 is out
    assert (mostly.config.tp, mostly.replicas, mostly.served_concurrency) == (2, 2, 64)


def test_calibrations_pick_stays_unless_the_mix_beats_it_by_more_than_the_noise(machine):
    p = _calibrated(machine, {(1, 4): {8: 470, 64: 2000}, (2, 2): {8: 845, 64: 2850}, (4, 1): {8: 860, 64: 2500}})
    near = repick_for_mix(p, parse_traffic_mix("8=1"), _launch)  # tp=4 ahead by 1.8% at 8 users: within noise
    assert (near.config.tp, near.replicas) == (2, 2)
    p = _calibrated(machine, {(1, 4): {8: 470, 64: 2000}, (2, 2): {8: 835, 64: 2850}, (4, 1): {8: 860, 64: 2500}})
    past = repick_for_mix(p, parse_traffic_mix("8=1"), _launch)  # ahead by 2.9%
    assert (past.config.tp, past.replicas) == (4, 1)


def test_calibrations_pick_is_not_kept_on_the_noise_band_where_it_misses_the_limits(machine):
    # the replicas, best at 64 users, answer too slowly at 8 users for balanced's ceiling. Calibration now serves
    # tp=4, which meets it at both; a profile from before 0.6.0 served the busiest level's winner, set here.
    p = _calibrated(machine, MEASURED, objective="balanced", ttft_by_shape={(2, 2): {8: 900}})
    assert (p.config.tp, p.replicas) == (4, 1)
    split = next(r for r in p.calibration_table if r.stage == "layout" and (r.config.tp, r.replicas) == (2, 2)
                 and r.config.batch == p.config.batch)
    p = p.model_copy(update={"objective": "balanced", "config": split.config, "replicas": 2})
    served = repick_for_mix(p, parse_traffic_mix("8=0.02,64=0.98"), _launch)  # it scores highest, but misses at 8
    assert (served.config.tp, served.replicas) == (4, 1)
    assert "missed the limits at 8 users" in served.notes[-1]


def test_calibrations_pick_is_never_dropped_unweighed(machine):
    # one GPU measured only 64 users (the single-GPU search stops at its busiest level within limits) and won there
    p = _calibrated(machine, MEASURED, ref_levels={64: 4000})
    assert p.replicas == 1 and p.config.tp in (None, 1)
    with pytest.raises(ValueError, match="calibration's pick .* was not measured at every level of the mix"):
        choose_for_mix(p, parse_traffic_mix("8=0.5,64=0.5"))
    assert repick_for_mix(p, {64: 1.0}, _launch).replicas == 1  # a level it measured: weighed, and it stays


@pytest.mark.parametrize("layout, shape", [("tp", (4, 1)), ("replicas", (1, 4))])
def test_a_layout_asked_for_by_name_is_never_swapped_for_one_gpu(machine, layout, shape):
    p = _calibrated(machine, MEASURED, layout=layout, ref_levels={8: 5000, 64: 9000})  # one GPU fastest everywhere
    assert p.layout == layout and (p.config.tp or 1, p.replicas) == shape
    served = repick_for_mix(p, parse_traffic_mix("8=1"), _launch)
    assert (served.config.tp or 1, served.replicas) == shape


def test_a_mix_no_layout_meets_the_limits_of_is_refused(machine):
    p = _calibrated(machine, MEASURED, objective="balanced", ref_levels={8: 400},
                    ttft_by_shape={(4, 1): {64: 900}, (2, 2): {64: 900}, (1, 4): {64: 900}})
    p = p.model_copy(update={"objective": "balanced"})
    with pytest.raises(ValueError, match="no measured layout met the balanced limits at every level"):
        choose_for_mix(p, parse_traffic_mix("8=0.5,64=0.5"))


def test_a_profile_picked_at_an_arrival_rate_is_refused(machine):
    p = _calibrated(machine, MEASURED, objective="efficiency")
    p = p.model_copy(update={"objective": "efficiency",
                             "calibration_constraints": {**p.calibration_constraints, "arrival_rate": 2.0}})
    with pytest.raises(ValueError, match="picked on joules per request at 2 req/s"):
        choose_for_mix(p, {8: 1.0})


def test_a_refusal_for_the_limits_names_the_levels_some_layout_met_them_at(machine):
    p = _calibrated(machine, MEASURED, objective="balanced", ref_levels={8: 400},
                    ttft_by_shape={(4, 1): {64: 900}, (2, 2): {64: 900}, (1, 4): {64: 900}})
    p = p.model_copy(update={"objective": "balanced"})
    with pytest.raises(ValueError, match="some layout met them at 8 users"):
        choose_for_mix(p, parse_traffic_mix("8=0.5,64=0.5"))


def test_an_older_profile_that_served_one_gpu_without_its_reference_is_refused_for_what_it_lacks(machine):
    p = _calibrated(machine, MEASURED, ref_levels={8: 5000, 64: 9000}).model_copy(update={"layout_reference": None})
    assert p.replicas == 1
    with pytest.raises(ValueError, match="written before the single-GPU pick was recorded"):
        choose_for_mix(p, {8: 1.0})


def test_a_mix_needs_measured_layouts_and_their_levels(machine):
    hw, reg, base = machine
    with pytest.raises(ValueError, match="measured none"):
        repick_for_mix(base, {8: 1.0}, _launch)
    with pytest.raises(ValueError, match="no measured configuration"):
        repick_for_mix(_calibrated(machine, MEASURED), {16: 1.0}, _launch)
    from rigtune.models import DisaggSpec

    p = _calibrated(machine, MEASURED)
    pair = p.model_copy(update={"disagg": DisaggSpec(prefill=p.config, decode=p.config)})
    with pytest.raises(ValueError, match="disaggregated"):
        repick_for_mix(pair, {8: 1.0}, _launch)


def test_explain_marks_what_serve_would_serve(machine):
    from rigtune.explain import explain_layout

    p = _calibrated(machine, MEASURED)
    lines = explain_layout(p, parse_traffic_mix("8=0.8,64=0.2"))
    i = next(k for k, x in enumerate(lines) if x.startswith("for the traffic mix 8=0.8,64=0.2"))
    assert lines[i + 1].startswith("  tp=4") and lines[i + 1].endswith("<- served for this mix")
    assert "8: 100%" in lines[i + 1]
    assert explain_layout(p, {16: 1.0})[-1].startswith("traffic mix 16=1: no measured")
    assert not any("traffic mix" in x for x in explain_layout(p))
    # within the noise band, serve keeps calibration's pick: explain says so too, though tp=4 scores higher
    near = _calibrated(machine, {(1, 4): {8: 470, 64: 2000}, (2, 2): {8: 845, 64: 2850},
                                 (4, 1): {8: 860, 64: 2500}})
    marked = [x for x in explain_layout(near, {8: 1.0}) if x.endswith("<- served for this mix")]
    assert len(marked) == 1 and marked[0].startswith("  2 replicas of tp=2")


# ---- on the command line


class _Engine:
    """A fake engine Supervisor that remembers the config it was given."""
    base_url = "http://127.0.0.1:9"
    configs: list = []

    def __init__(self, backend, cfg, *args, **kwargs):
        _Engine.configs.append(cfg)

    def start(self):
        pass

    def stop(self):
        pass

    def status(self):
        return {"alive": True, "ready": True}


def _serve(monkeypatch, profile, *args, model="m", hw=None):
    """`rigtune serve MODEL ...` up to uvicorn.run over `profile` (or a --profile file in `args`, on `hw`), with a
    fake engine; (exit code, output, the app or None, whether calibration was asked for)."""
    import rigtune.backends
    import rigtune.pipeline as pipeline
    import rigtune.serve
    import uvicorn
    from typer.testing import CliRunner

    from rigtune import cli

    captured, called = {}, []
    _Engine.configs = []
    if hw is not None:
        monkeypatch.setattr("rigtune.hardware.probe", lambda: hw)
    monkeypatch.delenv("RIGTUNE_API_KEY", raising=False)
    monkeypatch.setattr(pipeline, "resolve_profile", lambda *a, **kw: called.append(True) or profile)
    monkeypatch.setattr(rigtune.backends, "get_backend",
                        lambda *a, **kw: type("B", (), {"materialize": lambda self, *x: None,
                                                        "launch_spec": lambda self, cfg, m, port: type(
                                                            "S", (), {"args": _launch(cfg)})()})())
    monkeypatch.setattr(rigtune.serve, "Supervisor", _Engine)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: captured.setdefault("app", app))
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    result = CliRunner().invoke(cli.app, ["serve", model, *args], env={"COLUMNS": "300"})
    return result.exit_code, result.output, captured.get("app"), called


def test_serve_re_picks_for_a_mix_and_reports_the_profile_it_serves(machine, monkeypatch):
    from fastapi.testclient import TestClient

    p = _calibrated(machine, MEASURED)
    # the default workload measures 1, 4 and 8 users, so the mix keeps to those
    code, out, app, _ = _serve(monkeypatch, p, "--layout", "auto", "--traffic-mix", "8=1")
    assert code == 0, out
    served = TestClient(app).get("/rigtune/profile").json()
    assert (served["replicas"], served["config"]["tp"]) == (1, 4) and served["traffic_mix"] == {"8": 1.0}
    assert served["launch_args"] == _launch(p.config.model_copy(update={"tp": 4}))
    assert [c.tp for c in _Engine.configs] == [4]  # the engine started is the one the mix picked
    assert "serving tp=4" in out


def test_serve_refuses_before_calibrating_what_it_can(machine, monkeypatch):
    p = _calibrated(machine, MEASURED)
    for args, said in ((["--layout", "auto", "--traffic-mix", "8=0"], "is not LEVEL=WEIGHT"),
                       (["--traffic-mix", "8=1"], "add --layout auto"),  # the default layout measures none
                       (["--layout", "auto", "--traffic-mix", "16=1"], "levels 16 are not measured by this workload")):
        code, out, _, called = _serve(monkeypatch, p, *args)
        assert code == 2 and not called and said in out, out
    hw, reg, base = machine
    code, out, _, called = _serve(monkeypatch, base, "--layout", "auto", "--traffic-mix", "8=1")
    assert code == 2 and called and "measured none" in out


def test_serve_profile_checks_this_machine_against_the_layout_the_mix_serves(machine, monkeypatch, tmp_path):
    p = _calibrated(machine, MEASURED, ref_levels={8: 500, 64: 4000})  # one GPU served, tp=4 best at 8 users
    assert p.replicas == 1 and p.config.tp in (None, 1)
    path = tmp_path / "p.json"
    path.write_text(p.model_dump_json(), encoding="utf-8")
    one = p.hardware.model_copy(update={"gpus": p.hardware.gpus[:1]})
    code, out, _, called = _serve(monkeypatch, p, "--profile", str(path), "--traffic-mix", "8=1", model=p.model_id,
                                  hw=one)
    assert code == 2 and not called and "not served here: it needs 4 GPU(s) and this machine has 1" in out
    # the other way round: a pick that needs every GPU, and a mix that serves one GPU, which this machine has
    four = _calibrated(machine, MEASURED, ref_levels={8: 2000, 64: 900})  # replicas served, one GPU best at 8
    assert four.replicas == 2
    path.write_text(four.model_dump_json(), encoding="utf-8")
    code, out, _, _ = _serve(monkeypatch, four, "--profile", str(path), model=four.model_id, hw=one)
    assert code == 2 and "it needs 4 GPU(s)" in out  # without the mix, calibration's pick is what is checked
    code, out, _, _ = _serve(monkeypatch, four, "--profile", str(path), "--traffic-mix", "8=1", model=four.model_id,
                             hw=one)
    assert code == 0, out
    assert [(c.tp or 1) for c in _Engine.configs] == [1]


def test_explain_takes_a_mix(machine, tmp_path):
    from typer.testing import CliRunner

    from rigtune import cli

    path = tmp_path / "p.json"
    path.write_text(_calibrated(machine, MEASURED).model_dump_json(), encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["explain", str(path), "--traffic-mix", "8=0.8,64=0.2"])
    assert result.exit_code == 0, result.output
    assert "<- served for this mix" in result.output
    assert CliRunner().invoke(cli.app, ["explain", str(path), "--traffic-mix", "x"]).exit_code == 2


def test_explain_says_a_profile_without_layouts_has_nothing_to_weigh(machine, tmp_path):
    from typer.testing import CliRunner

    from rigtune import cli

    hw, reg, base = machine
    path = tmp_path / "single.json"
    path.write_text(base.model_dump_json(), encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["explain", str(path), "--traffic-mix", "8=1"], env={"COLUMNS": "300"})
    assert "traffic mix 8=1: this profile measured no layout" in result.output


def test_explain_keeps_the_mix_in_the_command_it_points_to(machine, spec, tmp_home, monkeypatch):
    import io as text_io
    from pathlib import Path

    from rich.console import Console
    from typer.testing import CliRunner

    from rigtune import cache, cli

    hw, reg, base = machine
    seeded = base.model_copy(update={"notes": [*base.notes, "seed measured as x", "seed: your flags were kept"]})
    layouts = _calibrated(machine, MEASURED)
    monkeypatch.setattr(cache, "list_profiles", lambda: [(Path("a.json"), seeded), (Path("b d.json"), layouts)])
    out = text_io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=100_000))
    result = CliRunner().invoke(cli.app, ["explain", spec.hf_id.split("/")[1], "--traffic-mix", "8=0.8,64=0.2"])
    assert result.exit_code == 0, result.exception
    assert ("layouts were measured in another cached profile: rigtune explain 'b d.json' --traffic-mix "
            "8=0.8,64=0.2") in out.getvalue()
