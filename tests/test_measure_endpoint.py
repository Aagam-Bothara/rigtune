"""benchmarks/measure_endpoint.py: one server measured with rigtune's load generator, every repeat written."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from tests.test_measure_and_proxy import _Server, fake_upstream

ROOT = Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location("measure_endpoint", ROOT / "benchmarks" / "measure_endpoint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_server_is_measured_at_each_level_and_every_repeat_is_kept(tmp_path):
    out = tmp_path / "stock.json"
    app = fake_upstream(token_delay_s=0.0)
    with _Server(app) as s:
        code = _script().main(["--label", "stock-dp4", "--url", s.url + "/", "--model", "fake", "--tokenizer", "none", "--levels", "1,2",
                               "--repeats", "2", "--out", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and data["label"] == "stock-dp4" and data["levels"] == [1, 2]
    assert [r["repeat"] for r in data["runs"]] == [1, 2]
    for run in data["runs"]:
        m = run["metrics"]
        assert m["failed"] == 0 and m["tok_s"] > 0 and set(m["by_concurrency"]) == {"1", "2"}
    assert app.state.peak_in_flight <= 2  # no more users than the top level


def test_a_tokenizer_with_its_own_code_is_loaded_only_when_trusted(tmp_path, monkeypatch):
    from rigtune.calibrate.tokens import TokenCounter

    asked = []
    monkeypatch.setattr(TokenCounter, "for_model", classmethod(
        lambda cls, hf_id, token=None, trust_remote_code=False: (asked.append((hf_id, trust_remote_code)), cls())[1]))
    with _Server(fake_upstream(token_delay_s=0.0)) as s:
        for extra in ([], ["--trust-remote-code"]):
            assert _script().main(["--label", "q", "--url", s.url, "--model", "fake", "--tokenizer", "org/tok",
                                   "--levels", "1", "--out", str(tmp_path / "q.json"), *extra]) == 0
    assert asked == [("org/tok", False), ("org/tok", True)]


def test_a_server_that_fails_requests_says_so(tmp_path):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    broken = FastAPI()
    broken.add_api_route("/v1/completions", lambda: JSONResponse({"error": "no"}, status_code=500), methods=["POST"])
    out = tmp_path / "down.json"
    with _Server(broken) as s:
        code = _script().main(["--label", "down", "--url", s.url, "--model", "fake", "--tokenizer", "none", "--levels", "1", "--out",
                               str(out)])
    assert code == 1 and json.loads(out.read_text(encoding="utf-8"))["runs"][0]["metrics"]["failed"] > 0


def test_levels_must_be_given(tmp_path):
    assert _script().main(["--label", "x", "--url", "http://h", "--model", "m", "--levels", "", "--out",
                           str(tmp_path / "x.json")]) == 2


def _peak(events):
    now = peak = 0
    for kind, _ in events:
        now += 1 if kind == "arrive" else -1
        peak = max(peak, now)
    return peak


def test_a_session_file_is_dealt_to_the_levels_asked_for(tmp_path):
    """The levels go in before the file is read: dealt to the preset's three levels instead, a level of 4 got two
    sessions of its own and ran two users."""
    from tests.test_explicit_replay import recording_engine, write_agent_file

    trace = write_agent_file(tmp_path, n=12, steps=5)
    app = recording_engine(delay_s=0.05)
    with _Server(app) as s:
        code = _script().main(["--label", "x", "--url", s.url, "--model", "m", "--tokenizer", "none", "--levels", "4",
                               "--workload-file", str(trace), "--out", str(tmp_path / "x.json")])
    assert code == 0 and _peak(app.state.events) >= 3


def test_each_repeat_takes_a_trace_of_its_own(tmp_path):
    from tests.test_explicit_replay import recording_engine, write_agent_file

    first = write_agent_file(tmp_path, n=12, steps=5, name="s1.jsonl")
    second = tmp_path / "s2.jsonl"
    second.write_text(first.read_text(encoding="utf-8").replace("memory of a", "memory of b")
                      .replace('"session": "a', '"session": "b'), encoding="utf-8")
    app = recording_engine()
    out = tmp_path / "two.json"
    with _Server(app) as s:
        args = ["--label", "x", "--url", s.url, "--model", "m", "--tokenizer", "none", "--levels", "2",
                "--workload-file", str(first), "--workload-file", str(second), "--out", str(out)]
        assert _script().main(args) == 0
        assert _script().main([*args, "--repeats", "3"]) == 2  # one repeat per file, or say so
    runs = json.loads(out.read_text(encoding="utf-8"))["runs"]
    assert [Path(r["file"]).name for r in runs] == ["s1.jsonl", "s2.jsonl"]
    seen = {b["messages"][1]["content"].split()[2][0] for b in app.state.bodies}
    assert seen == {"a", "b"}
