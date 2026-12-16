"""`rigtune recipes run`: commands launched as written, once each, on prompts no other run sends, and a fair verdict."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from typer.testing import CliRunner

from rigtune import recipes as R
from rigtune.calibrate.measure import _level_workload
from rigtune.calibrate.tokens import TokenCounter
from rigtune.models import TrialMetrics

ROOT = Path(__file__).resolve().parent.parent
ASK_ITS_NAME = R._served_name  # the real one: most tests here replace it


def _prompts(tmp_path, n=400, name="bulk.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps({"prompt": f"{name} prompt {i} " + "word " * 20}) + "\n" for i in range(n)),
                 encoding="utf-8")
    return p


def _chats(tmp_path, n=200, turns=3, name="agents.jsonl"):
    lines = []
    for i in range(n):
        messages = []
        for t in range(turns):
            messages += [{"role": "user", "content": f"{i} {t} " + "word " * 20}, {"role": "assistant", "content": "ok"}]
        lines.append(json.dumps({"session": f"s{i}", "messages": messages}) + "\n")
    p = tmp_path / name
    p.write_text("".join(lines), encoding="utf-8")
    return p


def _file(tmp_path, jobs=None, recipes=None, text=None):
    p = tmp_path / "mine.json"
    p.write_text(text if text is not None else json.dumps({
        "jobs": jobs or {"bulk": {"prompts": "bulk.jsonl", "users": 8}},
        "recipes": recipes or {"a": "vllm serve MODEL --max-num-seqs 128"}}), encoding="utf-8")
    return p


# ---- the file

def test_the_file_shown_to_users_reads(tmp_path):
    _prompts(tmp_path)
    _chats(tmp_path)
    jobs, setups = R.read_file(_file(tmp_path, {
        "bulk": {"prompts": "bulk.jsonl", "users": 64, "goal": "throughput"},
        "agents": {"prompts": "agents.jsonl", "users": [16, 4, 16], "goal": "stream speed",
                   "limits": ["ttft_p95_ms<=2s"], "session_turns": 5, "max_prompt_tokens": 50000}}, {
        "mine-a": "vllm serve MODEL --max-num-seqs 128",
        "mine-b": "python -m sglang.launch_server --model-path MODEL"}), "org/m")
    bulk, agents = jobs
    assert (bulk.users, bulk.goal, bulk.limits) == ((64,), "tok_s", ()) and bulk.prompts == tmp_path / "bulk.jsonl"
    assert (agents.users, agents.goal, agents.session_turns) == ((4, 16), "tpot_ms", 5)
    assert agents.limits[0].bound == 2000 and agents.max_prompt_tokens == 50000
    assert [(s.name, s.engine, s.model) for s in setups] == [("mine-a", "vllm", "org/m"), ("mine-b", "sglang", "org/m")]


JOB = {"prompts": "bulk.jsonl", "users": 8}


@pytest.mark.parametrize("change, said", [
    ({"jobs": {"a": {**JOB, "user": 3}}}, "unknown 'user'"),
    ({"jobs": {"a": {"prompts": "bulk.jsonl"}}}, 'needs "users"'),
    ({"jobs": {"a": {**JOB, "users": 0}}}, "at least 1"),
    ({"jobs": {"a": {**JOB, "users": True}}}, "at least 1"),
    ({"jobs": {"a": {**JOB, "users": []}}}, "is empty"),
    ({"jobs": {"a": {**JOB, "prompts": "gone.jsonl"}}}, "gone.jsonl is not a file"),
    ({"jobs": {"a": {**JOB, "goal": "speed"}}}, "stream speed"),
    ({"jobs": {"a": {**JOB, "goal": "joules_per_token"}}}, "not measured here"),
    ({"jobs": {"a": {**JOB, "limits": "ttft_p95_ms<=2"}}}, "must be a list"),
    ({"jobs": {"a": {**JOB, "limits": ["power_w<=300"]}}}, "not measured here"),
    ({"jobs": {"a": {**JOB, "limits": ["tok_s>=50%best"]}}}, "not a share"),
    ({"jobs": {"a": {**JOB, "limits": ["tok_s<=5"]}}}, "limit is >="),
    ({"jobs": {"[red]": JOB}}, "a name is"),
    ({"jobs": {}}, 'at least one entry in "jobs"'),
    ({"recipes": {"a": ""}}, "must be a server command"),
    ({"recipes": {"a": "docker run vllm"}}, "not a vLLM or SGLang server command"),
    ({"recipes": {"a": "vllm serve MODEL"}}, "give the model after the file"),
    ({"recipes": {"a": "vllm serve --max-num-seqs 4"}}, "names no model"),
    ({"recipes": {"a": "vllm serve m --ssl-certfile c"}}, "HTTPS"),
    ({"recipes": {"a": "vllm serve 'm"}}, "does not read as a shell command"),
    ({"extra": {}}, "and nothing else"),
])
def test_what_cannot_be_measured_is_refused_before_anything_starts(tmp_path, change, said):
    _prompts(tmp_path)
    data = {"jobs": {"a": JOB}, "recipes": {"a": "vllm serve org/m"}, **change}
    with pytest.raises(R.RecipeError, match=said.replace("(", r"\(")):
        R.read_file(_file(tmp_path, text=json.dumps(data)))


def test_a_name_given_twice_is_not_silently_dropped(tmp_path):
    with pytest.raises(R.RecipeError, match="'a' is given twice"):
        R.read_file(_file(tmp_path, text='{"jobs": {}, "recipes": {"a": "x", "a": "y"}}'))
    with pytest.raises(R.RecipeError, match="line 1"):
        R.read_file(_file(tmp_path, text="{jobs"))
    with pytest.raises(R.RecipeError, match="cannot be read"):
        R.read_file(tmp_path / "none.json")


# ---- a command, as written

def test_a_command_is_launched_as_written_but_for_where_it_listens(monkeypatch):
    from rigtune.backends import vllm

    monkeypatch.setattr(vllm, "_serve_cli", lambda: None)
    s = R.read_command("a", "CUDA_VISIBLE_DEVICES=0,1 vllm serve org/m --host 0.0.0.0 --port=8000 "
                            "--brand-new-switch --max_model_len 32768 -tp 2 --lora-modules a=b c=d "
                            "--speculative-config '{\"method\": \"x\"}' --dp 2")
    args = ["vllm", "serve", "org/m", "--brand-new-switch", "--max_model_len", "32768", "-tp", "2", "--lora-modules",
            "a=b", "c=d", "--speculative-config", '{"method": "x"}', "--dp", "2"]
    assert list(s.args) == args and s.env == {"CUDA_VISIBLE_DEVICES": "0,1"} and s.ctx == 32768
    spec = R.launch_spec(s, 1234)
    assert spec.args == [*args, "--host", "127.0.0.1", "--port", "1234"] and spec.env == s.env
    assert s.shown.startswith("CUDA_VISIBLE_DEVICES=0,1 vllm serve org/m --brand-new-switch")


def test_requests_use_the_name_and_tokenizer_the_command_sets():
    plain = R.read_command("a", "python3 -m sglang.launch_server --model-path=MODEL --trust-remote-code", "org/m")
    assert (plain.model, plain.served, plain.tokenizer, plain.trust_remote_code) == ("org/m", "org/m", "org/m", True)
    named = R.read_command("a", "vllm serve org/m --served-model-name short --tokenizer org/t")
    assert (named.model, named.served, named.tokenizer, named.trust_remote_code) == ("org/m", "short", "org/t", False)
    assert R.read_command("a", "sglang serve --model-path org/m").engine == "sglang"
    assert R.read_command("a", "/opt/v/bin/vllm serve org/m").args[0] == "/opt/v/bin/vllm"


def test_a_bare_program_is_the_one_rigtune_launches_engines_with(monkeypatch):
    from rigtune import hardware
    from rigtune.backends import vllm

    monkeypatch.setattr(hardware, "sglang_python", lambda: "/sg/python")
    monkeypatch.setattr(vllm, "_serve_cli", lambda: "/v/vllm")

    def program(command):
        return R.launch_spec(R.read_command("a", command), 1).args[0]

    assert program("python -m sglang.launch_server --model-path m") == "/sg/python"
    assert program("/mine/python -m sglang.launch_server --model-path m") == "/mine/python"
    assert program("python -m vllm.entrypoints.openai.api_server --model m") == sys.executable
    assert program("vllm serve m") == "/v/vllm"


@pytest.mark.parametrize("flag", ["--api-key s3cret", "--api-key=s3cret", "--api_key s3cret", "--api-k s3cret",
                                  "--api-key s3cret s3cret2", "--api s3cret"])
def test_a_client_key_is_left_out_and_never_shown(flag):
    s = R.read_command("a", f"vllm serve org/m {flag} --max-num-seqs 4")
    assert "s3cret" in s.hidden  # known, so it is kept out of whatever the engine says
    s = dataclasses.replace(s, hidden=())
    assert list(s.args) == ["vllm", "serve", "org/m", "--max-num-seqs", "4"]
    assert "s3cret" not in repr(s) and "--api-key is left out" in s.notes[0]


def test_a_hub_token_goes_to_the_environment():
    s = R.read_command("a", "MY_API_KEY=s3cret vllm serve org/m --hf-token hf_s3cret")
    assert s.env == {"MY_API_KEY": "s3cret", "HF_TOKEN": "hf_s3cret"} and "hf-token" not in " ".join(s.args)
    assert s.shown == "MY_API_KEY=*** HF_TOKEN=*** vllm serve org/m" and {"s3cret", "hf_s3cret"} <= set(s.hidden)
    bare = R.read_command("a", "vllm serve org/m --hf-token -tp 2 --max-num-seqs 4")  # the saved login
    assert list(bare.args) == ["vllm", "serve", "org/m", "--hf-token", "-tp", "2", "--max-num-seqs", "4"] and not bare.env


@pytest.mark.parametrize("command, shown", [
    ("vllm serve org/m --watermark-config '{\"key\": 987654321}'", "vllm serve org/m --watermark-config ***"),
    ("python -m sglang.launch_server --model-path m --watermark-key 987654321",
     "python -m sglang.launch_server --model-path m --watermark-key ***"),
    ("vllm serve org/m --x-y '{\"a\": [{\"bucket\": \"b\", \"secret_key\": 987654321, \"n\": 5}]}'",
     "vllm serve org/m --x-y '{\"a\": [{\"bucket\": \"b\", \"secret_key\": \"***\", \"n\": 5}]}'"),
    ("vllm serve org/m --kv-transfer-config.extra.access_key 987654321", "vllm serve org/m "
     "--kv-transfer-config.extra.access_key ***"),
    ("HTTPS_PROXY=http://me:987654321@host CUDA_VISIBLE_DEVICES=0 vllm serve org/m",
     "HTTPS_PROXY=*** CUDA_VISIBLE_DEVICES=0 vllm serve org/m"),
    ("vllm serve org/m --otlp-traces-endpoint http://me:987654321@host/x",
     "vllm serve org/m --otlp-traces-endpoint 'http://***@host/x'"),
    ("VLLM_SECRET_KEY=987654321 vllm serve org/m", "VLLM_SECRET_KEY=*** vllm serve org/m"),
])
def test_a_secret_is_launched_but_hidden_wherever_it_is_written(command, shown):
    s = R.read_command("a", command)
    assert s.shown == shown and "987654321" in " ".join([*s.args, *s.env.values()])
    assert "987654321" not in R._scrub("ValueError: bad value 987654321", s)
    assert R.launch_spec(s, 1).shown == shown


def test_the_launch_line_a_log_prints_is_the_one_without_secrets(tmp_path, caplog):
    from rigtune.backends.base import LaunchSpec, Process

    for spec, line in ((LaunchSpec(args=[sys.executable, "-c", "pass"], shown="python ***"), "launch: python ***"),
                       (LaunchSpec(args=[sys.executable, "-c", "pass"]), f"launch: {sys.executable} -c pass")):
        caplog.clear()
        with caplog.at_level("INFO"):
            proc = Process(spec, 1, "http://127.0.0.1:9/health").start()
            proc.stop()
        assert line in [r.getMessage() for r in caplog.records]


def test_a_key_in_the_environment_does_not_lock_rigtune_out(monkeypatch):
    s = R.read_command("a", "VLLM_API_KEY=s3cret vllm serve org/m")
    assert R.launch_spec(s, 1).env == {"VLLM_API_KEY": ""} and "VLLM_API_KEY" not in s.shown and s.notes
    monkeypatch.setenv("VLLM_API_KEY", "s3cret")
    assert R.launch_spec(R.read_command("a", "vllm serve org/m"), 1).env == {"VLLM_API_KEY": ""}
    assert R.launch_spec(R.read_command("a", "sglang serve org/m"), 1).env == {}


def test_the_model_is_found_where_the_engines_take_it():
    assert R.read_command("a", "sglang serve org/m --tp-size 2").model == "org/m"
    assert R.read_command("a", "vllm serve --port 8000 org/m --dtype auto").model == "org/m"
    assert R.read_command("a", "vllm serve org/m --served short").served == "short"
    with pytest.raises(R.RecipeError, match="write MODEL right after `vllm serve`"):
        R.read_command("a", "vllm serve --dtype bfloat16 org/m")
    with pytest.raises(R.RecipeError, match="--uds"):
        R.read_command("a", "vllm serve org/m --uds /tmp/s")


# ---- what each run sends

def _sent(run, k):
    wl = run.workloads[k].ensure_prompts()
    level = _level_workload(wl, 0, TokenCounter())
    return level.prompts[: level.level_requests(run.users)]


def _jobs(tmp_path, **jobs):
    return R.read_file(_file(tmp_path, jobs), "org/m")[0]


def test_no_prompt_is_sent_twice_to_one_engine(tmp_path):
    _prompts(tmp_path, 400)
    jobs = _jobs(tmp_path, a={"prompts": "bulk.jsonl", "users": [4, 8]}, b={"prompts": "bulk.jsonl", "users": 16})
    runs = R.plan_runs(jobs, 3)
    assert [(r.job.name, r.users) for r in runs] == [("a", 4), ("a", 8), ("b", 16)]
    sent = [p for r in runs for k in range(3) for p in _sent(r, k)]
    assert [len(_sent(r, 0)) for r in runs] == [16, 32, 64] and len(sent) == len(set(sent)) == 3 * 112


def test_a_small_file_is_shared_out_fairly_and_still_never_repeats(tmp_path):
    _prompts(tmp_path, 100)
    runs = R.plan_runs(_jobs(tmp_path, a={"prompts": "bulk.jsonl", "users": 4}, b={"prompts": "bulk.jsonl", "users": 16}), 3)
    sent = [p for r in runs for k in range(3) for p in _sent(r, k)]
    assert len(sent) == len(set(sent)) <= 100
    spare = [len(_sent(r, 0)) - r.users for r in runs]
    assert min(spare) > 0 and abs(spare[0] - spare[1]) <= 1


def test_a_file_that_cannot_reach_its_load_is_refused(tmp_path):
    _prompts(tmp_path, 47)
    with pytest.raises(R.RecipeError, match=r"has 47 prompts.*at least 48 \(3 repeats\)"):
        R.plan_runs(_jobs(tmp_path, a={"prompts": "bulk.jsonl", "users": 16}), 3)
    _prompts(tmp_path, 48, "enough.jsonl")
    [run] = R.plan_runs(_jobs(tmp_path, a={"prompts": "enough.jsonl", "users": 16}), 3)
    assert [len(_sent(run, k)) for k in range(3)] == [16, 16, 16]


def test_conversations_are_not_shared_between_runs_either(tmp_path):
    _chats(tmp_path, 120)
    runs = R.plan_runs(_jobs(tmp_path, a={"prompts": "agents.jsonl", "users": [4, 8]}), 3)
    ids = [s.id for r in runs for k in range(3) for s in r.workloads[k].ensure_prompts().session_list]
    assert all(r.workloads[0].sessions for r in runs) and len(ids) == len(set(ids))


def test_a_jobs_own_limits_on_its_prompts_are_used_and_its_cache_is_watched(tmp_path):
    _chats(tmp_path, 120, turns=12)
    [run] = R.plan_runs(_jobs(tmp_path, a={"prompts": "agents.jsonl", "users": 4, "session_turns": 10,
                                           "max_prompt_tokens": 9000}), 1)
    wl = run.workloads[0]
    assert (wl.turns_cap, wl.prefill_tokens, wl.overload, wl.concurrencies) == (10, 9000, 1.0, (4,))
    assert wl.history == "recorded"  # every setup is sent the file's answers, not its own


def test_a_context_the_job_may_not_fit_is_said_first(tmp_path):
    _prompts(tmp_path)
    jobs, setups = R.read_file(_file(tmp_path, recipes={"small": "vllm serve org/a --max-model-len 512",
                                                        "big": "vllm serve org/b --max-model-len 32768"}))
    said = R.warnings_for(setups, R.plan_runs(jobs, 1))
    assert len(said) == 2 and said[0].startswith("small has a context of 512 tokens and bulk may need")
    assert "different models (org/a, org/b)" in said[1]


# ---- measuring

@pytest.fixture(autouse=True)
def _no_models_endpoint(monkeypatch, request):
    """Stand-in engines answer no HTTP; the tests that start real ones ask them."""
    if "stub" not in request.fixturenames:
        monkeypatch.setattr(R, "_served_name", lambda url, setup: setup.served)


class Engine:
    """A stand-in for a launched server."""

    def start(self):
        return self

    def __init__(self, ready=True, dies_after=None, log=""):
        self.ready, self.left, self.log, self.stopped, self.pid = ready, dies_after, log, 0, 1

    def wait_ready(self, timeout):
        return self.ready

    def alive(self):
        if self.left is None:
            return True
        self.left -= 1
        return self.left >= 0

    def tail_log(self, n):
        return self.log

    def returncode(self):
        return 1

    def stop(self):
        self.stopped += 1


def _level(tok_s=100.0, tpot=10.0, ttft=50.0, ok=True, **pressure):
    return TrialMetrics(tok_s=tok_s, tpot_ms=tpot, ttft_ms=ttft, ttft_p95_ms=ttft * 2, requests=8, failed=0 if ok else 8,
                        output_tokens=80, errors=[] if ok else ["HTTP 400"], cache_pressure=pressure)


def _two(tmp_path, **jobs):
    _prompts(tmp_path)
    jobs, setups = R.read_file(_file(tmp_path, jobs or {"x": JOB, "y": {**JOB, "users": 4}},
                                     {"a": "vllm serve org/m", "b": "python -m sglang.launch_server --model-path org/m"}))
    return jobs, setups


def test_each_setup_starts_once_and_runs_every_job_interleaved(tmp_path):
    jobs, setups = _two(tmp_path)
    engines, order, saves = [], [], []

    def start(setup, port, log):
        engines.append((setup.name, Engine()))
        return engines[-1][1]

    def trial(url, hooks, wl, pid, warmup, request_timeout, on_level):
        order.append((engines[-1][0], wl.concurrencies[0], tuple(wl.prompts), warmup, hooks.metrics_path))
        return TrialMetrics(by_concurrency={str(wl.concurrencies[0]): _level()})

    runs = R.plan_runs(jobs, 2)
    cells = R.measure(setups, runs, [], counter=TokenCounter(), process=start, trial=trial, save=lambda c: saves.append(len(c)))
    assert [n for n, _ in engines] == ["a", "b"] and all(e.stopped == 1 for _, e in engines) and saves == [2, 4]
    assert [(u, w) for _, u, _, w, _ in order[:4]] == [(8, True), (4, True), (8, False), (4, False)]
    assert {m for _, _, _, _, m in order[:4]} == {"/metrics"} and {m for _, _, _, _, m in order[4:]} == {None}
    assert [x[1:4] for x in order[:4]] == [x[1:4] for x in order[4:]]  # the same prompts for every setup
    assert len({x[2] for x in order[:4]}) == 4  # and prompts of its own for every repeat
    assert all(len(c.runs) == 2 and c.error is None for c in cells)


def test_a_setup_that_does_not_start_fails_alone(tmp_path):
    jobs, setups = _two(tmp_path)
    engines = {"a": Engine(ready=False, log="torch.OutOfMemoryError: CUDA out of memory"), "b": Engine()}
    cells = R.measure(setups, R.plan_runs(jobs, 1), [], counter=TokenCounter(), process=lambda s, p, log: engines[s.name],
                      trial=lambda *a, **kw: _level())
    assert [c.error for c in cells] == ["it did not start: out of memory"] * 2 + [None] * 2
    assert engines["a"].stopped == 1


def test_a_setup_that_stops_part_way_keeps_only_what_it_finished(tmp_path):
    jobs, setups = _two(tmp_path)
    cells = R.measure(setups[:1], R.plan_runs(jobs, 1), [], counter=TokenCounter(), process=lambda *a: Engine(dies_after=0),
                      trial=lambda *a, **kw: _level())
    assert cells[0].error is None and cells[1].error.startswith("the engine stopped during x at 8 users")


def test_failed_requests_or_a_crashed_run_fail_that_job_and_no_other(tmp_path):
    jobs, setups = _two(tmp_path)

    def trial(url, hooks, wl, **kw):
        if wl.concurrencies[0] == 8:
            return _level(ok=False)
        if hooks.metrics_path is None:
            raise OSError("gone")
        return _level()

    cells = R.measure(setups, R.plan_runs(jobs, 2), [], counter=TokenCounter(), process=lambda *a: Engine(), trial=trial)
    assert [(c.job, c.error) for c in cells] == [
        ("x", "8/8 requests failed: HTTP 400"), ("y", None), ("x", "8/8 requests failed: HTTP 400"), ("y", "OSError: gone")]
    assert len(cells[0].runs) == 1  # not sent again


def test_a_program_that_is_not_there_is_said_plainly(tmp_path):
    jobs, _ = _two(tmp_path)
    setup = R.read_command("a", str(tmp_path / "no" / "vllm") + " serve org/m") if sys.platform != "win32" else \
        R.Setup("a", "vllm", (str(tmp_path / "no" / "vllm"), "serve", "org/m"), "org/m", "org/m", "org/m")
    [x, y] = R.measure([setup], R.plan_runs(jobs, 1), [], counter=TokenCounter())
    assert "could not be started" in x.error and x.error == y.error


# ---- the verdict

def _cells(**values):
    """{setup: {(job, users): [levels] or an error}}"""
    out = []
    for s, at in values.items():
        for (j, u), v in at.items():
            out.append(R.Cell(s, j, u, [] if isinstance(v, str) else v))
            if isinstance(v, str):
                out[-1].fail(v)
    return out


def _job(name="x", users=(8,), goal="tok_s", limits=()):
    from rigtune.goals import parse_limit

    return R.Job(name, Path("p"), tuple(users), goal, tuple(parse_limit(x) for x in limits))


def test_the_best_median_wins_and_runs_that_overlap_are_a_tie():
    at = ("x", 8)
    cells = _cells(a={at: [_level(100), _level(102), _level(98)]}, b={at: [_level(90), _level(99), _level(91)]},
                   c={at: [_level(80), _level(81), _level(82)]}, d={at: "boom"})
    [v] = R.judge(cells, [_job()])
    assert (v.best, v.ties, v.why_not) == ("a", ["b"], {"d": "failed: boom"})
    close = _cells(a={at: [_level(100)]}, b={at: [_level(98.5)]}, c={at: [_level(97)]})
    assert R.judge(close, [_job()])[0].ties == ["b"]  # within 2%, whatever the spread
    edge = _cells(a={at: [_level(100)] * 3}, b={at: [_level(98)] * 3})  # 1 - 98 / 100 is a hair over 0.02
    assert R.judge(edge, [_job()])[0].ties == ["b"]
    skewed = _cells(a={at: [_level(10), _level(10), _level(100)]}, b={at: [_level(20)] * 3})  # the median, not the mean
    assert R.judge(skewed, [_job()])[0].best == "b" and skewed[0].read("tok_s") == 10


def test_a_stream_goal_prefers_less_time_per_token():
    at = ("x", 8)
    cells = _cells(a={at: [_level(500, tpot=20), _level(500, tpot=21)]}, b={at: [_level(100, tpot=5), _level(100, tpot=6)]},
                   c={at: [_level(100, tpot=5.9), _level(100, tpot=9)]})
    [v] = R.judge(cells, [_job(goal="tpot_ms")])
    assert (v.best, v.ties) == ("b", ["c"])


def test_a_setup_past_the_jobs_limit_cannot_win_it():
    at = ("x", 8)
    cells = _cells(a={at: [_level(500, ttft=900)]}, b={at: [_level(100, ttft=100)]})
    [v] = R.judge(cells, [_job(limits=["ttft_p95_ms<=1000"])])
    assert v.best == "b" and v.why_not == {"a": "ttft_p95_ms 1,800, limit <=1000"}
    [none] = R.judge(cells, [_job(limits=["tok_s>=1000"])])
    assert none.best is None and set(none.why_not) == {"a", "b"}


def test_the_setup_closest_to_the_best_everywhere_is_named_with_its_worst_gap():
    x, y = ("x", 8), ("y", 8)
    cells = _cells(a={x: [_level(100)], y: [_level(50)]}, b={x: [_level(90)], y: [_level(95)]},
                   c={x: [_level(60)], y: [_level(100)]}, d={x: [_level(99)], y: "boom"})
    jobs = [_job("x"), _job("y")]
    name, share, where = R.one_for_all(cells, R.judge(cells, jobs))
    assert name == "b" and share == pytest.approx(0.10) and where == "x at 8 users"
    assert R.one_for_all(cells, R.judge(cells, jobs)[:1]) is None
    broken = _cells(a={x: "boom", y: [_level(1)]}, b={x: [_level(1)], y: "boom"})
    assert R.one_for_all(broken, R.judge(broken, jobs)) is None


def test_a_setup_gains_nothing_past_a_load_only_if_no_later_one_does_better():
    users = (8, 16, 32, 64)
    loads = {"flat": (100, 180, 182, 181), "dip": (100, 180, 182, 300), "falls": (100, 90, 80, 70)}
    cells = _cells(**{n: {("x", u): [_level(t)] for u, t in zip(users, at)} for n, at in loads.items()},
                   broken={("x", 8): [_level(100)], **{("x", u): "boom" for u in users[1:]}})
    assert R.saturation(cells, [_job(users=users)]) == [
        "x: flat gained nothing past 16 users (180 tok/s, then at most 182, at 32)",
        "x: falls gained nothing past 8 users (100 tok/s, then at most 90, at 16)"]
    assert R.saturation(cells, [_job(users=(8,))]) == []


def test_a_metric_one_repeat_lacks_is_not_read_from_the_others():
    at = ("x", 8)
    cells = _cells(a={at: [_level(100), _level(100, tpot=None)]}, b={at: [_level(90), _level(90)]})
    [v] = R.judge(cells, [_job(goal="tpot_ms")])
    assert v.best == "b" and v.why_not == {"a": "tpot_ms was not measured"}


def test_the_record_holds_the_command_with_its_environment_and_no_secret(tmp_path, hw_a100):
    jobs, _ = _two(tmp_path)
    setup = R.read_command("a", "MY_KEY=s3cret CUDA_VISIBLE_DEVICES=1 vllm serve org/m")
    data = R.record([], [setup], R.plan_runs(jobs, 1), 1, hw_a100)
    assert data["recipes"]["a"]["command"] == "MY_KEY=*** CUDA_VISIBLE_DEVICES=1 vllm serve org/m"
    assert data["gpus"] == [hw_a100.gpus[0].name] and "s3cret" not in json.dumps(data)


def test_the_table_says_speed_per_user_and_how_far_behind(monkeypatch):
    from rich.console import Console

    from rigtune import cli

    shown = Console(width=260, record=True, quiet=False)
    monkeypatch.setattr(cli, "console", shown)
    at = ("x", 8)
    a = [_level(1000, tpot=8, cache_peak=c, waiting_peak=w) for c, w in ((0.25, 1), (0.75, 3), (0.5, 2))]
    a[0].failed, a[1].client_bound = 2, True
    cli._print_recipes(_cells(a={at: a}, b={at: [_level(750, tpot=10)] * 3}, c={at: "boom"}), [_job()], 3)
    text = shown.export_text()
    rows = [r for r in text.splitlines() if " a " in r or " b " in r or " c " in r]
    assert "125.0" in rows[0] and "best" in rows[0] and "75%" in rows[0] and " 3 " in rows[0]
    assert "2 of 24 requests failed" in rows[0] and "load generator" in rows[0] and "cache and waiting are the highest" in text
    assert "100.0" in rows[1] and "25% behind" in rows[1] and "failed: boom" in rows[2]


# ---- the same work for every setup, at the load it says

def _replay(tmp_path, jobs, setups, delay=lambda name, body: 0.0, answer="x y", repeats=1, counter=None, monkeypatch=None):
    """Measure with the real load generator against a local server; returns the cells and, per setup, the bodies sent
    (warm-ups aside) and the most in flight."""
    import asyncio

    from tests.test_measure_and_proxy import _Server

    sent, state = {}, {"now": 0, "most": {}, "name": None}
    app = FastAPI()

    async def reply(req: Request):
        body = await req.json()
        name = state["name"]
        if body.get("max_tokens") != 16:
            sent.setdefault(name, []).append(json.dumps(body.get("messages") or body.get("prompt")))

        async def gen():
            state["now"] += 1
            state["most"][name] = max(state["most"].get(name, 0), state["now"])
            try:
                await asyncio.sleep(0.02 + delay(name, body))
                text = answer(name) if callable(answer) else answer
                yield f"data: {json.dumps({'choices': [{'text': text, 'delta': {'content': text}}]})}\n\n"
                yield f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': 2, 'prompt_tokens': 9}})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                state["now"] -= 1

        return StreamingResponse(gen(), media_type="text/event-stream")

    app.post("/v1/completions")(reply)
    app.post("/v1/chat/completions")(reply)
    with _Server(app) as server:
        port = int(server.url.rsplit(":", 1)[1])
        monkeypatch.setattr(R, "free_port", lambda: port)

        def process(setup, p, log):
            state["name"] = setup.name
            return Engine()

        cells = R.measure(setups, R.plan_runs(jobs, repeats), [], process=process, counter=counter or TokenCounter())
    return cells, sent, state["most"]


def _ab(tmp_path, **job):
    return R.read_file(_file(tmp_path, {"x": job}, {"a": "sglang serve org/m", "b": "sglang serve org/m"}))


def test_long_conversations_keep_every_user_busy(tmp_path, monkeypatch):
    _chats(tmp_path, 40, turns=12)
    jobs, setups = _ab(tmp_path, prompts="agents.jsonl", users=8, session_turns=12)
    [cell, _], sent, most = _replay(tmp_path, jobs, setups, monkeypatch=monkeypatch)
    assert cell.error is None and most["a"] == 8 and len(sent["a"]) == 16 * 12  # 2 conversations a user, to their end


def test_a_setups_speed_and_answers_do_not_change_what_it_is_sent(tmp_path, monkeypatch):
    _chats(tmp_path, 40, turns=5)
    jobs, setups = _ab(tmp_path, prompts="agents.jsonl", users=4, session_turns=5)
    cells, sent, _ = _replay(tmp_path, jobs, setups, monkeypatch=monkeypatch, repeats=2, answer=lambda name: f"from {name}",
                             delay=lambda name, body: 0.05 if name == "b" and len(body["messages"]) == 1 else 0.0)
    assert [c.error for c in cells] == [None, None]
    assert sorted(sent["a"]) == sorted(sent["b"]) and len(sent["a"]) == len(set(sent["a"])) == 2 * 8 * 5


def test_recorded_requests_are_the_same_for_every_setup_too(tmp_path, monkeypatch):
    p = tmp_path / "agent.jsonl"
    p.write_text("".join(json.dumps({"session": str(i), "requests": [
        {"messages": [{"role": "user", "content": f"{i}.{j}"}]} for j in range(6)]}) + "\n" for i in range(10)),
        encoding="utf-8")
    jobs, setups = _ab(tmp_path, prompts="agent.jsonl", users=2)
    cells, sent, _ = _replay(tmp_path, jobs, setups, monkeypatch=monkeypatch,
                             delay=lambda name, body: 0.08 if name == "b" and body["messages"][0]["content"] == "7.0" else 0)
    assert [c.error for c in cells] == [None, None] and sorted(sent["a"]) == sorted(sent["b"])


def test_long_prompts_are_cut_once_for_every_setup(tmp_path, monkeypatch):
    p = tmp_path / "long.jsonl"
    p.write_text("".join(json.dumps({"prompt": f"{i:03d}" + "a" * 397}) + "\n" for i in range(16)), encoding="utf-8")
    jobs, setups = _ab(tmp_path, prompts="long.jsonl", users=4, max_prompt_tokens=64)
    counters = iter([TokenCounter(encode=len, name="one"), TokenCounter(encode=lambda t: len(t) // 4, name="four")])
    monkeypatch.setattr(TokenCounter, "for_model", classmethod(lambda cls, *a, **kw: next(counters)))
    _, sent, _ = _replay(tmp_path, jobs, setups, monkeypatch=monkeypatch, counter=TokenCounter(encode=len, name="one"))
    assert sorted(sent["a"]) == sorted(sent["b"]) and max(len(json.loads(x)) for x in sent["a"]) <= 64


def test_a_load_that_was_never_reached_is_not_a_result(tmp_path, monkeypatch):
    p = tmp_path / "s.jsonl"
    p.write_text("".join(json.dumps({"session": str(i), "messages": [
        {"role": "user", "content": "x" if i == 0 else "a" * 500}]}) + "\n" for i in range(8)), encoding="utf-8")
    jobs, setups = _ab(tmp_path, prompts="s.jsonl", users=8, max_prompt_tokens=64)
    [cell, _], _, _ = _replay(tmp_path, jobs, setups, monkeypatch=monkeypatch)
    assert cell.error == ("only 1 of 8 users were ever busy at once: 7 conversations were stopped before a prompt that "
                          "was too long")
    assert R.judge([cell], jobs)[0].best is None


def test_prompts_that_become_the_same_text_are_said(tmp_path):
    p = tmp_path / "same.jsonl"
    p.write_text("".join(json.dumps({"prompt": "a" * 256 + str(i)}) + "\n" for i in range(32)), encoding="utf-8")
    runs = R.plan_runs(_jobs(tmp_path, x={"prompts": "same.jsonl", "users": 4, "max_prompt_tokens": 64}), 2)
    [said] = R.freeze(runs, TokenCounter())
    assert said.startswith("x: 31 of the 32 prompts sent to a setup repeat another's text")
    _prompts(tmp_path)
    assert R.freeze(R.plan_runs(_jobs(tmp_path, x=JOB), 2), TokenCounter()) == []


# ---- what a number means, and what is saved

def test_a_whole_answers_time_is_measured_not_estimated(tmp_path, monkeypatch):
    from rigtune.calibrate.measure import RequestOutcome

    jobs, setups = _two(tmp_path, x={**JOB, "goal": "request_latency_ms"})
    took = {"/metrics": [0.05] * 12 + [1.05] * 4, None: [0.15] * 16}

    def trial(url, hooks, wl, on_level, **kw):
        failed = [RequestOutcome(ok=False, duration_s=90.0, error="HTTP 500")] * 40  # not an answer
        on_level(8, [RequestOutcome(ok=True, duration_s=t) for t in took[hooks.metrics_path]] + failed)
        return _level()

    cells = R.measure(setups, R.plan_runs(jobs, 1), [], counter=TokenCounter(), process=lambda *a: Engine(), trial=trial)
    assert [c.read("request_latency_ms") for c in cells] == [50.0, 150.0] and R.judge(cells, jobs)[0].best == "a"


def test_a_p95_is_unknown_when_more_than_one_in_twenty_failed():
    at = ("x", 16)
    few, many = _level(ttft=40), _level(ttft=40)
    few.requests, few.failed, many.requests, many.failed = 64, 3, 64, 6
    cells = _cells(few={at: [few]}, many={at: [many]})
    [v] = R.judge(cells, [_job(users=(16,), limits=["ttft_p95_ms<=200"])])
    assert v.best == "few" and v.why_not == {"many": "ttft_p95_ms unknown, 6 of 64 requests failed, limit <=200"}


def test_an_engines_own_words_are_shown_but_not_saved(tmp_path, hw_a100):
    jobs, _ = _two(tmp_path, x=JOB)
    setup = R.read_command("a", "vllm serve org/m --some-token s3cret1")
    runs = R.plan_runs(jobs, 1)

    def trial(*a, **kw):
        m = _level(ok=False)
        m.errors = ['HTTP 400: {"message": "invalid prompt: PRIVATE s3cret1"}']
        return m

    for engine in (dict(process=lambda *a: Engine(), trial=trial),
                   dict(process=lambda *a: Engine(ready=False, log="RuntimeError: PRIVATE s3cret1"))):
        lines = []
        cells = R.measure([setup], runs, [], counter=TokenCounter(), say=lines.append, **engine)
        saved = json.dumps(R.record(cells, [setup], runs, 1, hw_a100))
        assert "PRIVATE" in cells[0].error and "PRIVATE" in "".join(lines) and "PRIVATE" not in saved
        assert "s3cret1" not in cells[0].error + "".join(lines) + saved
        assert "8/8 requests failed: HTTP 400" in saved or "it did not start: RuntimeError" in saved


@pytest.mark.parametrize("when", ["start", "trial"])
def test_an_interrupt_stops_the_engine_and_keeps_what_was_finished(tmp_path, when):
    jobs, setups = _two(tmp_path)
    saved, engine = [], Engine()
    if when == "start":
        def start():
            raise KeyboardInterrupt

        engine.start = start
    seen = []

    def trial(*a, **kw):
        seen.append(1)
        if len(seen) == 2:
            raise KeyboardInterrupt
        return _level()

    with pytest.raises(KeyboardInterrupt):
        R.measure(setups, R.plan_runs(jobs, 1), [], counter=TokenCounter(), process=lambda *a: engine, trial=trial,
                  save=lambda c: saved.append([x.error for x in c]))
    assert engine.stopped == 1
    assert saved == [["interrupted", "interrupted"] if when == "start" else [None, "interrupted"]]


def test_the_name_the_server_gives_its_model_is_used():
    from tests.test_measure_and_proxy import _Server

    def answers(names):
        return lambda: {"data": [{"id": n} for n in names]}

    s = R.read_command("a", "vllm serve org/m --config x.yaml")
    for served, want in ((["other"], "other"), (["z", "org/m"], "org/m"), ([], "org/m")):
        app = FastAPI()
        app.get("/v1/models")(answers(served))
        with _Server(app) as server:
            assert ASK_ITS_NAME(server.url, s) == want
    locked = FastAPI()
    locked.get("/v1/models")(lambda: Response(status_code=401))
    with _Server(locked) as server, pytest.raises(R._Failure, match="asks for an API key"):
        ASK_ITS_NAME(server.url, s)
    assert ASK_ITS_NAME("http://127.0.0.1:9", s) == "org/m"


# ---- answers

def _answers(tolerance=0.03, **grades):
    """Answers with each setup's outcomes given: "1" right, "0" wrong, "-" unanswered, None never graded."""
    from types import SimpleNamespace

    return R.Answers(SimpleNamespace(grades={k: v for k, v in grades.items() if v}, set_name="set", sha256="x",
                                     items=range(300)), tolerance, order=list(grades))


def _outcomes(lost=0, gained=0, right=250):
    """Against "1" * 250 + "0" * 50."""
    return "0" * lost + "1" * (right - lost) + "1" * gained + "0" * (300 - right - gained)


def test_a_setup_whose_answers_may_be_worse_cannot_win():
    a = _answers(a=_outcomes(), same=_outcomes(), noisy=_outcomes(10, 10), worse=_outcomes(30, 2), better=_outcomes(0, 20))
    assert a.reference == "a" and a.score("worse") == (222, 300)
    assert [a.check(n)[0] for n in a.order] == [True, True, False, False, True]
    assert set(a.barred()) == {"noisy", "worse"}
    assert "more questions" in a.check("noisy")[1] and "more questions" not in a.check("worse")[1]
    assert a.check("worse")[1].startswith("-9.3 points against a, could be -")
    assert _answers(0.2, a=_outcomes(), worse=_outcomes(30, 2)).barred() == {}
    at = ("x", 8)
    cells = _cells(a={at: [_level(100)]}, worse={at: [_level(900)]})
    [v] = R.judge(cells, [_job()], a.barred())
    assert v.best == "a" and v.why_not["worse"].startswith("answers: -9.3 points")
    assert R.judge(cells, [_job()])[0].best == "worse"  # speed alone


def test_the_reference_is_the_first_setup_that_answered():
    a = _answers(a=None, b=_outcomes(), c=_outcomes())
    assert a.reference == "b" and a.barred() == {"a": "answers: its answers could not be checked"}
    assert _answers(a=None).barred().keys() == {"a"}
    few = _answers(a=_outcomes(), b="1" * 100 + "-" * 200)
    assert few.check("b") == (None, "only 100 of 300 questions were answered by both it and a") and "b" in few.barred()
    assert json.loads(json.dumps(a.record()))["setups"]["a"] == {
        "right": None, "holds": None, "finding": "its answers could not be checked", "outcomes": None}


def test_answers_are_graded_once_a_setup_after_its_runs_and_not_when_it_failed(tmp_path, monkeypatch, hw_a100):
    from rigtune import accuracy_gate
    from rigtune.bench.answers import RowGrader
    from rigtune.evalset import EvalItem

    jobs, setups = _two(tmp_path, x={**JOB, "users": 16}, y={**JOB, "users": 4})
    setups += [R.read_command(n, "vllm serve org/other") for n in ("dead", "failing")]
    order = []
    monkeypatch.setattr(accuracy_gate, "grading_template_kwargs", lambda spec: ({"think": spec.hf_id}, "why"))

    def answer(url, model, items, concurrency, max_tokens, wall, extra_body):
        order.append((model, concurrency, extra_body))
        return ["4"] * len(items)

    grader = RowGrader(items=[EvalItem(messages=[{"role": "user", "content": "2+2"}], answer="4", grader="exact")] * 200, set_name="sums", sha256="x", answer=answer)
    answers = R.Answers(grader)
    runs = R.plan_runs(jobs, 2)
    cells = R.measure(setups, runs, [], counter=TokenCounter(), answers=answers,
                      process=lambda s, p, log: Engine(ready=s.name != "dead"),
                      trial=lambda u, hooks, *a, **kw: order.append("run") or _level(ok=hooks.model_name == "org/m"))
    asked = ("org/m", 16, {"think": "org/m"})  # as many at once as the busiest job
    assert order == ["run"] * 4 + [asked] + ["run"] * 4 + [asked] + ["run"] * 2  # nothing to ask one that failed
    assert answers.order == ["a", "b"] and answers.barred() == {}
    saved = R.record(cells, setups, runs, 2, hw_a100, answers)["answers"]
    assert saved["reference"] == "a" and saved["setups"]["b"]["right"] == 200 and "2+2" not in json.dumps(saved)
    assert "answers" not in R.record(cells, setups, runs, 2, hw_a100)


# ---- the whole command, with real processes

STUB = '''"""Stands in for SGLang: the server tests measure against, started by a real command line."""
import json, os, sys
sys.path.insert(0, os.environ["RIGTUNE_ROOT"])
import uvicorn
from tests.test_measure_and_proxy import fake_upstream
argv = sys.argv[1:]
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
if "--broken" in argv:
    sys.exit("ValueError: this setup cannot start")
app = fake_upstream(token_delay_s=float(argv[argv.index("--delay") + 1]))
app.post("/v1/chat/completions")(lambda: {"choices": [{"message": {"content": argv[argv.index("--says") + 1]},
                                                       "finish_reason": "stop"}]})
app.get("/v1/loads")(lambda: {"loads": [{"token_usage": 0.5, "num_waiting_reqs": 2}]})
uvicorn.run(app, host="127.0.0.1", port=int(argv[argv.index("--port", argv.index("--host")) + 1]), log_level="error")
'''


@pytest.fixture
def stub(tmp_path, monkeypatch):
    from rich.console import Console

    from rigtune import cli

    package = tmp_path / "engine" / "sglang"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "launch_server.py").write_text(STUB, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "engine"))
    monkeypatch.setenv("RIGTUNE_ROOT", str(ROOT))
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "started.jsonl"))
    monkeypatch.setenv("RIGTUNE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("SGLANG_PYTHON", raising=False)
    monkeypatch.setattr(R, "STARTUP_TIMEOUT_S", 60.0)
    monkeypatch.setattr(cli, "console", Console(width=200))  # whatever the terminal the tests run in
    monkeypatch.setattr(cli, "err", Console(stderr=True, width=200))
    return tmp_path


def test_the_command_end_to_end(stub, monkeypatch, hw_cpu):
    import rigtune.hardware as hwmod
    from rigtune.cli import app

    monkeypatch.setattr(hwmod, "probe", lambda: hw_cpu)
    _prompts(stub)
    base = "python -m sglang.launch_server --model-path MODEL --port 30000 --api-key s3cret"
    file = _file(stub, {"bulk": {"prompts": "bulk.jsonl", "users": [2, 4]}},
                 {"slow": base + " --delay 0.01", "fast": base + " --delay 0.0", "broken": base + " --broken"})
    out = stub / "out.json"
    r = CliRunner().invoke(app, ["recipes", "run", str(file), "org/nothing", "--repeats", "2", "--out", str(out)])
    assert r.exit_code == 0, r.output
    started = [json.loads(x) for x in (stub / "started.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(started) == 3 and all(a[:2] == ["--model-path", "org/nothing"] for a in started)
    assert "bulk at 2 users: fast gives the most tokens per second" in r.output
    assert "one setup for everything: fast" in r.output and "this setup cannot start" in r.output
    data = json.loads(out.read_text(encoding="utf-8"))
    cells = {(c["recipe"], c["users"]): c for c in data["cells"]}
    assert len(cells) == 6 and all(len(cells[s, u]["runs"]) == 2 for s in ("slow", "fast") for u in (2, 4))
    assert cells["fast", 4]["runs"][0]["cache_pressure"] == {"cache_peak": 0.5, "waiting_peak": 2}
    assert cells["broken", 2]["error"].startswith("it did not start: ") and cells["broken", 2]["runs"] == []
    everything = r.output + out.read_text(encoding="utf-8")
    assert "s3cret" not in everything and "prompt 1 " not in everything


def test_the_fastest_setup_does_not_win_on_wrong_answers(stub, monkeypatch, hw_cpu):
    import rigtune.hardware as hwmod
    from rigtune.cli import app

    monkeypatch.setattr(hwmod, "probe", lambda: hw_cpu)
    _prompts(stub)
    labelled = stub / "sums.jsonl"
    labelled.write_text("".join(json.dumps({"prompt": f"2+2? ({i})", "answer": "4", "grader": "number"}) + "\n" for i in range(200)),
                        encoding="utf-8")
    base = "sglang serve MODEL".replace("sglang serve", "python -m sglang.launch_server --model-path")
    file = _file(stub, recipes={"trusted": base + " --delay 0.01 --says 4", "fast": base + " --delay 0 --says 5"})
    out = stub / "o.json"
    r = CliRunner().invoke(app, ["recipes", "run", str(file), "org/nothing", "--repeats", "1", "--out", str(out),
                                 "--check-answers", str(labelled), "--check-items", "150"])
    assert r.exit_code == 0, r.output
    assert "bulk at 8 users: trusted gives the most tokens" in r.output and "(cannot win)" in r.output
    assert "answers of trusted: 150 of 150 right, the reference" in r.output and "answers of fast: 0 of 150" in r.output
    saved = json.loads(out.read_text(encoding="utf-8"))["answers"]
    assert saved["items"] == 150 and saved["setups"]["fast"]["holds"] is False and saved["tolerance_points"] == 3.0
    loose = CliRunner().invoke(app, ["recipes", "run", str(file), "org/nothing", "--repeats", "1", "--max-accuracy-loss",
                                     "99.9", "--check-answers", str(labelled), "--check-items", "150", "--out",
                                     str(stub / "o2.json")])
    assert json.loads((stub / "o2.json").read_text(encoding="utf-8"))["answers"]["tolerance_points"] == 99.9, loose.output
    bad = CliRunner().invoke(app, ["recipes", "run", str(file), "org/m", "--check-answers", "nothing.jsonl"])
    assert bad.exit_code == 2 and "--check-answers" in bad.output
    few = CliRunner().invoke(app, ["recipes", "run", str(file), "org/m", "--check-answers", str(labelled),
                                   "--check-items", "50", "--dry-run"])
    assert few.exit_code == 2 and "50 questions cannot show" in few.output


def test_results_are_never_written_over_a_file(stub):
    from rigtune.cli import app

    prompts = _prompts(stub)
    file = _file(stub)
    for target in (file, prompts):
        before = target.read_bytes()
        r = CliRunner().invoke(app, ["recipes", "run", str(file), "org/m", "--repeats", "1", "--out", str(target)])
        assert r.exit_code == 2 and "already exists" in r.output and target.read_bytes() == before
    assert not (stub / "started.jsonl").exists()


def test_ctrl_c_prints_what_was_measured(stub, monkeypatch, hw_cpu):
    import rigtune.hardware as hwmod
    from rigtune.cli import app

    monkeypatch.setattr(hwmod, "probe", lambda: hw_cpu)
    _prompts(stub)

    def measure(setups, runs, gpu_ids, save, **kw):
        save(_cells(a={("bulk", 8): [_level(100)]}))
        raise KeyboardInterrupt

    monkeypatch.setattr(R, "measure", measure)
    out = stub / "o.json"
    r = CliRunner().invoke(app, ["recipes", "run", str(_file(stub)), "org/m", "--out", str(out)])
    assert r.exit_code == 130 and "interrupted" in r.output and "a gives the most tokens" in r.output and out.exists()


def test_a_dry_run_starts_nothing(stub):
    from rigtune.cli import app

    _prompts(stub)
    r = CliRunner().invoke(app, ["recipes", "run", str(_file(stub)), "org/m", "--dry-run"])
    assert r.exit_code == 0 and "vllm serve org/m --max-num-seqs 128" in r.output and "32 requests a run" in r.output
    assert not (stub / "started.jsonl").exists() and not (stub / "recipe-results").exists()
    bad = CliRunner().invoke(app, ["recipes", "run", str(_file(stub)), "--dry-run"])
    assert bad.exit_code == 2 and "give the model after the file" in bad.output


def test_when_every_setup_fails_the_command_fails(stub, monkeypatch, hw_cpu):
    import rigtune.hardware as hwmod
    from rigtune.cli import app

    monkeypatch.setattr(hwmod, "probe", lambda: hw_cpu)
    _prompts(stub)
    file = _file(stub, recipes={"broken": "python -m sglang.launch_server --model-path m --broken"})
    out = stub / "deep" / "out.json"
    r = CliRunner().invoke(app, ["recipes", "run", str(file), "--repeats", "1", "--out", str(out)])
    assert r.exit_code == 1 and "no setup finished" in r.output and out.exists()
