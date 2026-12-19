"""`rigtune recipes run`: commands launched as written, once each, on prompts no other run sends, and a fair verdict."""

from __future__ import annotations

import dataclasses
import json
import os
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
    ("vllm serve org/m --x-y ' {\"a\": {\"secret_key\": 987654321}}'",
     "vllm serve org/m --x-y '{\"a\": {\"secret_key\": \"***\"}}'"),
    ("vllm serve org/m --x-y '{\"bytes\": 10G, \"secret_key\": \"987654321\"}'", "vllm serve org/m --x-y ***"),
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
    for other in ("--uds /tmp/s", "--grpc", "--headless"):
        with pytest.raises(R.RecipeError, match=f"{other.split()[0]} .*rigtune measures over HTTP"):
            R.read_command("a", f"vllm serve org/m {other}")
    for typed in ("--model-type auto org/m", "--model-type=auto org/m"):
        s = R.read_command("a", f"sglang serve {typed} --tp-size 2")
        assert s.model == "org/m" and " ".join(s.args) == f"sglang serve {typed} --tp-size 2"


def test_the_last_of_a_repeated_flag_counts_as_in_the_engines():
    def trusts(flags):
        return R.read_command("a", f"vllm serve org/m {flags}").trust_remote_code

    assert trusts("--trust-remote-code") and not trusts("--trust-remote-code --no-trust-remote-code")
    assert trusts("--no-trust-remote-code --trust-remote-code")
    one = R.read_command("a", "HF_TOKEN=hf_env vllm serve org/m --hf-token hf_one --hf-token hf_two")
    assert one.env == {"HF_TOKEN": "hf_two"} and {"hf_env", "hf_one", "hf_two"} <= set(one.hidden)


def test_a_tokenizer_is_loaded_at_the_commit_and_with_the_token_the_command_gives(monkeypatch):
    asked = []
    monkeypatch.setattr(TokenCounter, "for_model", classmethod(lambda cls, name, **kw: asked.append((name, kw))))
    for flags, name, revision in (("--revision abc", "org/m", "abc"), ("--tokenizer-revision t1 --revision abc", "org/m", "t1"),
                                  ("--tokenizer org/t --revision abc", "org/t", None), ("", "org/m", None),
                                  ("--tokenizer org/m --revision abc", "org/m", "abc")):
        asked.clear()
        R.counter_for(R.read_command("a", f"vllm serve org/m {flags} --hf-token hf_x"))
        assert asked == [(name, {"token": "hf_x", "trust_remote_code": False, "revision": revision})]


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

    def trial(url, hooks, wl, pid, warmup, request_timeout, on_level, counter, answers):
        assert answers  # kept, to see a loop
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


def test_a_peak_one_repeat_did_not_read_is_left_blank_not_taken_from_the_others(monkeypatch):
    from rich.console import Console

    from rigtune import cli

    cell = R.Cell(setup="a", job="x", users=8, runs=[_level(cache_peak=0.25, waiting_peak=1), _level(waiting_peak=3)])
    assert cell.pressure("cache_peak") is None and cell.pressure("waiting_peak") == 3
    assert R.Cell(setup="a", job="x", users=8).pressure("cache_peak") is None
    shown = Console(width=260, record=True, quiet=False)
    monkeypatch.setattr(cli, "console", shown)
    cli._print_recipes([cell], [_job()], 2)
    assert "25%" not in shown.export_text()


# ---- the same work for every setup, at the load it says

def _replay(tmp_path, jobs, setups, delay=lambda name, body: 0.0, answer="x y", repeats=1, counter=None, monkeypatch=None,
            counted=lambda name: 9, breaks=lambda name: False):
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
                if breaks(name):
                    yield f"data: {json.dumps({'error': {'message': 'broken', 'code': 500}})}\n\n"
                usage = {'completion_tokens': 2, 'prompt_tokens': counted(name)}
                yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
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
    with pytest.raises(R.RecipeError, match="only 1 of a run's conversations have a turn that fits 64 tokens"):
        _replay(tmp_path, jobs, setups, monkeypatch=monkeypatch)
    # And one the requests themselves show: every answer is there before the next request is sent.
    _prompts(tmp_path)
    jobs, _ = _two(tmp_path, x=JOB)

    def trial(url, hooks, wl, on_level, **kw):
        on_level(8, [_outcome(at=i, took=0.5) for i in range(32)])
        return _level()

    [cell] = R.measure(setups[:1], R.plan_runs(jobs, 1), [], counter=TokenCounter(), process=lambda *a: Engine(), trial=trial)
    assert cell.error == "only 1 of 8 users were ever busy at once" and R.judge([cell], jobs)[0].best is None


def _outcome(ok=True, at=0.0, took=0.05, ttft=0.01, **kw):
    from rigtune.calibrate.measure import RequestOutcome

    return RequestOutcome(ok=ok, started_s=at, duration_s=took, ttft_s=ttft if ok else 0.0, **kw)


def test_a_failed_request_still_held_its_place_in_the_load():
    assert R._busiest([_outcome(ok=False, took=0.07)] + [_outcome(took=0.07) for _ in range(9)]) == 10
    assert R._busiest([_outcome(took=0.0) for _ in range(4)]) == 4 and R._busiest([]) is None


def test_each_setups_own_token_counts_do_not_change_which_turns_it_is_sent(tmp_path, monkeypatch):
    """One engine reported 60 prompt tokens where another reported 9, skipped half the job and won it."""
    p = tmp_path / "s.jsonl"
    p.write_text("".join(json.dumps({"session": str(i), "messages": [
        {"role": "user", "content": f"{i}.0"}, {"role": "assistant", "content": "OK"},
        {"role": "user", "content": f"{i}.1"}]}) + "\n" for i in range(12)), encoding="utf-8")
    jobs, setups = _ab(tmp_path, prompts="s.jsonl", users=2, max_prompt_tokens=64)
    cells, sent, _ = _replay(tmp_path, jobs, setups, monkeypatch=monkeypatch, counted=lambda name: 9 if name == "a" else 60)
    assert [c.error for c in cells] == [None, None]
    assert sorted(sent["a"]) == sorted(sent["b"]) and len(sent["a"]) == 12 and cells[1].runs[0].sessions_cut == 0


def test_a_conversation_stops_before_its_first_long_prompt_for_everyone(tmp_path):
    p = tmp_path / "s.jsonl"
    turns = [{"role": "user", "content": "a" * 80}, {"role": "assistant", "content": "b" * 40}] * 4
    p.write_text("".join(json.dumps({"session": str(i), "messages": [{"role": "user", "content": f"{i:03d}"},
                                                                     {"role": "assistant", "content": "c"}, *turns[:7]]})
                         + "\n" for i in range(12)), encoding="utf-8")
    [run] = R.plan_runs(_jobs(tmp_path, x={"prompts": "s.jsonl", "users": 2, "max_prompt_tokens": 80}), 1)
    said = R.freeze([run], TokenCounter())
    wl = run.workloads[0]
    assert {len(s.steps) for s in wl.session_list} == {2} and "leaves out 12 turns" in said[0]  # 3 of 5, in each of 4
    assert wl.level_turns == 2 * len(wl.session_list) and wl.prefill_tokens == sys.maxsize
    assert wl.longest_sent == 80  # what a warm-up prompt is sized by


def test_a_request_says_when_it_was_sent_and_how_long_it_held_its_place(monkeypatch):
    """A load is judged by the requests in flight at once: one refused after 50 ms was in flight for 50 ms."""
    import asyncio

    import httpx

    from rigtune.calibrate.measure import _one_request
    from tests.test_measure_and_proxy import _Server

    app = FastAPI()

    @app.post("/{how}")
    async def reply(how: str):
        await asyncio.sleep(0.05)
        if how == "refused":
            return Response(status_code=400)
        return Response('data: {"choices": [{"text": "x"}]}\n\ndata: [DONE]\n\n', media_type="text/event-stream")

    async def ask(url):
        async with httpx.AsyncClient() as client:
            return await _one_request(client, url, {}, 5.0, TokenCounter())

    with _Server(app) as server:
        for how, ok in (("refused", False), ("answered", True)):
            out = asyncio.run(ask(f"{server.url}/{how}"))
            assert out.ok is ok and out.started_s is not None and out.duration_s >= 0.04


def test_a_window_left_with_only_its_unmeasured_request_is_dropped():
    """Primers alone gave a setup a first-token time, and one won on it."""
    from rigtune.calibrate.datasets import Session, Step
    from rigtune.calibrate.workload import Workload

    def window(i, *sizes):
        return Session(id=str(i), system="", steps=tuple(
            Step("", messages=(("user", "a" * n),), primer=k == 0, chain=True) for k, n in enumerate(sizes)))

    wl = Workload(name="x", prefill_tokens=64, sessions=True, prompts=["x"] * 3,
                  session_list=[window(0, 8, 500, 8), window(1, 8, 8, 500), window(2, 500, 8, 8)])
    assert R._stop_long_ones(wl, TokenCounter()) == 3 + 1 + 3
    [kept] = wl.session_list
    assert kept.id == "1" and len(kept.steps) == 2 and not kept.steps[-1].chain and wl.n_prompts == 1


def test_a_stream_that_breaks_is_a_failed_request(tmp_path, monkeypatch):
    """It ended after one token with HTTP 200, was counted as an answer, and won on how quickly it ended."""
    _prompts(tmp_path, 16)
    jobs, setups = _ab(tmp_path, prompts="bulk.jsonl", users=4, goal="request_latency_ms")
    cells, _, _ = _replay(tmp_path, jobs, setups, monkeypatch=monkeypatch, breaks=lambda name: name == "a",
                          delay=lambda name, body: 0.0 if name == "a" else 0.05)
    assert cells[0].error == "16/16 requests failed: stream error: broken" and cells[0].reason.endswith(": stream error")
    assert R.judge(cells, jobs)[0].best == "b"


def test_prompts_that_become_the_same_text_are_said(tmp_path):
    p = tmp_path / "same.jsonl"
    p.write_text("".join(json.dumps({"prompt": "a" * 256 + str(i)}) + "\n" for i in range(32)), encoding="utf-8")
    runs = R.plan_runs(_jobs(tmp_path, x={"prompts": "same.jsonl", "users": 4, "max_prompt_tokens": 64}), 2)
    [said] = R.freeze(runs, TokenCounter())
    assert said.startswith("31 of the 32 prompts or conversations sent to a setup repeat another's text")
    _prompts(tmp_path)
    assert R.freeze(R.plan_runs(_jobs(tmp_path, x=JOB), 2), TokenCounter()) == []
    q = tmp_path / "pairs.jsonl"  # no repeat within a job, every one across the two
    q.write_text("".join(json.dumps({"prompt": f"{n}" + "a" * 259 + str(i)}) + "\n"
                         for i, n in enumerate([0, 1, 3, 1, 0, 2, 3, 2])), encoding="utf-8")
    two = {"prompts": "pairs.jsonl", "users": 4, "max_prompt_tokens": 64}
    assert R.freeze(R.plan_runs(_jobs(tmp_path, x=two, y=two), 1), TokenCounter())[0].startswith("4 of the 8")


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


def test_a_p95_counts_every_request_sent_the_failed_ones_too():
    def p95(*groups):
        return R._own([_outcome(ok=t is not None, ttft=(t or 0) / 1000) for n, t in groups for _ in range(n)])["ttft_p95_ms"]

    assert p95((92, 5), (4, 150), (4, None)) == 150  # over the 96 that answered it was 5
    assert p95((100, 55)) == 55 and p95((19, 80), (1, None)) == 80 and p95((58, 100), (6, None)) is None
    assert R._own([]) == {} and R._own([_outcome(primer=True)]) == {}
    at, m = ("x", 16), _level(ttft=40)
    m.requests, m.failed = 64, 6
    cells = _cells(many={at: [m]}, slow={at: [_level(ttft=90)]})
    cells[0].own = [{"ttft_p95_ms": None}]
    [v] = R.judge(cells, [_job(users=(16,), limits=["ttft_p95_ms<=200"])])
    assert v.best == "slow" and v.why_not == {"many": "ttft_p95_ms unknown, 6 of 64 requests failed, limit <=200"}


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


def test_a_second_interrupt_does_not_leave_the_engine_or_the_results(tmp_path):
    jobs, setups = _two(tmp_path)
    saved, engine, hits = [], Engine(), []

    def stop():
        hits.append(1)
        if len(hits) < 3:
            raise KeyboardInterrupt
        engine.stopped += 1

    engine.stop = stop
    with pytest.raises(KeyboardInterrupt):
        R.measure(setups, R.plan_runs(jobs, 1), [], counter=TokenCounter(), process=lambda *a: engine,
                  trial=lambda *a, **kw: _level(), save=lambda c: saved.append([x.error for x in c]))
    assert engine.stopped == 1 and saved == [[None, None]]


def test_a_secret_in_an_engines_log_stays_hidden_under_verbose(tmp_path, caplog):
    jobs, _ = _two(tmp_path, x=JOB)
    setup = R.read_command("a", "vllm serve org/m --watermark-config '{\"key\": 987654321}'")
    with caplog.at_level("DEBUG"):
        R.measure([setup], R.plan_runs(jobs, 1), [], counter=TokenCounter(),
                  process=lambda *a: Engine(ready=False, log="ValueError: invalid watermark key 987654321"))
    assert "invalid watermark key ***" in caplog.text and "987654321" not in caplog.text
    assert not any(r.exc_info for r in caplog.records)


def test_the_first_setups_tokenizer_cuts_for_all_and_each_counts_its_own_answers(tmp_path, monkeypatch):
    jobs, _ = _two(tmp_path, x=JOB)
    setups = [R.read_command(n, f"vllm serve org/{n}") for n in ("first", "second")]
    made = {n: TokenCounter(encode=len, name=n) for n in ("org/first", "org/second")}
    monkeypatch.setattr(TokenCounter, "for_model", classmethod(lambda cls, name, **kw: made[name]))
    cut, counts = [], []
    real = R.freeze
    monkeypatch.setattr(R, "freeze", lambda runs, counter: cut.append(counter.name) or real(runs, counter))
    R.measure(setups, R.plan_runs(jobs, 1), [], process=lambda *a: Engine(),
              trial=lambda *a, counter, **kw: counts.append(counter.name) or _level())
    assert cut == ["org/first"] and counts == ["org/first", "org/second"]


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


# ---- improving the setup that won

def _calibration_prompts(wl):
    """Everything a calibration can send of a level: its prompts, a close call's, and both again when in doubt."""
    from rigtune.calibrate.measure import _level_workload

    return [p for k in range(R.TUNE_PARTS) for p in _level_workload(wl.ensure_prompts(), k, TokenCounter()).prompts]


@pytest.mark.parametrize("make, name", [(_prompts, "bulk.jsonl"), (_chats, "agents.jsonl")])
def test_a_setup_is_tuned_on_prompts_no_run_is_measured_on(tmp_path, make, name):
    make(tmp_path, 400)
    jobs = _jobs(tmp_path, x={"prompts": name, "users": [4, 8]}, y={"prompts": name, "users": 4})
    runs = R.plan_runs(jobs, 2, improve="x")
    assert [r.tune is not None for r in runs] == [False, True, False] and runs[1].tune_apart  # at its busiest load
    tune, measured = runs[1].tune, {p for r in runs for wl in r.workloads for p in wl.ensure_prompts().prompts}
    asked = _calibration_prompts(tune)
    assert tune.concurrencies == (8,) and tune.n_prompts >= 8 and len(asked) == len(set(asked)) == R.TUNE_PARTS * tune.n_prompts
    assert not measured & set(asked) and tune.overload is None
    assert all(r.tune is None for r in R.plan_runs(jobs, 2))
    with pytest.raises(R.RecipeError, match="no job of that name .there is x, y."):
        R.plan_runs(jobs, 2, improve="z")


def test_a_file_too_small_for_both_is_tuned_on_what_is_measured_and_says_so(tmp_path):
    _prompts(tmp_path, 60)
    small = _jobs(tmp_path, x={"prompts": "bulk.jsonl", "users": 8})
    [run] = R.plan_runs(small, 3, improve="x")
    assert run.tune_apart and all(wl.n_prompts == 9 for wl in run.workloads)  # 60 - 4 x 8, in three
    assert run.tune.n_prompts == 8 and len(set(_calibration_prompts(run.tune))) == 32  # what the runs left, in four
    [run] = R.plan_runs(small, 4, improve="x")
    assert not run.tune_apart and run.tune.sample_offset == 0 and run.tune.name.endswith("-u8-tune4s")
    assert run.tune.name != R.plan_runs(small, 3, improve="x")[0].tune.name  # no profile of one answers for the other


@pytest.fixture
def calibrated(monkeypatch, tmp_path_factory, no_network):
    """A calibration's trials by FakeRunner: fp8 is faster than bf16, and a larger batch than a smaller one."""
    from rigtune import pipeline
    from tests.test_objectives_and_search import FakeRunner

    monkeypatch.setenv("RIGTUNE_HOME", str(tmp_path_factory.mktemp("h")))  # short: Windows stops a path at 260
    made = []

    def runner(*a, **kw):
        made.append((FakeRunner(), kw.get("workload"), os.environ.get("MY_FLAG")))
        return made[-1][0]

    monkeypatch.setattr(pipeline, "SubprocessTrialRunner", runner)
    return made


def _improve(tmp_path, hw, command, **job):
    _prompts(tmp_path)
    jobs, [base] = R.read_file(_file(tmp_path, {"x": {**JOB, **job}}, {"mine": command}))
    [run] = R.plan_runs(jobs, 1, improve="x")
    return base, R.improve(base, run, hw, "rigtune", 600.0)


LLAMA = "meta-llama/Llama-3.2-3B-Instruct"


def test_a_better_setup_is_found_from_the_command_and_can_be_launched(tmp_path, hw_a100, calibrated):
    base, mine = _improve(tmp_path, hw_a100, f"MY_FLAG=7 API_KEY=s3cret vllm serve {LLAMA} --dtype bfloat16 "
                                             "--max-num-seqs 16 --max-model-len 4096")
    assert mine.name == "rigtune" and mine.engine == "vllm" and mine.model == LLAMA and "--quantization" in mine.args
    assert "--port" not in mine.args and mine.env["MY_FLAG"] == "7" and mine.tokenizer == base.tokenizer
    assert "s3cret" not in mine.shown and "s3cret" in mine.hidden and R.launch_spec(mine, 5).args[-1] == "5"
    [(runner, wl, flag)] = calibrated
    assert runner.calls and wl.concurrencies == (8,) and flag == "7" and "MY_FLAG" not in os.environ


def test_the_goal_and_limits_of_the_job_are_the_calibrations(tmp_path, hw_a100):
    asked = {}

    class Enough(Exception):
        pass

    def resolve(spec, objective, **kw):
        asked.update(kw, spec=spec, objective=objective)
        raise Enough

    _prompts(tmp_path)
    for goal, limits, objective, text in (("throughput", [], "throughput", None),
                                          ("throughput", ["ttft_p95_ms<=2000"], "balanced", None),
                                          ("stream speed", ["tok_s>=500"], "custom", "tpot_ms")):
        jobs, [base] = R.read_file(_file(tmp_path, {"x": {**JOB, "goal": goal, "limits": limits}},
                                         {"mine": "/opt/vllm serve org/m --revision abc --trust-remote-code"}))
        [run] = R.plan_runs(jobs, 1, improve="x")
        with pytest.raises(Enough):
            R.improve(base, run, hw_a100, "r", 600.0, resolve=resolve)
        cons = asked["constraints"]
        assert asked["objective"] == objective and (text or "") in (cons.goal or "") and bool(cons.goal) == bool(text)
        assert asked["options"].budget_s == 600.0 and asked["options"].seed.startswith("vllm serve org/m")
        assert (asked["spec"].revision, asked["spec"].trust_remote_code) == ("abc", True) and asked["workload"] is run.tune
        assert objective != "balanced" or cons.ttft_ceiling_ms == 2000


def test_a_command_that_is_already_best_is_not_measured_again(tmp_path, hw_a100, monkeypatch, calibrated):
    from rigtune import pipeline

    real = pipeline.resolve_profile

    def seed_wins(*a, **kw):
        p = real(*a, **kw)
        p.config = next(r.config for r in p.calibration_table if r.stage == "seed")
        return p

    monkeypatch.setattr(pipeline, "resolve_profile", seed_wins)
    assert _improve(tmp_path, hw_a100, f"vllm serve {LLAMA} --max-model-len 4096")[1] is None


def test_a_command_a_calibration_cannot_start_from_says_why(tmp_path, hw_a100):
    with pytest.raises(R.RecipeError, match="mine cannot be improved: --data-parallel-size changes"):
        _improve(tmp_path, hw_a100, "vllm serve org/m --data-parallel-size 2")


# ---- the whole command, with real processes

STUB = '''"""Stands in for SGLang, started by a real command line: one short answer a request, after --delay seconds."""
import asyncio, json, os, sys
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
argv = sys.argv[1:]
def flag(name):
    return argv[argv.index(name) + 1] if name in argv else None
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
if "--broken" in argv:
    sys.exit("ValueError: this setup cannot start")
app = FastAPI()
@app.post("/v1/completions")
async def completions():
    async def gen():
        await asyncio.sleep(0.02)
        yield "data: " + json.dumps({"choices": [{"text": "x y"}]}) + "\\n\\n"
        await asyncio.sleep(float(flag("--delay")))
        yield "data: " + json.dumps({"choices": [], "usage": {"completion_tokens": 8}}) + "\\n\\ndata: [DONE]\\n\\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
app.post("/v1/chat/completions")(lambda: {"choices": [{"message": {"content": flag("--says")}, "finish_reason": "stop"}]})
app.get("/health")(lambda: {})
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
    monkeypatch.setattr("rigtune.calibrate.pressure.POLL_S", 0.01)  # these levels last a fraction of a second
    _prompts(stub)
    base = "python -m sglang.launch_server --model-path MODEL --port 30000 --api-key s3cret"
    file = _file(stub, {"bulk": {"prompts": "bulk.jsonl", "users": [2, 4]}},
                 {"slow": base + " --delay 0.5", "fast": base + " --delay 0.0", "broken": base + " --broken"})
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
    assert cells["slow", 4]["runs"][0]["cache_pressure"] == {"cache_peak": 0.5, "waiting_peak": 2}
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
    file = _file(stub, recipes={"trusted": base + " --delay 0.15 --says 4", "fast": base + " --delay 0 --says 5"})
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


def _improving(stub, monkeypatch, hw_cpu, improve, *more, recipes=None):
    import rigtune.hardware as hwmod
    from rigtune.cli import app

    monkeypatch.setattr(hwmod, "probe", lambda: hw_cpu)
    monkeypatch.setattr(R, "improve", improve)
    _prompts(stub)
    base = "python -m sglang.launch_server --model-path MODEL"
    file = _file(stub, recipes=recipes or {"slow": base + " --delay 0.8 --says 4", "mine": base + " --delay 0.12 --says 4"})
    out = stub / "o.json"
    r = CliRunner().invoke(app, ["recipes", "run", str(file), "org/nothing", "--repeats", "1", "--out", str(out),
                                 "--improve", "bulk", "--improve-budget", "5m", *more])
    return r, json.loads(out.read_text(encoding="utf-8")) if out.exists() else None


def test_the_winner_is_tuned_and_measured_beside_the_others(stub, monkeypatch, hw_cpu):
    asked = []

    def improve(base, run, hw, name, budget_s, progress):
        asked.append((base.name, run.job.name, run.users, budget_s))
        return dataclasses.replace(base, name=name, args=tuple("0.0" if a == "0.12" else a for a in base.args),
                                   shown="python ... tuned")

    r, data = _improving(stub, monkeypatch, hw_cpu, improve)
    assert r.exit_code == 0, r.output
    assert asked == [("mine", "bulk", 8, 300.0)] and "for at most 5 min, on prompts of its own" in r.output
    assert "bulk at 8 users: mine gives the most" in r.output and "bulk at 8 users: rigtune gives the most" in r.output
    assert "rigtune is mine as tuned for bulk: python ... tuned" in r.output
    assert [c["recipe"] for c in data["cells"]] == ["slow", "mine", "rigtune"] and all(not c["error"] for c in data["cells"])
    assert data["improved"] == {"recipe": "rigtune", "improved_from": "mine", "job": "bulk", "users": 8,
                                "tuned_on": "its own prompts"} and "rigtune" in data["recipes"]


def test_a_tuning_that_finds_nothing_or_fails_leaves_the_results_as_they_were(stub, monkeypatch, hw_cpu):
    def fails(base, *a, **kw):
        raise RuntimeError("memory planner left no feasible configuration")

    for improve, said in ((lambda *a, **kw: None, "found nothing better than mine"), (fails, "memory planner left")):
        (stub / "o.json").unlink(missing_ok=True)
        r, data = _improving(stub, monkeypatch, hw_cpu, improve)
        assert r.exit_code == 0 and said in r.output and r.output.count("bulk at 8 users: mine gives") == 1
        assert [c["recipe"] for c in data["cells"]] == ["slow", "mine"] and "improved" not in data


def test_nothing_is_tuned_when_no_setup_won(stub, monkeypatch, hw_cpu):
    r, _ = _improving(stub, monkeypatch, hw_cpu, lambda *a, **kw: pytest.fail("tuned"),
                      recipes={"broken": "python -m sglang.launch_server --model-path m --broken"})
    assert r.exit_code == 1 and "nothing to improve: no setup won bulk at 8 users" in r.output


def test_results_are_never_written_over_a_file(stub):
    from rigtune.cli import app

    prompts = _prompts(stub)
    file = _file(stub)
    for target in (file, prompts):
        before = target.read_bytes()
        r = CliRunner().invoke(app, ["recipes", "run", str(file), "org/m", "--repeats", "1", "--out", str(target)])
        assert r.exit_code == 2 and "already exists" in r.output and target.read_bytes() == before
    assert not (stub / "started.jsonl").exists()


def test_a_save_that_fails_keeps_the_results_before_it(stub, monkeypatch, hw_cpu):
    import rigtune.hardware as hwmod
    from rigtune.cli import app

    monkeypatch.setattr(hwmod, "probe", lambda: hw_cpu)
    _prompts(stub)
    out, real, seen = stub / "o.json", os.replace, []

    def replace(a, b):
        seen.append(1)
        if len(seen) == 2:
            raise OSError(28, "No space left on device")
        real(a, b)

    def measure(setups, runs, gpu_ids, save, **kw):
        first = _cells(a={("bulk", 8): [_level(100)]})
        save(first)
        save(first + _cells(b={("bulk", 8): [_level(200)]}))

    monkeypatch.setattr(R, "measure", measure)
    monkeypatch.setattr("rigtune.cli.os.replace", replace)
    CliRunner().invoke(app, ["recipes", "run", str(_file(stub)), "org/m", "--out", str(out)])
    assert [c["recipe"] for c in json.loads(out.read_text(encoding="utf-8"))["cells"]] == ["a"]
    assert [p.name for p in stub.glob("o.json*")] == ["o.json"]


def test_the_results_file_is_taken_before_anything_is_measured(stub, monkeypatch, hw_cpu):
    import rigtune.hardware as hwmod
    from rigtune.cli import app

    _prompts(stub)
    out, seen = stub / "o.json", []

    def probe():  # another run takes the name between the first look and the start
        if "other" in seen:
            out.write_text("ANOTHER JOB", encoding="utf-8")
        return hw_cpu

    monkeypatch.setattr(hwmod, "probe", probe)
    monkeypatch.setattr(R, "measure", lambda *a, **kw: seen.append(json.loads(out.read_text(encoding="utf-8"))["cells"]))
    args = ["recipes", "run", str(_file(stub)), "org/m", "--out", str(out)]
    CliRunner().invoke(app, args)
    assert seen == [[]]
    out.unlink()
    seen[:] = ["other"]
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 2 and seen == ["other"] and out.read_text(encoding="utf-8") == "ANOTHER JOB"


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


@pytest.mark.parametrize("flags", ["-tp 4 -dcp 2", "-tp 2 -dp 2"])
def test_improve_does_not_rewrite_an_explicit_parallel_layout(tmp_path, hw_a100, monkeypatch, flags):
    from rigtune import pipeline

    monkeypatch.setattr(pipeline, "resolve_profile", lambda *a, **kw: pytest.fail("must not tune this command"))
    with pytest.raises(R.RecipeError, match="cannot be improved"):
        _improve(tmp_path, hw_a100, f"vllm serve org/m {flags}")


def test_answers_that_only_repeat_themselves_are_said():
    from rigtune.models import AnswerStats

    def cell(setup, *loops, judged=100, error=None):
        runs = [_level().model_copy(update={"answers": AnswerStats(
            answers=judged, looping_answers=n, judged_for_repetition=judged)}) for n in loops]
        return R.Cell(setup, "bulk", 8, runs=runs, error=error)

    [line] = R.repeating([cell("a", 0, 50), cell("b", 49, 49), cell("c", 100, 100), cell("d", 100, error="died")])
    assert line.startswith("bulk at 8 users: most answers of a, c only repeat themselves") and "real prompts" in line
    assert R.repeating([cell("a", 0, judged=0), R.Cell("b", "bulk", 8, runs=[_level()])]) == []  # no text was kept
