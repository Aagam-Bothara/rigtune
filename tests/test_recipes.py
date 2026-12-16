"""`rigtune recipes run`: commands launched as written, once each, on prompts no other run sends, and a fair verdict."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rigtune import recipes as R
from rigtune.calibrate.measure import _level_workload
from rigtune.calibrate.tokens import TokenCounter
from rigtune.models import TrialMetrics

ROOT = Path(__file__).resolve().parent.parent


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


@pytest.mark.parametrize("flag", ["--api-key s3cret", "--api-key=s3cret", "--api_key s3cret", "--api-k s3cret"])
def test_a_client_key_is_left_out_and_never_shown(flag):
    s = R.read_command("a", f"vllm serve org/m {flag} --max-num-seqs 4")
    assert list(s.args) == ["vllm", "serve", "org/m", "--max-num-seqs", "4"]
    assert "s3cret" not in repr(s) and "--api-key is left out" in s.notes[0]


def test_a_hub_token_goes_to_the_environment_and_other_secrets_are_refused():
    s = R.read_command("a", "MY_API_KEY=s3cret vllm serve org/m --hf-token hf_s3cret")
    assert s.env == {"MY_API_KEY": "s3cret", "HF_TOKEN": "hf_s3cret"} and "hf-token" not in " ".join(s.args)
    assert s.shown == "MY_API_KEY=*** HF_TOKEN=*** vllm serve org/m"
    with pytest.raises(R.RecipeError) as e:
        R.read_command("a", "python -m sglang.launch_server --model-path m --watermark-key s3cret")
    assert "--watermark-key carries a secret" in str(e.value) and "s3cret" not in str(e.value)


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


def test_long_conversations_still_come_one_per_user(tmp_path):
    """Few long conversations hold a level's turns, but a user without one sends nothing."""
    _chats(tmp_path, 60, turns=40)
    [run] = R.plan_runs(_jobs(tmp_path, a={"prompts": "agents.jsonl", "users": 16, "session_turns": 40}), 3)
    assert run.workloads[0].n_prompts >= 16


def test_a_jobs_own_limits_on_its_prompts_are_used_and_its_cache_is_watched(tmp_path):
    _chats(tmp_path, 120, turns=12)
    [run] = R.plan_runs(_jobs(tmp_path, a={"prompts": "agents.jsonl", "users": 4, "session_turns": 10,
                                           "max_prompt_tokens": 9000}), 1)
    wl = run.workloads[0]
    assert (wl.turns_cap, wl.prefill_tokens, wl.overload, wl.concurrencies) == (10, 9000, 1.0, (4,))


def test_a_context_the_job_may_not_fit_is_said_first(tmp_path):
    _prompts(tmp_path)
    jobs, setups = R.read_file(_file(tmp_path, recipes={"small": "vllm serve org/a --max-model-len 512",
                                                        "big": "vllm serve org/b --max-model-len 32768"}))
    said = R.warnings_for(setups, R.plan_runs(jobs, 1))
    assert len(said) == 2 and said[0].startswith("small has a context of 512 tokens and bulk may need")
    assert "different models (org/a, org/b)" in said[1]


# ---- measuring

class Engine:
    """A stand-in for a launched server."""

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

    def trial(url, hooks, wl, pid, warmup, request_timeout):
        order.append((engines[-1][0], wl.concurrencies[0], wl.sample_offset, warmup, hooks.metrics_path))
        return TrialMetrics(by_concurrency={str(wl.concurrencies[0]): _level()})

    runs = R.plan_runs(jobs, 2)
    cells = R.measure(setups, runs, [], start=start, trial=trial, save=lambda c: saves.append(len(c)))
    assert [n for n, _ in engines] == ["a", "b"] and all(e.stopped == 1 for _, e in engines) and saves == [2, 4]
    assert [(u, w) for _, u, _, w, _ in order[:4]] == [(8, True), (4, True), (8, False), (4, False)]
    assert {m for _, _, _, _, m in order[:4]} == {"/metrics"} and {m for _, _, _, _, m in order[4:]} == {None}
    assert [x[1:4] for x in order[:4]] == [x[1:4] for x in order[4:]]  # the same prompts for every setup
    assert all(len(c.runs) == 2 and c.error is None for c in cells)


def test_a_setup_that_does_not_start_fails_alone(tmp_path):
    jobs, setups = _two(tmp_path)
    engines = {"a": Engine(ready=False, log="torch.OutOfMemoryError: CUDA out of memory"), "b": Engine()}
    cells = R.measure(setups, R.plan_runs(jobs, 1), [], start=lambda s, p, log: engines[s.name],
                      trial=lambda *a, **kw: _level())
    assert [c.error for c in cells] == ["it did not start: out of memory"] * 2 + [None] * 2
    assert engines["a"].stopped == 1


def test_a_setup_that_stops_part_way_keeps_only_what_it_finished(tmp_path):
    jobs, setups = _two(tmp_path)
    cells = R.measure(setups[:1], R.plan_runs(jobs, 1), [], start=lambda *a: Engine(dies_after=0),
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

    cells = R.measure(setups, R.plan_runs(jobs, 2), [], start=lambda *a: Engine(), trial=trial)
    assert [(c.job, c.error) for c in cells] == [
        ("x", "8/8 requests failed: HTTP 400"), ("y", None), ("x", "8/8 requests failed: HTTP 400"), ("y", "OSError: gone")]
    assert len(cells[0].runs) == 1  # not sent again


def test_a_program_that_is_not_there_is_said_plainly(tmp_path):
    jobs, _ = _two(tmp_path)
    setup = R.read_command("a", str(tmp_path / "no" / "vllm") + " serve org/m") if sys.platform != "win32" else \
        R.Setup("a", "vllm", (str(tmp_path / "no" / "vllm"), "serve", "org/m"), "org/m", "org/m", "org/m")
    [x, y] = R.measure([setup], R.plan_runs(jobs, 1), [])
    assert "could not be started" in x.error and x.error == y.error


# ---- the verdict

def _cells(**values):
    """{setup: {(job, users): [levels] or an error}}"""
    return [R.Cell(s, j, u, *(([], v) if isinstance(v, str) else (v, None))) for s, at in values.items()
            for (j, u), v in at.items()]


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


def test_the_load_past_which_a_setup_gains_nothing_is_said():
    cells = _cells(a={("x", 8): [_level(100)], ("x", 16): [_level(180)], ("x", 32): [_level(182)], ("x", 64): [_level(300)]},
                   b={("x", 8): [_level(100)], ("x", 16): "boom", ("x", 32): [_level(150)], ("x", 64): [_level(200)]})
    said = R.saturation(cells, [_job(users=(8, 16, 32, 64))])
    assert said == ["x: a stopped gaining past 16 users (180 tok/s, then 182 at 32)"]
    assert R.saturation(cells, [_job(users=(8,))]) == []


def test_only_the_first_load_that_gained_nothing_is_said():
    flat = _cells(a={("x", u): [_level(t)] for u, t in ((8, 100), (16, 101), (32, 102))})
    assert len(R.saturation(flat, [_job(users=(8, 16, 32))])) == 1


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

    shown = Console(width=200, record=True, quiet=False)
    monkeypatch.setattr(cli, "console", shown)
    at = ("x", 8)
    cli._print_recipes(_cells(a={at: [_level(1000, tpot=8)]}, b={at: [_level(750, tpot=10)]}, c={at: "boom"}), [_job()], 1)
    rows = [r for r in shown.export_text().splitlines() if " a " in r or " b " in r or " c " in r]
    assert "125.0" in rows[0] and "best" in rows[0]
    assert "100.0" in rows[1] and "25% behind" in rows[1] and "failed: boom" in rows[2]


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
app.get("/v1/loads")(lambda: {"loads": [{"token_usage": 0.5, "num_waiting_reqs": 2}]})
uvicorn.run(app, host="127.0.0.1", port=int(argv[argv.index("--port", argv.index("--host")) + 1]), log_level="error")
'''


@pytest.fixture
def stub(tmp_path, monkeypatch):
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
    r = CliRunner().invoke(app, ["recipes", "run", str(file), "org/nothing", "--repeats", "2", "--out", str(out)],
                           env={"COLUMNS": "200"})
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


def test_a_dry_run_starts_nothing(stub):
    from rigtune.cli import app

    _prompts(stub)
    r = CliRunner().invoke(app, ["recipes", "run", str(_file(stub)), "org/m", "--dry-run"], env={"COLUMNS": "200"})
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
