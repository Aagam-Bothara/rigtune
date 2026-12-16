"""The recommended command must reproduce the admission policy that actually passed."""

import json
import shlex
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from rigtune import agent_engine, agent_replay
from rigtune.cli import app


@pytest.fixture
def job(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps({"session": str(i), "messages": [{"role": "user", "content": str(i)}]})
                             + "\n" for i in range(40)), encoding="utf-8")
    profile = tmp_path / "our pick.json"
    profile.touch()
    started = []

    @contextmanager
    def engine(model, path, deadline):
        started.append((model, path))
        yield "http://engine", SimpleNamespace(
            prepared=SimpleNamespace(spec=SimpleNamespace(hf_id="served")), backend="vllm", served_concurrency=3,
            config=SimpleNamespace(extra={"tool_call_parser": "PRIVATE_VALUE", "disable_log_stats": False}, batch=8),
        )

    monkeypatch.setattr(agent_engine, "agent_engine", engine)
    args = ["tune-agents", "org/m", "--profile", str(profile), "--within", "60", "--max-agents", "4",
            "--workload-file", str(tasks)]
    # Even a broken early validation must never let a test contact a real upstream.
    import httpx

    async def unexpected_upstream(*args, **kwargs):
        pytest.fail("unexpected upstream request")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", unexpected_upstream)
    return args, started


def test_one_engine_command_matches_verified_winner(job, monkeypatch):
    args, started = job

    async def trial(url, model, sessions, users, limits, *, deadline, max_tokens):
        assert (url, model, max_tokens) == ("http://engine", "served", 512)
        return [None if users == 4 and not limits.active else 60.0] * len(sessions)

    monkeypatch.setattr(agent_replay, "replay", trial)
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    assert len(started) == 1
    assert "--tool-call-parser" in run.output and "PRIVATE_VALUE" not in run.output
    assert "--disable-log-stats" not in run.output
    assert "20/20 on time" in run.output and "0/20 on time" in run.output
    assert "Defaults passed up to 3" in run.output and "4 concurrent agents" in run.output and "holdout" in run.output
    cmd = next(line for line in run.output.splitlines() if line.startswith("rigtune serve "))
    assert shlex.split(cmd) == ["rigtune", "serve", "org/m", "--profile", args[3],
                                "--max-in-flight", "2", "--queue", "4", "--queue-order", "priority"]


def test_real_proxy_default_win_and_no_holdout(job, monkeypatch):
    import httpx

    args, started = job
    calls = []

    async def reply(self, request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", reply)
    from pathlib import Path

    tasks = Path(args[-1])
    tasks.write_text("\n".join(tasks.read_text().splitlines()[:20]))
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    judged = [c for c in calls if "-filler-" not in c["cache_salt"]]
    assert len(started) == 1 and len(judged) == 84 and len({c["cache_salt"] for c in judged}) == 5
    assert "Repeat rows reuse search tasks" in run.output
    assert "unconfirmed" in run.output and "Defaults passed up to 4" in run.output
    cmd = next(line for line in run.output.splitlines() if line.startswith("rigtune serve "))
    assert shlex.split(cmd) == ["rigtune", "serve", "org/m", "--profile", args[3]]


def test_too_few_tasks_does_not_start_the_engine_or_give_a_load(job):
    from pathlib import Path

    args, started = job
    tasks = Path(args[-1])
    tasks.write_text("\n".join(tasks.read_text().splitlines()[:19]))
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 2 and not started
    assert "at least 20" in run.output and "rigtune serve " not in run.output


def test_timeout_before_a_valid_pair_shows_partial_count_but_no_command(job, monkeypatch):
    args, _ = job

    async def incomplete(*a, **kw):
        return [0.1, None, None, None]

    monkeypatch.setattr(agent_replay, "replay", incomplete)
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 1
    assert "1/4 on time" in run.output and "incomplete" in run.output and "budget" in run.output
    assert "rigtune serve " not in run.output


def test_budget_cut_during_last_full_wave_cannot_manufacture_a_win(job, monkeypatch):
    from rigtune import agent_tuner

    args, _ = job
    calls = []
    now = [0.0]
    monkeypatch.setattr(agent_tuner, "monotonic", lambda: now[0])

    async def trial(url, model, sessions, users, limits, *, deadline, max_tokens):
        if sessions[0].steps[0].primer:
            return [0.1] * users
        calls.append(limits.active)
        if len(calls) == 6:
            now[0] = deadline
            # Every task started. The budget cancelled the four still running in the final default wave.
            return [0.1] * 16 + [None] * 4
        return [0.1 if limits.active else None] * len(sessions)

    monkeypatch.setattr(agent_replay, "replay", trial)
    run = CliRunner().invoke(app, args)
    assert calls == [False, True, True, True, True, False]
    assert run.exit_code == 1 and "rigtune serve " not in run.output
    assert "16/20 on time (incomplete)" in run.output and "budget" in run.output


@pytest.mark.parametrize("option,value", [("--within", "nan"), ("--budget", "inf"), ("--within", "0")])
def test_deadlines_have_to_be_positive_and_finite(job, option, value):
    args, started = job
    run = CliRunner().invoke(app, args + [option, value])
    assert run.exit_code == 2 and not started and option.lstrip("-") in run.output


def test_visible_gap_between_measured_loads(job, monkeypatch):
    args, _ = job

    async def trial(url, model, sessions, users, limits, **kw):
        return [61.0 if users > 3 else 1.0] * len(sessions)

    monkeypatch.setattr(agent_replay, "replay", trial)
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0 and "3 passed, 4 missed" in run.output


def test_show_miss_counts_but_never_the_engine_error_or_prompt(job, monkeypatch):
    import httpx

    args, _ = job

    async def reply(self, request):
        name = json.loads(request.content)["messages"][-1]["content"]
        if name in ("0", "1"):
            return httpx.Response(400 if name == "0" else 429, json={"error": {"message": "PRIVATE_PROMPT"}})
        finish = "length" if name == "2" else "stop"
        return httpx.Response(200, json={"choices": [{"message": {"content": ""}, "finish_reason": finish}]})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", reply)
    run = CliRunner().invoke(app, args[:-4] + ["--max-agents", "1"] + args[-2:])
    assert run.exit_code == 1 and "PRIVATE_PROMPT" not in run.output
    for why in ("HTTP 400=1", "HTTP 429=1", "token limit=1", "empty=17"):
        assert why in run.output
    assert "queue refused" not in run.output


def test_slow_start_does_not_consume_measurements_and_estimate_precedes_launch(job, monkeypatch):
    from rigtune import agent_tuner, cli

    args, _ = job
    now = [1.0]
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(agent_tuner, "monotonic", lambda: now[0])
    engine = agent_engine.agent_engine

    @contextmanager
    def slow(*args):
        print("LAUNCH")
        now[0] += 300
        with engine(*args) as outcome:
            yield outcome

    async def trial(url, model, sessions, users, limits, *, deadline, max_tokens):
        assert deadline == 311
        return [0.1] * len(sessions)

    monkeypatch.setattr(agent_engine, "agent_engine", slow)
    monkeypatch.setattr(agent_replay, "replay", trial)
    run = CliRunner().invoke(app, args + ["--budget", "10"])
    assert run.exit_code == 0, run.output
    assert run.output.index("1200") < run.output.index("LAUNCH")
    assert "after readiness" in run.output


@pytest.mark.parametrize("ceiling", [4, 45])
def test_passing_highest_available_load_is_no_maximum(job, monkeypatch, ceiling):
    args, _ = job

    async def trial(url, model, sessions, users, limits, **kw):
        return [0.2] * len(sessions)

    monkeypatch.setattr(agent_replay, "replay", trial)
    run = CliRunner().invoke(app, args + ["--max-agents", str(ceiling)])
    assert run.exit_code == 0 and "More agents may work" in run.output
    assert ("raise --max-agents" in run.output) == (ceiling == 4)
    assert ("more sessions" in run.output) == (ceiling == 45)


def test_profile_measured_level_can_beat_both_fractional_limits(job, monkeypatch):
    args, _ = job
    attempts = []

    async def trial(url, model, sessions, users, limits, **kw):
        if not sessions[0].steps[0].primer and users == 8:
            attempts.append(limits.max_in_flight)
        ok = users < 8 or limits.max_in_flight == 3
        return [1.0 if ok else 70.0] * len(sessions)

    monkeypatch.setattr(agent_replay, "replay", trial)
    run = CliRunner().invoke(app, args + ["--max-agents", "8"])
    assert run.exit_code == 0
    assert attempts == [None, 4, 6, 3, 3, 6, 4, None]
    assert "--max-in-flight 3 --queue 8" in run.output
