"""The drop-in prefix: `rigtune [options] vllm serve MODEL [flags]` is `rigtune serve` seeded with that command."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from rigtune import cli
from rigtune.cli import drop_in_argv
from rigtune.seed import parse_command, server_flags

QWEN = "Qwen/Qwen3-8B"


def test_a_vllm_command_becomes_a_seeded_serve_on_its_own_port():
    env = {}
    out = drop_in_argv(["vllm", "serve", QWEN, "--max-model-len", "8192", "--port", "9000"], env)
    assert out == ["serve", QWEN, "--seed", f"vllm serve {QWEN} --max-model-len 8192", "--backend", "vllm",
                   "--port", "9000", "--host", "0.0.0.0",  # vLLM listens on every interface with no --host
                   "--budget", "20m", "--objective", "throughput", "--keep", "precision,kv,context",
                   "--speculative", "all"]
    assert env == {}


@pytest.mark.parametrize("command, port, host", [
    (["vllm", "serve", QWEN], "8000", "0.0.0.0"),  # each engine's own defaults, so clients do not change
    (["python", "-m", "sglang.launch_server", "--model-path", QWEN], "30000", "127.0.0.1"),
    (["python3", "-m", "sglang.launch_server", "--model-path", QWEN, "--port=30001"], "30001", "127.0.0.1"),
    (["/usr/bin/python3.12", "-m", "vllm.entrypoints.openai.api_server", "--model", QWEN], "8000", "0.0.0.0"),
    (["sglang", "serve", "--model-path", QWEN, "--host", "0.0.0.0"], "30000", "0.0.0.0"),
    (["vllm", "serve", QWEN, "--host", "127.0.0.1", "--port", "1", "--port", "2"], "2", "127.0.0.1"),  # last wins
])
def test_each_server_command_form_listens_where_it_would_have(command, port, host):
    out = drop_in_argv(command, {})
    assert out[:2] == ["serve", QWEN]
    assert out[out.index("--port") + 1] == port
    assert out[out.index("--host") + 1] == host
    engine = "sglang" if "sglang" in " ".join(command) else "vllm"
    assert out[out.index("--backend") + 1] == engine
    seed = out[out.index("--seed") + 1]
    assert "--port" not in seed and "--host" not in seed  # a new port is not a new calibration
    assert parse_command(seed).engine == engine


def test_rigtune_options_before_the_command_are_serve_s_and_verbose_stays_global():
    out = drop_in_argv(["-v", "--budget", "20m", "--workload", "long", "--", "vllm", "serve", QWEN], {})
    assert out[0] == "-v" and out[1:3] == ["serve", QWEN]
    assert out[-4:] == ["--budget", "20m", "--workload", "long"]  # last: one left without a value takes none of ours
    assert "--" not in out
    assert drop_in_argv(["--quant", "vllm", "serve", QWEN], {})[-1] == "--quant"


def test_environment_variables_after_rigtune_are_refused_with_where_they_go():
    with pytest.raises(ValueError, match="set them before it") as exc:
        drop_in_argv(["CUDA_VISIBLE_DEVICES=1", "vllm", "serve", QWEN], {})
    assert "=1" not in str(exc.value)


@pytest.mark.parametrize("port", ["", "0", "65536", "-1", "x", "²"])
def test_a_port_that_is_not_one_is_the_engine_s_to_refuse(port):
    with pytest.raises(cli.RunAsGiven, match="not a port number"):
        drop_in_argv(["vllm", "serve", QWEN, f"--port={port}"], {})


def test_help_in_the_command_shows_serve_s_help():
    assert drop_in_argv(["vllm", "serve", QWEN, "--help"], {}) == ["serve", "--help"]


def test_a_renamed_model_runs_as_given_rather_than_404_its_clients():
    with pytest.raises(cli.RunAsGiven, match="served-model-name") as exc:
        drop_in_argv(["vllm", "serve", QWEN, "--served-model-name", "qwen"], {})
    assert exc.value.command == ["vllm", "serve", QWEN, "--served-model-name", "qwen"]


def test_the_command_s_hub_token_reaches_the_download_and_not_the_seed():
    env = {}
    out = drop_in_argv(["vllm", "serve", QWEN, "--hf-token", "hf_secret"], env)
    assert env == {"HF_TOKEN": "hf_secret"} and not any("hf_secret" in t for t in out)
    assert out == drop_in_argv(["vllm", "serve", QWEN], {})  # a new token is not a new calibration
    env = {"HF_TOKEN": "hf_b"}  # the command's token wins over the environment's, as it does without rigtune
    assert drop_in_argv(["vllm", "serve", QWEN, "--hf-token", "hf_a"], env) == out and env == {"HF_TOKEN": "hf_a"}


@pytest.mark.parametrize("argv", [
    [], ["--help"], ["serve", QWEN], ["version"],
    ["calibrate", QWEN, "--seed", f"vllm serve {QWEN}"],  # a command word first: rigtune's own command
    ["serve", "vllm", "serve", QWEN],
    ["vllm"], ["vllm", "--help"],
])
def test_rigtune_s_own_commands_are_left_alone(argv):
    assert drop_in_argv(argv, {}) is None


@pytest.mark.parametrize("before", [["--port", "1"], ["--seed", "recipe"], ["--backend", "sglang"], ["--host=x"],
                                    ["--profile", "p.json"]])
def test_what_the_command_says_itself_is_refused_before_it(before):
    with pytest.raises(ValueError, match="the command itself says that"):
        drop_in_argv([*before, "vllm", "serve", QWEN], {})


def test_the_command_s_api_key_becomes_rigtune_s_and_never_enters_argv():
    env = {}
    out = drop_in_argv(["vllm", "serve", QWEN, "--api-key", "sk-secret-1", "--max-num-seqs", "64"], env)
    assert env == {"RIGTUNE_API_KEY": "sk-secret-1"}
    assert not any("sk-secret-1" in t for t in out)
    env = {"RIGTUNE_API_KEY": "sk-secret-1"}  # the same key already set: fine
    assert drop_in_argv(["vllm", "serve", QWEN, "--api-key=sk-secret-1"], env) is not None
    with pytest.raises(ValueError) as exc:
        drop_in_argv(["vllm", "serve", QWEN, "--api-key", "sk-secret-2"], {"RIGTUNE_API_KEY": "sk-other"})
    assert "sk-" not in str(exc.value)
    with pytest.raises(ValueError, match="one way"):
        drop_in_argv(["--api-key-env", "MY_KEY", "vllm", "serve", QWEN, "--api-key", "k"], {})


def test_a_key_change_is_not_a_new_calibration():
    a = drop_in_argv(["vllm", "serve", QWEN, "--api-key", "one", "--port", "1"], {})
    b = drop_in_argv(["vllm", "serve", QWEN, "--api-key", "two", "--port", "2"], {})
    assert a[a.index("--seed") + 1] == b[b.index("--seed") + 1]


def test_a_command_rigtune_cannot_read_runs_as_given_without_being_echoed():
    env = {}
    with pytest.raises(cli.RunAsGiven) as exc:
        drop_in_argv(["vllm", "serve", "--hf-token", "hf_abc", "--max-model-len"], env)
    assert "hf_abc" not in exc.value.why and env == {}  # nothing of it reached rigtune's environment either
    with pytest.raises(cli.RunAsGiven, match="names no model"):
        drop_in_argv(["vllm", "serve", "--max-model-len", "8192"], {})


@pytest.mark.parametrize("flags, why", [
    (["--quantization", "nope"], "not one rigtune launches"),  # a setting rigtune does not launch
    (["--enable-something-new"], "needs a value"),  # a bare flag rigtune does not know: the engine may well
    (["--max-num-seqs", "8", "stray"], "not a --flag"),
    (["--speculative-config", '{"method": "new", "num_speculative_tokens": 3}'], "not one rigtune launches"),
    (["--revision", "abc123"], "cannot pin a model's revision"),
    (["--api-key", "sk-secret", "--gpu-memory-utilization", "1.5"], "at most 1"),
])
def test_whatever_rigtune_cannot_serve_its_own_way_runs_as_given_with_the_reason(flags, why):
    env = {}
    command = ["vllm", "serve", QWEN, *flags]
    with pytest.raises(cli.RunAsGiven, match=why) as exc:
        drop_in_argv(["--as-is", *command], env)
    assert exc.value.command == command and exc.value.unused == ["--as-is"] and env == {}
    assert exc.value.why.startswith("cannot tune this command: ") and "sk-secret" not in exc.value.why


def test_a_mistake_in_rigtune_s_own_options_still_stops_whatever_the_command():
    # The command would run as given; the mistake is rigtune's to report, and it comes first.
    with pytest.raises(ValueError, match="the command itself says that"):
        drop_in_argv(["--port", "1", "vllm", "serve", QWEN, "-pp", "2", "--quantization", "nope"], {})
    with pytest.raises(ValueError, match="set them before it"):
        drop_in_argv(["A=1", "vllm", "serve", "--max-model-len"], {})


def test_server_flags_keeps_every_other_token_in_order():
    tokens = ["vllm", "serve", QWEN, "--port", "9", "--speculative-config", '{"method": "mtp"}', "--host=h",
              "--enforce-eager"]
    engine, kept, found = server_flags(tokens)
    assert engine == "vllm" and found == {"port": "9", "host": "h"}
    assert kept == ["vllm", "serve", QWEN, "--speculative-config", '{"method": "mtp"}', "--enforce-eager"]
    assert shlex.split(shlex.join(kept)) == kept


def test_main_runs_the_drop_in_as_serve_and_reports_a_refusal(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(type(cli.app), "__call__", lambda self, args=None, prog_name=None: seen.append(args))
    monkeypatch.delenv("RIGTUNE_API_KEY", raising=False)
    cli.main(["vllm", "serve", QWEN])
    cli.main(["version"])
    assert seen[0][:2] == ["serve", QWEN] and seen[1] == ["version"]
    with pytest.raises(SystemExit) as exc:
        cli.main(["--port", "1", "vllm", "serve", QWEN])
    assert exc.value.code == 2 and "the command itself says that" in capsys.readouterr().err


def test_the_installed_command_is_main():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'rigtune = "rigtune.cli:main"' in text


def test_a_first_run_calibrates_under_twenty_minutes_unless_told_otherwise():
    out = drop_in_argv(["vllm", "serve", QWEN], {})
    assert out[out.index("--budget") + 1] == "20m"
    out = drop_in_argv(["--budget", "1h", "vllm", "serve", QWEN], {})
    assert out.count("--budget") == 1 and out[out.index("--budget") + 1] == "1h"
    assert "--budget" not in drop_in_argv(["--budget=5m", "vllm", "serve", QWEN], {})[:-1]
    as_is = drop_in_argv(["--as-is", "vllm", "serve", QWEN], {})
    assert "--budget" not in as_is and as_is[-1] == "--as-is"


def test_as_is_is_serve_s_skip_calibration():
    import typer.main

    cmd = typer.main.get_command(cli.app).commands["serve"]
    out = drop_in_argv(["--as-is", "vllm", "serve", QWEN, "--max-num-seqs", "8"], {})
    params = cmd.make_context("serve", out[1:]).params
    assert params["skip_calibration"] is True and params["seed"] == f"vllm serve {QWEN} --max-num-seqs 8"


# ---------------------------------------------------------------- a command rigtune cannot plan (D3)

UNPLANNED = ["vllm", "serve", QWEN, "--api-key", "sk-secret", "--port", "9000", "--quantization", "nope", "-pp", "2"]


def test_a_command_whose_launch_rigtune_cannot_plan_is_to_run_as_given():
    env = {}
    with pytest.raises(cli.RunAsGiven) as exc:  # not the error --quantization alone would be
        drop_in_argv(["--limit", "-1", "--budget", "5m", "-v", *UNPLANNED], env)
    assert exc.value.command == UNPLANNED  # every token, its port and key included: nothing of it is rigtune's now
    assert "--pipeline-parallel-size" in exc.value.why and "sk-secret" not in exc.value.why
    assert exc.value.unused == ["--budget", "--limit"] and env == {}  # the options' names, not their values
    # Read as a seed elsewhere (rigtune serve --seed), it is still refused, with what to do.
    with pytest.raises(ValueError, match="remove it to seed with this command"):
        parse_command(shlex.join(UNPLANNED))


def test_main_says_why_runs_the_command_and_exits_with_its_status(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(cli, "run_as_given", lambda command: ran.append(list(command)) or 7)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--budget", "5m", *UNPLANNED])
    assert exc.value.code == 7 and ran == [UNPLANNED]
    said = " ".join(capsys.readouterr().err.split())
    assert "--pipeline-parallel-size changes the GPUs" in said and "Running your command as given" in said
    assert "--budget not used" in said and "sk-secret" not in said


def test_run_as_given_reports_a_command_that_is_not_there(tmp_path, capsys):
    assert cli.run_as_given([str(tmp_path / "no-such-engine"), "serve", "--api-key", "sk-secret"]) == 127
    said = "".join(capsys.readouterr().err.split())
    assert "no-such-engine" in said and "sk-secret" not in said


def test_the_command_really_runs_in_rigtune_s_place_with_its_own_arguments_and_exit_status(tmp_path):
    engine = tmp_path / "sglang"
    engine.mkdir()
    (engine / "__init__.py").write_text("", encoding="utf-8")
    (engine / "launch_server.py").write_text(
        "import os, sys\nprint('ENGINE', sys.argv[1:])\nprint('PID', os.getpid())\nsys.exit(7)\n", encoding="utf-8")
    repo = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(repo)])}
    flags = ["--model-path", QWEN, "--pp-size", "2", "--port", "30001", "--api-key", "sk-secret"]
    proc = subprocess.Popen([sys.executable, "-m", "rigtune.cli", sys.executable, "-m", "sglang.launch_server", *flags],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, said = proc.communicate(timeout=300)
    assert proc.returncode == 7, said
    assert f"ENGINE {flags}" in out
    if os.name == "posix":  # the engine is rigtune's own process, not a child: its signals and status are its own
        assert f"PID {proc.pid}" in out
    assert "--pp-size changes the GPUs" in said and "sk-secret" not in said
    assert len(said.strip().splitlines()) == 1  # one line, however long, for a log


def test_a_command_that_serves_https_runs_as_given_rather_than_be_answered_in_plain_http():
    env = {}
    command = ["vllm", "serve", QWEN, "--ssl-keyfile", "k.pem", "--ssl-certfile=c.pem", "--ssl-keyfile-password",
               "pw-secret", "--max-num-seqs", "8"]
    with pytest.raises(cli.RunAsGiven, match="sets up HTTPS") as exc:
        drop_in_argv(command, env)
    assert exc.value.command == command and env == {}
    assert "--ssl-keyfile, --ssl-certfile, --ssl-keyfile-password" in exc.value.why
    assert "pw-secret" not in exc.value.why and "k.pem" not in exc.value.why
    # They are the server's flags, like its port: not part of what a calibration is cached under.
    engine, kept, found = server_flags(command)
    assert kept == ["vllm", "serve", QWEN, "--max-num-seqs", "8"] and set(found) == {
        "ssl-keyfile", "ssl-certfile", "ssl-keyfile-password"}


@pytest.mark.parametrize("flag", ["--admin-api-key", "--watermark-key", "--watermark_key_b",
                                  "--hicache-storage-backend-extra-config", "--unified-cache-external-linker-config"])
def test_a_command_with_a_secret_of_the_engine_s_own_runs_as_given_rather_than_lose_it(flag):
    env = {}
    command = ["sglang", "serve", "--model-path", QWEN, "--api-key", "sk-secret", flag, "adm-secret"]
    with pytest.raises(cli.RunAsGiven, match=flag.replace("_", "-")) as exc:
        drop_in_argv(command, env)
    assert exc.value.command == command and "secret" not in exc.value.why.replace("a secret of", "")
    assert env == {}  # the command's own key did not reach rigtune's environment either


# ---------------------------------------------------------------- what a drop-in says before it starts (D5)


def test_a_drop_in_says_what_it_read_and_what_the_first_run_costs_before_anything_starts():
    said = []
    drop_in_argv(["vllm", "serve", QWEN, "--max-num-seqs", "16", "--chat-template", "t.jinja", "--api-key", "sk-secret",
                  "--enable-auto-tool-choice", "--compilation-config.mode", "3"], {}, said=said)
    assert said[0] == f"rigtune: serving {QWEN} from your vLLM command"
    assert "  passed to vllm unchanged, not tuned: --chat-template, --enable-auto-tool-choice" in said
    assert any(n.startswith("  --compilation-config is not kept") for n in said)
    first = next(n for n in said if "measured for up to 20m" in n)
    # The drop-in's own goal is the most tok/s, so the pick is never one measured slower than the command, except
    # where the command breaks the per-token limit that bounds every goal.
    assert ("then the one with the most tok/s is served (--objective for another goal), never one measured slower "
            "than your command unless yours breaks the per-token latency limit;") in first
    assert f"`rigtune explain {QWEN}`" in said[-1]
    assert not any("sk-secret" in n or "t.jinja" in n for n in said)
    assert len(said) <= 6  # a few lines, not a screen


@pytest.mark.parametrize("before, budget", [(["--budget", "5m"], "5m"), (["--budget=1h", "--workload", "long"], "1h")])
def test_the_start_names_the_budget_given(before, budget):
    said = []
    drop_in_argv([*before, "sglang", "serve", "--model-path", QWEN], {}, said=said)
    assert said[0].endswith("your SGLang command") and any(f"for up to {budget}," in n for n in said)


def test_as_is_says_nothing_is_measured():
    said = []
    drop_in_argv(["--as-is", "vllm", "serve", QWEN], {}, said=said)
    assert said[-1] == "  --as-is: your command is served as it is; nothing is measured or changed"
    assert not any("measured for up to" in n for n in said)


def test_main_says_it_on_stderr_before_serving_and_nothing_for_rigtune_s_own_commands(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(type(cli.app), "__call__", lambda self, args=None, prog_name=None: seen.append(args))
    monkeypatch.delenv("RIGTUNE_API_KEY", raising=False)
    cli.main(["vllm", "serve", QWEN, "--enforce-eager"])
    io = capsys.readouterr()
    assert io.out == "" and f"rigtune: serving {QWEN} from your vLLM command" in io.err
    assert "not tuned: --enforce-eager" in io.err and seen[0][:2] == ["serve", QWEN]
    cli.main(["version"])
    assert capsys.readouterr().err == ""
    cli.main(["vllm", "serve", QWEN, "--help"])
    assert capsys.readouterr().err == "" and seen[-1] == ["serve", "--help"]


def test_a_drop_in_command_with_a_flag_cut_short_runs_as_given_and_its_secret_goes_nowhere():
    env = {}
    command = ["vllm", "serve", QWEN, "--api-k", "sk-secret", "--max-num-seqs", "8"]
    with pytest.raises(cli.RunAsGiven, match="write it in full") as exc:
        drop_in_argv(command, env)
    assert exc.value.command == command and "sk-secret" not in exc.value.why and env == {}


def test_a_drop_in_command_with_a_config_file_runs_as_given():
    command = ["vllm", "serve", "--config", "serve.yaml"]  # the file may name the model, the port, a key
    with pytest.raises(cli.RunAsGiven, match="in a file") as exc:
        drop_in_argv(command, {})
    assert exc.value.command == command


def test_a_command_that_must_run_as_given_is_not_run_keyless_where_rigtune_s_key_is_set(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(cli, "run_as_given", lambda command: ran.append(list(command)) or 0)
    monkeypatch.setenv("RIGTUNE_API_KEY", "sk-secret")
    with pytest.raises(SystemExit) as exc:  # rigtune would have required the key; the engine as given asks for none
        cli.main(["vllm", "serve", QWEN, "-pp", "2"])
    said = " ".join(capsys.readouterr().err.split())
    assert exc.value.code == 2 and ran == [] and "the one in RIGTUNE_API_KEY" in said and "sk-secret" not in said
    # With a key of its own the command is as guarded as it says: it runs.
    with pytest.raises(SystemExit) as exc:
        cli.main(["vllm", "serve", QWEN, "-pp", "2", "--api_key=sk-other"])
    assert exc.value.code == 0 and len(ran) == 1
    # The variable --api-key-env names is the one that counts.
    monkeypatch.setenv("MY_KEY", "sk-secret")
    monkeypatch.delenv("RIGTUNE_API_KEY")
    with pytest.raises(cli.RunAsGiven) as given:
        drop_in_argv(["--api-key-env", "MY_KEY", "vllm", "serve", QWEN, "-pp", "2"])
    assert given.value.unguarded == "MY_KEY"
    with pytest.raises(cli.RunAsGiven) as given:
        drop_in_argv(["vllm", "serve", QWEN, "-pp", "2"])
    assert given.value.unguarded is None


@pytest.mark.parametrize("flags, keyed", [
    (["--api-key", "sk-x"], True), (["--api_key=sk-x"], True), (["--api-k", "sk-x"], True),  # as the engine takes it
    (["--api-key", ""], False), (["--api-key="], False), (["--api-key", "--port", "9"], False), ([], False),
    (["--admin-api-key", "adm"], False),
])
def test_a_command_gives_a_key_only_with_a_value_however_the_flag_is_spelled(flags, keyed, monkeypatch):
    monkeypatch.setenv("RIGTUNE_API_KEY", "sk-secret")
    with pytest.raises(cli.RunAsGiven) as exc:
        drop_in_argv(["sglang", "serve", "--model-path", QWEN, "--pp-size", "2", *flags])
    assert (exc.value.unguarded is None) == keyed


def test_required_but_unset_is_as_guarded_as_set(monkeypatch):
    monkeypatch.delenv("RIGTUNE_API_KEY", raising=False)
    with pytest.raises(cli.RunAsGiven) as exc:  # serve would have refused to start without the key
        drop_in_argv(["--require-api-key", "vllm", "serve", QWEN, "-pp", "2"])
    assert exc.value.unguarded == "RIGTUNE_API_KEY"


def test_nothing_is_said_before_help_for_rigtune_s_options_or_about_a_budget_left_without_its_value():
    said = []
    drop_in_argv(["--help", "vllm", "serve", QWEN], {}, said=said)
    assert said == []
    drop_in_argv(["--budget", "vllm", "serve", QWEN], {}, said=said)
    assert not any("for up to" in n for n in said)


# ---------------------------------------------------------------- what a drop-in keeps (decision 1, 8 Dec)


def test_a_drop_in_keeps_the_command_s_precision_kv_cache_and_context_unless_its_options_say_otherwise():
    def keep(*before):
        out = drop_in_argv([*before, "vllm", "serve", QWEN], {})
        return out[out.index("--keep") + 1] if "--keep" in out else None

    assert keep() == "precision,kv,context"
    assert keep("--quant", "bf16,fp8") == "kv,context"
    assert keep("--kv-quant=on") == "precision,context"
    assert keep("--eval-set", "gsm8k") == "context"  # the gate certifies the served precision and cache
    assert keep("-w", "long") == keep("--workload", "chat") == keep("--workload-file", "p.jsonl") == "precision,kv"
    assert keep("-wlong") == "precision,kv"  # serve takes a short option's value attached
    assert keep("--quant", "fp8", "--kv-quant", "on", "--workload", "long") is None
    out = drop_in_argv(["--keep", "context", "vllm", "serve", QWEN], {})
    assert out.count("--keep") == 1 and out[out.index("--keep") + 1] == "context"  # the user's own, as given
    assert "--keep" not in drop_in_argv(["--as-is", "vllm", "serve", QWEN], {})  # nothing is measured


def test_a_drop_in_says_what_it_keeps_and_what_lets_it_change():
    said = []
    drop_in_argv(["vllm", "serve", QWEN], {}, said=said)
    assert ("  every change keeps your command's weight precision, KV-cache type and context length (or a longer "
            "one), unless --eval-set, --kv-quant, --quant, --workload or --workload-file says otherwise") in said
    said = []
    drop_in_argv(["--quant", "fp8", "--workload", "long", "vllm", "serve", QWEN], {}, said=said)
    assert "  every change keeps your command's KV-cache type, unless --eval-set or --kv-quant says otherwise" in said
    said = []
    drop_in_argv(["--as-is", "vllm", "serve", QWEN], {}, said=said)
    assert not any("every change keeps" in n for n in said)


def test_serve_reads_keep_and_refuses_it_without_a_seed_or_with_a_setting_it_does_not_know():
    import typer
    import typer.main

    cmd = typer.main.get_command(cli.app).commands["serve"]
    out = drop_in_argv(["vllm", "serve", QWEN], {})
    assert cmd.make_context("serve", out[1:]).params["keep"] == "precision,kv,context"
    assert cli._keep("context,precision", "vllm serve m") == ("precision", "context")  # in one order: one cache key
    assert cli._keep(None, None) == cli._keep("none", "vllm serve m") == ()
    with pytest.raises(typer.BadParameter, match="give the command with --seed"):
        cli._keep("kv", None)
    with pytest.raises(typer.BadParameter, match="batch: expected a list of precision, kv, context"):
        cli._keep("kv,batch", "vllm serve m")


# ---------------------------------------------------------------- the drop-in's goal (decision 2, 8 Dec)


@pytest.mark.parametrize("before", [[], ["--budget", "5m"], ["--workload", "long"], ["--tpot-ceiling", "80"],
                                    ["--keep", "context"], ["--tok-s-floor", "500"],  # a floor bounds other goals
                                    ["--limit", "tpot_ms<=80"], ["--limit=tok_s>=500"]])  # limits of the goal
def test_a_drop_in_serves_the_most_tok_s_unless_a_goal_is_stated(before):
    import typer.main

    out = drop_in_argv([*before, "vllm", "serve", QWEN], {})
    assert out.count("--objective") == 1 and out[out.index("--objective") + 1] == "throughput"
    cmd = typer.main.get_command(cli.app).commands["serve"]
    assert cmd.make_context("serve", out[1:]).params["objective"] == "throughput"


@pytest.mark.parametrize("before", [["--objective", "balanced"], ["--objective=latency"], ["--optimise", "tok_s"],
                                    ["--optimize", "ttft_p95_ms"], ["--limit", "ttft_p95_ms<=300"],
                                    ["--limit=ttft_p50_ms<=200"], ["--ttft-ceiling", "300"],
                                    ["--ttft-percentile", "50"]])
def test_a_goal_the_user_states_is_theirs_and_the_start_says_so_without_a_promise(before):
    said = []
    out = drop_in_argv([*before, "vllm", "serve", QWEN], {}, said=said)
    assert "throughput" not in out[:out.index("--budget") + 2] and out.count("--objective") <= 1
    first = next(n for n in said if "measured for up to" in n)
    assert "the best measured for the goal is served, your command among those measured" in first
    assert "slower" not in first


def test_as_is_states_no_goal():
    assert "--objective" not in drop_in_argv(["--as-is", "vllm", "serve", QWEN], {})



@pytest.mark.parametrize("before", [["--limit", "tpot_ms<=80"], ["--eval-set", "gsm8k"], ["--power", "cap"],
                                    ["--phases", "disaggregated"], ["--layout=replicas"]])
def test_where_the_pick_can_be_slower_than_the_command_the_start_promises_nothing(before):
    # A limit the command may break, the accuracy gate refusing its precision, a power cap that ties, an arrangement
    # served as forced: the goal is still the most tok/s, but the line says only what holds.
    said = []
    drop_in_argv([*before, "vllm", "serve", QWEN], {}, said=said)
    first = next(n for n in said if "measured for up to" in n)
    assert "the best measured for the goal is served, your command among those measured" in first
    assert "slower" not in first


def test_serve_takes_the_drop_in_s_goal_with_a_limit_on_another_metric():
    import typer.main

    cmd = typer.main.get_command(cli.app).commands["serve"]
    out = drop_in_argv(["--limit", "tpot_ms<=80", "vllm", "serve", QWEN], {})
    params = cmd.make_context("serve", out[1:]).params
    assert params["objective"] == "throughput" and list(params["limit"]) == ["tpot_ms<=80"]



# ---------------------------------------------------------------- every speculation method (8 Dec, the user's choice)


def test_a_drop_in_tries_every_speculation_method_unless_told_which():
    import typer.main

    out = drop_in_argv(["vllm", "serve", QWEN], {})
    assert out[out.index("--speculative") + 1] == "all"
    cmd = typer.main.get_command(cli.app).commands["serve"]
    assert cmd.make_context("serve", out[1:]).params["speculative"] == "all"
    for given in (["--speculative", "on"], ["--speculative=off"]):
        out = drop_in_argv([*given, "vllm", "serve", QWEN], {})
        assert out.count("--speculative") + sum(o.startswith("--speculative=") for o in out) == 1
        assert "all" not in out
    assert "--speculative" not in drop_in_argv(["--as-is", "vllm", "serve", QWEN], {})


def test_the_start_says_the_mtp_head_and_the_hub_s_drafters_are_tried():
    said = []
    drop_in_argv(["vllm", "serve", QWEN], {}, said=said)
    assert any("changes to it (the model's own MTP head and the Hub's drafters among them)" in n for n in said)
    said = []
    drop_in_argv(["--speculative", "on", "vllm", "serve", QWEN], {}, said=said)
    assert not any("MTP head" in n for n in said)
