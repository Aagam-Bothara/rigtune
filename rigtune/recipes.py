"""`rigtune recipes run FILE MODEL`: your own setups measured on your own jobs, one engine launch per setup.

Someone who serves a model for several jobs (a bulk job, agents, coding) keeps a server command for each, and the
question is which command wins which job. Starting an engine is most of a measurement's cost (55-96% of a calibration,
benchmarks/sessions/2026-11/startup-breakdown), so the unit of work is a launch: each setup starts once and runs every
job at every load, and the answer is the table of setups against jobs.

A command is launched as written. `--seed` reads a command into rigtune's own settings, drops some flags and refuses
others; here nothing is read that changes the launch. Only where the server listens is rigtune's (host and port), the
keys a client would need are left out, and a Hub token moves to the environment.

The work is fixed before the first launch, so no setup chooses its own: the same text for every setup (cut, where it
must be, by one tokenizer), conversations replayed to their end with the answers the file recorded, and each run its
own part of the file, so none is served from a cache an earlier one filled. A level that never had its users busy is
not a result.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import logging
import os
import re
import shlex
import statistics
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rigtune.backends.base import LaunchSpec, LlmtraceHooks, Process, free_port
from rigtune.calibrate.objectives import METRICS, Limit
from rigtune.calibrate.workload import Workload, get_workload, workload_from_file
from rigtune.models import TrialMetrics

logger = logging.getLogger(__name__)

SCHEMA = 1
PLACEHOLDER = "MODEL"  # stands for the model given on the command line, wherever a command has it as a value
GOALS = {"throughput": "tok_s", "stream speed": "tpot_ms", "first token": "ttft_p95_ms"}
# What a job may aim at or limit: what one level of requests measures. Energy and memory are not among them, since
# a command's GPUs are the engine's choice and reading them all would charge a setup for cards it leaves idle.
JOB_METRICS = ("tok_s", "ttft_p95_ms", "ttft_p50_ms", "tpot_ms", "request_latency_ms")
REQUESTS_PER_USER = 4
CHATS_PER_USER, TURNS_PER_USER = 2, 6  # conversations a run replays to their end: both at least
MIN_REQUESTS = 16
TIE = 0.02  # within this of the best is a tie, as calibration counts one
STARTUP_TIMEOUT_S = 1800.0  # a big model's first start, its weights already here
REQUEST_TIMEOUT_S = 900.0  # a job that overloads its cache waits; the same for every setup

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+-]{0,39}")
_JOB_KEYS = ("prompts", "users", "goal", "limits", "max_prompt_tokens", "session_turns")
# What may be shown of a command. Secrets come in names rigtune does not list (an object store's secret_key inside a
# JSON flag, a proxy's password inside a URL), so a name that ends like one hides its value wherever it appears, and
# an environment variable is hidden unless it is one of an engine's or a GPU library's own.
_SECRET_NAME = re.compile(r"(^|[^a-z])(api)?(key|token|secret|password|passwd|passphrase|credentials?|authorization)"
                          r"([-_.]?(id|b|password))?$", re.I)
_OPEN_ENV = re.compile(r"(CUDA|NVIDIA|VLLM|SGLANG|NCCL|UCX|OMP|PYTORCH|TORCH|TRITON|FLASHINFER|RAY|MKL)_|LD_LIBRARY_PATH$|"
                       r"HF_(HOME|HUB_\w+)$|TOKENIZERS_PARALLELISM$")
_PAIR = re.compile(r"""["']([^"']+)["']\s*:\s*["']?([^"',}\]\s]+)""")  # a key and its value, in text like JSON
_USERINFO = re.compile(r"(?<=://)[^/@\s]+(?=@)")
HIDDEN = "***"


class RecipeError(ValueError):
    """Something in the recipes file rigtune cannot measure as written, with what to change."""


# --------------------------------------------------------------------------- the file


@dataclass(frozen=True)
class Job:
    name: str
    prompts: Path
    users: Tuple[int, ...]  # each load is measured on its own
    goal: str  # a METRICS name
    limits: Tuple[Limit, ...] = ()
    max_prompt_tokens: Optional[int] = None
    session_turns: Optional[int] = None


@dataclass(frozen=True)
class Setup:
    """One command as it will be launched, less the host and port. `shown` is what may be printed and saved."""

    name: str
    engine: str
    args: Tuple[str, ...]
    model: str
    served: str  # the name requests give
    tokenizer: str
    env: Dict[str, str] = field(default_factory=dict)
    trust_remote_code: bool = False
    tokenizer_revision: Optional[str] = None
    ctx: Optional[int] = None  # its context flag, for a warning before anything starts
    shown: str = ""
    notes: Tuple[str, ...] = ()
    hidden: Tuple[str, ...] = ()  # the secrets it held, to keep out of whatever an engine says back


def _unique(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise RecipeError(f"{k!r} is given twice in one object; json would keep only the last")
        out[k] = v
    return out


def _positive(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RecipeError(f"{what} must be a whole number of at least 1")
    return value


def _job(name: str, raw: Any, base: Path) -> Job:
    from rigtune.goals import GoalError, check_optimise, parse_limit

    where = f"job {name!r}"
    if not isinstance(raw, dict):
        raise RecipeError(f"{where} must be an object, such as {{\"prompts\": \"chat.jsonl\", \"users\": 16}}")
    unknown = sorted(set(raw) - set(_JOB_KEYS))
    if unknown:
        raise RecipeError(f"{where}: unknown {', '.join(map(repr, unknown))} (it takes {', '.join(_JOB_KEYS)})")
    if not isinstance(raw.get("prompts"), str) or not raw["prompts"]:
        raise RecipeError(f"{where} needs \"prompts\": a JSONL file, as --workload-file takes")
    path = (base / Path(raw["prompts"]).expanduser()).resolve()
    if not path.is_file():
        raise RecipeError(f"{where}: {raw['prompts']} is not a file (it is looked for beside the recipes file)")
    if "users" not in raw:
        raise RecipeError(f"{where} needs \"users\": how many requests are in flight at once, such as 16 or [16, 64]")
    loads = raw["users"] if isinstance(raw["users"], list) else [raw["users"]]
    users = tuple(sorted({_positive(u, f"{where}: \"users\"") for u in loads}))
    if not users:
        raise RecipeError(f"{where}: \"users\" is empty")
    goal, limits = raw.get("goal", "throughput"), raw.get("limits", [])
    if not isinstance(goal, str):
        raise RecipeError(f"{where}: \"goal\" must be text")
    if not isinstance(limits, list) or not all(isinstance(x, str) for x in limits):
        raise RecipeError(f"{where}: \"limits\" must be a list, such as [\"ttft_p95_ms<=2000\"]")
    try:
        metric = GOALS.get(goal.strip().lower()) or check_optimise(goal)
        parsed = tuple(parse_limit(x) for x in limits)
    except GoalError as exc:
        raise RecipeError(f"{where}: {exc} (a goal may also be {', '.join(GOALS)})") from None
    for m in (metric, *(x.metric for x in parsed)):
        if m not in JOB_METRICS:
            raise RecipeError(f"{where}: {m} is not measured here; use one of {', '.join(JOB_METRICS)}")
    if any(x.of_best for x in parsed):
        raise RecipeError(f"{where}: a limit here is a number, not a share of the best")
    most, turns = raw.get("max_prompt_tokens"), raw.get("session_turns")
    return Job(name=name, prompts=path, users=users, goal=metric, limits=parsed,
               max_prompt_tokens=None if most is None else _positive(most, f"{where}: \"max_prompt_tokens\""),
               session_turns=None if turns is None else _positive(turns, f"{where}: \"session_turns\""))


def read_file(path: Path, model: Optional[str] = None) -> Tuple[List[Job], List[Setup]]:
    """The jobs and setups of a recipes file. Raises RecipeError, before anything starts, on what cannot be measured."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    except OSError as exc:
        raise RecipeError(f"{path} cannot be read ({exc.strerror})") from None
    except UnicodeDecodeError:
        raise RecipeError(f"{path.name} is not UTF-8 text") from None
    except json.JSONDecodeError as exc:
        raise RecipeError(f"{path.name} is not valid JSON: line {exc.lineno}, {exc.msg}") from None
    if not isinstance(data, dict) or set(data) - {"jobs", "recipes"}:
        raise RecipeError(f"{path.name} must hold two objects, \"jobs\" and \"recipes\", and nothing else")
    for part in ("jobs", "recipes"):
        if not isinstance(data.get(part), dict) or not data[part]:
            raise RecipeError(f"{path.name} needs at least one entry in \"{part}\"")
        for name in data[part]:
            if not _NAME.fullmatch(name):
                raise RecipeError(f"{name!r} in \"{part}\": a name is up to 40 letters, digits, spaces or . _ + -")
    jobs = [_job(n, raw, path.resolve().parent) for n, raw in data["jobs"].items()]
    return jobs, [read_command(n, cmd, model) for n, cmd in data["recipes"].items()]


# --------------------------------------------------------------------------- a command, as written


_NOT_HTTP = {"uds": "has the server listen on a socket file", "grpc": "starts a gRPC server",
             "grpc-mode": "starts a gRPC server", "headless": "starts no API server"}


@functools.lru_cache(maxsize=None)
def _options(engine: str) -> frozenset:
    """Every option the newest checked release of the engine takes, as its own parser listed them."""
    from rigtune.engines import DATA

    records = [r for f in DATA.glob(f"{engine}-*.json") for r in json.loads(f.read_text(encoding="utf-8"))]
    flags = [r["probe"]["flags"] for r in records if (r.get("probe") or {}).get("flags")]
    return frozenset(f.lstrip("-").replace("_", "-") for f in max(flags, key=len, default=[]))


def _full_name(engine: str, name: str) -> str:
    """The option `name` stands for. Both engines take any start of a name that only one option has, so --served is
    --served-model-name. One that could be a secret's is read as that secret."""
    from rigtune.seed import SECRET

    known = _options(engine)
    if name in known or name in SECRET[engine]:
        return name
    found = [o for o in known if o.startswith(name)]
    if len(found) == 1:
        return found[0]
    return next((x for x in SECRET[engine] if x.startswith(name)), name)


def _starts_flag(tok: str) -> bool:
    return len(tok) > 1 and tok[0] == "-" and not re.fullmatch(r"-\d+(\.\d*)?|-\.\d+", tok)


def _split(tokens: List[str], where: str) -> Tuple[str, List[str], List[str]]:
    """(engine, the program, everything after it)."""
    program = Path(tokens[0]).name if tokens else ""
    if len(tokens) > 1 and program in ("vllm", "sglang") and tokens[1] == "serve":
        return program, tokens[:2], tokens[2:]
    if len(tokens) > 2 and program.startswith("python") and tokens[1] == "-m":
        for module, engine in (("vllm.entrypoints.openai.api_server", "vllm"), ("sglang.launch_server", "sglang")):
            if tokens[2] == module:
                return engine, tokens[:3], tokens[3:]
    raise RecipeError(f"{where} is not a vLLM or SGLang server command (expected `vllm serve {PLACEHOLDER} ...` or "
                      f"`python -m sglang.launch_server --model-path {PLACEHOLDER} ...`)")


def _hide(name: str, value: str, hidden: List[str]) -> str:
    """`value` as it may be shown for a flag or key called `name`; what is left out goes to `hidden`."""
    if _SECRET_NAME.search(name):
        hidden.append(value)
        return HIDDEN
    if value.lstrip()[:1] in ("{", "["):
        try:
            return json.dumps(_hide_in(json.loads(value), hidden))
        except ValueError:  # vLLM also takes 10G for a number: what cannot be read cannot be shown in part
            hidden += [value, *(v for k, v in _PAIR.findall(value) if _SECRET_NAME.search(k))]
            return HIDDEN
    for part in _USERINFO.findall(value):
        hidden += [part, *part.split(":")[1:]]
    return _USERINFO.sub(HIDDEN, value)


def _leaves(value: str) -> List[str]:
    """Every value inside a JSON text: an engine that refuses one names it alone."""
    try:
        todo, out = [json.loads(value)], []
    except ValueError:
        return []
    while todo:
        x = todo.pop()
        if isinstance(x, (dict, list)):
            todo += list(x.values()) if isinstance(x, dict) else x
        elif x is not None and not isinstance(x, bool):
            out.append(str(x))
    return out


def _hide_in(data: Any, hidden: List[str], name: str = "") -> Any:
    if isinstance(data, dict):
        return {k: _hide_in(v, hidden, k) for k, v in data.items()}
    if isinstance(data, list):
        return [_hide_in(v, hidden, name) for v in data]
    if data is None or isinstance(data, bool):
        return data
    shown = _hide(name, str(data), hidden)
    return data if shown == str(data) else shown


def read_command(name: str, command: Any, model: Optional[str] = None) -> Setup:
    """A server command as rigtune will launch it. Flags rigtune does not know are left exactly as they are; no
    message repeats a value, which may be a secret."""
    from rigtune.seed import ENV, SECRET, is_tls

    where = f"recipe {name!r}"
    if not isinstance(command, str) or not command.strip():
        raise RecipeError(f"{where} must be a server command, such as \"vllm serve {PLACEHOLDER} --max-num-seqs 64\"")
    try:
        tokens = shlex.split(command.replace("\\\n", " "))
    except ValueError as exc:
        raise RecipeError(f"{where} does not read as a shell command ({exc})") from None
    env: Dict[str, str] = {}
    while tokens and ENV.match(tokens[0]):
        key, _, value = tokens.pop(0).partition("=")
        env[key] = value
    if any(t == PLACEHOLDER or t.endswith("=" + PLACEHOLDER) for t in tokens):
        if not model:
            raise RecipeError(f"{where} says {PLACEHOLDER}: give the model after the file, "
                              "rigtune recipes run FILE org/name")
        tokens = [model if t == PLACEHOLDER else t[: -len(PLACEHOLDER)] + model if t.endswith("=" + PLACEHOLDER) else t
                  for t in tokens]
    engine, head, rest = _split(tokens, where)
    args, shown = list(head), list(head)  # the launch, and the same with its secrets hidden
    notes: List[str] = []
    hidden: List[str] = []
    found: Dict[str, List[str]] = {}  # the last of each, as both engines' parsers have it
    trust = False
    dcp_size = None
    loose: List[str] = []  # words that belong to no flag: the model, where the command gives it on its own
    i = 0
    while i < len(rest):
        if not _starts_flag(rest[i]):
            loose.append(rest[i])
            args.append(rest[i])
            shown.append(rest[i])
            i += 1
            continue
        end = i + 1
        while end < len(rest) and not _starts_flag(rest[end]):
            end += 1
        flag, eq, first = rest[i].partition("=")
        values = ([first] if eq else []) + rest[i + 1:end]
        base, _, inner = flag.lstrip("-").replace("_", "-").partition(".")
        full = _full_name(engine, base) if flag.startswith("--") else base
        group, i = rest[i:end], end
        if is_tls(full):
            raise RecipeError(f"{where}: --{full} makes the server answer in HTTPS, which changes nothing that is "
                              "measured; leave it out")
        if full in _NOT_HTTP:
            raise RecipeError(f"{where}: --{full} {_NOT_HTTP[full]}, and rigtune measures over HTTP; leave it out")
        if full in ("host", "port"):  # one value; a word after it is the model's
            loose += values[1:]
            args += values[1:]
            shown += values[1:]
            continue
        if full in ("api-key", "admin-api-key"):  # vLLM takes several
            hidden += values
            notes.append(f"--{full} is left out: only rigtune talks to this server, on this machine")
            continue
        if full in ("hf-token", "token") and values:  # without one, the engine uses the saved login: left as it is
            hidden += [*values, *([env["HF_TOKEN"]] if env.get("HF_TOKEN") else [])]
            env["HF_TOKEN"] = values[0]  # over a variable of that name, as in the engine
            continue
        if full == "model-type":  # SGLang's, of one value: a word after it is the model's
            loose += values[1:]
        if full in ("trust-remote-code", "no-trust-remote-code"):  # the last one counts
            trust = full == "trust-remote-code"
        if full in ("dcp-size", "decode-context-parallel-size") and values:
            dcp_size = values[0]  # aliases share one destination, last occurrence wins
        found[full] = values
        args += group
        secret = full in SECRET[engine] or full == "watermark-config"
        if secret:
            hidden += [x for v in values for x in (v, *_leaves(v))]
            shown += [flag, *([HIDDEN] * len(values))]
        else:
            safe = [_hide(inner or full, v, hidden) for v in values]
            shown += [flag + "=" + safe[0], *safe[1:]] if eq else [flag, *safe]
    if engine == "sglang" and dcp_size is not None:
        from rigtune.parallel import sglang_dcp_warning

        if warning := sglang_dcp_warning({"dcp_size": dcp_size}):
            notes.append(warning)
    if engine == "vllm" and (env.pop("VLLM_API_KEY", None) or os.environ.get("VLLM_API_KEY")):
        env["VLLM_API_KEY"] = ""  # the server would ask every request for it
        notes.append("VLLM_API_KEY is left out: only rigtune talks to this server, on this machine")

    def first_of(*names: str) -> Optional[str]:
        return next((found[n][0] for n in names if found.get(n)), None)

    used = first_of("model-path", "model", "model-tag") or (loose[0] if loose else None)
    if not used:
        start = "right after `vllm serve`" if engine == "vllm" else "after --model-path"
        raise RecipeError(f"{where} names no model rigtune can find: write {PLACEHOLDER} {start}")
    said = []
    for key, value in env.items():
        if key == "VLLM_API_KEY":
            continue
        safe = _hide(key, value, hidden)  # read either way: a proxy's password is hidden in what an engine says too
        if not _OPEN_ENV.match(key):
            hidden.append(value)
            safe = HIDDEN
        said.append(f"{key}={safe if safe == HIDDEN else shlex.quote(safe)}")
    ctx = first_of("max-model-len", "context-length")
    return Setup(name=name, engine=engine, args=tuple(args), model=used, served=first_of("served-model-name") or used,
                 tokenizer=first_of("tokenizer-path", "tokenizer") or used, env=env,
                 trust_remote_code=trust, notes=tuple(notes),
                 tokenizer_revision=first_of("tokenizer-revision") or (
                     None if first_of("tokenizer-path", "tokenizer") not in (None, used) else first_of("revision")),
                 shown=" ".join([*said, *(a if a == HIDDEN else shlex.quote(a) for a in shown)]),
                 hidden=tuple(dict.fromkeys(h for h in hidden if len(h) > 2)),
                 ctx=int(ctx) if ctx and ctx.isdigit() else None)


def launch_spec(setup: Setup, port: int) -> LaunchSpec:
    """The command with rigtune's host and port last, where both engines' parsers let them win. A bare `vllm` or
    `python` is the one rigtune launches engines with (vLLM's own CLI, $SGLANG_PYTHON), since rigtune may run in an
    environment the shell has not activated; a path is run as given."""
    args = list(setup.args)
    if args[0] in ("python", "python3"):
        from rigtune.hardware import sglang_python

        args[0] = (sglang_python() if setup.engine == "sglang" else None) or sys.executable
    elif args[0] == "vllm":
        from rigtune.backends.vllm import _serve_cli

        args[0] = _serve_cli() or args[0]
    return LaunchSpec(args=[*args, "--host", "127.0.0.1", "--port", str(port)], env=dict(setup.env),
                      shown=setup.shown)


# --------------------------------------------------------------------------- what each run sends


@dataclass
class Run:
    """One job at one load."""

    job: Job
    users: int
    workloads: List[Workload]  # one per repeat, each on prompts of its own
    frozen: bool = False  # freeze() has fixed what they send
    tune: Optional[Workload] = None  # --improve: this job at this load, for calibrating its best setup on
    tune_apart: bool = False  # on a part of the file no run is measured on


TUNE_PARTS = 4  # what a calibration draws of a level: its prompts, a close call's, and both again when in doubt


def plan_runs(jobs: Sequence[Job], repeats: int, improve: Optional[str] = None) -> List[Run]:
    """Every job at every load, with each repeat's part of its file. The parts never overlap, across jobs that share
    a file too: a prompt sent twice to one engine is served from its cache the second time. A file too small for that
    sends fewer requests a run, and one too small to reach its load at all is refused.

    With `improve`, the job of that name gets prompts to calibrate on as well (Run.tune, at its busiest load): a part
    of the file of its own where that leaves every run its users, else the runs' own."""
    from rigtune.calibrate import datasets

    if improve is not None and improve not in [j.name for j in jobs]:
        raise RecipeError(f"--improve {improve}: no job of that name (there is {', '.join(j.name for j in jobs)})")

    runs: List[Run] = []
    pools: Dict[Tuple[str, bool], List[Run]] = {}
    for job in jobs:
        for users in job.users:
            template = dataclasses.replace(get_workload("default"), concurrencies=(users,), requests_per_slot=0,
                                           n_prompts=max(MIN_REQUESTS, REQUESTS_PER_USER * users))
            def read(**options: Any) -> Workload:
                return workload_from_file(job.prompts, template=template, turns_cap=job.session_turns,
                                          max_prompt_tokens=job.max_prompt_tokens, **options)

            try:
                wl = read()
                if wl.sessions and wl.history != "explicit":
                    # The file's answers, not each setup's own, or every setup would be sent different later turns.
                    wl = read(history="recorded")
            except ValueError as exc:
                raise RecipeError(f"job {job.name!r}: {exc}") from None
            # An overload of 1 changes no plan; it has each level's cache use read (calibrate/pressure.py).
            run = Run(job, users, [dataclasses.replace(wl, overload=1.0)])
            runs.append(run)
            pools.setdefault((wl.source, wl.sessions), []).append(run)
    for (source, sessions), sharing in pools.items():
        kind = "conversations" if sessions else "prompts"
        have = len(datasets.session_pool(source[len(datasets.FILE_PREFIX):], False) if sessions
                   else datasets.pool(source))
        least = [r.users for r in sharing]  # fewer, and the load is never reached
        if repeats * sum(least) > have:
            raise RecipeError(f"{sharing[0].job.prompts.name} has {have} {kind}, and reaching its load with fresh ones "
                              f"every run takes at least {repeats * sum(least)} ({repeats} repeats): add {kind}, or "
                              "lower \"users\" or --repeats")
        counts = [max(n, _chats_for(r) if sessions else r.workloads[0].n_prompts) for n, r in zip(least, sharing)]
        tuned = max((r for r in sharing if r.job.name == improve), key=lambda r: r.users, default=None)
        spare = TUNE_PARTS * tuned.users if tuned is not None else 0
        if repeats * sum(least) + spare > have:
            spare = 0
        while repeats * sum(counts) > have - spare:  # whichever has the most above its least gives way
            j = max(range(len(counts)), key=lambda x: counts[x] - least[x])
            counts[j] -= 1
        offset = 0
        for run, n in zip(sharing, counts):
            first = run.workloads[0]
            run.workloads = [dataclasses.replace(first, n_prompts=n, prompts=[], session_list=[], token_counts=[],
                                                 fitted=False, sample_offset=offset + k * n) for k in range(repeats)]
            offset += repeats * n
        if tuned is not None:
            n = counts[sharing.index(tuned)]
            tuned.tune_apart = spare > 0
            tuned.tune = dataclasses.replace(
                tuned.workloads[0], overload=None, n_prompts=min(n, (have - offset) // TUNE_PARTS) if spare else n,
                sample_offset=offset if spare else tuned.workloads[0].sample_offset,
                # A calibration of this load on this part of the file: no other's profile answers for it.
                name=f"{tuned.workloads[0].name}-u{tuned.users}-tune{repeats}{'' if spare else 's'}")
    return runs


def _chats_for(run: Run) -> int:
    """Conversations a run replays, to their end: enough of them, and enough turns, for its users."""
    from rigtune.calibrate import datasets

    wl = run.workloads[0]
    drawn = datasets.sample_sessions(wl.source, 64, 0, wl.turns_cap, None, wl.force_sessions)
    turns = statistics.fmean(s.turns for s in drawn)
    return max(CHATS_PER_USER * run.users, -(-TURNS_PER_USER * run.users // max(1, int(turns))))


def freeze(runs: Sequence[Run], counter: Any) -> List[str]:
    """Fix what every run sends, before any setup starts, so that no setup's tokenizer, answers or speed changes it:
    the text, cut by `counter` where it is too long, and for conversations every turn of the ones drawn. Returns what
    is worth saying of it."""
    said: List[str] = []
    sent: List[str] = []
    for run in runs:
        dropped = 0
        for wl in run.workloads:
            wl.ensure_prompts()
            if wl.sessions:
                dropped += _stop_long_ones(wl, counter)
                if len(wl.session_list) < run.users:
                    raise RecipeError(f"job {run.job.name!r}: only {len(wl.session_list)} of a run's conversations have "
                                      f"a turn that fits {wl.prefill_tokens} tokens, fewer "
                                      f"than its {run.users} users: raise \"max_prompt_tokens\" or lower \"users\"")
                # Run to the end of them all: at a budget of turns, a quicker setup would reach different ones.
                wl.level_turns = sum(len(s.steps) for s in wl.session_list)
                # Already stopped, so replay does not: it would ask each setup's own count of tokens.
                # The warm-up still sizes its prompts by the job's limit (Workload.longest_sent).
                wl.longest_prompt, wl.prefill_tokens = wl.prefill_tokens, sys.maxsize
                sent += [repr(s.steps) for s in wl.session_list]
            else:
                wl.fit_prompts(counter)
                sent += [repr(x) for x in wl.prompts]
            wl.fitted = True  # cut for every setup alike; a setup's own tokenizer does not cut it again
        run.frozen = True
        if dropped:
            said.append(f"{run.job.name} at {run.users} users: conversations stop before a prompt longer than the job's "
                        f"limit, which leaves out {dropped} turns, the same for every setup")
    if len(set(sent)) < len(sent):
        said.append(f"{len(sent) - len(set(sent))} of the {len(sent)} prompts or conversations sent to a setup repeat "
                    "another's text, after any cut, so its cache may serve part of them")
    return said


def _stop_long_ones(wl: Workload, counter: Any) -> int:
    """Cut each conversation before its first prompt over the job's limit, and drop one with nothing measured left:
    the rule replay applies (calibrate/measure.py), decided once, by one tokenizer and the file's own answers instead
    of by what each setup reports. Returns the turns left out."""
    from rigtune.calibrate.measure import _LiveSession

    kept, dropped = [], 0
    for session in wl.session_list:
        state, n = _LiveSession(session), 0
        for step in session.steps:
            messages = state.request()
            if state.next_prompt_tokens(messages, counter, wl.chars_per_token) > wl.prefill_tokens:
                break
            state.history = messages[1 if session.system and not step.explicit else 0:] + [
                {"role": "assistant", "content": step.answer or ""}]
            state.step += 1
            n += 1
        steps = session.steps[:n]
        dropped += len(session.steps) - n
        if any(not s.primer for s in steps):
            if n < len(session.steps):
                steps = (*steps[:-1], dataclasses.replace(steps[-1], answer=None, chain=False))
            kept.append(dataclasses.replace(session, steps=tuple(steps)))
        else:
            dropped += n
    wl.session_list, wl.prompts, wl.n_prompts = kept, [s.first_turn for s in kept], len(kept)
    return dropped


def counter_for(setup: Setup) -> Any:
    """The setup's own tokenizer, at the commit and with the trust its command gives."""
    from rigtune.calibrate.tokens import TokenCounter

    return TokenCounter.for_model(setup.tokenizer, token=setup.env.get("HF_TOKEN"),
                                  trust_remote_code=setup.trust_remote_code, revision=setup.tokenizer_revision)


def _kind(wl: Workload) -> str:
    return "conversations" if wl.sessions else "prompts"


def warnings_for(setups: Sequence[Setup], runs: Sequence[Run]) -> List[str]:
    """What is known before anything starts: a context a job may not fit, setups of different models."""
    out: List[str] = []
    needs: Dict[str, int] = {}
    for r in runs:
        needs[r.job.name] = max(needs.get(r.job.name, 0), r.workloads[0].min_ctx)
    for s in setups:
        out += [f"{s.name}: {n}" for n in s.notes]
        out += [f"{s.name} has a context of {s.ctx:,} tokens and {job} may need {need:,}: its longest requests may be "
                "refused" for job, need in needs.items() if s.ctx is not None and s.ctx < need]
    models = list(dict.fromkeys(s.model for s in setups))
    if len(models) > 1:
        out.append(f"the setups serve different models ({', '.join(models)}): speed is compared, answers are not, "
                   f"and prompts too long for a job are cut by {setups[0].tokenizer}'s tokenizer for all of them")
    return out


# --------------------------------------------------------------------------- measuring


@dataclass
class Cell:
    """One setup on one job at one load: every repeat's level, or why there is none. `error` is for the screen;
    `reason` says the same without an engine's own words, which can repeat a prompt, and is what is saved."""

    setup: str
    job: str
    users: int
    runs: List[TrialMetrics] = field(default_factory=list)
    own: List[Dict[str, Optional[float]]] = field(default_factory=list)  # each repeat, read from its requests (_own)
    error: Optional[str] = None
    reason: Optional[str] = None

    def fail(self, error: str, reason: Optional[str] = None) -> None:
        if self.error is None:
            self.error, self.reason = error, reason or error

    def _value(self, metric: str, k: int) -> Optional[float]:
        m = self.runs[k]
        if k < len(self.own) and metric in self.own[k]:
            return self.own[k][metric]
        if metric == "request_latency_ms":
            return None  # the objective's own is an estimate from means
        return METRICS[metric].read(m)

    def values(self, metric: str) -> List[float]:
        """The metric of every repeat, or nothing where any repeat did not measure it."""
        got = [self._value(metric, k) for k in range(len(self.runs))]
        return [] if any(v is None for v in got) else got  # type: ignore[return-value]

    def read(self, metric: str) -> Optional[float]:
        got = self.values(metric)
        return statistics.median(got) if got else None

    def pressure(self, key: str) -> Optional[float]:
        """The highest over the repeats, or nothing where any repeat did not read it: it may have been that one's."""
        got = [m.cache_pressure.get(key) for m in self.runs]
        return None if not got or any(v is None for v in got) else max(got)  # type: ignore[type-var]

    @property
    def lost(self) -> Tuple[int, int]:
        """(requests that failed, requests sent), over the repeats."""
        return sum(m.failed for m in self.runs), sum(m.requests for m in self.runs)


class _Failure(RuntimeError):
    """A setup's failure: what the screen says, and `reason`, the same without the engine's own words."""

    def __init__(self, error: str, reason: str):
        super().__init__(error)
        self.reason = reason


def measure(setups: Sequence[Setup], runs: Sequence[Run], gpu_ids: Sequence[int], log_dir: Optional[Path] = None,
            say: Callable[[str], None] = lambda s: None, save: Callable[[List[Cell]], None] = lambda c: None,
            process: Optional[Callable[[Setup, int, Optional[Path]], Any]] = None,
            trial: Optional[Callable[..., TrialMetrics]] = None, counter: Any = None,
            answers: Optional["Answers"] = None) -> List[Cell]:
    """Launch each setup once and run every job on it, repeats interleaved so a drift over the hour falls on every job
    alike. A setup that does not start, or stops, fails its own cells and the next one is measured. `save` gets every
    cell so far after each setup, and when interrupted, so a lost run keeps what was measured."""
    from rigtune.calibrate.doctor import shared_floor
    from rigtune.calibrate.measure import run_trial

    process, trial = process or _process, trial or run_trial
    if not all(r.frozen for r in runs):
        for line in freeze(runs, counter if counter is not None else counter_for(setups[0])):
            say(line)
    repeats = len(runs[0].workloads)
    cells: List[Cell] = []
    for n, setup in enumerate(setups, 1):
        mine = [Cell(setup.name, r.job.name, r.users) for r in runs]
        cells += mine
        say(f"[{n}/{len(setups)}] starting {setup.name}")
        proc = None
        failure: Optional[Tuple[str, str]] = None
        try:
            shared_floor().wait(list(gpu_ids), time.sleep)  # the last engine's memory back first
            port = free_port()
            log = log_dir / f"{int(time.time())}_{re.sub(r'[^A-Za-z0-9._+-]+', '_', setup.name)}.log" if log_dir else None
            proc = process(setup, port, log)  # held before it starts: an interrupt while it does still stops it
            t0 = time.monotonic()
            try:
                proc.start()
            except OSError as exc:
                raise _Failure(*[f"{setup.args[0]} could not be started ({exc.strerror or type(exc).__name__})"] * 2)
            if not proc.wait_ready(timeout=STARTUP_TIMEOUT_S):
                raise _why("it did not start", proc, log)
            say(f"  ready in {time.monotonic() - t0:.0f} s")
            url = f"http://127.0.0.1:{port}"
            hooks = LlmtraceHooks(model_name=_served_name(url, setup), tokenizer_id=setup.tokenizer,
                                  gpu_ids=list(gpu_ids), metrics_path="/metrics" if setup.engine == "vllm" else None,
                                  trust_remote_code=setup.trust_remote_code)
            counts = counter if counter is not None else counter_for(setup)  # its answers' tokens
            for k in range(repeats):
                for cell, run in zip(mine, runs):
                    if cell.error is None:
                        _one(cell, run, k, url, hooks, proc, trial, lambda line: say(_scrub(line, setup)), counts)
                    if not proc.alive():
                        raise _why(f"the engine stopped during {cell.job} at {cell.users} users", proc, log)
            if answers is not None and any(c.error is None for c in mine):  # last: it changes nothing measured
                say("  checking its answers")
                answers.grade(setup, url, hooks.model_name, max(r.users for r in runs))
        except Exception as exc:
            logger.debug("setup %s: %s", setup.name, _scrub(traceback.format_exc(), setup))
            failure = (_scrub(str(exc) or type(exc).__name__, setup), getattr(exc, "reason", type(exc).__name__))
            say(f"  {setup.name}: {failure[0]}")
        except BaseException:  # Ctrl+C: what it had not finished is not a result
            failure = ("interrupted", "interrupted")
            raise
        finally:
            try:
                if proc is not None:
                    _stop(proc)
            finally:  # whatever happened to the engine, what was measured is kept
                for cell in mine:  # a cell short of its repeats is not a result, whatever it has
                    cell.error = _scrub(cell.error, setup) if cell.error else None
                    if failure and len(cell.runs) < repeats:
                        cell.fail(*failure)
                save(cells)
    return cells


def _stop(proc: Any) -> None:
    """Stop the engine, through an impatient second Ctrl+C too: half-stopped, it would keep the GPU."""
    interrupted: Optional[KeyboardInterrupt] = None
    for _ in range(5):
        try:
            proc.stop()
            break
        except KeyboardInterrupt as exc:
            interrupted = exc
    if interrupted is not None:
        raise interrupted


def _scrub(text: str, setup: Setup) -> str:
    """`text` without the command's secrets: an engine may print its arguments when it refuses them."""
    for secret in sorted(setup.hidden, key=len, reverse=True):
        text = text.replace(secret, HIDDEN)
    return text


def _process(setup: Setup, port: int, log: Optional[Path]) -> Process:
    return Process(launch_spec(setup, port), port, f"http://127.0.0.1:{port}/health", log_path=log)


def _served_name(url: str, setup: Setup) -> str:
    """The name requests give. A config file or a flag rigtune does not read may have set another than the command
    says, so the server is asked."""
    import httpx

    try:
        resp = httpx.get(url + "/v1/models", timeout=30.0)
        names = [m["id"] for m in resp.json()["data"]] if resp.status_code == 200 else []
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return setup.served
    if resp.status_code in (401, 403):
        raise _Failure(*["the server asks for an API key (from a config file or the environment); leave it out, only "
                         "rigtune talks to this server"] * 2)
    return setup.served if setup.served in names or not names else names[0]


def _why(what: str, proc: Any, log: Optional[Path]) -> _Failure:
    """Why an engine is not running: its own last error for the screen, and for the record only what kind it was."""
    from rigtune.calibrate.search import log_error, mentions_oom

    text, where = proc.tail_log(400), f" (log: {log})" if log else ""
    if mentions_oom(text):
        return _Failure(*[f"{what}: out of memory{where}"] * 2)
    code = proc.returncode()
    plain = "it was not ready in time" if code is None else f"exit code {code}"
    line = log_error(text)
    kind = re.search(r"\b(\w+(?:Error|Exception|Interrupt|Exit))\b", line or "")
    return _Failure(f"{what}: {line or plain}{where}", f"{what}: {kind.group(1) if kind else plain}{where}")


def _busiest(outcomes: Sequence[Any]) -> Optional[int]:
    """The most requests in flight at once, the failed ones too; None when none says when it was sent."""
    sent = [o for o in outcomes if o.skipped is None and o.started_s is not None]
    # At one instant, starts before ends: a request that took no measurable time was still one of them.
    edges = sorted([(o.started_s, 0, 1) for o in sent] + [(o.started_s + o.duration_s, 1, -1) for o in sent])
    now = most = 0
    for _, _, step in edges:
        now += step
        most = max(most, now)
    return most if sent else None


def _own(outcomes: Sequence[Any]) -> Dict[str, Optional[float]]:
    """What a job is judged by that the level's summary has otherwise: the median time of a whole answer, measured
    (its own is an estimate from means), and the p95 of the first token over every request sent, where one that failed
    never had a token (its own is over those that succeeded). Nothing without the requests themselves."""
    asked = [o for o in outcomes if o.skipped is None and not o.primer]
    if not asked:
        return {}
    took = [o.duration_s * 1000 for o in asked if o.ok]
    first = sorted(o.ttft_s * 1000 for o in asked if o.ok)
    at = int(round(0.95 * (len(asked) - 1)))
    return {"request_latency_ms": statistics.median(took) if took else None,
            "ttft_p95_ms": first[at] if at < len(first) else None}


def _one(cell: Cell, run: Run, k: int, url: str, hooks: LlmtraceHooks, proc: Any, trial: Callable[..., TrialMetrics],
         say: Callable[[str], None], counter: Any = None) -> None:
    """One repeat of one job at one load on the running engine."""
    wl, kept = run.workloads[k], []
    try:
        # A job's first run compiles the kernels its shapes need; the warm-up takes that, once. A copy each time:
        # what one setup's replay leaves on a workload is not the next one's.
        got = trial(url, hooks, dataclasses.replace(wl, prompts=list(wl.prompts), session_list=list(wl.session_list),
                                                    left_out=[]), pid=proc.pid, warmup=k == 0,
                    request_timeout=REQUEST_TIMEOUT_S, on_level=lambda c, outcomes: kept.extend(outcomes),
                    counter=counter, answers=True)
    except Exception as exc:
        cell.fail(f"{type(exc).__name__}: {exc}", type(exc).__name__)
        say(f"  {cell.job} at {cell.users} users: {cell.error}")
        return
    level = got.by_concurrency.get(str(run.users), got)
    cell.runs.append(level)
    cell.own.append(_own(kept))
    busiest = _busiest(kept)
    if not level.ok:
        summary = level.failure_summary()
        cell.fail(summary, summary.partition(": ")[0] + "".join(f": {_plain(e)}" for e in level.errors[:1]))
    elif busiest is not None and busiest < run.users:
        cell.fail(f"only {busiest} of {run.users} users were ever busy at once")
    say(f"  {cell.job} at {cell.users} users: {cell.error or f'{level.tok_s:,.0f} tok/s'}")


def _plain(error: str) -> str:
    """A request's error as it may be saved: its status or kind, without the server's words."""
    return error.partition(":")[0][:40]


# --------------------------------------------------------------------------- whether the answers hold


@dataclass
class Answers:
    """--check-answers: every setup answers the same labelled questions once, on its own warm engine, and one whose
    answers may have got worse than the reference's cannot win a job. The reference is the first setup of the file that
    answered, so a file starts with the setup its owner trusts. The rule is the one `compare --check-answers` uses
    (bench/answers.py): the lower end of the 95% interval of the difference must lie above minus `tolerance`."""

    grader: Any  # bench.answers.RowGrader
    tolerance: float = 0.03
    order: List[str] = field(default_factory=list)  # setups asked, in the file's order

    def grade(self, setup: Setup, url: str, served: Optional[str], users: int) -> None:
        from rigtune.accuracy_gate import grading_template_kwargs
        from rigtune.models import Config, ModelSpec

        self.order.append(setup.name)
        # A model that thinks is asked not to, or its answers run out of tokens; per setup, which may serve another.
        self.grader.extra_body, self.grader.graded_with = grading_template_kwargs(
            ModelSpec(hf_id=setup.tokenizer, trust_remote_code=setup.trust_remote_code))
        shape = Config(backend=setup.engine, quant="engine-default", ctx=0, batch=users)  # how many at a time
        self.grader.record(url, served, shape, key=setup.name)

    @property
    def reference(self) -> Optional[str]:
        return next((n for n in self.order if n in self.grader.grades), None)

    def score(self, name: str) -> Optional[Tuple[int, int]]:
        """(right, asked); a question with no answer is not right."""
        got = self.grader.grades.get(name)
        return None if got is None else (got.count("1"), len(got))

    def check(self, name: str) -> Tuple[Optional[bool], str]:
        """Whether a setup's answers hold against the reference's, and the finding in words. None: not known."""
        from rigtune.accuracy_gate import _counts
        from rigtune.calibrate.paired import certifies, score_bounds

        got, ref = self.grader.grades.get(name), self.reference
        if got is None:
            return None, "its answers could not be checked"
        if name == ref:
            return True, "the reference"
        lost, gained, n = _counts(self.grader.grades[ref], got)  # type: ignore[index]
        if n < len(got) / 2:
            return None, f"only {n} of {len(got)} questions were answered by both it and {ref}"
        points = (gained - lost) / n * 100
        low = score_bounds(lost, gained, n)[0] * 100
        said = f"{points:+.1f} points against {ref}, could be {low:+.1f}"
        holds = certifies(lost, gained, n, self.tolerance)
        if not holds and points > -100 * self.tolerance:  # not shown to be worse either
            said += "; more questions (--check-items) may settle it"
        return holds, said

    def barred(self) -> Dict[str, str]:
        """Setups that cannot win, with the reason."""
        out = {}
        for name in self.order:
            holds, said = self.check(name)
            if not holds:
                out[name] = f"answers: {said}"
        return out

    def record(self) -> Dict[str, Any]:
        return {"eval_set": self.grader.set_name, "sha256": self.grader.sha256, "items": len(self.grader.items),
                "tolerance_points": round(self.tolerance * 100, 3), "reference": self.reference,
                "setups": {n: {"right": s[0] if (s := self.score(n)) else None, "holds": self.check(n)[0],
                               "finding": self.check(n)[1], "outcomes": self.grader.grades.get(n)} for n in self.order}}


# --------------------------------------------------------------------------- the answer


@dataclass
class Verdict:
    job: str
    users: int
    metric: str
    best: Optional[str]  # None when no setup finished within the job's limits
    ties: List[str]
    why_not: Dict[str, str]  # setup -> that it failed, or the limit it missed


def _missed(cell: Cell, limits: Sequence[Limit]) -> Optional[str]:
    for lim in limits:
        v = cell.read(lim.metric)
        if v is None or (v > lim.bound if lim.op == "<=" else v < lim.bound):
            failed, sent = cell.lost
            none = f"unknown, {failed} of {sent} requests failed" if failed else "not measured"
            return f"{lim.metric} {none if v is None else f'{v:,.0f}'}, limit {lim.op}{lim.bound:g}"
    return None


def behind(c: Cell, top: Cell, metric: str) -> float:
    """How far `c` is behind `top`, as a share: 0.1 is 10% fewer tokens per second, or 10% less speed to a token."""
    a, b = c.read(metric), top.read(metric)
    if not a or not b:
        return 0.0 if a == b else 1.0
    return 1 - a / b if METRICS[metric].sense == "max" else 1 - b / a


def _tied(c: Cell, top: Cell, metric: str) -> bool:
    if behind(c, top, metric) <= TIE + 1e-9:  # 98 is within 2% of 100, whatever 1 - 98 / 100 says
        return True
    mine, best = c.values(metric), top.values(metric)
    return max(mine) >= min(best) if METRICS[metric].sense == "max" else min(mine) <= max(best)


def judge(cells: Sequence[Cell], jobs: Sequence[Job], barred: Optional[Dict[str, str]] = None) -> List[Verdict]:
    """The best setup for each job at each load: the best median of the job's metric among the setups that met its
    limits and are not `barred` (Answers.barred). A setup within 2% of it, or whose repeats reach into its range, is a tie: these runs do not separate them."""
    out = []
    for job in jobs:
        for users in job.users:
            why: Dict[str, str] = {}
            fit: List[Cell] = []
            for c in (c for c in cells if (c.job, c.users) == (job.name, users)):
                reason = f"failed: {c.error}" if c.error else _missed(c, job.limits) or (barred or {}).get(c.setup)
                if reason is None and c.read(job.goal) is None:
                    reason = f"{job.goal} was not measured"
                if reason:
                    why[c.setup] = reason
                else:
                    fit.append(c)
            top = (max if METRICS[job.goal].sense == "max" else min)(
                fit, key=lambda c: c.read(job.goal), default=None)  # type: ignore[arg-type, return-value]
            ties = [c.setup for c in fit if c is not top and _tied(c, top, job.goal)]
            out.append(Verdict(job.name, users, job.goal, top.setup if top else None, ties, why))
    return out


def one_for_all(cells: Sequence[Cell], verdicts: Sequence[Verdict]) -> Optional[Tuple[str, float, str]]:
    """(setup, how far behind at worst, where) of the single setup closest to the best everywhere; None when there is
    one job and load, or when every setup failed or missed a limit somewhere."""
    if len(verdicts) < 2 or any(v.best is None for v in verdicts):
        return None
    at = {(c.setup, c.job, c.users): c for c in cells}
    options = []
    for name in dict.fromkeys(c.setup for c in cells):
        if any(name in v.why_not for v in verdicts):
            continue
        share, where = max(((behind(at[name, v.job, v.users], at[v.best, v.job, v.users], v.metric),  # type: ignore[index]
                             f"{v.job} at {v.users} users") for v in verdicts), key=lambda x: x[0])
        options.append((name, share, where))
    return min(options, key=lambda o: o[1]) if options else None


def improve(base: Setup, run: Run, hw: Any, name: str, budget_s: Optional[float] = None,
            progress: Optional[Callable] = None, resolve: Optional[Callable] = None) -> Optional[Setup]:
    """rigtune's own version of a setup for one job: a calibration that starts from its command (`--seed`), on the
    job's prompts at its busiest load, for its goal and limits. None when the command itself came out best. Raises
    RecipeError for a command a calibration cannot start from: here it is read into rigtune's settings, unlike when it
    is measured as written."""
    from rigtune.backends import get_backend
    from rigtune.goals import limit_text
    from rigtune.goals import resolve as resolve_goal
    from rigtune.models import ModelSpec
    from rigtune.pipeline import SearchOptions, resolve_profile
    from rigtune.parallel import explicit_parallel_flags
    from rigtune.seed import parse_command

    command = shlex.join([*(["vllm"] if Path(base.args[0]).name == "vllm" else base.args[:1]), *base.args[1:]])
    try:
        seed = parse_command(command)
        if explicit_parallel_flags(seed.extra):
            why = ("--data-parallel-size changes the GPU layout" if "data_parallel_size" in seed.extra
                   else "an explicit parallel layout is measured as given")
            raise ValueError(why)
    except ValueError as exc:
        raise RecipeError(f"{base.name} cannot be improved: {exc}") from None
    wl = run.tune
    goal = resolve_goal(None, run.job.goal, [limit_text(x) for x in run.job.limits], ttft_ceiling=None,
                        ttft_percentile=95, tok_s_floor=None, tpot_ceiling=None, workload_ttft_ms=wl.ttft_ceiling_ms,
                        workload_tpot_ms=None)
    with _environment(base.env):
        profile = (resolve or resolve_profile)(
            ModelSpec(hf_id=seed.model, revision=seed.revision, trust_remote_code=base.trust_remote_code),
            goal.objective, force_backend=base.engine, workload=wl, constraints=goal.constraints, hw=hw,
            progress=progress, options=SearchOptions(seed=command, budget_s=budget_s,
                                                     ttft_percentile=goal.ttft_percentile))
        if any(r.stage == "seed" and r.config.key() == profile.config.key() for r in profile.calibration_table):
            return None
        spec = get_backend(profile.backend).launch_spec(
            profile.config, (profile.prepared_all or {}).get(profile.backend) or profile.prepared, 0)
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in {**base.env, **spec.env}.items())
    tuned = read_command(name, f"{env} {shlex.join(spec.args)}".strip())
    return dataclasses.replace(tuned, tokenizer=base.tokenizer, tokenizer_revision=base.tokenizer_revision,
                               hidden=tuple(dict.fromkeys([*tuned.hidden, *base.hidden])), notes=())


@contextlib.contextmanager
def _environment(env: Dict[str, str]):
    """The command's own variables (its GPUs, its Hub token) while rigtune launches engines in its place."""
    before = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def saturation(cells: Sequence[Cell], jobs: Sequence[Job]) -> List[str]:
    """For a job measured at several loads, where more users stopped adding throughput, per setup."""
    out = []
    for job in jobs:
        for name in dict.fromkeys(c.setup for c in cells):
            got = {c.users: c.read("tok_s") for c in cells if (c.setup, c.job) == (name, job.name) and not c.error}
            loads = [u for u in job.users if got.get(u)]
            for i, a in enumerate(loads[:-1]):
                later = max(loads[i + 1:], key=lambda u: got[u])  # type: ignore[arg-type, return-value]
                if got[later] <= got[a] * (1 + TIE):  # type: ignore[operator]
                    out.append(f"{job.name}: {name} gained nothing past {a} users ({got[a]:,.0f} tok/s, then at most "
                               f"{got[later]:,.0f}, at {later})")
                    break
    return out


def repeating(cells: Sequence[Cell]) -> List[str]:
    """Where most answers were loops. Every setup is sent the same prompts, so none of them looks odd beside the
    others, and the one that drafts from text it has seen looks far faster than it would on real answers."""
    out = []
    for (job, users) in dict.fromkeys((c.job, c.users) for c in cells):
        bad = [c.setup for c in cells if (c.job, c.users) == (job, users) and not c.error
               and any(m.answers is not None and m.answers.mostly_loops for m in c.runs)]
        if bad:
            out.append(f"{job} at {users} users: most answers of {', '.join(bad)} only repeat themselves, which makes "
                       "drafting from earlier text (n-gram, suffix) look faster than it is. Are these real prompts?")
    return out


def record(cells: Sequence[Cell], setups: Sequence[Setup], runs: Sequence[Run], repeats: int, hw: Any,
           answers: Optional[Answers] = None, improved: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The results file: every repeat's measurements, the commands without their secrets, and no prompt text."""
    from rigtune import __version__

    return {
        "schema": SCHEMA, "rigtune_version": __version__, "created_at": time.time(), "repeats": repeats,
        "gpus": [g.name for g in hw.gpus],
        "engines": {e: hw.backend_version(e) for e in dict.fromkeys(s.engine for s in setups)},
        "recipes": {s.name: {"command": s.shown, "model": s.model} for s in setups},
        "jobs": [{"job": r.job.name, "users": r.users, "goal": r.job.goal,
                  "limits": [f"{x.metric}{x.op}{x.bound:g}" for x in r.job.limits],
                  "workload": r.workloads[0].name, f"{_kind(r.workloads[0])}_per_run": r.workloads[0].n_prompts,
                  **({"left_out": r.workloads[0].left_out} if r.workloads[0].left_out else {})} for r in runs],
        "cells": [{"recipe": c.setup, "job": c.job, "users": c.users, "error": c.reason,
                   "from_requests": c.own, "runs": [_saved(m) for m in c.runs]} for c in cells],
        **({"answers": answers.record()} if answers is not None else {}),
        **({"improved": improved} if improved else {}),
    }


def _saved(m: TrialMetrics) -> Dict[str, Any]:
    return m.model_copy(update={"errors": [_plain(e) for e in m.errors]}).model_dump(mode="json")
