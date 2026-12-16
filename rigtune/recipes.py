"""`rigtune recipes run FILE MODEL`: your own setups measured on your own jobs, one engine launch per setup.

Someone who serves a model for several jobs (a bulk job, agents, coding) keeps a server command for each, and the
question is which command wins which job. Starting an engine is most of a measurement's cost (55-96% of a calibration,
benchmarks/sessions/2026-11/startup-breakdown), so the unit of work is a launch: each setup starts once and runs every
job at every load, and the answer is the table of setups against jobs.

A command is launched as written. `--seed` reads a command into rigtune's own settings, drops some flags and refuses
others; here nothing is read that changes the launch. Only where the server listens is rigtune's (host and port), the
keys a client would need are left out, and a Hub token moves to the environment. Every setup gets the same prompts at
the same load, and each run its own part of the file, so no run is served from a cache an earlier one filled.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import shlex
import statistics
import sys
import time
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
MIN_REQUESTS = 16
TIE = 0.02  # within this of the best is a tie, as calibration counts one
STARTUP_TIMEOUT_S = 1800.0  # a big model's first start, its weights already here
REQUEST_TIMEOUT_S = 900.0  # a job that overloads its cache waits; the same for every setup

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+-]{0,39}")
_JOB_KEYS = ("prompts", "users", "goal", "limits", "max_prompt_tokens", "session_turns")
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASS|CREDENTIAL", re.I)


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
    ctx: Optional[int] = None  # its context flag, for a warning before anything starts
    shown: str = ""
    notes: Tuple[str, ...] = ()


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


def _flag(tok: str) -> Optional[str]:
    """A token's flag name with dashes, whatever its spelling; None for a value."""
    return tok[2:].partition("=")[0].replace("_", "-") if tok.startswith("--") and len(tok) > 2 else None


def _split(tokens: List[str], where: str) -> Tuple[str, List[str], List[str], Optional[str]]:
    """(engine, the program, its flags, vLLM's positional model)."""
    program = Path(tokens[0]).name if tokens else ""
    if len(tokens) > 1 and program == "vllm" and tokens[1] == "serve":
        rest = tokens[2:]
        if rest and not rest[0].startswith("-"):
            return "vllm", tokens[:2], rest[1:], rest[0]
        return "vllm", tokens[:2], rest, None
    if len(tokens) > 1 and program == "sglang" and tokens[1] == "serve":
        return "sglang", tokens[:2], tokens[2:], None
    if len(tokens) > 2 and program.startswith("python") and tokens[1] == "-m":
        for module, engine in (("vllm.entrypoints.openai.api_server", "vllm"), ("sglang.launch_server", "sglang")):
            if tokens[2] == module:
                return engine, tokens[:3], tokens[3:], None
    raise RecipeError(f"{where} is not a vLLM or SGLang server command (expected `vllm serve {PLACEHOLDER} ...` or "
                      f"`python -m sglang.launch_server --model-path {PLACEHOLDER} ...`)")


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
    engine, head, rest, positional = _split(tokens, where)
    kept: List[str] = []
    notes: List[str] = []
    found: Dict[str, Optional[str]] = {}  # flag -> its value, None for a switch
    i = 0
    while i < len(rest):
        flag, end = _flag(rest[i]), i + 1
        if flag is None:  # a short flag, or one more value of the flag before it
            kept.append(rest[i])
            i = end
            continue
        value: Optional[str] = None
        if "=" in rest[i]:
            value = rest[i].partition("=")[2]
        elif end < len(rest) and not rest[end].startswith("--"):
            value, end = rest[end], end + 1
        here, i = rest[i:end], end
        if is_tls(flag):
            raise RecipeError(f"{where}: --{flag} makes the server answer in HTTPS, which changes nothing that is "
                              "measured; leave it out")
        if flag in ("host", "port"):
            continue
        # Both engines take any unambiguous start of a flag, so --api-k is a key too.
        secret = next((s for s in SECRET[engine] if s == flag or (len(flag) > 3 and s.startswith(flag))), None)
        if secret in ("api-key", "admin-api-key"):
            notes.append(f"--{secret} is left out: only rigtune talks to this server, on this machine")
            continue
        if secret in ("hf-token", "token"):
            if value:
                env.setdefault("HF_TOKEN", value)
            continue
        if secret is not None:
            raise RecipeError(f"{where}: --{secret} carries a secret, which rigtune does not put on a command line it "
                              "logs; leave it out")
        found[flag] = value
        kept += here
    used = positional or found.get("model-path") or found.get("model")
    if not used:
        raise RecipeError(f"{where} names no model (write {PLACEHOLDER} where it goes)")
    ctx = found.get("max-model-len") or found.get("context-length")
    args = [*head, *([positional] if positional else []), *kept]
    shown = " ".join([*(f"{k}={'***' if _SECRET_ENV.search(k) else shlex.quote(v)}" for k, v in env.items()),
                      *map(shlex.quote, args)])
    return Setup(name=name, engine=engine, args=tuple(args), model=used, served=found.get("served-model-name") or used,
                 tokenizer=found.get("tokenizer-path") or found.get("tokenizer") or used, env=env,
                 trust_remote_code="trust-remote-code" in found, shown=shown, notes=tuple(notes),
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
    return LaunchSpec(args=[*args, "--host", "127.0.0.1", "--port", str(port)], env=dict(setup.env))


# --------------------------------------------------------------------------- what each run sends


@dataclass
class Run:
    """One job at one load."""

    job: Job
    users: int
    workloads: List[Workload]  # one per repeat, each on prompts of its own


def plan_runs(jobs: Sequence[Job], repeats: int) -> List[Run]:
    """Every job at every load, with each repeat's part of its file. The parts never overlap, across jobs that share
    a file too: a prompt sent twice to one engine is served from its cache the second time. A file too small for that
    sends fewer requests a run, and one too small to reach its load at all is refused."""
    from rigtune.calibrate import datasets

    runs: List[Run] = []
    pools: Dict[Tuple[str, bool], List[Run]] = {}
    for job in jobs:
        for users in job.users:
            template = dataclasses.replace(get_workload("default"), concurrencies=(users,), requests_per_slot=0,
                                           n_prompts=max(MIN_REQUESTS, REQUESTS_PER_USER * users))
            try:
                wl = workload_from_file(job.prompts, template=template, turns_cap=job.session_turns,
                                        max_prompt_tokens=job.max_prompt_tokens)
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
        counts = [max(n, r.workloads[0].n_prompts) for n, r in zip(least, sharing)]
        while repeats * sum(counts) > have:  # whichever has the most above its least gives way
            j = max(range(len(counts)), key=lambda x: counts[x] - least[x])
            counts[j] -= 1
        offset = 0
        for run, n in zip(sharing, counts):
            first = run.workloads[0]
            run.workloads = [dataclasses.replace(first, n_prompts=n, prompts=[], session_list=[], token_counts=[],
                                                 fitted=False, sample_offset=offset + k * n) for k in range(repeats)]
            offset += repeats * n
    return runs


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
        out.append(f"the setups serve different models ({', '.join(models)}): speed is compared, answers are not")
    return out


# --------------------------------------------------------------------------- measuring


@dataclass
class Cell:
    """One setup on one job at one load: every repeat's level, or why there is none."""

    setup: str
    job: str
    users: int
    runs: List[TrialMetrics] = field(default_factory=list)
    error: Optional[str] = None

    def values(self, metric: str) -> List[float]:
        """The metric of every repeat, or nothing where any repeat did not measure it."""
        got = [METRICS[metric].read(m) for m in self.runs]
        return [] if any(v is None for v in got) else got  # type: ignore[return-value]

    def read(self, metric: str) -> Optional[float]:
        got = self.values(metric)
        return statistics.median(got) if got else None

    def pressure(self, key: str) -> Optional[float]:
        got = [m.cache_pressure[key] for m in self.runs if key in m.cache_pressure]
        return max(got) if got else None


def measure(setups: Sequence[Setup], runs: Sequence[Run], gpu_ids: Sequence[int], log_dir: Optional[Path] = None,
            say: Callable[[str], None] = lambda s: None, save: Callable[[List[Cell]], None] = lambda c: None,
            start: Optional[Callable[[Setup, int, Optional[Path]], Any]] = None,
            trial: Optional[Callable[..., TrialMetrics]] = None) -> List[Cell]:
    """Launch each setup once and run every job on it, repeats interleaved so a drift over the hour falls on every job
    alike. A setup that does not start, or stops, fails its own cells and the next one is measured. `save` gets every
    cell so far after each setup, so a lost run keeps what was measured."""
    from rigtune.calibrate.doctor import shared_floor
    from rigtune.calibrate.measure import run_trial

    start, trial = start or _start, trial or run_trial
    cells: List[Cell] = []
    for n, setup in enumerate(setups, 1):
        mine = [Cell(setup.name, r.job.name, r.users) for r in runs]
        cells += mine
        say(f"[{n}/{len(setups)}] starting {setup.name}")
        proc = None
        try:
            shared_floor().wait(list(gpu_ids), time.sleep)  # the last engine's memory back first
            port = free_port()
            log = log_dir / f"{int(time.time())}_{re.sub(r'[^A-Za-z0-9._+-]+', '_', setup.name)}.log" if log_dir else None
            proc = start(setup, port, log)
            t0 = time.monotonic()
            if not proc.wait_ready(timeout=STARTUP_TIMEOUT_S):
                raise RuntimeError("it did not start: " + _why(proc, log))
            say(f"  ready in {time.monotonic() - t0:.0f} s")
            hooks = LlmtraceHooks(model_name=setup.served, tokenizer_id=setup.tokenizer, gpu_ids=list(gpu_ids),
                                  metrics_path="/metrics" if setup.engine == "vllm" else None,
                                  trust_remote_code=setup.trust_remote_code)
            for k in range(len(runs[0].workloads)):
                for cell, run in zip(mine, runs):
                    if cell.error is None:
                        _one(cell, run, k, f"http://127.0.0.1:{port}", hooks, proc, trial, say)
                    if not proc.alive():
                        raise RuntimeError(f"the engine stopped during {cell.job} at {cell.users} users: "
                                           + _why(proc, log))
        except Exception as exc:
            logger.debug("setup %s", setup.name, exc_info=True)
            why = str(exc) or type(exc).__name__
            for cell in mine:  # a cell short of its repeats is not a result, whatever it has
                if cell.error is None and len(cell.runs) < len(runs[0].workloads):
                    cell.error = why
            say(f"  {setup.name}: {why}")
        finally:
            if proc is not None:
                proc.stop()
            save(cells)
    return cells


def _start(setup: Setup, port: int, log: Optional[Path]) -> Process:
    try:
        return Process(launch_spec(setup, port), port, f"http://127.0.0.1:{port}/health", log_path=log).start()
    except OSError as exc:
        raise RuntimeError(f"{setup.args[0]} could not be started ({exc.strerror or exc})") from None


def _why(proc: Any, log: Optional[Path]) -> str:
    from rigtune.calibrate.search import log_error, mentions_oom

    text = proc.tail_log(400)
    if mentions_oom(text):
        reason = "out of memory"
    else:
        code = proc.returncode()
        reason = log_error(text) or ("it was not ready in time" if code is None else f"exit code {code}")
    return reason + (f" (log: {log})" if log else "")


def _one(cell: Cell, run: Run, k: int, url: str, hooks: LlmtraceHooks, proc: Any, trial: Callable[..., TrialMetrics],
         say: Callable[[str], None]) -> None:
    """One repeat of one job at one load on the running engine."""
    try:
        # A job's first run compiles the kernels its shapes need; the warm-up takes that, once.
        got = trial(url, hooks, dataclasses.replace(run.workloads[k]), pid=proc.pid, warmup=k == 0,
                    request_timeout=REQUEST_TIMEOUT_S)
    except Exception as exc:
        cell.error = f"{type(exc).__name__}: {exc}"
        say(f"  {cell.job} at {cell.users} users: {cell.error}")
        return
    level = got.by_concurrency.get(str(run.users), got)
    cell.runs.append(level)
    if not level.ok:
        cell.error = level.failure_summary()
    say(f"  {cell.job} at {cell.users} users: {cell.error or f'{level.tok_s:,.0f} tok/s'}")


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
            return f"{lim.metric} {'not measured' if v is None else f'{v:,.0f}'}, limit {lim.op}{lim.bound:g}"
    return None


def behind(c: Cell, top: Cell, metric: str) -> float:
    """How far `c` is behind `top`, as a share: 0.1 is 10% fewer tokens per second, or 10% less speed to a token."""
    a, b = c.read(metric), top.read(metric)
    if not a or not b:
        return 0.0 if a == b else 1.0
    return 1 - a / b if METRICS[metric].sense == "max" else 1 - b / a


def _tied(c: Cell, top: Cell, metric: str) -> bool:
    if behind(c, top, metric) <= TIE:
        return True
    mine, best = c.values(metric), top.values(metric)
    return max(mine) >= min(best) if METRICS[metric].sense == "max" else min(mine) <= max(best)


def judge(cells: Sequence[Cell], jobs: Sequence[Job]) -> List[Verdict]:
    """The best setup for each job at each load: the best median of the job's metric among the setups that met its
    limits. A setup within 2% of it, or whose repeats reach into its range, is a tie: these runs do not separate them."""
    out = []
    for job in jobs:
        for users in job.users:
            why: Dict[str, str] = {}
            fit: List[Cell] = []
            for c in (c for c in cells if (c.job, c.users) == (job.name, users)):
                reason = f"failed: {c.error}" if c.error else _missed(c, job.limits)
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


def saturation(cells: Sequence[Cell], jobs: Sequence[Job]) -> List[str]:
    """For a job measured at several loads, where more users stopped adding throughput, per setup."""
    out = []
    for job in jobs:
        for name in dict.fromkeys(c.setup for c in cells):
            got = {c.users: c.read("tok_s") for c in cells if (c.setup, c.job) == (name, job.name) and not c.error}
            loads = [u for u in job.users if got.get(u)]
            for a, b in zip(loads, loads[1:]):
                if got[b] <= got[a] * (1 + TIE):  # type: ignore[operator]
                    out.append(f"{job.name}: {name} stopped gaining past {a} users ({got[a]:,.0f} tok/s, then "
                               f"{got[b]:,.0f} at {b})")
                    break
    return out


def record(cells: Sequence[Cell], setups: Sequence[Setup], runs: Sequence[Run], repeats: int, hw: Any) -> Dict[str, Any]:
    """The results file: every repeat's measurements, the commands without their secrets, and no prompt text."""
    from rigtune import __version__

    return {
        "schema": SCHEMA, "rigtune_version": __version__, "created_at": time.time(), "repeats": repeats,
        "gpus": [g.name for g in hw.gpus],
        "engines": {e: hw.backend_version(e) for e in dict.fromkeys(s.engine for s in setups)},
        "recipes": {s.name: {"command": s.shown, "model": s.model} for s in setups},
        "jobs": [{"job": r.job.name, "users": r.users, "goal": r.job.goal,
                  "limits": [f"{x.metric}{x.op}{x.bound:g}" for x in r.job.limits],
                  "workload": r.workloads[0].name, "requests_per_run": r.workloads[0].n_prompts,
                  **({"left_out": r.workloads[0].left_out} if r.workloads[0].left_out else {})} for r in runs],
        "cells": [{"recipe": c.setup, "job": c.job, "users": c.users, "error": c.error,
                   "runs": [m.model_dump(mode="json") for m in c.runs]} for c in cells],
    }
