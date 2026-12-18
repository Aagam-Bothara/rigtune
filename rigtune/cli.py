"""rigtune CLI: serve | probe | plan | recalibrate | profiles | bench"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from rigtune import __version__
from rigtune.models import OBJECTIVES, Config, GiB, ModelSpec, Profile, TrialResult

app = typer.Typer(help="rigtune: an autotuner for LLM serving. It measures serving settings on your GPU and your "
                       "traffic, then serves the fastest behind one OpenAI-compatible API. Put it in front of the "
                       "command you already run: `rigtune [options] vllm serve MODEL [flags]` measures that command "
                       "and changes to it, and serves the fastest (the options are `rigtune serve`'s).",
                  no_args_is_help=True, add_completion=False)
console = Console()
err = Console(stderr=True)
if sys.platform == "win32":
    # Legacy Windows consoles are cp1252: print what they cannot encode (α, →) as '?' rather than crash.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(message)s", datefmt="[%X]",
                        handlers=[RichHandler(console=err, show_path=False, rich_tracebacks=verbose)])
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _objective(value: Optional[str]) -> Optional[str]:
    if value is not None and value not in OBJECTIVES:
        raise typer.BadParameter(f"objective must be one of {', '.join(OBJECTIVES)}")
    return value


def _fmt(x: Optional[float], nd: int = 1, suffix: str = "") -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}{suffix}"


def _trial_table(results: List[TrialResult], winner: Optional[str] = None) -> Table:
    t = Table(title="Calibration", show_lines=False)
    for col in ("stage", "config", "tok/s", "TTFT ms", "TPOT ms", "peak MB", "W", "MHz", "J/tok", "status"):
        t.add_column(col, justify="right" if col not in ("stage", "config", "status") else "left",
                     overflow="fold", min_width=(40 if col == "config" else None))
    for r in results:
        m = r.metrics
        status = "ok" if r.ok else (r.error or "failed").splitlines()[0][:40]
        key = _trial_key(r)
        style = "bold green" if winner and key == winner else None
        t.add_row(r.stage, key, _fmt(m.tok_s), _fmt(m.ttft_ms, 0), _fmt(m.tpot_ms, 1), _fmt(m.peak_mem_mb, 0),
                  _fmt(m.power_w, 0), _fmt(m.sm_clock_mhz, 0), _fmt(m.joules_per_token, 3), status, style=style)
    return t


def _trial_key(r: TrialResult) -> str:
    if r.disagg is not None:
        return r.disagg.key()
    return f"{r.config.key()} x{r.replicas}" if r.replicas > 1 else r.config.key()


def _print_field(label: str, value: str) -> None:
    """A labelled value that may quote the user's command (a config key, launch arguments): text, never markup."""
    from rich.text import Text

    console.print(Text.assemble((label, "bold"), ":" + " " * max(1, 9 - len(label)) + value))


def _print_profile(p: Profile) -> None:
    console.print(f"[bold]objective[/]: {p.objective}   [bold]workload[/]: {p.workload}")
    if p.calibration_constraints.get("goal"):  # a custom goal: what it optimised, within which limits
        console.print(f"[bold]goal[/]:      {p.calibration_constraints['goal']}")
    found = p.hardware.backends.get(p.backend)
    libs = ", ".join(f"{k} {v}" for k, v in sorted(found.libs.items())) if found is not None else ""
    console.print(f"[bold]backend[/]: {p.backend} {p.backend_version or ''}" + (f"  [dim]({libs})[/]" if libs else ""))
    _print_field("config", p.config.key())
    if p.disagg is not None:
        def _on(gpus: List[int]) -> str:
            return f"GPU {gpus[0]}" if len(gpus) == 1 else f"GPUs {', '.join(map(str, gpus))}"

        console.print(f"[bold]phases[/]:  disaggregated over {p.disagg.connector}; "
                      f"prefill {_on(p.disagg.prefill_pool)}: {p.disagg.prefill.key()}")
        console.print(f"          decode {_on(p.disagg.decode_pool)}: {p.disagg.decode.key()}")
    if p.replicas > 1:
        each = "one per GPU" if p.config.tp <= 1 else f"each a tensor-parallel engine on {p.config.tp} GPUs"
        console.print(f"[bold]layout[/]:  {p.replicas} replicas, {each}, behind a load balancer")
    elif p.config.tp > 1:
        from rigtune.parallel import attention_groups, attention_label

        if attention_groups(p.config) > 1:
            console.print(f"[bold]layout[/]:  {attention_label(p.config)} ({p.config.tp} GPUs total)")
        else:
            split = f", DCP {p.config.dcp}" if p.config.dcp > 1 else ""
            console.print(f"[bold]layout[/]:  tensor parallel across {p.config.tp} GPUs{split}")
    if p.options:
        console.print(f"[bold]options[/]: {', '.join(f'{k}={v}' for k, v in sorted(p.options.items()))}")
    _print_field("launch", " ".join(p.launch_args))
    from rigtune import moe_tables

    env = dict(p.launch_env)
    shown = moe_tables.shown_env(p.config.kernels)  # without it the launch line runs vLLM's default MoE kernels
    if shown is not None:
        env[shown[0]] = shown[1]
    if env:
        _print_field("env", " ".join(f"{k}={v}" for k, v in env.items()))
    if shown is not None:
        console.print(f"note: {moe_tables.shown_note(p.config.kernels)}", style="yellow", markup=False)
    from rigtune.explain import explain as explain_lines
    from rigtune.memory import mla_size_note

    if p.prepared and (note := mla_size_note(p.prepared, p.config)):
        console.print(f"note: {note}", style="yellow", markup=False)
    told = explain_lines(p)  # a seeded profile: what became of the command, said once, after the other notes
    for n in p.notes:  # notes quote commands and engine output: printed as text, never read as markup
        if not (told and n.startswith(("seed", "the seed ", "rule "))):
            console.print(f"note: {n}", style="dim", markup=False)
    _print_explanation(told)


def _print_explanation(lines: List[str]) -> None:
    if lines:
        console.print("[bold]your command[/]:")
    for line in lines:
        console.print(f"  {line}", markup=False, highlight=False, soft_wrap=True)


def _winner_key(p: Profile) -> str:
    if p.disagg is not None:
        return p.disagg.key()
    return f"{p.config.key()} x{p.replicas}" if p.replicas > 1 else p.config.key()


def _progress_line(stage: str, cfg, res, objective: Optional[str] = None, cons=None) -> str:
    """One calibration trial as the progress log shows it: while it runs, then its result. With an objective,
    the result is the level the objective scores it at, not its fastest level, which may break the limits:
    on an L4 a trial printed as 695 tok/s counted at 219, because 32 users broke the p95 ceiling."""
    if res is None:
        return f"[cyan]{stage:>7}[/] {cfg.key()} ..."
    if not res.ok:
        return f"[red]{stage:>7}[/] {cfg.key()}  FAILED: {(res.error or '').splitlines()[0][:80]}"
    m, verdict = res.metrics, ""
    if objective is not None:
        from rigtune.calibrate.objectives import rank

        ranked = rank([res], objective, cons)
        if ranked:
            m = ranked[0].metrics
            verdict = "" if ranked[0].feasible else "  [yellow]breaks the limits at every level[/]"
    p95 = f" (p95 {_fmt(m.ttft_p95_ms, 0)})" if m.ttft_p95_ms is not None else ""
    energy = f"  {_fmt(m.joules_per_token, 3)} J/tok" if m.joules_per_token else ""
    return (f"[green]{stage:>7}[/] {cfg.key()}  {m.tok_s:.1f} tok/s at {m.concurrency} users  "
            f"TTFT {_fmt(m.ttft_ms, 0)} ms{p95}{energy}{verdict}")


def _progress(stage: str, cfg, res) -> None:
    err.print(_progress_line(stage, cfg, res))


def _progress_for(objective: str, cons):
    """A progress printer that reports each trial at the level the objective scores it."""
    return lambda stage, cfg, res: err.print(_progress_line(stage, cfg, res, objective, cons))


def _calibrating(view, fn, *args, **kwargs):
    """Run a calibration, and turn an eval-set problem found during it (an item too long for every feasible
    context, which needs the plan to see) into a one-line error instead of a traceback under the live view."""
    from rigtune.evalset import EvalSetError
    from rigtune.pipeline import FastVerificationFailed, OptionRefused, ParallelTrialFailed

    try:
        return fn(*args, **kwargs)
    except (FastVerificationFailed, ParallelTrialFailed):
        view.stop()
        raise
    except EvalSetError as exc:
        view.stop()
        err.print(f"[red]--eval-set: {exc}[/]")
        raise typer.Exit(2)
    except OptionRefused as exc:  # found once the hardware is probed, before anything is downloaded or measured
        view.stop()
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2)


def _search_view(objective: str, cons):
    """The search drawn as it runs. On a terminal it is a picture; piped, it is the same per-trial lines as
    before, so logs that scripts grep are unchanged."""
    from rigtune.searchview import SearchView

    return SearchView(err, objective=objective, constraints=cons, fallback=_progress_for(objective, cons))


def _seed_trusts_remote_code(seed: Optional[str]) -> bool:
    """Whether a `--seed` command passes --trust-remote-code itself, in any spelling the seed parser keeps (a
    seed that does not parse says no; the seed parser reports why when it is used)."""
    if not seed or seed == "recipe":
        return False
    from rigtune.models import is_trust_remote_code_flag
    from rigtune.seed import parse_command

    try:
        parsed = parse_command(seed)
    except ValueError:
        return False
    return any(is_trust_remote_code_flag(k) and v is not False and v is not None for k, v in parsed.extra.items())


def _portable_profile(path: Path, model: str, check: bool = True, own_trusting: bool = False) -> Profile:
    """`serve --profile`: the profile at `path`, checked against this machine (cache.portable_problems) unless
    `check` is off (the caller checks the layout it will serve instead). `own_trusting`: the file is in this
    machine's cache and --trust-remote-code was given, so a profile that runs the repository's code may serve."""
    try:
        profile = Profile.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(f"{path} is not a rigtune profile: {exc}", param_hint="--profile") from None
    if profile.model_id.lower() != model.lower():
        raise typer.BadParameter(f"{path} is a profile of {profile.model_id}, not {model}", param_hint="--profile")
    if check:
        _check_portable(profile, own_trusting)
    return profile


def _check_portable(profile: Profile, own_trusting: bool = False) -> None:
    """`serve --profile`: refuse, saying why, a profile this machine cannot serve (cache.portable_problems)."""
    from rigtune import cache as profile_cache
    from rigtune.hardware import probe

    refuse, warn = profile_cache.portable_problems(profile, probe(), own_trusting=own_trusting)
    for w in warn:
        err.print(f"[yellow]--profile: {w}[/]")
    if refuse:
        for r in refuse:
            err.print(f"[red]--profile: not served here: {r}[/]")
        raise typer.Exit(2)


def _profiles_named(which: str) -> List[tuple]:
    """(path, profile) of every calibrated profile in the cache whose model id holds `which`. One `rigtune pull` saved
    is somebody else's set-up with two measurements behind it: it is used only where its file is given."""
    from rigtune import cache as profile_cache

    matches = [(path, pr) for path, pr in profile_cache.list_profiles() if which.lower() in pr.model_id.lower()]
    calibrated = [(path, pr) for path, pr in matches if profile_cache.pulled_from(pr) is None]
    if matches and not calibrated:
        path, pr = matches[0]
        err.print(f"the only cached profile matching {which} was not calibrated here: {profile_cache.pulled_from(pr)}. "
                  f"To use it all the same, give its file: {path}", style="red", markup=False, soft_wrap=True)
        raise typer.Exit(2)
    if not calibrated:
        err.print(f"no cached profile matching {which}", style="red", markup=False)
        raise typer.Exit(2)
    return calibrated


def _find_profile(which: str) -> Profile:
    """A path to a profile JSON, or part of a calibrated cached profile's model id."""
    path = Path(which)
    if path.is_file():
        return Profile.model_validate_json(path.read_text(encoding="utf-8"))
    return _profiles_named(which)[0][1]


def _print_tradeoffs(profile: Profile, objective: str, cons) -> None:
    """After a calibration: what the goal's limits cost, from its own recorded trials (rigtune/tradeoff.py). It
    only reads what was measured, so a failure here is said and never loses the calibration before it is saved."""
    from rigtune.tradeoff import to_lines, tradeoffs as trade_offs

    if not profile.calibration_table:
        return
    gate = [n for n in profile.notes if n.startswith("accuracy gate: refusing")]
    try:
        t = trade_offs(profile.calibration_table, objective, cons, accuracy=gate, winner=_winner_key(profile))
        lines = to_lines(t)
    except Exception as exc:  # the table is a reading; the profile is what matters
        err.print(f"[yellow]trade-off table not shown: {exc}[/]", highlight=False)
        return
    console.print("\n".join(lines), markup=False, highlight=False, soft_wrap=True)


def _trace(which: str) -> None:
    """Redraw a finished search: a path to a profile JSON, or part of a cached profile's model id."""
    from rigtune.searchview import SearchView

    p = _find_profile(which)
    if not p.calibration_table:
        err.print("[yellow]that profile has no calibration table: it was served without a search[/]")
        raise typer.Exit(2)
    from rigtune.goals import recorded_constraints

    cons = recorded_constraints(p.calibration_constraints) if p.calibration_constraints.get("goal") else None
    view = SearchView.from_trials(p.calibration_table, console, winner=_winner_key(p), objective=p.objective,
                                  constraints=cons, notes=p.notes)
    console.print(view.render())


def _overload(wl, overload: Optional[float]):
    """The workload with --overload on it, from which planning, the trials and the profile's name all read it."""
    from dataclasses import replace

    return replace(wl, overload=overload) if overload and overload > 1 else wl


def _workload(name: str, file: Optional[Path] = None, sessions: bool = False, session_pool: Optional[int] = None,
              session_turns: Optional[int] = None, history: Optional[str] = None,
              session_system: Optional[Path] = None, max_prompt_tokens: Optional[int] = None):
    from rigtune.calibrate.workload import WORKLOAD_NAMES, get_workload, workload_from_file

    if name not in WORKLOAD_NAMES:
        raise typer.BadParameter(f"workload must be one of {', '.join(WORKLOAD_NAMES)}")
    options = {"--sessions": sessions or None, "--session-pool": session_pool, "--session-turns": session_turns,
               "--history": history, "--session-system": session_system, "--max-prompt-tokens": max_prompt_tokens}
    if file is None:
        given = [k for k, v in options.items() if v is not None]
        if given:
            raise typer.BadParameter(f"{', '.join(given)} need a --workload-file", param_hint=given[0])
        return get_workload(name)
    try:
        system = session_system.read_text(encoding="utf-8-sig") if session_system is not None else None
        return workload_from_file(file, template=get_workload(name), session_pool=session_pool,
                                  turns_cap=session_turns, history=history, session_system=system, sessions=sessions,
                                  max_prompt_tokens=max_prompt_tokens)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--workload-file")


def _constraints(ttft_ceiling: Optional[float], tok_s_floor: Optional[float], workload=None,
                 tpot_ceiling: Optional[float] = None, ttft_percentile: int = 95,
                 arrival_rate: Optional[float] = None, strict: bool = False):
    from rigtune.calibrate.objectives import Constraints

    ceiling = ttft_ceiling if ttft_ceiling is not None else (workload.ttft_ceiling_ms if workload else 500.0)
    tpot = tpot_ceiling if tpot_ceiling is not None else (workload.tpot_ceiling_ms if workload else None)
    return Constraints(ttft_ceiling_ms=ceiling, tok_s_floor_abs=tok_s_floor, tpot_ceiling_ms=tpot,
                       ttft_percentile=ttft_percentile, arrival_rate=arrival_rate, strict=strict)


def _goal(objective: Optional[str], optimise: Optional[str], limits: Optional[List[str]],
          ttft_ceiling: Optional[float], ttft_percentile: int, tok_s_floor: Optional[float],
          tpot_ceiling: Optional[float], wl, arrival_rate: Optional[float], strict: bool,
          eval_set: Optional[str] = None, max_accuracy_loss: float = 3.0, gpu_hourly_usd: Optional[float] = None,
          kwh_usd: Optional[float] = None):
    """(objective, constraints, TTFT percentile and accuracy-loss tolerance for the search options): a preset named
    by --objective (balanced when none is), or a goal stated with --optimise and --limit, which is a preset when one
    says the same thing (rigtune/goals.py). Refused before anything is probed; a stated goal is said once before
    calibration."""
    if optimise is None and not limits and gpu_hourly_usd is None and kwh_usd is None:
        return (objective or "balanced", _constraints(ttft_ceiling, tok_s_floor, wl, tpot_ceiling, ttft_percentile,
                                                      arrival_rate, strict=strict), ttft_percentile,
                max_accuracy_loss)
    from rigtune.goals import GoalError, resolve

    try:
        r = resolve(objective, optimise, limits or [], ttft_ceiling=ttft_ceiling, ttft_percentile=ttft_percentile,
                    tok_s_floor=tok_s_floor, tpot_ceiling=tpot_ceiling, workload_ttft_ms=wl.ttft_ceiling_ms,
                    workload_tpot_ms=wl.tpot_ceiling_ms, arrival_rate=arrival_rate, strict=strict,
                    eval_set=eval_set, max_accuracy_loss=max_accuracy_loss, gpu_hourly_usd=gpu_hourly_usd,
                    kwh_usd=kwh_usd)
    except GoalError as exc:
        raise typer.BadParameter(str(exc), param_hint="--optimise/--limit") from None
    err.print(r.line, style="dim", markup=False, highlight=False)
    return r.objective, r.constraints, r.ttft_percentile, r.max_accuracy_loss


def _power_mode(value: str) -> str:
    from rigtune.power import MODES

    if value not in MODES:
        raise typer.BadParameter(f"power must be one of {', '.join(MODES)}")
    return value


def _traffic_mix(text: Optional[str]) -> Optional[Dict[int, float]]:
    """--traffic-mix parsed (objectives.parse_traffic_mix), or None without one."""
    if text is None:
        return None
    from rigtune.calibrate.objectives import parse_traffic_mix

    try:
        return parse_traffic_mix(text)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--traffic-mix") from None


def _for_traffic_mix(profile: Profile, mix: Dict[int, float]) -> Profile:
    """The profile with its served layout re-picked for --traffic-mix among those it measured
    (layout.repick_for_mix), its launch arguments rebuilt as calibration records them; a usage error, with the
    reason, for any mix layout.choose_for_mix refuses."""
    from rigtune.backends import get_backend
    from rigtune.layout import repick_for_mix
    from rigtune.pairing import redact_paths

    def launch_args(cfg: Config) -> List[str]:
        prepared = profile.prepared
        if prepared is None:  # serve stops on such a profile just after, saying so
            return list(profile.launch_args)
        be = get_backend(profile.backend, report_reuse=bool(profile.workload_spec.get("sessions"))
                         or profile.options.get("reuse") == "on")
        return [redact_paths(arg, prepared.spec_paths) for arg in be.launch_spec(cfg, prepared, 0).args]

    try:
        out = repick_for_mix(profile, mix, launch_args)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--traffic-mix") from None
    for note in out.notes[len(profile.notes):]:
        err.print(note, style="dim", markup=False)
    return out


def _prepare_replay(profile: Profile, hw=None) -> None:
    from rigtune.layout import apply_replay_fraction
    from rigtune.serve.supervisor import check_text_only_profile

    try:
        check_text_only_profile(profile)
        apply_replay_fraction(profile, hw)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


def _power_controller(profile: Profile):
    """A controller for serving/comparing a profile that carries a power setting, else None."""
    if profile.config.power_limit_w is None and profile.config.sm_clock_mhz is None:
        return None
    from rigtune.power import controller_for

    if profile.disagg is not None:  # disaggregated: the decode GPU is the one that is capped
        return controller_for(profile.disagg.decode_gpu)
    return controller_for(profile.hardware.gpu.index if profile.hardware.gpu else 0)


WORKLOAD_OPT = typer.Option("default", "--workload", "-w", help="Workload preset; see `rigtune workloads`")
WORKLOAD_FILE_OPT = typer.Option(
    None, "--workload-file",
    help="Calibrate on your own prompts: a JSONL file with one prompt per line, as a string, {\"prompt\": ...} or "
         "{\"messages\": [...]}. --workload then sets only the concurrency levels and latency ceilings.")
SESSIONS_OPT = typer.Option(
    False, "--sessions",
    help="Replay every line of --workload-file as a session, turn by turn, even without a \"session\" key (a file "
         "whose lines have one is a session file anyway). Without it, multi-turn {\"messages\": [...]} lines are "
         "flattened into one prompt each, as before.")
SESSION_POOL_OPT = typer.Option(
    None, "--session-pool", min=1,
    help="Session files: sessions live at once per level (default: one per concurrency slot). A session's next turn "
         "waits behind the others, so its reuse distance is this many minus one; a larger pool tests whether its "
         "cached history survives. A level then draws on at least twice this many sessions.")
SESSION_TURNS_OPT = typer.Option(None, "--session-turns", min=1,
                                 help="Session files: turns replayed per session (default 8)")
HISTORY_OPT = typer.Option(
    None, "--history",
    help="Session files: what a later turn carries as the earlier answers: generated (the model's own, default) or "
         "recorded (the file's, the same for every configuration)")
MAX_PROMPT_OPT = typer.Option(None, "--max-prompt-tokens", min=64,
                              help="With --workload-file: size the job for prompts up to this many tokens (default: the "
                                   "file's longest, at most 32768). Longer prompts are cut, and sessions stop there")
OVERLOAD_OPT = typer.Option(None, "--overload", min=1.0,
                            help="vLLM, SGLang: also try setups whose KV cache holds only 1/N of what rigtune otherwise "
                                 "plans for (2 = half), and record how full it got. For jobs that may queue")
SESSION_SYSTEM_OPT = typer.Option(None, "--session-system",
                                  help="Session files: a text file whose contents are every session's system prompt, "
                                       "in place of the file's own")
POWER_OPT = typer.Option(
    "off", "--power", callback=_power_mode,
    help="Energy tuning: off | cap (power limit) | clock (locked SM clock) | both. Needs root; machine-wide; "
         "restored on exit and by `rigtune power reset`.",
)


def _phases(value: str) -> str:
    from rigtune.disagg import PHASES

    if value not in PHASES:
        raise typer.BadParameter(f"phases must be one of {', '.join(PHASES)}")
    return value


TPOT_OPT = typer.Option(None, "--tpot-ceiling", help="Per-token decode latency ceiling in ms (default: the workload's)")
PHASES_OPT = typer.Option(
    "unified", "--phases", callback=_phases,
    help="unified (default): one engine, prefill and decode knobs tuned separately. disaggregated: prefill and "
         "decode on separate GPUs joined by KV transfer (vLLM, two GPUs, a KV connector). auto: measure both, "
         "keep the better.",
)
KV_OPT = typer.Option("nixl", "--kv-connector", help="KV-cache transfer connector for --phases disaggregated/auto")


def _on_off(value: str) -> str:
    if value not in ("on", "off"):
        raise typer.BadParameter("expected on or off")
    return value


def _on_off_all(value: str) -> str:
    if value not in ("on", "off", "all"):
        raise typer.BadParameter("expected on, off or all")
    return value


def _layout(value: str) -> str:
    from rigtune.layout import LAYOUTS

    if value not in LAYOUTS:
        raise typer.BadParameter(f"layout must be one of {', '.join(LAYOUTS)}")
    return value


def _quant_list(value: str) -> str:
    from rigtune.gguf import GGUF_QUANTS

    known = {"auto", "bf16", "fp16", "fp8", "awq", "gptq", "w8a8", *GGUF_QUANTS}
    if value != "auto":
        bad = [q for q in value.split(",") if q.strip() not in known]
        if bad:
            raise typer.BadParameter(f"unknown precision {', '.join(bad)}; known: auto, {', '.join(sorted(known))}")
    return value


def _duration(value: Optional[str]) -> Optional[float]:
    """Seconds from '90s', '10m', '1h' or a plain number of seconds."""
    if value is None:
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", str(value))
    if not m or float(m.group(1)) <= 0:
        raise typer.BadParameter("expected a duration such as 90s, 10m or 1h")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


def _rate(value: Optional[str]) -> Optional[float]:
    """Requests per second from '0.5', '0.5/s', '12/min' or '720/h'."""
    if value is None:
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?|\.\d+)\s*(?:/\s*(s|sec|min|m|h|hr|hour))?\s*", str(value))
    if not m or float(m.group(1)) <= 0:
        raise typer.BadParameter("expected requests per second such as 0.5, or a rate such as 12/min or 720/h")
    per = {None: 1, "s": 1, "sec": 1, "min": 60, "m": 60, "h": 3600, "hr": 3600, "hour": 3600}[m.group(2)]
    return float(m.group(1)) / per


def _check_rate(objective: str, rate: Optional[float]) -> None:
    if rate is not None and objective != "efficiency":
        raise typer.BadParameter(f"--arrival-rate scores energy per request, so it applies to --objective efficiency "
                                 f"only, not {objective}", param_hint="--arrival-rate")


def _percentile(value: int) -> int:
    if value not in (50, 95):
        raise typer.BadParameter("expected 95 (the default) or 50 (the median)")
    return value


def _routing(value: str) -> str:
    from rigtune.serve.affinity import ROUTINGS

    v = value.strip().lower()
    if v not in ROUTINGS:
        raise typer.BadParameter(f"{value!r} is not one of {', '.join(ROUTINGS)}")
    return v


def _kv_tier(value: str) -> str:
    if value not in ("off", "auto"):
        raise typer.BadParameter("expected off or auto")
    return value


def _check_kv_tier(kv_tier: str, wl) -> None:
    """--kv-tier auto sizes a tier from the working set session replay measures: it needs a session file."""
    if kv_tier != "off" and not wl.sessions:
        raise typer.BadParameter("needs a session file (--workload-file with sessions): a tier is sized from "
                                 "the working set session replay measures", param_hint="--kv-tier")


def _in_flight(value: Optional[str]) -> Optional[str]:
    """--max-in-flight: a positive whole number, or `measured`."""
    if value is None or value == "measured":
        return value
    try:
        if int(value) >= 1:
            return value
    except ValueError:
        pass
    raise typer.BadParameter(f"{value!r} is neither a positive whole number nor 'measured'")


def _check_min_requests(min_requests: Optional[int], wl) -> None:
    """--min-requests on a session file, or more than its prompts can give fresh, fails now, not after the download."""
    from rigtune.calibrate.workload import with_minimum_requests

    try:
        with_minimum_requests(wl, min_requests)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--min-requests") from None


def _seed(command: Optional[str]) -> Optional[str]:
    """--seed read now, so a command rigtune cannot launch fails before any download, with the reason."""
    if not command:
        return None
    from rigtune.seed import RECIPE, parse_command

    if command == RECIPE:  # resolved once the model, its engines and the GPU are known (pipeline.seed_for)
        return command
    try:
        parse_command(command)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--seed") from None
    return command


def _check_text_only(backend, layout="single", phases="unified", seed=None, skip=False):
    """Refuse incompatible combinations before downloading weights or changing a user command."""
    if backend not in (None, "vllm") or layout != "single" or phases != "unified":
        raise typer.BadParameter("requires single-GPU vLLM with unified phases", param_hint="--text-only")
    if skip:
        raise typer.BadParameter("requires calibration. Leave out --as-is or --skip-calibration",
                                 param_hint="--text-only")
    if seed == "recipe":
        raise typer.BadParameter("shipped recipes omit --language-model-only. Pass an explicit --seed command",
                                 param_hint="--text-only --seed recipe")
    if seed:
        from rigtune.seed import parse_command

        try:
            command = parse_command(seed)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--seed") from None
        if (command.engine != "vllm" or command.fixed_args is not None
                or command.fields.get("tp", 1) != 1 or not command.fields.get("text_only")):
            raise typer.BadParameter("use a single-GPU vLLM seed that already says --language-model-only",
                                     param_hint="--text-only")


def _plan_cli(*args, text_only=False, **kwargs):
    from rigtune.pipeline import OptionRefused, prepare_and_plan

    if text_only:
        kwargs["text_only"] = True
    try:
        return prepare_and_plan(*args, **kwargs)
    except OptionRefused as exc:
        raise typer.BadParameter(str(exc)) from None


def _opts(quant: str, kv_quant: str, speculative: str, prefix_cache: str, combine: str = "on",
          budget: Optional[float] = None, ttft_percentile: int = 95, confirm: str = "on", all_levels: bool = False,
          explore: str = "off", quality_probe: str = "off", eval_set: Optional[str] = None,
          max_accuracy_loss: float = 3.0, eval_items: int = 300, report_reuse: bool = False,
          kv_tier: str = "off", seed: Optional[str] = None,
          arrival_rate: Optional[float] = None, rate_check: str = "on",
          confirm_rounds: int = 1, min_requests: Optional[int] = None, eval_attempts: int = 3,
          drafts: str = "table", draft: Optional[str] = None, hub: str = "on",
          kernel: Optional[str] = None, keep: Optional[str] = None, fast: bool = False,
          text_only: bool = False, tune_kernels: Optional[int] = None):
    from rigtune.pipeline import SearchOptions

    if tune_kernels is not None and kernel != "auto":
        raise typer.BadParameter("tunes a table only for the MoE fallback --kernel auto finds; pass --kernel auto",
                                 param_hint="--tune-kernels")

    if eval_set:
        from rigtune.evalset import EvalSetError, load_eval_set

        try:  # read and check every item now, not after the weights have downloaded
            load_eval_set(eval_set, eval_items)
        except EvalSetError as exc:
            raise typer.BadParameter(str(exc), param_hint="--eval-set") from None
    return SearchOptions(
        quants=None if quant == "auto" else [q.strip() for q in quant.split(",") if q.strip()],
        kv_quant=kv_quant == "on", speculative=speculative != "off", speculative_all=speculative == "all",
        prefix_cache=prefix_cache == "on", combine=combine == "on", budget_s=budget, ttft_percentile=ttft_percentile, confirm=confirm == "on",
        all_levels=all_levels, explore=explore == "on", quality_probe=quality_probe == "on",
        eval_set=eval_set, max_accuracy_loss=max_accuracy_loss, eval_items=eval_items, report_reuse=report_reuse,
        kv_tier=kv_tier, seed=_seed(seed),
        arrival_rate=arrival_rate, rate_check=rate_check == "on",
        confirm_rounds=confirm_rounds, min_requests=min_requests, eval_attempts=eval_attempts,
        drafts=drafts, draft=draft, hub=hub, kernel=kernel, keep=_keep(keep, seed), fast=fast, text_only=text_only,
        tune_kernels=tune_kernels,
    )


def _keep(value: Optional[str], seed: Optional[str]) -> tuple:
    """--keep read into the settings the pick keeps from the seed, in KEEPS' order; refused without a seed."""
    from rigtune.pipeline import KEEPS

    if not value or value == "none":
        return ()
    asked = {v.strip() for v in value.split(",") if v.strip()}
    unknown = sorted(asked - set(KEEPS))
    if unknown:
        raise typer.BadParameter(f"{', '.join(unknown)}: expected a list of {', '.join(KEEPS)}, or none",
                                 param_hint="--keep")
    if not seed:
        raise typer.BadParameter("keeps a seed's settings: give the command with --seed", param_hint="--keep")
    return tuple(k for k in KEEPS if k in asked)


def _drafts(value: str) -> str:
    if value not in ("table", "verified"):
        raise typer.BadParameter("expected table or verified")
    return value


DRAFTS_OPT = typer.Option("table", "--drafts", callback=_drafts,
                          help="table: existing proposals; verified: check files and pin second models.")
DRAFT_OPT = typer.Option(None, "--draft", help="Extra draft repository or directory; enables verified checking.")
HUB_OPT = typer.Option("on", "--hub", callback=_on_off,
                       help="off: pair evidence from local files/cache only (also HF_HUB_OFFLINE=1).")
TRUST_REMOTE_CODE_OPT = typer.Option(
    False, "--trust-remote-code",
    help="Allow the named Hugging Face repository's own tokenizer or model code (passes --trust-remote-code to "
         "vLLM/SGLang and AutoTokenizer; also taken from a --seed command that passes it). Profiles calibrated "
         "with it are cached apart, reused only with it, and never served from --profile or a bundle.")


def _kernel(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    low = value.strip().lower()
    if low == "off":
        return None
    if low == "auto":
        return "auto"
    from rigtune.kernels import canonical

    try:
        return canonical(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--kernel") from None


KERNEL_OPT = typer.Option(
    None, "--kernel", callback=_kernel,
    help="Try engine kernel/compiler settings on each tuned engine's leader: 'auto' (probe-verified CUDA-graph, "
         "attention, and compile candidates) or a specific setting like cgmax=64 or attn=TRITON_ATTN. Kept only "
         "if it measurably wins.")


TUNE_KERNELS_OPT = typer.Option(
    None, "--tune-kernels", min=1, max=10,
    help="With --kernel auto: when vLLM falls back to its default fused-MoE kernel config, spend up to this many "
         "minutes (1-10, inside --budget) tuning a table for the exact MoE shape on this card, then measure it as one "
         "more candidate beside vLLM's default and any sibling card's shipped table. Kept only if it measurably "
         "wins; tuned tables are cached and reused on later calibrations.")


KV_TIER_OPT = typer.Option(
    "off", "--kv-tier", callback=_kv_tier,
    help="Session files: auto tries a host-RAM KV-cache tier (vLLM's offloading connector, SGLang's "
         "hierarchical cache), and a disk tier under rigtune's cache dir when host RAM cannot hold the "
         "working set, only when the leader's working set outgrows the GPU pool. With --layout replicas or "
         "auto: one trial with a host-RAM tier on each replica, where RAM holds every live conversation. "
         "Exercised by tests only; "
         "has not run on hardware. off (default): no tier is ever tried.")
SEED_OPT = typer.Option(
    None, "--seed",
    help="The command you would run yourself, or 'recipe' for the model's published recipe where rigtune ships "
         "one, e.g. \"vllm serve MODEL "
         "--max-model-len 32768 --speculative-config '{...}'\". It is measured first, so the pick is never "
         "measured below it, and the later stages improve from it. Settings it does not keep are noted. Has not run "
         "on hardware.")
KEEP_OPT = typer.Option(
    None, "--keep",
    help="With --seed: what of the command every trial keeps, a list of precision (its weight precision), kv (its "
         "KV-cache type) and context (at least its context length), or none (the default). The prefix form "
         "(`rigtune vllm serve ...`) keeps all three unless --quant, --kv-quant, --eval-set, --workload or "
         "--workload-file says otherwise.")
REPORT_REUSE_OPT = typer.Option(
    False, "--report-reuse",
    help="Launch the engines with their per-request cached-token reports for a flat file or a preset too (a session "
         "file always has them), so each level records how much of its prompts the prefix cache served. The profile "
         "is cached under its own name.")
QUANT_OPT = typer.Option("auto", "--quant", callback=_quant_list,
                         help="Weight precisions calibration may choose. auto: everything supported except the "
                              "Hub's pre-quantized checkpoints, 4-bit AWQ/GPTQ and 8-bit W8A8, which can cost quality "
                              "(auto,awq,gptq,w8a8 adds them; with --eval-set, auto includes them and the accuracy "
                              "gate decides). Or a list such as bf16, bf16,fp8 or gptq (also fp16, "
                              "Q4_K_M, Q5_K_M, Q6_K, Q8_0).")
KVQ_OPT = typer.Option("on", "--kv-quant", callback=_on_off,
                       help="Try quantized KV caches (fp8 on vLLM and SGLang, q8_0 and q4_0 on llama.cpp)")
SPEC_OPT = typer.Option("on", "--speculative", callback=_on_off_all,
                        help="Try speculative decoding (n-gram prompt lookup, a small draft model, suffix decoding). "
                             "all: also SGLang's n-gram, EAGLE3 and draft model, vLLM's EAGLE3 head, and the "
                             "checkpoint's own MTP head (on vLLM for any family vLLM has a draft for, on SGLang for "
                             "Qwen3.5), choosing engines after speculation (opt-in)")
PREFIX_OPT = typer.Option("on", "--prefix-cache", callback=_on_off,
                          help="Keep prefix caching on and tune it for workloads whose prompts share a prefix")
QUALITY_OPT = typer.Option("off", "--quality-probe", callback=_on_off,
                           help="Measure how far each weight precision's answers drift from the most faithful "
                                "precision that runs, on your own calibration prompts, and record it in the "
                                "profile. It refuses nothing: the comparison saturates (identical weights "
                                "differ from themselves on ~10% of answer openings, cheaper ones on 83-100%). "
                                "Costs two short generation passes per precision.")


def _max_loss(value: float) -> float:
    if not 0 < value < 100:
        raise typer.BadParameter("expected a loss in accuracy points, above 0 and below 100 (3 = three points)")
    return value


EVAL_SET_OPT = typer.Option(None, "--eval-set",
                            help="Gate weight precisions on labelled accuracy: gsm8k (bundled, 1319 problems) or a "
                                 "JSONL file of {prompt or messages, answer, grader} items. Each precision answers "
                                 "them during calibration, and one below the most precise format that runs is "
                                 "served only if its loss is certified to be under --max-accuracy-loss. With "
                                 "--quant auto it also tries the AWQ, GPTQ and W8A8 checkpoints auto otherwise "
                                 "leaves out.")
MAX_LOSS_OPT = typer.Option(3.0, "--max-accuracy-loss", callback=_max_loss,
                            help="With --eval-set: the largest accuracy loss, in points, a cheaper precision may "
                                 "carry. It is admitted only when the lower end of the 95% interval for its "
                                 "difference from the reference is above minus this.")
EVAL_ITEMS_OPT = typer.Option(300, "--eval-items", min=0,
                              help="With --eval-set: grade the first N items (0 = all). 300 items certify at best "
                                   "about 1.3 points, when no answer changes.")
EVAL_ATTEMPTS_OPT = typer.Option(3, "--eval-attempts", min=0,
                                 help="With --eval-set: configurations the final check may grade, faster ones first, "
                                      "before falling back to one already certified (each costs a trial and a "
                                      "grading pass)")
LAYOUT_OPT = typer.Option("single", "--layout", callback=_layout,
                          help="Multi-GPU layout: single (default), replicas (one engine per GPU behind a load "
                               "balancer), tp (tensor parallel), auto (measure both, and on 4+ GPUs replicas of "
                               "tensor-parallel engines, keep the best)")
COMBINE_OPT = typer.Option("on", "--combine", callback=_on_off,
                           help="After tuning one setting at a time, measure the leader with each adopted "
                                "change undone, then combinations of the settings that came close on their "
                                "own (up to 8 extra trials in all)")
CONFIRM_OPT = typer.Option("on", "--confirm", callback=_on_off,
                           help="Re-measure the best three configurations at the end and choose on those "
                                "runs (on|off)")
CONFIRM_ROUNDS_OPT = typer.Option(1, "--confirm-rounds", min=1,
                                  help="Fresh runs of each configuration --confirm re-measures; each is judged on "
                                       "its median run (one engine on one GPU only)")
MIN_REQUESTS_OPT = typer.Option(None, "--min-requests", min=1,
                                help="Send at least this many requests at every measured concurrency (flat "
                                     "workloads; 72 is the fewest that bound a p95 at 95% confidence)")
STRICT_OPT = typer.Option(False, "--strict-constraints",
                          help="Fail the calibration when no measured configuration meets the TTFT/TPOT ceilings "
                               "and throughput floor, instead of serving the least-violating one")
EXPLORE_OPT = typer.Option("off", "--explore", callback=_on_off,
                           help="After the other stages, spend about 30% more trials on random configurations of "
                                "the leading engine and precision, for settings that only pay together (on|off; off "
                                "by default: on an RTX 4090 it did not close the gap to random search)")
ALL_LEVELS_OPT = typer.Option(False, "--all-levels",
                              help="Measure every concurrency level of every trial instead of stopping at the busiest "
                                   "level that meets the objective; slower, for checking that shortcut")
TEXT_ONLY_OPT = typer.Option(
    False, "--text-only",
    help="Use only the language model of a multimodal model on single-GPU vLLM. For a seed, include "
         "--language-model-only in its command. Images, video and audio are rejected. "
         "Compare keeps stock rows and adds a text-only vLLM control.")
FAST_OPT = typer.Option(False, "--fast", help="Try the experimental single-GPU search with fresh confirmation. "
                                             "Uses its own cached picks and respects --budget.")
BUDGET_OPT = typer.Option(None, "--budget", callback=_duration,
                          help="Stop calibrating after about this long (90s, 10m, 1h). Stages run in a fixed order "
                               "(precision, memory, batch, then variations and combinations); later trials are "
                               "skipped, the best so far wins, and the profile lists what was skipped.")
TRAFFIC_MIX_OPT = typer.Option(
    None, "--traffic-mix",
    help="LEVEL=WEIGHT,...: how much of the time traffic runs at each level of users (e.g. 8=0.7,64=0.3). Serves "
         "the layout a --layout calibration measured that does best over it (its share of each level's best, "
         "weighted, among those within the goal's limits at every level of it) instead of the busiest level's "
         "winner; measures nothing")
EXPLAIN_MIX_OPT = typer.Option(
    None, "--traffic-mix",
    help="LEVEL=WEIGHT,...: also show how each measured layout scores over this mix, and which `rigtune serve "
         "--traffic-mix` would serve")
RATE_OPT = typer.Option(None, "--arrival-rate", callback=_rate,
                        help="efficiency: the requests per second the server will see (0.5, 12/min, 720/h). Scores "
                             "each configuration by joules per request at that rate, the card's idle draw between "
                             "requests and its wind-down after them included, instead of joules per token at full "
                             "load. Not yet run on hardware.")
RATE_CHECK_OPT = typer.Option("on", "--rate-check", callback=_on_off,
                              help="With --arrival-rate: launch the pick once more and send it up to 24 requests at "
                                   "Poisson arrival times at that rate (at most 5 minutes), and record the measured "
                                   "J/request beside the predicted one (on|off)")
OBJECTIVE_HELP = ("A preset goal: balanced (default; most tok/s within the TTFT ceiling), throughput (the prefix "
                  "form's default: `rigtune vllm serve ...`), latency or efficiency. Leave it out with --optimise")
OPTIMISE_OPT = typer.Option(
    None, "--optimise", "--optimize",
    help="State the goal instead of naming a preset: the one metric to optimise (tok_s, req_s, ttft_p95_ms, "
         "ttft_p50_ms, tpot_ms, request_latency_ms, joules_per_token, cost_per_mtok), within every --limit. A goal a preset expresses is that "
         "preset, with its cached profile; the workload's TPOT ceiling still applies")
GPU_PRICE_OPT = typer.Option(None, "--gpu-hourly-usd",
                             help="What one GPU costs per hour, in US dollars: prices cost_per_mtok (dollars per "
                                  "million output tokens) for --optimise or --limit, a trial on several GPUs paying "
                                  "for each; with serve --spillover-endpoint, also the hybrid report's local cost")
ENERGY_PRICE_OPT = typer.Option(None, "--kwh-usd",
                                help="With --gpu-hourly-usd: electricity per kWh, so cost_per_mtok counts the "
                                     "power measured too (needs NVML power readings)")
LIMIT_OPT = typer.Option(
    None, "--limit",
    help="A limit on the goal, quoted: \"ttft_p95_ms<=800\", \"tok_s>=200\", \"tok_s>=50%best\", \"power_w<=250\", "
         "\"mem_mb<=20GiB\" (<= or >=; units ms, s, W, MiB, GiB). Repeatable; added to --objective's own goal when "
         "given with it")
TTFT_OPT = typer.Option(None, "--ttft-ceiling", help="balanced: TTFT ceiling in ms (default: the workload's)")
TTFT_PCT_OPT = typer.Option(95, "--ttft-percentile", callback=_percentile,
                            help="balanced: which time to first token the ceiling applies to: 95 (default; at "
                                 "most 1 request in 20 may be slower) or 50 (the median)")


# --------------------------------------------------------------------------- commands


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging")) -> None:
    _setup_logging(verbose)


@app.command()
def version() -> None:
    """Print the rigtune version."""
    console.print(__version__)


@app.command()
def workloads() -> None:
    """List workload presets."""
    from rigtune.calibrate.workload import workload_table

    t = Table(title="Workload presets (latency ceilings in ms)")
    for col in ("name", "prefill", "shared", "decode", "concurrency", "TTFT", "TPOT"):
        t.add_column(col, justify="right" if col != "name" else "left")
    for w in workload_table():
        t.add_row(str(w["name"]), str(w["prefill_tokens"]), str(w.get("shared_prefix_tokens") or "-"),
                  str(w["decode_tokens"]),
                  "/".join(str(c) for c in w["concurrencies"]), f"{w['ttft_ceiling_ms']:.0f}",
                  f"{w['tpot_ceiling_ms']:.0f}" if w.get("tpot_ceiling_ms") else "-")
    console.print(t)


@app.command()
def selfcheck(
    users: str = typer.Option("1,32,64,128", "--users", help="Comma-separated numbers of users to check"),
    ttft_ms: float = typer.Option(20.0, "--ttft-ms", help="The fake engine's time to first token"),
    itl_ms: float = typer.Option(10.0, "--itl-ms", help="Its time between tokens; 0 sends as fast as it can"),
    tokens: int = typer.Option(128, "--tokens", help="Tokens in each answer"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """Check that the load generator measures a fake engine of known speed faithfully at each number of users.
    Exits 1 when a level misses a threshold."""
    from rigtune import selfcheck as sc
    from rigtune.hardware import probe_cpu

    try:
        levels = [int(u) for u in users.split(",") if u.strip()]
    except ValueError:
        raise typer.BadParameter(f"--users takes comma-separated numbers, not {users!r}")
    reports = sc.run(levels, ttft_ms=ttft_ms, itl_ms=itl_ms, tokens=tokens)
    cpu = probe_cpu().model_name
    if as_json:
        console.print_json(json.dumps({"cpu": cpu, "ttft_ms": ttft_ms, "itl_ms": itl_ms, "tokens": tokens,
                                       "levels": [r.to_dict() for r in reports]}))
    else:
        t = Table(title=f"Client self-check on {cpu} (engine: {ttft_ms:g} ms to first token, {itl_ms:g} ms a token, "
                        f"{tokens} tokens)")
        for col in ("users", "TTFT p50 ms", "TTFT p95 ms", "engine p95 ms", "p95 error ms", "tok/s ratio",
                    "loop lag p99 ms", "result"):
            t.add_column(col, justify="right" if col != "result" else "left")
        for r in reports:
            t.add_row(str(r.users), _fmt(r.client_ttft_p50_ms), _fmt(r.client_ttft_p95_ms),
                      _fmt(r.engine_ttft_p95_ms), f"{r.ttft_error_p95_ms:.1f} (< {r.ttft_allowance_ms:.1f})",
                      f"{r.throughput_ratio:.3f}", _fmt(r.loop_lag_p99_ms),
                      "ok" if r.passed else "; ".join(r.problems()))
        console.print(t)
        if itl_ms == 0:
            for r in reports:
                console.print(f"client ceiling at {r.users} users: {r.client_tok_s:.0f} tokens/s")
        missed = [r for r in reports if not r.passed]
        if missed:
            console.print(f"[yellow]{len(missed)} of {len(reports)} levels missed a threshold.[/] At "
                          f"{missed[-1].users} users, try: {sc.suggestion(missed[-1].users)}.")
    if any(not r.passed for r in reports):
        raise typer.Exit(1)


@app.command()
def conformance(
    engine: str = typer.Argument(..., help="vllm or sglang"),
    model: str = typer.Option("Qwen/Qwen2.5-0.5B-Instruct", "--model", help="The small model most checks launch"),
    hybrid_model: Optional[str] = typer.Option(None, "--hybrid-model", help="A hybrid-attention model with its own MTP "
                                               "head, e.g. Qwen/Qwen3.5-9B: adds C10 and MTP to C06"),
    multimodal_model: Optional[str] = typer.Option(None, "--multimodal-model", help="A multimodal checkpoint for "
                                                   "vLLM's text-only launch (C08)"),
    out: Path = typer.Option(Path("conformance"), "--out", help="Where the record and the engine logs go"),
    only: Optional[str] = typer.Option(None, "--only", help="Comma-separated check ids to run, e.g. C01,C04"),
    startup_timeout: float = typer.Option(900.0, "--startup-timeout", help="Seconds each launch may take to start"),
    drafts: str = DRAFTS_OPT,
    draft: Optional[str] = DRAFT_OPT,
    hub: str = HUB_OPT,
) -> None:
    """Check on this machine's GPU that an installed engine release does what rigtune plans for, and write the record
    that adds it to the checked releases. Exits 0 when the release is certified."""
    from rigtune import conformance as cf
    from rigtune.backends import registry
    from rigtune.hardware import probe as _probe

    if engine not in ("vllm", "sglang"):
        err.print(f"[red]conformance checks vllm or sglang, not {engine!r}[/]")
        raise typer.Exit(2)
    hw = _probe()
    if hw.gpu is None or hw.gpu.vendor != "nvidia":
        err.print("[red]rigtune conformance needs an NVIDIA GPU: every check but the probe launches the engine[/]")
        raise typer.Exit(2)
    found = hw.backends.get(engine)
    if found is None or not found.available:
        err.print(f"[red]{engine} is not available here: {found.reason if found else 'not found'}[/]")
        raise typer.Exit(2)
    roles = {"small": model, "hybrid": hybrid_model, "multimodal": multimodal_model}
    backend = registry()[engine]
    run = cf.Conformance(engine, backend, hw, _conformance_models(backend, hw, roles), out,
                         drafts=drafts, draft=draft, hub=hub,
                         startup_timeout=startup_timeout, reporting=registry(report_reuse=True)[engine],
                         only=[c.strip() for c in only.split(",") if c.strip()] if only else None)

    def progress(r) -> None:
        colour = {"pass": "green", "fail": "red", "skip": "yellow"}[r.status]
        console.print(f"[{colour}]{r.status:4}[/] {r.id} {r.name}" + (f": {r.detail}" if r.detail else ""),
                      highlight=False)

    results = run.run(progress=progress)
    facts = backend.facts()
    version = (facts.version if facts is not None and facts.version else None) or hw.backend_version(engine) or "unknown"
    rec = cf.record(engine, version, hw, results, facts, {k: v for k, v in roles.items() if v})
    path = cf.write(out, rec)
    verdict = "certified" if rec["certified"] else "not certified (C01 to C05 must pass and C07 must not fail)"
    console.print(f"{engine} {version} on {rec['card']}: {verdict}. Record: {path}")
    raise typer.Exit(0 if rec["certified"] else 1)


def _conformance_models(backend, hw, roles: dict) -> dict:
    """PreparedModel per role ("small", "hybrid", "multimodal") for the models given."""
    return {role: backend.prepare(ModelSpec(hf_id=hf_id), hw) for role, hf_id in roles.items() if hf_id}


@app.command()
def probe(
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output"),
    engines: bool = typer.Option(False, "--engines", help="Also ask vLLM and SGLang, in their own Python, what they "
                                 "offer (once per install; kept under rigtune's home)"),
    reprobe: bool = typer.Option(False, "--reprobe", help="With --engines: ask again instead of reading what was kept"),
) -> None:
    """Print the HardwareDescriptor."""
    from rigtune.hardware import hardware_hash, probe as _probe
    from rigtune.selector import explain

    hw = _probe()
    facts = _engine_facts(reprobe) if engines or reprobe else {}
    if as_json:
        data = hw.model_dump(mode="json")
        data["hardware_hash"] = hardware_hash(hw)
        if engines or reprobe:
            data["engine_facts"] = {name: f.model_dump(mode="json") if f else None for name, f in facts.items()}
            data["feature_checks"] = {name: {check: {"probe": _plain(p), "source": _plain(s)}
                                             for check, (p, s) in report.items()}
                                      for name, report in _feature_reports().items()}
            data["startup_diagnostics"] = {name: diag.to_portable_dict()
                                           for name, diag in _startup_diagnostics(facts).items()}
        console.print_json(json.dumps(data))
        return
    console.print(f"[bold]hardware hash[/]: {hardware_hash(hw)}   [dim]{hw.os}, python {hw.python}[/]")
    if hw.gpus:
        for g in hw.gpus:
            console.print(f"[bold]GPU {g.index}[/]: {g.name} (cc {g.cc[0]}.{g.cc[1]}) "
                          f"{g.vram_free_bytes / GiB:.1f}/{g.vram_total_bytes / GiB:.1f} GiB free"
                          + (" (unified memory: the system's, shared with the CPU)" if g.unified_memory else "")
                          + f", driver {g.driver_version or '?'}, CUDA {g.cuda_version or '?'}")
    else:
        console.print("[bold]GPU[/]: none")
    c = hw.cpu
    console.print(f"[bold]CPU[/]: {c.model_name} ({c.physical_cores}c/{c.logical_cores}t, {c.arch}) "
                  f"AVX2={'y' if c.avx2 else 'n'} AVX512={'y' if c.avx512 else 'n'}  "
                  f"RAM {c.ram_free_bytes / GiB:.1f}/{c.ram_total_bytes / GiB:.1f} GiB free")
    console.print("[bold]backends[/]:")
    for line in explain(hw):
        console.print(f"  {line}")
    _print_checked_engines(hw)
    if engines or reprobe:
        _print_engine_facts(facts)
        _print_feature_reports(_feature_reports())
        _print_startup_diagnostics(_startup_diagnostics(facts))


def _engine_facts(refresh: bool) -> dict:
    """vLLM's and SGLang's answers to the engine probe (rigtune.backends.facts), None for one not found or with
    probing off."""
    from rigtune.backends import registry

    reg = registry()
    return {name: reg[name].facts(refresh=refresh) for name in ("vllm", "sglang")}


def _feature_reports() -> dict:
    """Each engine's feature checks, answered by the probe and by the source (backends' feature_report)."""
    import rigtune.backends.sglang as sg
    import rigtune.backends.vllm as vl

    return {"vllm": vl.feature_report(), "sglang": sg.feature_report()}


def _startup_diagnostics(facts: dict) -> dict:
    """Passive cache-root and weight-loader diagnostics for each probed engine (Part J0)."""
    from rigtune.backends.startup_diag import probe_engine_startup

    return {name: probe_engine_startup(name, facts=facts.get(name)) for name in ("vllm", "sglang")}


def _print_startup_diagnostics(diags: dict) -> None:
    t = Table(title="Startup cache and weight-loader diagnostics (passive)", title_justify="left")
    for col in ("engine", "loaders", "load-format choices", "uncaptured cache roots"):
        t.add_column(col)
    for name, d in diags.items():
        ld = ", ".join(
            f"{k}={v.status}" + (f"({v.version})" if v.version else "")
            for k, v in d.loaders.loaders.items()
        )
        choices = ", ".join(d.loaders.load_format_choices) if d.loaders.load_format_choices else "unknown"
        uncap = ", ".join(d.caches.uncaptured_external_roots) or "none"
        t.add_row(name, ld, choices, uncap)
    console.print(t)


def _plain(value):
    return sorted(value) if isinstance(value, (set, frozenset)) else value


def _print_feature_reports(reports: dict) -> None:
    t = Table(title="Feature checks: the probe's answer, the source's, and which one rigtune uses",
              title_justify="left")
    for col in ("engine", "check", "probe", "source", "used"):
        t.add_column(col)
    for name, report in reports.items():
        for check, (probed, source) in report.items():
            used = "source (no probe answer)" if probed is None else (
                "probe" if _plain(probed) == _plain(source) else "probe; [yellow]the source disagrees[/]")
            t.add_row(name, check, "-" if probed is None else str(_plain(probed)), str(_plain(source)), used)
    console.print(t)


def _print_engine_facts(facts: dict) -> None:
    t = Table(title="What each engine says it offers (asked in its own Python)", title_justify="left")
    for col in ("engine", "version", "flags", "architectures", "speculative methods", "asked", "not answered"):
        t.add_column(col)
    for name, f in facts.items():
        if f is None:
            t.add_row(name, "-", "-", "-", "-", "-", "not asked: not found, or RIGTUNE_ENGINE_PROBE=off")
            continue
        missing = f.unanswered()
        t.add_row(name, f.version or "?", str(len(f.flags)) if f.flags is not None else "-",
                  str(len(f.archs)) if f.archs is not None else "-",
                  ", ".join(f.spec_methods) if f.spec_methods is not None else "-",
                  f"{f.probed_at or '?'} ({f.seconds if f.seconds is not None else '?'} s)",
                  "; ".join(f"{k}: {f.errors.get(k, '')}" for k in missing) or "none")
    console.print(t)


def _print_checked_engines(hw) -> None:
    """The engine releases rigtune was checked with, and a warning for an installed one that is not among them."""
    from rigtune import engines

    t = Table(title="Engine releases rigtune was checked with", title_justify="left")
    for col in ("engine", "card", "date", "torch", "transformers", "checks"):
        t.add_column(col)
    for engine in engines.CHECKED_ENGINES:
        for r in engines.tested().get(engine, []):
            failed = [k for k, v in r.checks.items() if v == "fail"]
            t.add_row(f"{engine} {r.version}", r.card, r.date, r.torch or "-", r.transformers or "-",
                      f"{len(r.checks)} run" + (f", failed: {'; '.join(failed)}" if failed else ""))
    console.print(t)
    for engine in engines.CHECKED_ENGINES:
        note = engines.support_note(engine, hw.backend_version(engine))
        if note:
            console.print(f"[yellow]note[/]: {note}")


@app.command()
def plan(
    model: str,
    backend: Optional[str] = typer.Option(None, "--backend", help="Force one backend"),
    workload: str = WORKLOAD_OPT,
    workload_file: Optional[Path] = WORKLOAD_FILE_OPT,
    sessions: bool = SESSIONS_OPT,
    session_pool: Optional[int] = SESSION_POOL_OPT,
    session_turns: Optional[int] = SESSION_TURNS_OPT,
    max_prompt_tokens: Optional[int] = MAX_PROMPT_OPT,
    overload: Optional[float] = OVERLOAD_OPT,
    history: Optional[str] = HISTORY_OPT,
    session_system: Optional[Path] = SESSION_SYSTEM_OPT,
    as_json: bool = typer.Option(False, "--json"),
    drafts: str = DRAFTS_OPT,
    draft: Optional[str] = DRAFT_OPT,
    hub: str = HUB_OPT,
    speculative: str = SPEC_OPT,
    text_only: bool = TEXT_ONLY_OPT,
    trust_remote_code: bool = TRUST_REMOTE_CODE_OPT,
) -> None:
    """Print feasible configs (after the memory planner) without running them."""
    from rigtune.hardware import probe as _probe
    from rigtune.pipeline import select

    if text_only:
        _check_text_only(backend)
        backend = "vllm"
    wl = _workload(workload, workload_file, sessions, session_pool, session_turns, history, session_system,
                   max_prompt_tokens)
    wl = _overload(wl, overload)
    hw = _probe()
    spec = ModelSpec(hf_id=model, trust_remote_code=trust_remote_code)
    if drafts == "verified" or draft:
        from rigtune.pairing import pin_target
        spec = pin_target(spec, draft=draft, hub=hub)
    candidates, reg = select(hw, spec, force=backend, workload=wl if wl.overload else None)
    if not candidates:
        err.print("[red]no candidate backends for this machine/model[/]")
        raise typer.Exit(2)
    result = _plan_cli(hw, spec, candidates, reg, workload=wl, speculative_all=speculative == "all",
                       drafts=drafts, draft=draft, hub=hub, text_only=text_only)
    from rigtune.memory import layout_note

    notes = {}
    for name, p in result.prepared.items():
        configs = [c for c, _ in result.feasible.get(name, [])]
        if note := layout_note(p, reg[name].memory_model(hw), configs):
            notes[name] = note
    if as_json:
        out = {
            name: [{"config": c.model_dump(), "estimate": e.model_dump()} for c, e in cfgs]
            for name, cfgs in result.feasible.items()
        }
        out["_errors"] = result.errors
        if notes:
            out["_notes"] = notes
        console.print_json(json.dumps(out))
        return
    console.print(f"candidates: {', '.join(candidates)}   budget: {hw.available_memory_bytes / GiB:.1f} GiB   "
                  f"workload: {wl.describe()}")
    if text_only:
        console.print("text-only (--language-model-only) excludes images, video and audio.")
    for name in candidates:
        if name in result.errors:
            console.print(f"[red]{name}: {result.errors[name]}[/]")
            continue
        cfgs = result.feasible.get(name, [])
        if name in result.needs_gpus:
            console.print(f"{name}: the model does not fit on one GPU here; split over {result.needs_gpus[name]} it "
                          "does (--layout auto when calibrating or serving)")
        t = Table(title=f"{name}: {len(cfgs)}/{result.considered.get(name, 0)} feasible")
        for col in ("config", "weights GiB", "kv GiB", "workspace GiB", "margin GiB", "total GiB", "budget GiB"):
            t.add_column(col, justify="right" if col != "config" else "left", overflow="fold",
                         min_width=(40 if col == "config" else None))
        for c, e in cfgs:
            t.add_row(c.key(), f"{e.weights / GiB:.2f}", f"{e.kv_cache / GiB:.2f}", f"{e.runtime_workspace / GiB:.2f}",
                      f"{e.safety_margin / GiB:.2f}", f"{e.total / GiB:.2f}", f"{e.budget / GiB:.2f}")
        console.print(t)
        if name in notes:
            console.print(f"note: {notes[name]}", style="yellow", markup=False)


@app.command()
def tune_agents(
    model: str = typer.Argument(...),
    profile: Path = typer.Option(..., "--profile", exists=True, dir_okay=False, help="Saved single-engine profile"),
    workload_file: Path = typer.Option(..., "--workload-file", exists=True, dir_okay=False,
                                      help="Recorded tasks in session JSONL, at least 20"),
    within: float = typer.Option(..., "--within", help="Seconds for a whole task, met by at least 95% of starts"),
    max_agents: int = typer.Option(32, "--max-agents", min=1, help="Most concurrent agents to try"),
    budget: float = typer.Option(600, "--budget", help="Seconds after engine readiness for warm-up and trials"),
    max_tokens: int = typer.Option(512, "--max-tokens", min=1, help="Output cap for steps without their own limit"),
) -> None:
    """Measure how many concurrent agents finish tasks on time and print the matching serve command."""
    import asyncio

    from rigtune.agent_engine import agent_engine, extra_flags
    from rigtune.agent_replay import replay
    from rigtune.agent_tuner import levels, search
    from rigtune.calibrate.datasets import read_sessions
    from rigtune.serve.limits import measured_in_flight

    for name, value in (("within", within), ("budget", budget)):
        if not math.isfinite(value) or value <= 0:
            raise typer.BadParameter(f"{name} must be finite and above zero", param_hint="--" + name)
    try:
        sessions = read_sessions(workload_file, force=True)
        top, count = next(levels(len(sessions), max_agents))
        trials = 4 if top > 1 else 2
        estimate = trials * math.ceil(count / top) * within
        console.print(f"Search budget after readiness is {budget:g} s, including warm-up.")
        console.print(f"First load at {top} agents with confirmation ({trials} trials of {count} tasks) "
                      f"would take about {estimate:g} s if every task took {within:g} s. "
                      "Warm-up, filler drain, extra settings and other loads take additional time.")
        # Give startup its own allowance, matching the serve supervisor.
        with agent_engine(model, profile, time.monotonic() + 900) as (url, pick_profile):
            deadline = time.monotonic() + budget
            served = pick_profile.prepared.spec.hf_id
            if kept := extra_flags(pick_profile):
                console.print("Kept profile flags " + ", ".join(kept), markup=False)

            async def measure(tasks, users, limits):
                return await replay(url, served, tasks, users, limits, deadline=deadline, max_tokens=max_tokens)

            measured = measured_in_flight(pick_profile)
            result = asyncio.run(search(sessions, max_agents, within, deadline, measure, measured=measured))
    except TimeoutError:
        err.print("Engine startup timed out. Check the engine log and model files.")
        raise typer.Exit(1) from None
    except (OSError, ValueError) as exc:
        err.print(str(exc), markup=False)
        raise typer.Exit(2) from None

    console.print(f"Goal: at least 95% of started tasks finish within {within} seconds. "
                  "Agents keep working until all judged tasks finish.")
    for row in result.runs:
        policy = f"priority, {row.slots} slots" if row.slots else "defaults"
        verdict = "pass" if row.passed else "incomplete" if not row.complete else "miss"
        if row.filler_error:
            verdict = f"invalid load, filler failed with {row.filler_error}"
        console.print(f"{row.users} agents, {policy}, {row.stage}: {row.on_time}/{row.started} on time ({verdict})")
        if row.misses:
            console.print("  " + ", ".join(f"{cause}={n}" for cause, n in row.misses.items()), soft_wrap=True)
    if any(r.stage == "repeat" for r in result.runs):
        console.print("Repeat rows reuse search tasks because too few unused sessions remain.")
    if result.timed_out:
        console.print("Search budget exhausted. Only completed comparisons can qualify.")
    if result.default is not None:
        console.print(f"Defaults passed up to {result.default} concurrent agents among the tested loads.")
    else:
        console.print("No passing default load verified.")
    pick = result.chosen
    if pick is None:
        console.print("No recommendation. No tested setting cleared both runs and the comparison with defaults.")
        raise typer.Exit(1)
    if pick.users == top:
        advice = []
        if top == max_agents:
            advice.append("raise --max-agents")
        if top == len(sessions):
            advice.append("supply more sessions")
        console.print("More agents may work. To test higher loads, " + " and ".join(advice) + ".")
    if result.next_load is not None:
        high = result.next_load
        console.print(f"Tested loads in agents: {pick.users} passed, {high} {result.rejected[high]}.")
    check = "confirmed on holdout tasks" if pick.stage == "holdout" else "repeat only, unconfirmed on fresh tasks"
    console.print(f"Recommended for {pick.users} concurrent agents ({check}).")
    command = ["rigtune", "serve", model, "--profile", str(profile.resolve())]
    if pick.slots:
        command += ["--max-in-flight", str(pick.slots), "--queue", str(pick.users), "--queue-order", "priority"]
    console.print(shlex.join(command), markup=False, soft_wrap=True)


@app.command()
def bench(
    model: str,
    objective: Optional[str] = typer.Option(None, "--objective", callback=_objective, help=OBJECTIVE_HELP),
    optimise: Optional[str] = OPTIMISE_OPT,
    limit: Optional[List[str]] = LIMIT_OPT,
    gpu_hourly_usd: Optional[float] = GPU_PRICE_OPT,
    kwh_usd: Optional[float] = ENERGY_PRICE_OPT,
    workload: str = WORKLOAD_OPT,
    workload_file: Optional[Path] = WORKLOAD_FILE_OPT,
    sessions: bool = SESSIONS_OPT,
    session_pool: Optional[int] = SESSION_POOL_OPT,
    session_turns: Optional[int] = SESSION_TURNS_OPT,
    max_prompt_tokens: Optional[int] = MAX_PROMPT_OPT,
    overload: Optional[float] = OVERLOAD_OPT,
    history: Optional[str] = HISTORY_OPT,
    session_system: Optional[Path] = SESSION_SYSTEM_OPT,
    backend: Optional[str] = typer.Option(None, "--backend"),
    ttft_ceiling: Optional[float] = TTFT_OPT,
    ttft_percentile: int = TTFT_PCT_OPT,
    tok_s_floor: Optional[float] = typer.Option(None, help="latency/efficiency: absolute tok/s floor"),
    save: bool = typer.Option(False, "--save", help="Also write the winning profile to the cache"),
    power: str = POWER_OPT,
    tpot_ceiling: Optional[float] = TPOT_OPT,
    phases: str = PHASES_OPT,
    kv_connector: str = KV_OPT,
    quant: str = QUANT_OPT,
    kv_quant: str = KVQ_OPT,
    speculative: str = SPEC_OPT,
    drafts: str = DRAFTS_OPT,
    draft: Optional[str] = DRAFT_OPT,
    kernel: Optional[str] = KERNEL_OPT,
    tune_kernels: Optional[int] = TUNE_KERNELS_OPT,
    hub: str = HUB_OPT,
    prefix_cache: str = PREFIX_OPT,
    layout: str = LAYOUT_OPT,
    combine: str = COMBINE_OPT,
    confirm: str = CONFIRM_OPT,
    confirm_rounds: int = CONFIRM_ROUNDS_OPT,
    min_requests: Optional[int] = MIN_REQUESTS_OPT,
    strict_constraints: bool = STRICT_OPT,
    all_levels: bool = ALL_LEVELS_OPT,
    explore: str = EXPLORE_OPT,
    budget: Optional[str] = BUDGET_OPT,
    fast: bool = FAST_OPT,
    text_only: bool = TEXT_ONLY_OPT,
    quality_probe: str = QUALITY_OPT,
    report_reuse: bool = REPORT_REUSE_OPT,
    kv_tier: str = KV_TIER_OPT,
    seed: Optional[str] = SEED_OPT,
    keep: Optional[str] = KEEP_OPT,
    eval_set: Optional[str] = EVAL_SET_OPT,
    max_accuracy_loss: float = MAX_LOSS_OPT,
    eval_items: int = EVAL_ITEMS_OPT,
    eval_attempts: int = EVAL_ATTEMPTS_OPT,
    arrival_rate: Optional[str] = RATE_OPT,
    rate_check: str = RATE_CHECK_OPT,
    trust_remote_code: bool = TRUST_REMOTE_CODE_OPT,
) -> None:
    """Run calibration and print the table; do not serve."""
    from rigtune import cache as profile_cache
    from rigtune.hardware import probe as _probe
    from rigtune.pipeline import (
        calibrate,
        check_distributed_options,
        check_fast_options,
        check_goal_measurable,
        select,
    )

    if text_only:
        _check_text_only(backend, layout, phases, seed)
        backend = "vllm"
    wl = _workload(workload, workload_file, sessions, session_pool, session_turns, history, session_system,
                   max_prompt_tokens)
    wl = _overload(wl, overload)
    objective, cons, ttft_percentile, max_accuracy_loss = _goal(
        objective, optimise, limit, ttft_ceiling, ttft_percentile, tok_s_floor, tpot_ceiling, wl, arrival_rate,
        strict_constraints, eval_set, max_accuracy_loss, gpu_hourly_usd, kwh_usd)
    _check_rate(objective, arrival_rate)
    _check_kv_tier(kv_tier, wl)
    _check_min_requests(min_requests, wl)
    hw = _probe()
    trust_remote_code = trust_remote_code or _seed_trusts_remote_code(seed)
    spec = ModelSpec(hf_id=model, trust_remote_code=trust_remote_code)
    if drafts == "verified" or draft:
        from rigtune.pairing import pin_target
        spec = pin_target(spec, draft=draft, hub=hub)
    candidates, reg = select(hw, spec, force=backend, workload=wl, report_reuse=report_reuse)
    if not candidates:
        err.print("[red]no candidate backends for this machine/model[/]")
        raise typer.Exit(2)
    opts = _opts(quant, kv_quant, speculative, prefix_cache, combine, budget, ttft_percentile, confirm, all_levels, explore, quality_probe,
                 eval_set=eval_set, max_accuracy_loss=max_accuracy_loss, eval_items=eval_items,
                 eval_attempts=eval_attempts,
                 report_reuse=report_reuse, kv_tier=kv_tier, seed=seed, keep=keep, arrival_rate=arrival_rate, rate_check=rate_check,
                 confirm_rounds=confirm_rounds, min_requests=min_requests, drafts=drafts, draft=draft, hub=hub,
                 kernel=kernel, fast=fast, text_only=text_only,
                 tune_kernels=tune_kernels)
    try:  # as resolve_profile does: refused before the weights download and the search runs
        check_fast_options(opts, hw, power, layout=layout, phases=phases, constraints=cons, backend=candidates[0])
        check_distributed_options(opts, hw, layout, phases)
        check_goal_measurable(objective, cons, opts, hw, layout, phases)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    layout_tier = "off"
    if layout != "single" and opts.kv_tier != "off":  # as pipeline._resolve_layout does
        if layout == "tp":
            err.print(f"[yellow]--kv-tier {opts.kv_tier} is not tried under --layout {layout}: a KV-cache tier's "
                      "host RAM is budgeted for one engine on one GPU[/]")
        else:
            layout_tier = opts.kv_tier  # calibrate_layout tries one on replicas
        opts.kv_tier = "off"
    result = _plan_cli(hw, spec, candidates, reg, materialize=True, workload=wl, quants=opts.search_quants(),
                       speculative_all=opts.speculative_all, drafts=opts.drafts, draft=opts.draft, hub=opts.hub,
                       text_only=text_only)
    err.print(f"{len(result.all_feasible)}/{result.total_considered} configs feasible; "
              f"calibrating for {objective} on workload {wl.name}")
    view = _search_view(objective, cons)
    profile = _calibrating(view, calibrate, hw, spec, objective, result, reg, workload=wl, constraints=cons,
                           progress=view.progress, power_mode=power, options=opts)
    if phases != "unified":
        from rigtune.disagg import calibrate_disaggregated

        profile = calibrate_disaggregated(hw, spec, objective, profile, reg, workload=wl, constraints=cons,
                                          phases=phases, connector=kv_connector, progress=view.progress,
                                          power_mode=power)
    if layout != "single":
        from rigtune.layout import calibrate_layout

        profile = calibrate_layout(hw, objective, profile, reg, layout, workload=wl, constraints=cons,
                                   progress=view.progress, kv_tier=layout_tier,
                                   log_dir=profile_cache.logs_dir() / spec.safe_id if layout_tier != "off" else None)
        if layout_tier != "off":
            from rigtune.pipeline import record_layout_tier

            record_layout_tier(profile, layout_tier, layout)
    view.stop()
    console.print(_trial_table(profile.calibration_table, winner=_winner_key(profile)))
    _print_profile(profile)
    if save:  # before the table: nothing printed after a calibration can lose it
        profile_cache.save(profile, ModelSpec(hf_id=model, trust_remote_code=trust_remote_code))
    _print_tradeoffs(profile, objective, cons)


@app.command()
def recalibrate(
    model: str,
    objective: Optional[str] = typer.Option(None, "--objective", callback=_objective, help=OBJECTIVE_HELP),
    optimise: Optional[str] = OPTIMISE_OPT,
    limit: Optional[List[str]] = LIMIT_OPT,
    gpu_hourly_usd: Optional[float] = GPU_PRICE_OPT,
    kwh_usd: Optional[float] = ENERGY_PRICE_OPT,
    workload: str = WORKLOAD_OPT,
    workload_file: Optional[Path] = WORKLOAD_FILE_OPT,
    sessions: bool = SESSIONS_OPT,
    session_pool: Optional[int] = SESSION_POOL_OPT,
    session_turns: Optional[int] = SESSION_TURNS_OPT,
    max_prompt_tokens: Optional[int] = MAX_PROMPT_OPT,
    overload: Optional[float] = OVERLOAD_OPT,
    history: Optional[str] = HISTORY_OPT,
    session_system: Optional[Path] = SESSION_SYSTEM_OPT,
    backend: Optional[str] = typer.Option(None, "--backend"),
    ttft_ceiling: Optional[float] = TTFT_OPT,
    ttft_percentile: int = TTFT_PCT_OPT,
    tok_s_floor: Optional[float] = typer.Option(None),
    power: str = POWER_OPT,
    tpot_ceiling: Optional[float] = TPOT_OPT,
    phases: str = PHASES_OPT,
    kv_connector: str = KV_OPT,
    quant: str = QUANT_OPT,
    kv_quant: str = KVQ_OPT,
    speculative: str = SPEC_OPT,
    drafts: str = DRAFTS_OPT,
    draft: Optional[str] = DRAFT_OPT,
    kernel: Optional[str] = KERNEL_OPT,
    tune_kernels: Optional[int] = TUNE_KERNELS_OPT,
    hub: str = HUB_OPT,
    prefix_cache: str = PREFIX_OPT,
    layout: str = LAYOUT_OPT,
    combine: str = COMBINE_OPT,
    confirm: str = CONFIRM_OPT,
    confirm_rounds: int = CONFIRM_ROUNDS_OPT,
    min_requests: Optional[int] = MIN_REQUESTS_OPT,
    strict_constraints: bool = STRICT_OPT,
    all_levels: bool = ALL_LEVELS_OPT,
    explore: str = EXPLORE_OPT,
    budget: Optional[str] = BUDGET_OPT,
    fast: bool = FAST_OPT,
    text_only: bool = TEXT_ONLY_OPT,
    quality_probe: str = QUALITY_OPT,
    report_reuse: bool = REPORT_REUSE_OPT,
    kv_tier: str = KV_TIER_OPT,
    seed: Optional[str] = SEED_OPT,
    keep: Optional[str] = KEEP_OPT,
    eval_set: Optional[str] = EVAL_SET_OPT,
    max_accuracy_loss: float = MAX_LOSS_OPT,
    eval_items: int = EVAL_ITEMS_OPT,
    eval_attempts: int = EVAL_ATTEMPTS_OPT,
    arrival_rate: Optional[str] = RATE_OPT,
    rate_check: str = RATE_CHECK_OPT,
    trust_remote_code: bool = TRUST_REMOTE_CODE_OPT,
) -> None:
    """Force a calibration rerun and overwrite the cached profile."""
    from rigtune.pipeline import resolve_profile

    if text_only:
        _check_text_only(backend, layout, phases, seed)
    wl = _workload(workload, workload_file, sessions, session_pool, session_turns, history, session_system,
                   max_prompt_tokens)
    wl = _overload(wl, overload)
    objective, cons, ttft_percentile, max_accuracy_loss = _goal(
        objective, optimise, limit, ttft_ceiling, ttft_percentile, tok_s_floor, tpot_ceiling, wl, arrival_rate,
        strict_constraints, eval_set, max_accuracy_loss, gpu_hourly_usd, kwh_usd)
    _check_rate(objective, arrival_rate)
    _check_kv_tier(kv_tier, wl)
    _check_min_requests(min_requests, wl)
    view = _search_view(objective, cons)
    trust_remote_code = trust_remote_code or _seed_trusts_remote_code(seed)
    profile = _calibrating(view, resolve_profile, ModelSpec(hf_id=model, trust_remote_code=trust_remote_code), objective,
                           force_backend=backend, recalibrate=True,
                              workload=wl, constraints=cons,
                              progress=view.progress, on_stage=view.on_stage,
                              power_mode=power, phases=phases, kv_connector=kv_connector,
                              options=_opts(quant, kv_quant, speculative, prefix_cache, combine, budget, ttft_percentile, confirm, all_levels, explore, quality_probe,
                 eval_set=eval_set, max_accuracy_loss=max_accuracy_loss, eval_items=eval_items,
                 eval_attempts=eval_attempts,
                 report_reuse=report_reuse, kv_tier=kv_tier, seed=seed, keep=keep, arrival_rate=arrival_rate, rate_check=rate_check,
                 confirm_rounds=confirm_rounds, min_requests=min_requests, drafts=drafts, draft=draft, hub=hub,
                 kernel=kernel, fast=fast, text_only=text_only,
                 tune_kernels=tune_kernels), layout=layout)
    view.stop()
    console.print(_trial_table(profile.calibration_table, winner=_winner_key(profile)))
    _print_profile(profile)
    _print_tradeoffs(profile, objective, cons)


@app.command()
def compare(
    model: str,
    objective: Optional[str] = typer.Option(None, "--objective", callback=_objective, help=OBJECTIVE_HELP),
    optimise: Optional[str] = OPTIMISE_OPT,
    limit: Optional[List[str]] = LIMIT_OPT,
    gpu_hourly_usd: Optional[float] = GPU_PRICE_OPT,
    kwh_usd: Optional[float] = ENERGY_PRICE_OPT,
    workload: str = WORKLOAD_OPT,
    workload_file: Optional[Path] = WORKLOAD_FILE_OPT,
    sessions: bool = SESSIONS_OPT,
    session_pool: Optional[int] = SESSION_POOL_OPT,
    session_turns: Optional[int] = SESSION_TURNS_OPT,
    max_prompt_tokens: Optional[int] = MAX_PROMPT_OPT,
    overload: Optional[float] = OVERLOAD_OPT,
    history: Optional[str] = HISTORY_OPT,
    session_system: Optional[Path] = SESSION_SYSTEM_OPT,
    eval_workload_file: Optional[Path] = typer.Option(
        None, "--eval-workload-file",
        help="Measure every row on these prompts instead (JSONL, as --workload-file). Calibration never sees them, "
             "so the comparison shows whether the pick holds on held-out traffic"),
    backend: Optional[str] = typer.Option(None, "--backend", help="Restrict rigtune's candidates to one backend"),
    ollama_model: Optional[str] = typer.Option(None, "--ollama-model", help="Ollama tag for the ollama row"),
    include: Optional[List[str]] = typer.Option(None, "--include", help="Only these reference rows"),
    out: Optional[Path] = typer.Option(None, "--out", help="Results directory (default benchmarks/results)"),
    repeats: int = typer.Option(1, "--repeats", min=1,
                                help="Measure every row this many times, interleaved, and report the median and "
                                     "the spread; rows whose runs overlap rigtune's are flagged as within noise"),
    rows: Optional[List[Path]] = typer.Option(
        None, "--rows",
        help="Also measure the rows in this JSON file (repeatable): other tools' picks, such as vLLM "
             "auto_tune's from benchmarks/vllm_auto_tune.py, each recorded with its kind and source"),
    expert: bool = typer.Option(
        False, "--expert",
        help="Also measure the expert rows: stock rows with the settings the engines' own tuning guides "
             "recommend (rigtune/data/expert_rows.json, each quoted with its page); a row this card or "
             "engine cannot use is skipped with a note"),
    verdict: bool = typer.Option(
        False, "--verdict",
        help="Keep a record of every run of every row, append each to <name>.runs.jsonl as it is measured, "
             "score the result as a win, tie or loss against every row at the default thresholds, and write "
             "the verdict as JSON and Markdown beside it (`rigtune verdict` re-scores at others); never "
             "writes over an earlier run's files"),
    bare_stock: bool = typer.Option(
        False, "--bare-stock",
        help="Also measure vLLM and SGLang launched with the model and port alone, every other setting at "
             "the engine's own default (`<engine>-bare` rows), beside the `<engine>-default` rows, which "
             "pass what rigtune takes the defaults to be"),
    levels: Optional[str] = typer.Option(
        None, "--levels",
        help="Measure every row at these numbers of users (comma-separated, e.g. 64,128,256) instead of the "
             "workload's own, to see settings act that cannot at its levels; results are named "
             "<workload>-c<levels>"),
    check_answers: Optional[str] = typer.Option(
        None, "--check-answers",
        help="Grade every row's answers on this labelled set (gsm8k, or a JSONL file as --eval-set takes), "
             "all of it unless --check-items says fewer, once per row while its engine is up, against its "
             "engine's stock row, which answers twice to show its own noise; a row that loses more than "
             "--max-accuracy-loss points, or was not checked, is not applicable in the verdict, and if "
             "rigtune's own row is either, no row counts"),
    check_items: int = typer.Option(
        0, "--check-items", min=0,
        help="With --check-answers: grade only the first N items (0, the default, grades them all: 1319 for "
             "gsm8k)"),
    endpoint: Optional[List[str]] = typer.Option(
        None, "--endpoint",
        help="Also measure a running OpenAI-compatible server head-to-head: LABEL=URL (or LABEL=URL@MODEL), "
             "e.g. luminal=http://127.0.0.1:9000. Repeatable."),
    endpoint_key_env: Optional[List[str]] = typer.Option(
        None, "--endpoint-key-env",
        help="Environment variable holding a bearer API key for --endpoint: ENV_VAR (all endpoints) or "
             "LABEL=ENV_VAR. Repeatable; keys are never written to results."),
    ttft_ceiling: Optional[float] = TTFT_OPT,
    ttft_percentile: int = TTFT_PCT_OPT,
    tok_s_floor: Optional[float] = typer.Option(None),
    power: str = POWER_OPT,
    tpot_ceiling: Optional[float] = TPOT_OPT,
    phases: str = PHASES_OPT,
    kv_connector: str = KV_OPT,
    quant: str = QUANT_OPT,
    kv_quant: str = KVQ_OPT,
    speculative: str = SPEC_OPT,
    drafts: str = DRAFTS_OPT,
    draft: Optional[str] = DRAFT_OPT,
    kernel: Optional[str] = KERNEL_OPT,
    tune_kernels: Optional[int] = TUNE_KERNELS_OPT,
    hub: str = HUB_OPT,
    prefix_cache: str = PREFIX_OPT,
    layout: str = LAYOUT_OPT,
    combine: str = COMBINE_OPT,
    confirm: str = CONFIRM_OPT,
    confirm_rounds: int = CONFIRM_ROUNDS_OPT,
    min_requests: Optional[int] = MIN_REQUESTS_OPT,
    strict_constraints: bool = STRICT_OPT,
    all_levels: bool = ALL_LEVELS_OPT,
    explore: str = EXPLORE_OPT,
    budget: Optional[str] = BUDGET_OPT,
    fast: bool = FAST_OPT,
    text_only: bool = TEXT_ONLY_OPT,
    quality_probe: str = QUALITY_OPT,
    report_reuse: bool = REPORT_REUSE_OPT,
    kv_tier: str = KV_TIER_OPT,
    seed: Optional[str] = SEED_OPT,
    keep: Optional[str] = KEEP_OPT,
    eval_set: Optional[str] = EVAL_SET_OPT,
    max_accuracy_loss: float = MAX_LOSS_OPT,
    eval_items: int = EVAL_ITEMS_OPT,
    eval_attempts: int = EVAL_ATTEMPTS_OPT,
    arrival_rate: Optional[str] = RATE_OPT,
    rate_check: str = RATE_CHECK_OPT,
    trust_remote_code: bool = TRUST_REMOTE_CODE_OPT,
) -> None:
    """Measure rigtune's pick vs stock defaults (and Ollama) on one workload; write a results JSON."""
    from rigtune.bench import compare as _compare, to_markdown
    from rigtune.bench.compare import parse_endpoint, save
    from rigtune.bench.rows import RowsFileError, expert_rows, read_rows_file
    from rigtune.hardware import probe as _probe
    from rigtune.pipeline import prepare_and_plan, resolve_profile, select

    if text_only:
        _check_text_only(backend, layout, phases, seed)
    wl = _workload(workload, workload_file, sessions, session_pool, session_turns, history, session_system,
                   max_prompt_tokens if workload_file or not eval_workload_file else None)  # it may be for the other file
    wl = _overload(wl, overload)
    objective, cons, ttft_percentile, max_accuracy_loss = _goal(
        objective, optimise, limit, ttft_ceiling, ttft_percentile, tok_s_floor, tpot_ceiling, wl, arrival_rate,
        strict_constraints, eval_set, max_accuracy_loss, gpu_hourly_usd, kwh_usd)
    _check_rate(objective, arrival_rate)
    if verdict and cons.goal is not None:  # a verdict counts tok/s: it cannot judge a goal that optimises another
        from rigtune.calibrate.objectives import parse_goal

        metric = parse_goal(cons.goal).optimise
        if metric != "tok_s":
            raise typer.BadParameter(f"a verdict weighs tok/s, and this goal optimises {metric}: leave out "
                                     "--verdict, or optimise tok_s", param_hint="--verdict")
    _check_kv_tier(kv_tier, wl)
    _check_min_requests(min_requests, wl)
    # Held-out prompts are read before calibrating, so a bad file fails in seconds rather than after the search.
    eval_wl = _workload(workload, eval_workload_file, sessions, session_pool, session_turns, history, session_system,
                        max_prompt_tokens) if eval_workload_file else wl
    eval_wl = _overload(eval_wl, overload)
    # So are added rows. The expert rows' labels (`*-expert-*`) are reserved whether or not --expert is given,
    # so a label means the same row in every results file.
    extra: dict = {}
    for path in rows or []:
        try:
            extra.update(read_rows_file(path, taken=extra))
        except RowsFileError as exc:
            raise typer.BadParameter(str(exc), param_hint="--rows")
    ep_keys: dict = {}
    for item in endpoint_key_env or []:
        if "=" in item:
            k, v = item.split("=", 1)
            ep_keys[k.strip()] = v.strip()
        else:
            ep_keys["*"] = item.strip()
    endpoint_rows = []
    seen_ep = set(extra)
    for item in endpoint or []:
        try:
            ep = parse_endpoint(item, key_envs=ep_keys)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--endpoint") from None
        if ep.label in seen_ep:
            raise typer.BadParameter(f"duplicate row label {ep.label!r}", param_hint="--endpoint")
        seen_ep.add(ep.label)
        endpoint_rows.append(ep)
    grader = None
    if check_answers:  # read now, so a bad set fails in seconds rather than after the search
        from rigtune.bench.answers import RowGrader
        from rigtune.evalset import EvalSetError, load_eval_set

        try:
            graded = load_eval_set(check_answers, check_items)
        except EvalSetError as exc:
            raise typer.BadParameter(str(exc), param_hint="--check-answers")
        grader = RowGrader(items=graded.items, set_name=graded.name, sha256=graded.sha256)
    users = None
    if levels:
        try:
            users = [int(x) for x in levels.split(",") if x.strip()]
            if not users or min(users) < 1:
                raise ValueError
        except ValueError:
            raise typer.BadParameter(f"{levels!r}: numbers of users of at least 1, comma-separated",
                                     param_hint="--levels")
    hw = _probe()
    trust_remote_code = trust_remote_code or _seed_trusts_remote_code(seed)
    spec = ModelSpec(hf_id=model, trust_remote_code=trust_remote_code)
    view = _search_view(objective, cons)
    profile = _calibrating(view, resolve_profile, spec, objective, force_backend=backend, workload=wl, constraints=cons,
                              progress=view.progress, hw=hw, on_stage=view.on_stage,
                              power_mode=power, phases=phases, kv_connector=kv_connector,
                              options=_opts(quant, kv_quant, speculative, prefix_cache, combine, budget, ttft_percentile, confirm, all_levels, explore, quality_probe,
                 eval_set=eval_set, max_accuracy_loss=max_accuracy_loss, eval_items=eval_items,
                 eval_attempts=eval_attempts,
                 report_reuse=report_reuse, kv_tier=kv_tier, seed=seed, keep=keep, arrival_rate=arrival_rate, rate_check=rate_check,
                 confirm_rounds=confirm_rounds, min_requests=min_requests, drafts=drafts, draft=draft, hub=hub,
                 kernel=kernel, fast=fast, text_only=text_only,
                 tune_kernels=tune_kernels), layout=layout)
    view.stop()
    _prepare_replay(profile, hw)
    _print_profile(profile)
    # Compare the checked target commit, including stock rows prepared on another backend.
    if profile.prepared is not None and profile.prepared.spec.revision:
        spec = profile.prepared.spec
    if grader is not None:  # a template that thinks is graded with thinking off, or every answer runs out of tokens
        from rigtune.accuracy_gate import grading_template_kwargs

        grader.extra_body, grader.graded_with = grading_template_kwargs(spec)
        if grader.graded_with:
            err.print(f"[dim]answer check: {grader.graded_with}[/]")
    candidates, reg = select(hw, spec, force=backend, workload=eval_wl, report_reuse=report_reuse)
    planned = prepare_and_plan(hw, spec, candidates, reg, materialize=True, workload=wl,
                               quants=_opts(quant, kv_quant, speculative, prefix_cache, combine, budget, ttft_percentile, confirm, all_levels, explore, quality_probe,
                 eval_set=eval_set, max_accuracy_loss=max_accuracy_loss, eval_items=eval_items,
                 eval_attempts=eval_attempts,
                 report_reuse=report_reuse, arrival_rate=arrival_rate, rate_check=rate_check).search_quants())

    def _row_progress(label: str, row) -> None:
        if row is None:
            err.print(f"[cyan]compare[/] {label} ...")
        elif row.ok:
            err.print(f"[green]compare[/] {label}: {row.scored_tok_s:.1f} tok/s @c{row.scored_concurrency}, "
                      f"TTFT {_fmt(row.scored_ttft_ms, 0)} ms, SLO {'met' if row.meets_slo else 'missed'}")
        else:
            err.print(f"[red]compare[/] {label} FAILED: {(row.error or '').splitlines()[0][:80]}")

    from rigtune import cache as profile_cache

    if expert:
        extra = {**expert_rows(hw, planned.prepared, reg), **extra}
    target = runs = origin = requests = probe = None
    if verdict:  # a name no earlier run used, and every run on disk beside it the moment it is measured
        from rigtune.bench.compare import (copy_inputs, free_results_path, gpu_state, name_only, provenance,
                                           results_path, runs_path_for, with_levels)
        from rigtune.bench.verdict import Thresholds
        from rigtune.hardware import hardware_hash

        named = ModelSpec(hf_id=name_only(spec.hf_id))  # a local model folder by its name, not its path
        measured = with_levels(eval_wl, users)[0].name if users else eval_wl.name
        target = free_results_path(results_path(hardware_hash(hw), named, measured,
                                                profile.objective, out, goal=cons.goal))
        runs = runs_path_for(target)
        requests, probe = target.with_name(target.name.removesuffix(".json") + ".requests"), gpu_state
        if grader is not None:  # every graded answer, so a failed check can be read item by item
            grader.answers_file = target.with_name(target.name.removesuffix(".json") + ".answers.jsonl")
        prompts = {"calibration_prompts": workload_file, "measured_prompts": eval_workload_file}
        options = {"objective": objective, "workload": wl.name, "measured_on": measured, "levels": users,
                   "repeats": repeats, "include": list(include or []), "backend": backend,
                   "ttft_ceiling_ms": cons.ttft_ceiling_ms, "ttft_percentile": ttft_percentile,
                   "tpot_ceiling_ms": cons.tpot_ceiling_ms, "expert": expert, "bare_stock": bare_stock,
                   "rows": [p.name for p in rows or []],
                   "endpoints": [f"{ep.label}={ep.safe_url}" for ep in endpoint_rows],
                   "check_answers": name_only(check_answers) if check_answers else None,
                   "check_items": check_items if check_answers else None,
                   "max_accuracy_loss_points": max_accuracy_loss if check_answers else None,
                   "verdict_thresholds": vars(Thresholds()), **({"goal": cons.goal} if cons.goal else {})}
        origin = provenance(hw, prompts, model=spec, workload=eval_wl, options=options, command=sys.argv,
                            rows=list(rows or []), expert=expert, inputs=copy_inputs(target, prompts),
                            logs=f"{named.safe_id if named.hf_id == spec.hf_id else '<the model>'}"
                                 f"/compare-{eval_wl.name}")
        err.print(f"[dim]each run is appended to {runs} as it is measured[/]")
    result = _compare(hw, spec, profile, planned.prepared, reg, workload=eval_wl, constraints=cons,
                      ollama_tag=ollama_model, include=include or None, progress=_row_progress,
                      log_dir=profile_cache.logs_dir() / spec.safe_id / f"compare-{eval_wl.name}",
                      power=_power_controller(profile), repeats=repeats, extra=extra or None,
                      record_runs=verdict, runs_path=runs, answers=verdict, grader=grader,
                      answer_tolerance=max_accuracy_loss / 100, origin=origin, gpu_probe=probe,
                      requests_dir=requests, bare_stock=bare_stock, rotate=verdict, levels=users,
                      endpoints=endpoint_rows or None)
    path = save(result, out, path=target)
    console.print(to_markdown(result))
    console.print(f"[dim]saved {path}[/]")
    if verdict:
        _write_verdict(path)


def _write_verdict(path: Path, thresholds=None, out: Optional[Path] = None) -> None:
    from rigtune.bench import verdict as vd

    try:
        v, js, md = vd.write(path, thresholds, out)
    except ValueError as exc:  # a runs file with nothing to score, or not a comparison at all
        err.print(f"[red]rigtune verdict: {exc}[/]")
        raise typer.Exit(2)
    console.print(vd.to_markdown(v), markup=False)
    console.print(f"[dim]wrote {js} and {md}[/]")


@app.command()
def verdict(
    results: Path = typer.Argument(..., exists=True, dir_okay=False,
                                   help="A results JSON written by `rigtune compare`, or the "
                                        "<name>.runs.jsonl beside it (`compare --verdict`), which holds "
                                        "every finished run even when the comparison stopped early"),
    stock_gain: float = typer.Option(20.0, "--stock-gain",
                                     help="Percent rigtune's median must be above a stock row's to win"),
    tuner_gain: float = typer.Option(10.0, "--tuner-gain",
                                     help="Percent above a tuner row's (another tool's pick) to win"),
    expert_gain: float = typer.Option(10.0, "--expert-gain",
                                      help="Percent above an expert row's (a guide's settings) to win"),
    loss_margin: float = typer.Option(0.0, "--loss-margin",
                                      help="Percent a row must be ahead, ranges apart, to count as a loss"),
    out: Optional[Path] = typer.Option(None, "--out", help="Directory for the verdict (default: beside it)"),
) -> None:
    """Score a comparison as a win, tie or loss against every row. Only runs that met the limits count; a win
    needs the threshold at the median and in the worst paired round, every rigtune run above every run of the
    row, 3 runs on each side, and rigtune's answers checked and unchanged (else it is ahead on speed, answers
    unchecked); a row that could not start is not applicable, never a win."""
    from rigtune.bench.verdict import Thresholds

    thresholds = Thresholds(stock=stock_gain / 100, tuner=tuner_gain / 100, expert=expert_gain / 100,
                            loss_margin=loss_margin / 100)
    _write_verdict(results, thresholds, out)


@app.command()
def report(
    results: Optional[Path] = typer.Option(None, "--results", help="Results dir (default benchmarks/results)"),
    out: Optional[Path] = typer.Option(None, "--out", help="Where to write RESULTS.md and the SVG"),
) -> None:
    """Aggregate compare results: median gain over the best SLO-meeting default, RESULTS.md, plot."""
    from rigtune.bench.report import write_report

    md, svg, summary = write_report(results, out)
    console.print(summary.headline())
    console.print(f"[dim]wrote {md} and {svg}[/]")


@app.command()
def predict(
    model: str,
    workload: str = WORKLOAD_OPT,
    workload_file: Optional[Path] = WORKLOAD_FILE_OPT,
    sessions: bool = SESSIONS_OPT,
    session_pool: Optional[int] = SESSION_POOL_OPT,
    session_turns: Optional[int] = SESSION_TURNS_OPT,
    max_prompt_tokens: Optional[int] = MAX_PROMPT_OPT,
    history: Optional[str] = HISTORY_OPT,
    session_system: Optional[Path] = SESSION_SYSTEM_OPT,
    backend: Optional[str] = typer.Option(None, "--backend"),
    top: int = typer.Option(20, "--top", help="Rows to show"),
) -> None:
    """Predict tok/s and TTFT for every feasible config without launching anything."""
    from rigtune.hardware import hardware_hash, probe as _probe
    from rigtune.pipeline import prepare_and_plan, select
    from rigtune.predict import Predictor

    wl = _workload(workload, workload_file, sessions, session_pool, session_turns, history, session_system,
                   max_prompt_tokens)
    hw = _probe()
    spec = ModelSpec(hf_id=model)
    candidates, reg = select(hw, spec, force=backend)
    if not candidates:
        err.print("[red]no candidate backends for this machine/model[/]")
        raise typer.Exit(2)
    planned = prepare_and_plan(hw, spec, candidates, reg, workload=wl)
    pred = Predictor(hw)
    rows = []
    for name, cfgs in planned.feasible.items():
        for cfg, _ in cfgs:
            p = pred.best_level(planned.prepared[name], cfg, wl.longest_sent, wl.decode_tokens, wl.concurrencies,
                                wl.ttft_ceiling_ms)
            rows.append((cfg, p))
    rows.sort(key=lambda r: -r[1].tok_s)
    d = pred.dev
    console.print(f"[bold]{d.name}[/]: {d.mem_bw_gbs:.0f} GB/s, {d.tflops:.0f} TFLOPS"
                  f"{'' if d.known else ' (estimated)'}   workload {wl.name}   hardware {hardware_hash(hw)}")
    t = Table(title=f"Predicted ({len(rows)} feasible configs, top {top})")
    for col in ("config", "pred tok/s", "@c", "pred TTFT ms", "pred TPOT ms", "bound", "params"):
        t.add_column(col, justify="left" if col in ("config", "bound", "params") else "right", overflow="fold",
                     min_width=(40 if col == "config" else None))
    for cfg, p in rows[:top]:
        t.add_row(cfg.key(), f"{p.tok_s:.0f}", str(p.concurrency), f"{p.ttft_ms:.0f}", f"{p.tpot_ms:.1f}",
                  "memory" if p.memory_bound else "compute", "fitted" if p.fitted else "prior")
    console.print(t)
    if not any(p.fitted for _, p in rows):
        err.print("[dim]no fitted parameters for this machine yet; run `rigtune fit` after a calibration[/]")


@app.command()
def fit(
    apply: bool = typer.Option(False, "--apply", help="Write fitted parameters to ~/.rigtune/perf-model.json"),
    all_machines: bool = typer.Option(False, "--all", help="Report every machine's profiles (no --apply)"),
) -> None:
    """Fit the performance predictor from cached calibration profiles; report leave-one-out accuracy."""
    from rigtune import cache as profile_cache
    from rigtune import predict as P
    from rigtune.hardware import hardware_hash, probe as _probe

    if apply and all_machines:
        err.print("[red]--apply needs this machine's profiles only; drop --all[/]")
        raise typer.Exit(2)
    hh = hardware_hash(_probe())
    # One fit per machine, against the GPU its trials ran on: a roofline fitted to another card's
    # bandwidth and compute says nothing about either card.
    groups: dict = {}
    for _, p in profile_cache.list_profiles():
        if (all_machines or p.hardware_hash == hh) and p.hardware is not None:
            groups.setdefault(p.hardware_hash, (p.hardware, []))[1].extend(P.observations_from_profile(p))
    if not groups:
        console.print(f"no calibration profiles for hardware {hh} under {profile_cache.profiles_dir()}")
        return
    for machine, (machine_hw, obs) in sorted(groups.items()):
        dev = P.device_spec(machine_hw)
        evals = P.fit_all(obs, dev)
        if len(groups) > 1:
            console.print(f"[bold]hardware {machine}[/]")
        console.print(P.render_markdown(evals, dev))
        if apply and machine == hh:
            path = P.save_params(hh, {b: e.params for b, e in evals.items() if not e.keeps_prior})
            console.print(f"[green]wrote {path}[/]; calibration on hardware {hh} now prunes with these parameters")


@app.command("memory-report")
def memory_report(
    results: Optional[Path] = typer.Option(None, "--results", help="compare results dir (default benchmarks/results)"),
    apply: bool = typer.Option(False, "--apply", help="Write fitted workspace/margin to ~/.rigtune/memory-model.json"),
    all_machines: bool = typer.Option(False, "--all", help="Include profiles/results from other hardware hashes"),
) -> None:
    """Planner prediction vs measured peak memory across cached profiles and compare results."""
    from rigtune import cache as profile_cache
    from rigtune import memcal
    from rigtune.bench.report import load_results
    from rigtune.hardware import hardware_hash, probe as _probe
    from rigtune.models import TrialResult

    hw = _probe()
    hh = hardware_hash(hw)
    obs = []
    for _, p in profile_cache.list_profiles():
        if all_machines or p.hardware_hash == hh:
            obs += memcal.observations_from_trials(p.calibration_table, p.hardware_hash)
    for r in load_results(results):
        if all_machines or r.hardware_hash == hh:
            trials = [TrialResult(config=row.config, stage=row.label, metrics=row.metrics, launched=row.ok or row.error is None,
                                  error=row.error, memory=row.memory) for row in r.rows if row.memory is not None]
            obs += memcal.observations_from_trials(trials, r.hardware_hash)
    cals = memcal.analyse(obs)
    console.print(memcal.render_markdown(cals, hardware=None if all_machines else (hw.gpu.name if hw.gpu else hw.cpu.model_name)))
    if apply:
        if all_machines:
            err.print("[red]--apply needs this machine's observations only; drop --all[/]")
            raise typer.Exit(2)
        path = memcal.save_overrides(hh, cals)
        console.print(f"[green]wrote {path}[/]; the planner now uses these constants for hardware {hh}")


@app.command()
def profiles(
    trace: Optional[str] = typer.Option(None, "--trace", help="Draw the search behind one profile: part of a "
                                                             "cached profile's model id, or a path to a profile JSON"),
) -> None:
    """List cached profiles, or draw the search behind one."""
    from rigtune import cache as profile_cache

    if trace is not None:
        _trace(trace)
        return
    rows = profile_cache.list_profiles()
    if not rows:
        console.print(f"no profiles under {profile_cache.profiles_dir()}")
        return
    t = Table(title=str(profile_cache.profiles_dir()))
    for col in ("hardware", "model", "objective", "workload", "backend", "config", "trials", "created"):
        t.add_column(col)
    import datetime as dt

    for path, p in rows:
        kind = " (pulled)" if profile_cache.pulled_from(p) else ""
        t.add_row(p.hardware_hash, p.model_id, p.objective + kind, p.workload, f"{p.backend} {p.backend_version or ''}",
                  p.config.key(), str(len(p.calibration_table)),
                  dt.datetime.fromtimestamp(p.created_at).strftime("%Y-%m-%d %H:%M"))
    console.print(t)


@app.command()
def explain(
    which: str = typer.Argument(..., help="A profile JSON, or part of a cached profile's model id"),
    traffic_mix: Optional[str] = EXPLAIN_MIX_OPT,
) -> None:
    """Say again what a calibration did with the command it started from (`rigtune vllm serve ...`, or --seed): the
    pick against the command, each setting changed, what was kept and what was never tuned. For a --layout
    calibration, also each layout's tok/s at each level of users and where another beat the pick. Launches nothing."""
    from rigtune.explain import explain as explain_lines
    from rigtune.explain import explain_layout

    if Path(which).is_file():
        found = [(Path(which), _find_profile(which))]
    else:  # a model may have several cached profiles: one calibrated from a command, then one with layouts
        found = _profiles_named(which)
    mix = _traffic_mix(traffic_mix)
    told = [(path, pr, explain_lines(pr), explain_layout(pr, mix)) for path, pr in found]
    path, p, lines, layouts = next((t for t in told if t[2]), None) or next((t for t in told if t[3]), told[0])
    others = [str(t[0]) for t in told if t[3] and t[1] is not p and t[1].model_id == p.model_id]
    if not layouts and others:  # the command's profile is the one meant; say where its layouts were measured
        import shlex

        layouts = [f"layouts were measured in another cached profile: rigtune explain {shlex.quote(others[0])}"
                   + (f" --traffic-mix {shlex.quote(traffic_mix)}" if traffic_mix else "")]
    elif not layouts and mix is not None:  # say why nothing is weighed, as serve does
        layouts = [f"traffic mix {traffic_mix}: this profile measured no layout (--layout) to weigh over it"]
    # what the machine did to its measurements; for a pulled profile, where it came from and what it was beside
    doctors = [n for n in p.notes if n.startswith(("doctor: ", "doctor (", "pulled from ",
                                                   "measured on this machine "))]
    if not lines and not layouts and not doctors:
        err.print("[yellow]that profile was not calibrated from a command (rigtune vllm serve ..., or --seed), "
                  "measured no multi-GPU layout (--layout), and the doctor found nothing[/]")
        raise typer.Exit(2)
    _print_field("pick", p.config.key() + (f" x{p.replicas}" if p.replicas > 1 else ""))
    _print_field("launch", " ".join(p.launch_args))
    _print_explanation(lines)
    for line in layouts:
        console.print(line, markup=False, highlight=False, soft_wrap=True)
    for line in doctors:
        console.print(line, markup=False, highlight=False, soft_wrap=True)


@app.command()
def tradeoffs(
    which: str = typer.Argument(..., help="A profile JSON, or part of a cached profile's model id"),
    objective: Optional[str] = typer.Option(None, "--objective", callback=_objective,
                                            help="Re-score under this preset instead of the profile's own goal"),
    optimise: Optional[str] = OPTIMISE_OPT,
    limit: Optional[List[str]] = LIMIT_OPT,
    gpu_hourly_usd: Optional[float] = GPU_PRICE_OPT,
    kwh_usd: Optional[float] = ENERGY_PRICE_OPT,
) -> None:
    """Show what a profile's limits cost, from its recorded trials, under its own goal or another one stated
    here (prices alone add a $/Mtok column). Launches nothing and changes no profile."""
    from rigtune.goals import GoalError, rescore_goal
    from rigtune.tradeoff import profile_constraints, to_lines, tradeoffs as trade_offs

    p = _find_profile(which)
    if not p.calibration_table:
        err.print("[yellow]that profile has no calibration table: it was served without a search[/]")
        raise typer.Exit(2)
    own = profile_constraints(p)
    try:
        goal, cons, prices, note = rescore_goal(p.objective, own, objective, optimise, limit or [],
                                                gpu_hourly_usd, kwh_usd)
    except GoalError as exc:
        raise typer.BadParameter(str(exc), param_hint="--optimise/--limit") from None
    gate = [n for n in p.notes if n.startswith("accuracy gate: refusing")]
    same = (goal, cons) == (p.objective, own)
    t = trade_offs(p.calibration_table, goal, cons, accuracy=gate, prices=prices,
                   winner=_winner_key(p) if same else None)
    if note:
        t.notes.insert(0, note)
    console.print("\n".join(to_lines(t)), markup=False, highlight=False, soft_wrap=True)


def _is_loopback(host: str) -> bool:
    """True for an address only this machine can reach."""
    import ipaddress

    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # a hostname, which may well resolve to an address other machines reach


@app.command()
def serve(
    model: str,
    objective: Optional[str] = typer.Option(None, "--objective", callback=_objective, help=OBJECTIVE_HELP),
    optimise: Optional[str] = OPTIMISE_OPT,
    limit: Optional[List[str]] = LIMIT_OPT,
    gpu_hourly_usd: Optional[float] = GPU_PRICE_OPT,
    kwh_usd: Optional[float] = ENERGY_PRICE_OPT,
    workload: str = WORKLOAD_OPT,
    workload_file: Optional[Path] = WORKLOAD_FILE_OPT,
    sessions: bool = SESSIONS_OPT,
    session_pool: Optional[int] = SESSION_POOL_OPT,
    session_turns: Optional[int] = SESSION_TURNS_OPT,
    max_prompt_tokens: Optional[int] = MAX_PROMPT_OPT,
    overload: Optional[float] = OVERLOAD_OPT,
    history: Optional[str] = HISTORY_OPT,
    session_system: Optional[Path] = SESSION_SYSTEM_OPT,
    port: int = typer.Option(8000, "--port"),
    host: str = typer.Option("127.0.0.1", "--host", envvar=["RIGTUNE_HOST", "POLYSERVE_HOST"],
                             help="Address to listen on. The default is this machine only; 0.0.0.0 exposes the "
                                  "server, which has no authentication, to every network it can reach"),
    backend: Optional[str] = typer.Option(None, "--backend", help="Force a backend by name"),
    skip_calibration: bool = typer.Option(False, "--skip-calibration", "--as-is",
                                          help="Serve without calibrating: the --seed command as given (rigtune "
                                               "only supervises it), else the backend's defaults"),
    ttft_ceiling: Optional[float] = TTFT_OPT,
    ttft_percentile: int = TTFT_PCT_OPT,
    tok_s_floor: Optional[float] = typer.Option(None, help="latency/efficiency: absolute tok/s floor"),
    power: str = POWER_OPT,
    tpot_ceiling: Optional[float] = TPOT_OPT,
    phases: str = PHASES_OPT,
    kv_connector: str = KV_OPT,
    quant: str = QUANT_OPT,
    kv_quant: str = KVQ_OPT,
    speculative: str = SPEC_OPT,
    drafts: str = DRAFTS_OPT,
    draft: Optional[str] = DRAFT_OPT,
    kernel: Optional[str] = KERNEL_OPT,
    tune_kernels: Optional[int] = TUNE_KERNELS_OPT,
    hub: str = HUB_OPT,
    prefix_cache: str = PREFIX_OPT,
    layout: str = LAYOUT_OPT,
    combine: str = COMBINE_OPT,
    confirm: str = CONFIRM_OPT,
    confirm_rounds: int = CONFIRM_ROUNDS_OPT,
    min_requests: Optional[int] = MIN_REQUESTS_OPT,
    strict_constraints: bool = STRICT_OPT,
    all_levels: bool = ALL_LEVELS_OPT,
    explore: str = EXPLORE_OPT,
    budget: Optional[str] = BUDGET_OPT,
    fast: bool = FAST_OPT,
    text_only: bool = TEXT_ONLY_OPT,
    quality_probe: str = QUALITY_OPT,
    report_reuse: bool = REPORT_REUSE_OPT,
    kv_tier: str = KV_TIER_OPT,
    seed: Optional[str] = SEED_OPT,
    keep: Optional[str] = KEEP_OPT,
    eval_set: Optional[str] = EVAL_SET_OPT,
    max_accuracy_loss: float = MAX_LOSS_OPT,
    eval_items: int = EVAL_ITEMS_OPT,
    eval_attempts: int = EVAL_ATTEMPTS_OPT,
    arrival_rate: Optional[str] = RATE_OPT,
    rate_check: str = RATE_CHECK_OPT,
    max_in_flight: Optional[str] = typer.Option(
        None, "--max-in-flight", callback=_in_flight,
        help="Serve at most N inference requests at once, or `measured`: the busiest level the pick met its "
             "constraints at, capped by the engines' batch. Off by default"),
    queue: Optional[int] = typer.Option(None, "--queue", min=0,
                                        help="With --max-in-flight: requests that may wait for a slot before "
                                             "429 (default twice the limit)"),
    queue_timeout: float = typer.Option(30.0, "--queue-timeout",
                                        help="With --max-in-flight: seconds a queued request waits before 429"),
    queue_order: str = typer.Option(
        "priority", "--queue-order",
        help="With --max-in-flight: serve the queue by class (`priority`: a request continuing a conversation first, "
             "one marked X-Rigtune-Priority: background last) or in arrival order (`fifo`)"),
    background_share: float = typer.Option(
        0.5, "--background-share",
        help="With --max-in-flight and --queue-order priority: the share of its slots that requests marked "
             "X-Rigtune-Priority: background may hold at once"),
    routing: str = typer.Option(
        "balanced", "--routing", callback=_routing,
        help="Replicas only. `balanced`: no engine gets far ahead of the others. `sticky`: keep a conversation on the "
             "engine that holds its history through more extra load, for long conversations with waits between "
             "requests, such as coding agents (simulated, not yet measured on a GPU)"),
    idle_timeout: Optional[float] = typer.Option(None, "--idle-timeout",
                                                 help="Close a stream that sends nothing for this many seconds, "
                                                      "with an SSE error event. Off by default"),
    max_body_mb: Optional[float] = typer.Option(None, "--max-body-mb",
                                                help="Refuse request bodies over this many MiB with 413. Off by "
                                                     "default"),
    body_timeout: Optional[float] = typer.Option(None, "--body-timeout",
                                                 help="Refuse with 408 a request body that takes longer than this "
                                                      "many seconds to arrive. Off by default"),
    api_key_env: str = typer.Option("RIGTUNE_API_KEY", "--api-key-env",
                                    help="Environment variable holding a bearer API key; when it is set, every "
                                         "route but /health requires it"),
    require_api_key: bool = typer.Option(False, "--require-api-key",
                                         help="Refuse to start unless the API key variable is set"),
    profile_file: Optional[Path] = typer.Option(
        None, "--profile", exists=True, dir_okay=False,
        help="Serve this profile's pick, calibrated on this or another machine with the same GPU, instead of the "
             "cached one; nothing is calibrated, and the calibration options are not used"),
    traffic_mix: Optional[str] = TRAFFIC_MIX_OPT,
    spillover_endpoint: Optional[str] = typer.Option(
        None, "--spillover-endpoint",
        help="Send the POST /v1/* requests that find every local slot taken to this OpenAI-compatible API instead "
             "of queueing them: URL or URL@MODEL (the model name the remote API serves). A request with the header "
             "X-Rigtune-Policy: local-only is never sent there. With replicas or disaggregated engines the local "
             "limit counts the requests on all of them"),
    spillover_key_env: Optional[str] = typer.Option(
        None, "--spillover-key-env",
        help="Environment variable holding the remote API's bearer key (never taken on the command line)"),
    spillover_price: Optional[str] = typer.Option(
        None, "--spillover-price",
        help="The remote API's USD per 1M input,output tokens (e.g. 0.50,1.50), to report what spilled requests "
             "cost at /rigtune/hybrid"),
    spillover_omit: Optional[str] = typer.Option(
        None, "--spillover-omit",
        help="Top-level request fields to leave out of spilled requests, comma-separated, for a remote that refuses "
             "them (e.g. temperature: newer Claude models take only the default); the local engine still gets them"),
    spillover_set: Optional[List[str]] = typer.Option(
        None, "--spillover-set",
        help="FIELD=JSON to set in spilled requests (repeatable), e.g. thinking='{\"type\": \"disabled\"}' in bash "
             "or zsh, 'thinking={\\\"type\\\": \\\"disabled\\\"}' in Windows PowerShell 5.1; the local engine never "
             "sees it. Values are on the command line, where other users of the machine can read them: no secrets"),
    spillover_max_local: Optional[str] = typer.Option(
        None, "--spillover-max-local", callback=_in_flight,
        help="Local requests in flight before spilling: a whole number, or 'measured' (the default: the busiest "
             "load the pick was measured to serve within its limits, Profile.served_concurrency)"),
    trust_remote_code: bool = TRUST_REMOTE_CODE_OPT,
) -> None:
    """Discover hardware, calibrate once (cached), then serve an OpenAI-compatible API."""
    import dataclasses
    import os

    import uvicorn

    from rigtune import cache as profile_cache
    from rigtune.backends import get_backend
    from rigtune.pipeline import resolve_profile
    from rigtune.serve import Supervisor, create_app
    from rigtune.serve.limits import ServingLimits, ServingMiddleware, measured_in_flight

    if text_only:
        _check_text_only(backend, layout, phases, seed, skip_calibration)
    if fast and profile_file is not None:
        raise typer.BadParameter("--profile bypasses calibration. Leave out --fast", param_hint="--fast")
    spillover_target = None
    if spillover_endpoint:
        from rigtune.serve.hybrid import parse_body_edits, parse_spillover

        try:
            parse_body_edits(spillover_omit, spillover_set)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--spillover-omit/--spillover-set") from None
        try:
            spillover_target = parse_spillover(spillover_endpoint, key_env=spillover_key_env, price=spillover_price,
                                               omit=spillover_omit, set_fields=spillover_set)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--spillover-endpoint") from None
        if max_in_flight is not None:
            raise typer.BadParameter("--max-in-flight holds requests back before they reach the proxy, so none would "
                                     "spill; with --spillover-endpoint the local limit is --spillover-max-local",
                                     param_hint="--max-in-flight")
    elif (spillover_key_env is not None or spillover_price is not None or spillover_max_local is not None
          or spillover_omit is not None or spillover_set):
        raise typer.BadParameter("--spillover-key-env, --spillover-price, --spillover-omit, --spillover-set and "
                                 "--spillover-max-local need --spillover-endpoint", param_hint="--spillover-endpoint")

    mix = _traffic_mix(traffic_mix)  # checked before an hour of calibration, not after
    if mix is not None and profile_file is None and layout == "single":
        raise typer.BadParameter("it picks among the layouts a --layout calibration measures: add --layout auto (or "
                                 "tp, replicas), or serve such a profile with --profile", param_hint="--traffic-mix")
    api_key = os.environ.get(api_key_env) or None
    if require_api_key and not api_key:
        raise typer.BadParameter(f"environment variable {api_key_env} is empty or unset", param_hint="--api-key-env")
    if max_body_mb is not None and not (math.isfinite(max_body_mb) and max_body_mb > 0):
        raise typer.BadParameter(f"{max_body_mb} is not a size above 0 MiB; leave it out for no cap",
                                 param_hint="--max-body-mb")
    try:  # checked before an hour of calibration, not after
        limits = ServingLimits(
            max_in_flight=1 if max_in_flight == "measured" else (int(max_in_flight) if max_in_flight else None),
            queue=queue, queue_timeout=queue_timeout, idle_timeout=idle_timeout,
            max_body_bytes=int(max_body_mb * 2**20) if max_body_mb is not None else None,
            body_timeout=body_timeout, api_key=api_key, order=queue_order.strip().lower(),
            background_share=background_share)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    wl = _workload(workload, workload_file, sessions, session_pool, session_turns, history, session_system,
                   max_prompt_tokens)
    wl = _overload(wl, overload)
    if mix is not None and profile_file is None and set(mix) - set(wl.concurrencies):
        raise typer.BadParameter(f"levels {', '.join(str(n) for n in sorted(set(mix) - set(wl.concurrencies)))} "
                                 f"are not measured by this workload ({', '.join(map(str, wl.concurrencies))} users)",
                                 param_hint="--traffic-mix")
    # With --spillover-endpoint the GPU's price also prices the hybrid report, so it may be given for that alone;
    # calibration's goal sees it only when it names cost_per_mtok.
    names_cost = (optimise or "").strip().lower() == "cost_per_mtok" or any(
        "cost_per_mtok" in x.lower() for x in (limit or []))
    if spillover_endpoint is not None and gpu_hourly_usd is not None and not names_cost and not (
            math.isfinite(gpu_hourly_usd) and gpu_hourly_usd > 0):
        raise typer.BadParameter("--gpu-hourly-usd is a price above 0", param_hint="--gpu-hourly-usd")
    objective, cons, ttft_percentile, max_accuracy_loss = _goal(
        objective, optimise, limit, ttft_ceiling, ttft_percentile, tok_s_floor, tpot_ceiling, wl, arrival_rate,
        strict_constraints, eval_set, max_accuracy_loss,
        gpu_hourly_usd if names_cost or spillover_endpoint is None else None, kwh_usd)
    _check_rate(objective, arrival_rate)
    _check_kv_tier(kv_tier, wl)
    _check_min_requests(min_requests, wl)
    # A --seed command that already says --trust-remote-code (the prefix form) has opted in itself.
    trust_remote_code = trust_remote_code or _seed_trusts_remote_code(seed)
    spec = ModelSpec(hf_id=model, trust_remote_code=trust_remote_code)
    # this machine's own profile, from its cache, with the code trusted as serving it by name would trust it
    own_trusting = profile_file is not None and trust_remote_code and profile_cache.in_cache(profile_file)
    if profile_file is not None:
        profile = _portable_profile(profile_file, model, check=mix is None,  # with a mix: the layout it serves
                                    own_trusting=own_trusting)
    else:
        view = _search_view(objective, cons)
        profile = _calibrating(view, resolve_profile, spec, objective, force_backend=backend,
                               skip_calibration=skip_calibration,
                               workload=wl, constraints=cons,
                               progress=view.progress, on_stage=view.on_stage,
                               power_mode=power, phases=phases, kv_connector=kv_connector,
                               options=_opts(quant, kv_quant, speculative, prefix_cache, combine, budget,
                                             ttft_percentile, confirm, all_levels, explore, quality_probe,
                                             eval_set=eval_set, max_accuracy_loss=max_accuracy_loss,
                                             eval_items=eval_items, eval_attempts=eval_attempts,
                                             report_reuse=report_reuse, kv_tier=kv_tier, seed=seed, keep=keep, arrival_rate=arrival_rate,
                                             rate_check=rate_check, confirm_rounds=confirm_rounds,
                                             min_requests=min_requests, drafts=drafts, draft=draft, hub=hub,
                                             kernel=kernel, fast=fast, text_only=text_only,
                                             tune_kernels=tune_kernels), layout=layout)
        view.stop()
    if mix is not None:
        profile = _for_traffic_mix(profile, mix)
        if profile_file is not None:  # what this machine must hold is the layout served, not calibration's pick
            _check_portable(profile, own_trusting)
    if text_only and (not profile.config.text_only or profile.options.get("text_only") != "on"):
        raise typer.BadParameter("requires a profile calibrated with --text-only", param_hint="--profile")
    _prepare_replay(profile)
    _print_profile(profile)
    if profile.prepared is None:
        err.print("[red]profile has no prepared model; run `rigtune recalibrate`[/]")
        raise typer.Exit(2)
    # A session profile was calibrated, and its launch_args recorded, with the engine reporting cached tokens.
    be = get_backend(profile.backend, report_reuse=bool(profile.workload_spec.get("sessions"))
                     or profile.options.get("reuse") == "on")
    be.materialize(profile.prepared, [profile.config.quant])  # no-op if already on disk
    max_local: Optional[int] = None
    from rigtune.calibrate.objectives import gpus_of

    # --gpu-hourly-usd is one GPU's price: the hybrid report prices every GPU the profile runs on.
    local_gpus_hourly_usd = None if gpu_hourly_usd is None else gpu_hourly_usd * gpus_of(profile)
    if spillover_target is not None:
        max_local = (measured_in_flight(profile) if spillover_max_local in (None, "measured")
                     else int(spillover_max_local))
        err.print(f"[dim]hybrid spillover: up to {max_local} requests in flight locally"
                  + (f" over {len(profile.disagg.decode_pool)} decode engines"
                     if profile.disagg is not None and len(profile.disagg.decode_pool) > 1
                     else f" over {profile.replicas} replicas" if profile.disagg is None and profile.replicas > 1
                     else "")
                  + f", the rest to {spillover_target.safe_url}"
                  + ("" if spillover_target.model_name else " (with the model name the client sends)")
                  + (f"; spilled requests leave out {', '.join(spillover_target.omit_fields)}"
                     if spillover_target.omit_fields else "")
                  + (f"; spilled requests set {', '.join(n for n, _ in spillover_target.set_fields)}"
                     if spillover_target.set_fields else "") + "[/]")
    if routing != "balanced" and (profile.disagg is not None or profile.replicas <= 1):
        err.print(f"[yellow]--routing {routing} changes nothing here: it chooses between replicas, and this profile "
                  "serves " + ("disaggregated engines" if profile.disagg is not None else "one engine") + "[/]")
    if profile.disagg is not None:
        from rigtune.disagg import DisaggSupervisor, create_pd_app

        sup = DisaggSupervisor(be, profile.disagg, profile.prepared, log_dir=profile_cache.logs_dir() / spec.safe_id,
                               power=_power_controller(profile))
        err.print(f"[dim]starting prefill engines on GPUs {profile.disagg.prefill_pool} and decode engines on GPUs "
                  f"{profile.disagg.decode_pool} ...[/]")
        sup.start()
        app_ = create_pd_app(lambda: sup.prefill_urls, lambda: sup.decode_urls, profile=profile, status_fn=sup.status,
                             spillover=spillover_target, max_local_in_flight=max_local,
                             gpu_hourly_usd=local_gpus_hourly_usd)
        upstream = f"prefill {', '.join(sup.prefill_urls)}, decode {', '.join(sup.decode_urls)}"
    elif profile.replicas > 1:
        from rigtune.layout import ReplicaSupervisor, create_lb_app

        gpus = [g.index for g in profile.hardware.gpus
                if g.vendor == "nvidia"][: profile.replicas * max(1, profile.config.tp)]
        sup = ReplicaSupervisor(be, profile.config, profile.prepared, gpus, log_dir=profile_cache.logs_dir() / spec.safe_id)
        err.print(f"[dim]starting {len(sup.groups)} {profile.backend} replicas on GPUs "
                  f"{sup.groups if profile.config.tp > 1 else sup.gpus} ...[/]")
        sup.start()
        app_ = create_lb_app(sup.urls, profile=profile, status_fn=sup.status, spillover=spillover_target,
                             max_local_in_flight=max_local, gpu_hourly_usd=local_gpus_hourly_usd, routing=routing)
        upstream = ", ".join(sup.urls)
    else:
        sup = Supervisor(be, profile.config, profile.prepared,
                         log_path=profile_cache.logs_dir() / spec.safe_id / "serve.log",
                         power=_power_controller(profile))
        err.print(f"[dim]starting {profile.backend} ...[/]")
        sup.start()
        from rigtune.drift import TrafficWatch

        app_ = create_app(sup.base_url, profile=profile, status_fn=sup.status,
                          watch=TrafficWatch(profile.workload_spec),
                          spillover=spillover_target, max_local_in_flight=max_local,
                          gpu_hourly_usd=local_gpus_hourly_usd)
        upstream = sup.base_url

    if max_in_flight == "measured":
        limits = dataclasses.replace(limits, max_in_flight=measured_in_flight(profile))
    if limits.active:  # none asked for: the app is served exactly as it was before these limits existed
        app_.add_middleware(ServingMiddleware, limits=limits)
        err.print("[dim]serving limits: " + "; ".join(limits.describe()) + "[/]")

    def _shutdown(*_: object) -> None:
        sup.stop()

    signal.signal(signal.SIGTERM, lambda *_: (_shutdown(), sys.exit(0)))
    console.print(f"[bold green]rigtune listening on http://{host}:{port}/v1[/]  "
                  f"(backend {profile.backend} on {upstream})")
    if not _is_loopback(host) and not api_key:
        err.print(f"[yellow]{host} is reachable from other machines, and no API key is set: anyone "
                  f"who can reach port {port} can use the model and read /rigtune/profile. Set "
                  f"{api_key_env}, put an authenticating proxy in front of it, or pass --host 127.0.0.1.[/]")
    try:
        uvicorn.run(app_, host=host, port=port, log_level="warning")
    finally:
        _shutdown()


# --------------------------------------------------------------------------- power control

power_app = typer.Typer(help="GPU power cap and clock lock used by --power (needs root).", no_args_is_help=True)
app.add_typer(power_app, name="power")


@power_app.command("status")
def power_status() -> None:
    """Show what this GPU allows: power limit range, supported clocks, and whether control is permitted."""
    from rigtune import power as P
    from rigtune.hardware import probe as _probe

    hw = _probe()
    if hw.gpu is None:
        err.print("[red]no visible GPU; power tuning needs an NVIDIA GPU[/]")
        raise typer.Exit(1)
    try:
        caps = P.controller_for(hw.gpu.index).capabilities()
    except P.PowerControlUnavailable as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    console.print(f"[bold]GPU {caps.gpu_index}[/]: {hw.gpu.name}")
    console.print(f"power limit: default {caps.power_limit_default_w} W, current {caps.power_limit_current_w} W, "
                  f"allowed {caps.power_limit_min_w}-{caps.power_limit_max_w} W")
    if caps.sm_clocks_mhz:
        console.print(f"SM clocks: {caps.sm_clocks_mhz[-1]}-{caps.sm_clocks_mhz[0]} MHz "
                      f"({len(caps.sm_clocks_mhz)} steps), max {caps.sm_clock_max_mhz} MHz")
    for knob, ok in (("cap", caps.can_cap), ("clock", caps.can_lock)):
        why = "" if ok else f"  ({caps.reasons.get(knob, 'unknown')})"
        console.print(f"{'power capping' if knob == 'cap' else 'clock locking'}: "
                      f"{'[green]permitted[/]' if ok else '[red]not permitted[/]'}{why}")
    trying = [p.label() for p in P.candidate_points(caps, "both") if not p.is_default]
    console.print(f"--power both would try: {', '.join(trying) if trying else 'nothing'}")
    if P.pending_restore():
        err.print("[yellow]a previous run left a power change behind; run `rigtune power reset`[/]")


@power_app.command("reset")
def power_reset(gpu: Optional[int] = typer.Option(None, "--gpu", help="GPU index (default: the recorded one)")) -> None:
    """Undo a power cap or clock lock left behind by a crashed run."""
    from rigtune import power as P

    try:
        state = P.reset_from_file(gpu)
    except P.PowerControlUnavailable as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    if state:
        console.print(f"restored GPU {state.get('gpu_index')} power limit to {int(state['power_limit_mw']) // 1000} W "
                      "and unlocked clocks")
    else:
        console.print("no recorded change; unlocked clocks anyway")


# --------------------------------------------------------------------------- bundles

bundle_app = typer.Typer(help="Carry a calibrated pick, and the caches that start it warm, to another machine with "
                              "the same GPU.", no_args_is_help=True)
app.add_typer(bundle_app, name="bundle")


@bundle_app.command("export")
def bundle_export(
    which: str = typer.Argument(..., help="A profile JSON, or part of a cached profile's model id"),
    out: Path = typer.Option(..., "--out", help="The bundle to write: .tar, or .tar.gz to compress it"),
) -> None:
    """Write a profile and rigtune's kernel cache (Triton's kernels, vLLM's compile caches, FlashInfer's kernels)
    to one file, with a manifest of what it is for and every file's sha256. Compiled caches can hold this machine's
    paths: a bundle is meant for machines you control."""
    from rigtune import bundle as bd
    from rigtune import cache

    profile = _find_profile(which)
    if source := cache.pulled_from(profile):
        err.print(f"this pick is somebody else's published set-up, {source}; the bundle carries it as it is",
                  style="yellow", markup=False, soft_wrap=True)
    try:
        manifest = bd.export(profile, out)
    except (bd.BundleError, OSError) as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2)
    console.print(f"wrote {out}: {profile.model_id}, {profile.backend} {profile.backend_version}, "
                  f"{len(manifest['files'])} cache files ({manifest['cache_bytes'] / 2**20:.0f} MiB)")
    if profile.backend != "vllm":
        err.print(f"[yellow]{profile.backend} launches do not use the kernel cache: the bundle starts it no "
                  f"warmer[/]")


@bundle_app.command("import")
def bundle_import(
    bundle: Path = typer.Argument(..., exists=True, dir_okay=False, help="A bundle from `rigtune bundle export`"),
    profile_out: Optional[Path] = typer.Option(None, "--profile-out",
                                               help="Where to write its profile (default: beside the bundle, "
                                                    "<name>.profile.json)"),
) -> None:
    """Check a bundle against this machine, as `serve --profile` checks a profile, then add its caches to rigtune's
    kernel cache (never over a file already there) and write its profile out to serve."""
    from rigtune import bundle as bd
    from rigtune.hardware import probe

    try:
        res = bd.import_(bundle, probe())
    except (bd.BundleError, OSError) as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2)
    for w in res.warnings:
        err.print(f"[yellow]{w}[/]")
    if res.refusals:
        for r in res.refusals:
            err.print(f"[red]not imported: {r}[/]")
        raise typer.Exit(2)
    stem = bundle.name
    for suf in (".tar.gz", ".tgz", ".tar"):
        if stem.endswith(suf) and len(stem) > len(suf):
            stem = stem[:-len(suf)]
            break
    dest = profile_out or bundle.with_name(f"{stem}.profile.json")
    dest.write_text(res.profile.model_dump_json(indent=1), encoding="utf-8")
    console.print(f"kernel cache: {res.written} files added, {res.kept} already there; profile written to {dest}")
    console.print(f"serve it with: rigtune serve {res.profile.model_id} --profile {dest}", markup=False)


# --------------------------------------------------------------------------- trial ledger

recipes_app = typer.Typer(help="Your own server commands measured on your own jobs: which one wins which.",
                          no_args_is_help=True)
app.add_typer(recipes_app, name="recipes")


@recipes_app.callback()
def _recipes() -> None:
    """Your own server commands measured on your own jobs: which one wins which."""


@recipes_app.command("run")
def recipes_run(
    file: Path = typer.Argument(..., help="The recipes file: a JSON object of \"jobs\" and \"recipes\""),
    model: Optional[str] = typer.Argument(None, help="Hugging Face model id, for commands that say MODEL"),
    repeats: int = typer.Option(3, "--repeats", min=1, help="Runs of every job on each setup, interleaved"),
    check_answers: Optional[str] = typer.Option(
        None, "--check-answers", help="Also grade every setup's answers on gsm8k or a labelled JSONL file; one whose "
                                      "answers may be worse than the first setup's cannot win a job"),
    check_items: int = typer.Option(300, "--check-items", min=0, help="With --check-answers: the first N questions "
                                                                      "(0 = all)"),
    max_accuracy_loss: float = MAX_LOSS_OPT,
    improve: Optional[str] = typer.Option(
        None, "--improve", help="A job: then tune the setup that won it at its busiest load, starting from its command, "
                                "and measure rigtune's version beside the others"),
    improve_budget: str = typer.Option("30m", "--improve-budget", callback=_duration,
                                       help="With --improve: stop tuning after about this long (10m, 1h)"),
    out: Optional[Path] = typer.Option(None, "--out", help="Results file (default recipe-results/FILE-TIME.json)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Check the file and say what would run, and start nothing"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Start each setup once, run every job on it, and print which setup wins which job."""
    _setup_logging(verbose)
    from rich.markup import escape

    from rigtune import recipes as rc

    try:
        jobs, setups = rc.read_file(file, model)
        runs = rc.plan_runs(jobs, repeats, improve)
    except rc.RecipeError as exc:
        err.print(f"[red]{escape(str(exc))}[/]", soft_wrap=True)
        raise typer.Exit(2) from None
    answers = None
    if check_answers:
        from rigtune.bench.answers import RowGrader
        from rigtune.evalset import EvalSetError, load_eval_set

        try:
            asked = load_eval_set(check_answers, check_items)
        except EvalSetError as exc:
            raise typer.BadParameter(str(exc), param_hint="--check-answers") from None
        from rigtune.calibrate.paired import certifies

        if not certifies(0, 0, len(asked.items), max_accuracy_loss / 100):  # every setup but the first would be barred
            raise typer.BadParameter(f"{len(asked.items)} questions cannot show a loss under {max_accuracy_loss:g} "
                                     "points even for identical answers: ask more, or allow a larger loss",
                                     param_hint="--check-items")
        answers = rc.Answers(RowGrader(items=asked.items, set_name=asked.name, sha256=asked.sha256),
                             max_accuracy_loss / 100)
        console.print(f"  answers: {len(asked.items)} questions of {escape(asked.name)} on each setup, against "
                      f"{escape(setups[0].name)}; more than {max_accuracy_loss:g} points worse cannot be ruled out: no win")
    console.print(f"{len(setups)} setups, each started once for {len(runs) * repeats} runs ({repeats} of every job "
                  "and load)")
    for s in setups:
        console.print(f"  {escape(s.name)}: {escape(s.shown)}", soft_wrap=True)
    for r in runs:
        console.print(f"  {escape(r.job.name)} at {r.users} users: {r.workloads[0].n_prompts} "
                      f"{'conversations' if r.workloads[0].sessions else 'requests'} a run, for "
                      f"{_RECIPE_GOAL[r.job.goal]}")
    tuning = next((r for r in runs if r.tune is not None), None)
    if tuning is not None:
        console.print(f"  then the winner of {escape(tuning.job.name)} at {tuning.users} users is tuned, for at most "
                      f"{improve_budget / 60:g} min, "  # type: ignore[operator]
                      + ("on prompts of its own" if tuning.tune_apart else
                         "on the prompts it is measured on: the file has too few for both"))
    for line in rc.warnings_for(setups, runs):
        err.print(f"[yellow]{escape(line)}[/]", soft_wrap=True)
    path = out or Path("recipe-results") / f"{file.stem}-{time.strftime('%Y%m%d-%H%M%S')}.json"

    def taken() -> None:  # it may be the recipes file, a job's prompts, or another run's results
        err.print(f"[red]{escape(str(path))} already exists, and results are never written over a file; "
                  "choose another --out[/]", soft_wrap=True)
        raise typer.Exit(2)

    if path.exists():
        taken()
    if dry_run:
        return
    from rigtune import cache as profile_cache
    from rigtune.hardware import probe as _probe

    hw = _probe()
    try:
        for line in rc.freeze(runs, rc.counter_for(setups[0])):
            err.print(f"[yellow]{escape(line)}[/]", soft_wrap=True)
    except rc.RecipeError as exc:
        err.print(f"[red]{escape(str(exc))}[/]", soft_wrap=True)
        raise typer.Exit(2) from None
    path.parent.mkdir(parents=True, exist_ok=True)
    cells: list = []
    improved: dict = {}

    def text() -> str:
        return json.dumps(rc.record(cells, setups, runs, repeats, hw, answers, improved), indent=1)

    try:
        with open(path, "x", encoding="utf-8") as fh:  # this run's from here on, before an hour is spent on it
            fh.write(text())
    except FileExistsError:
        taken()

    def save(so_far) -> None:
        cells[:] = so_far
        part = path.with_name(path.name + ".part")
        try:  # whole or not at all: a full disk or Ctrl+C leaves the results of the setups before
            part.write_text(text(), encoding="utf-8")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)

    def measure(some, keep) -> None:
        rc.measure(some, runs, [g.index for g in hw.gpus if g.vendor == "nvidia"],
                   log_dir=profile_cache.logs_dir() / "recipes", say=lambda line: console.print(escape(line)),
                   save=lambda so_far: save([*keep, *so_far]), answers=answers)

    stopped = False
    try:
        measure(setups, [])
        if tuning is not None:
            _print_recipes(cells, jobs, repeats, answers)
            mine = _improve_recipe(rc, tuning, setups, cells, answers, hw, improve_budget)
            if mine is not None:
                improved.update(recipe=mine[0].name, improved_from=mine[1], job=tuning.job.name, users=tuning.users,
                                tuned_on="its own prompts" if tuning.tune_apart else "the prompts it is measured on")
                setups.append(mine[0])
                measure([mine[0]], list(cells))
    except KeyboardInterrupt:
        stopped = True
        if cells:
            save(list(cells))  # it may have come while they were being saved
        console.print("interrupted; what was measured before that:")
    if cells:
        if tuning is None or improved or stopped:  # else it is above, and nothing was added to it
            _print_recipes(cells, jobs, repeats, answers)
        if improved:
            mine = setups[-1]
            console.print(f"{escape(mine.name)} is {escape(improved['improved_from'])} as tuned for "
                          f"{escape(tuning.job.name)}: {escape(mine.shown)}", soft_wrap=True)
        console.print(f"results: {path}", soft_wrap=True)
    if stopped:
        raise typer.Exit(130)
    if all(c.error for c in cells):
        raise typer.Exit(1)


def _improve_recipe(rc, tuning, setups, cells, answers, hw, budget_s):
    """(rigtune's version of the setup that won the job, that setup's name), or None, saying why."""
    from rich.markup import escape

    from rigtune.goals import GoalError

    job = tuning.job
    won = next((v.best for v in rc.judge(cells, [job], answers.barred() if answers is not None else None)
                if v.users == tuning.users), None)
    if won is None:
        console.print(f"nothing to improve: no setup won {escape(job.name)} at {tuning.users} users")
        return None
    base = next(s for s in setups if s.name == won)
    name = "rigtune" if all(s.name != "rigtune" for s in setups) else "rigtune-tuned"
    console.print(f"tuning {escape(won)} for {escape(job.name)} at {tuning.users} users")
    try:
        mine = rc.improve(base, tuning, hw, name, budget_s, progress=_progress)
    except KeyboardInterrupt:
        raise
    except (rc.RecipeError, GoalError, RuntimeError, ValueError) as exc:  # the table above stands without it
        err.print(f"[yellow]{escape(rc._scrub(str(exc), base))}[/]", soft_wrap=True)
        return None
    if mine is None:
        console.print(f"rigtune found nothing better than {escape(won)} for {escape(job.name)}")
        return None
    return mine, won


_RECIPE_GOAL = {"tok_s": "the most tokens per second", "tpot_ms": "the fastest stream",
                "ttft_p95_ms": "the quickest first token (p95)", "ttft_p50_ms": "the quickest first token (median)",
                "request_latency_ms": "the quickest whole answer"}


def _print_recipes(cells, jobs, repeats: int, answers=None) -> None:
    """The table of setups against jobs, then the answer in words."""
    from rich.markup import escape

    from rigtune import recipes as rc

    verdicts = rc.judge(cells, jobs, answers.barred() if answers is not None else None)
    at = {(c.setup, c.job, c.users): c for c in cells}
    t = Table(title=f"Median of {repeats} runs; cache and waiting are the highest of them" if repeats > 1
              else "One run each")
    for col in ("job", "users", "setup", "tok/s", "stream tok/s", "first token p50 ms", "p95 ms", "cache peak",
                "waiting peak", "result"):
        t.add_column(col, justify="left" if col in ("job", "setup", "result") else "right", overflow="fold")
    for v in verdicts:
        row = [c for c in cells if (c.job, c.users) == (v.job, v.users)]
        for i, c in enumerate(row):
            def read(metric: str) -> Optional[float]:
                return None if c.error else c.read(metric)

            tpot, cache, waited = read("tpot_ms"), c.pressure("cache_peak"), c.pressure("waiting_peak")
            said = ("[bold green]best[/]" if c.setup == v.best else "tie" if c.setup in v.ties
                    else f"[red]{escape(v.why_not[c.setup])}[/]" if c.setup in v.why_not
                    else f"{rc.behind(c, at[v.best, v.job, v.users], v.metric):.0%} behind")
            failed, sent = c.lost
            if failed and not c.error:
                said += f", {failed} of {sent} requests failed"
            if any(m.client_bound for m in c.runs) and not c.error:
                said += ", held back by rigtune's own load generator"
            t.add_row(escape(v.job) if i == 0 else "", str(v.users) if i == 0 else "", escape(c.setup),
                      _fmt(read("tok_s"), 0), _fmt(1000 / tpot if tpot else None, 1), _fmt(read("ttft_p50_ms"), 0),
                      _fmt(read("ttft_p95_ms"), 0), f"{cache:.0%}" if cache is not None else "",
                      str(int(waited)) if waited is not None else "", said, end_section=i == len(row) - 1)
    console.print(t)
    for v in verdicts:
        where = escape(f"{v.job} at {v.users} users")
        if v.best is None:
            console.print(f"{where}: no setup finished within the job's limits")
        else:
            tied = escape(f", tied with {', '.join(v.ties)}") if v.ties else ""
            console.print(f"{where}: [bold]{escape(v.best)}[/] gives {_RECIPE_GOAL[v.metric]}{tied}")
    if answers is not None:
        for name in answers.order:
            score, (holds, said) = answers.score(name), answers.check(name)
            right = f"{score[0]} of {score[1]} right, " if score else ""
            console.print(f"answers of {escape(name)}: {right}{escape(said)}"
                          + ("" if holds else " [red](cannot win)[/]"), soft_wrap=True)
    for line in rc.saturation(cells, jobs):
        console.print(escape(line))
    for line in rc.repeating(cells):
        console.print(f"[yellow]{escape(line)}[/]")
    single = rc.one_for_all(cells, verdicts)
    if single is not None and len({c.setup for c in cells}) > 1:
        name, worst, where = single
        console.print(f"one setup for everything: [bold]{escape(name)}[/], " + (
            f"at worst {worst:.0%} behind the best ({escape(where)})" if worst >= 0.005 else "the best at every job"))
    if repeats == 1 and len({c.setup for c in cells}) > 1:
        console.print("one run each says nothing of the noise between runs; --repeats 3 does")


# --------------------------------------------------------------------------- set-ups shared on the Hugging Face Hub

# search and push are rigtune.hub.cli's own commands, given every argument as typed (--help too). They are loaded when
# run: importing the hub here would add a second to every other command.
_HUB_ARGS = {"allow_extra_args": True, "ignore_unknown_options": True, "allow_interspersed_args": False}


@app.command(context_settings=_HUB_ARGS, add_help_option=False)
def search(ctx: typer.Context) -> None:
    """Search the Hugging Face Hub for measured rigtune picks."""
    from rigtune.hub.cli import hub_app

    hub_app(["search", *ctx.args], prog_name="rigtune")


@app.command(context_settings=_HUB_ARGS, add_help_option=False)
def push(ctx: typer.Context) -> None:
    """Share a local measured profile on the Hugging Face Hub, after showing every byte and asking."""
    from rigtune.hub.cli import hub_app

    hub_app(["push", *ctx.args], prog_name="rigtune")


@app.command()
def pull(
    ref: str = typer.Argument(..., help="Model id (owner/model) for the best match to this machine, or a pick "
                                        "(owner/repo:tag or owner/repo@commit)"),
    against: Optional[str] = typer.Option(
        None, "--against",
        help="The command you serve with now, such as \"vllm serve MODEL --max-model-len 32768\": the pick is measured "
             "beside it. Without it, beside the engine's stock set-up"),
    check_only: bool = typer.Option(False, "--check-only",
                                    help="Say whether the pick could run here, and start nothing"),
    repeats: int = typer.Option(2, "--repeats", min=2, help="Runs of each, interleaved"),
    workload: str = WORKLOAD_OPT,
    workload_file: Optional[Path] = WORKLOAD_FILE_OPT,
    sessions: bool = SESSIONS_OPT,
    session_pool: Optional[int] = SESSION_POOL_OPT,
    session_turns: Optional[int] = SESSION_TURNS_OPT,
    history: Optional[str] = HISTORY_OPT,
    session_system: Optional[Path] = SESSION_SYSTEM_OPT,
    max_prompt_tokens: Optional[int] = MAX_PROMPT_OPT,
    objective: Optional[str] = typer.Option(None, "--objective", callback=_objective, help=OBJECTIVE_HELP),
    optimise: Optional[str] = OPTIMISE_OPT,
    limit: Optional[List[str]] = LIMIT_OPT,
    ttft_ceiling: Optional[float] = TTFT_OPT,
    ttft_percentile: int = TTFT_PCT_OPT,
    tpot_ceiling: Optional[float] = TPOT_OPT,
    allow_third_party_draft: bool = typer.Option(
        False, "--allow-third-party-draft",
        help="Accept a pick whose speculative draft model comes from an unknown third-party publisher"),
    output: Optional[Path] = typer.Option(None, "--output", "-o",
                                          help="Also save the published entry as it was pulled"),
) -> None:
    """Measure a set-up somebody published beside your own command, and keep it only if it wins here.

    Nothing is served and nothing is uploaded. Exit status 1 when the pick is refused or not recommended."""
    from rich.text import Text

    from rigtune import hardware
    from rigtune import pulled as pl
    from rigtune.hub import cli as hub_cli
    from rigtune.hub import ops
    from rigtune.hub.entry import HubError
    from rigtune.pipeline import SearchOptions, check_goal_measurable

    def say(line: str, style: str = "") -> None:  # an entry's words are text, never markup, and never wrapped
        console.print(Text(line, style=style), soft_wrap=True)

    def fail(why: str) -> None:
        err.print(Text(why, style="red"), soft_wrap=True)
        raise typer.Exit(1)

    wl = _workload(workload, workload_file, sessions, session_pool, session_turns, history, session_system,
                   max_prompt_tokens)
    objective, cons, _, _ = _goal(objective, optimise, limit, ttft_ceiling, ttft_percentile, None, tpot_ceiling, wl,
                                  None, False)
    if why := pl.goal_problem(objective, cons):
        raise typer.BadParameter(why, param_hint="--objective/--optimise")
    if against and (why := pl.against_problem(against)):
        raise typer.BadParameter(why, param_hint="--against")
    hw = hardware.probe()
    try:
        check_goal_measurable(objective, cons, SearchOptions(), hw)
        found = ops.pull(ref, hw, hub_cli._default_hub(), allow_third_party_draft=allow_third_party_draft)
        for line in pl.facts(found):
            say(line)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(found.raw_bytes)
            say(f"saved:    {output}")
        ready = pl.check(found, hw, wl, objective, against)
        for note in ready.notes:
            say(f"your command: {note}", "dim")
        if check_only:
            pl.forget_tables(ready.stored_tables)  # kept only by a pull that goes on to measure
            say("The pick passed every check a launch here would make. Nothing was started; leave out --check-only to "
                "measure it.")
            return
        say(f"measuring the pick beside {ready.rival_name} on workload {wl.name}: {pl.estimate_line(ready, repeats)}")
        pl.download(ready)
        started = time.monotonic()

        def progress(label: str, row) -> None:
            if row is None:
                err.print(Text(f"measuring {'the pick' if label == 'rigtune' else ready.rival_name} ...", style="dim"))

        result = pl.measure(ready, cons, repeats, progress)
        won, said = pl.outcome(ready, result, repeats)
    except pl.PullRefused as exc:
        fail(f"not measured here: {exc}")
    except (HubError, ValueError) as exc:
        fail(f"error: {exc}")
    for line in said:
        say(line)
    if not won:
        pl.forget_tables(ready.stored_tables)  # a pick that is not saved needs no table here
        raise typer.Exit(1)
    path = pl.save(ready, result, cons, repeats, time.monotonic() - started)
    say(f"saved {path}; nothing is served until you run")
    say(f"  {pl.serve_command(ready.profile, path)}")


ledger_app = typer.Typer(help="The trial ledger: every calibration trial, kept under rigtune's home.",
                         no_args_is_help=True)
app.add_typer(ledger_app, name="ledger")


def _ledger_root() -> Path:
    from rigtune import ledger as lg

    base = lg.root()
    if base is None:
        err.print("[yellow]the trial ledger is off (RIGTUNE_LEDGER=off)[/]")
        raise typer.Exit(2)
    return base


@ledger_app.command("show")
def ledger_show(
    model: Optional[str] = typer.Option(None, "--model", help="Only calibrations of models whose id contains this"),
    calibration: Optional[str] = typer.Option(None, "--calibration",
                                              help="One calibration's trials: its id, or its first 6+ characters"),
) -> None:
    """List the calibrations in the ledger, or one calibration's trials. Paths are cut to their last part."""
    from rigtune import ledger as lg

    base = _ledger_root()
    if calibration is not None:
        try:
            cal = lg.find(calibration, base)
        except lg.LedgerError as exc:
            err.print(f"[red]{exc}[/]")
            raise typer.Exit(2)
        t = Table(title=f"calibration {cal.calibration_id}")
        for col in ("seq", "stage", "config", "outcome", "tok/s", "p95 TTFT ms", "score", "", "error"):
            t.add_column(col, overflow="fold")
        for row in lg.trial_rows(cal):
            t.add_row(*row, style="bold green" if row[7] else None)
        console.print(t, markup=False, highlight=False)
        if cal.record is None:
            console.print("no profile record: the calibration failed or was stopped before its pick")
        for problem in cal.scan.problems():
            err.print(f"[yellow]{problem}[/]")
        return
    rows, notes = lg.calibration_rows(base, model)
    n, size = lg.sizes(base)
    if not rows:
        console.print(f"no calibrations in the ledger ({n} files)")
    else:
        t = Table(title=f"trial ledger: {n} file{'s' if n != 1 else ''}, {size / 2**20:.1f} MiB")
        for col in ("calibration", "model", "began (UTC)", "objective", "trials", "failed", "skipped", "pick"):
            t.add_column(col, overflow="fold")
        for row in rows:
            t.add_row(*row)
        console.print(t, markup=False, highlight=False)
    for note in notes:
        err.print(f"[yellow]{note}[/]")


@ledger_app.command("verify")
def ledger_verify(
    which: str = typer.Argument(..., help="A profile JSON, or part of a cached profile's model id"),
) -> None:
    """Check a profile against the ledger: its records are intact, they rebuild this profile and its table trial
    for trial, and the pick re-derived from the table is its configuration. Exits 0 when every check passed, 1 when
    any differs, 2 when there is no calibration to check against, 3 when nothing differs but something could not be
    checked (a --layout or --phases profile's own choice, an accuracy-gated pick)."""
    from rigtune import ledger as lg

    v = lg.verify(_find_profile(which), _ledger_root())
    for status, text in v.findings:
        console.print(f"{status:<12} {lg._scrub(text)}", markup=False, highlight=False)
    if v.exit_code:
        raise typer.Exit(v.exit_code)


@ledger_app.command("rebuild")
def ledger_rebuild(
    calibration_id: str = typer.Argument(..., help="The calibration's id, or its first 6+ characters"),
    out: Path = typer.Option(..., "--out", help="Where to write the rebuilt profile JSON"),
) -> None:
    """Write the profile a calibration recorded, rebuilt from the ledger: the same file it saved, for a profile that
    was lost or replaced by a later calibration. The profile cache is left alone."""
    from rigtune import ledger as lg

    try:
        profile = lg.rebuild(lg.find(calibration_id, _ledger_root()))
    except lg.LedgerError as exc:
        err.print(f"[red]{exc}[/]")
        raise typer.Exit(2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"wrote {out}: {lg._model_name(profile.model_id)} {profile.objective}, "
                  f"{lg._scrub(profile.config.key())}, "
                  f"{len(profile.calibration_table)} trials", markup=False, highlight=False)


# --------------------------------------------------------------------------- the drop-in prefix

_PYTHON = re.compile(r"^python(3(\.\d+)?)?(\.exe)?$")
_DROP_IN_OWN = ("--seed", "--backend", "--port", "--host", "--profile")  # the command says these itself
DROP_IN_BUDGET = "20m"  # a first run's calibration, unless --budget says otherwise; later runs start from the cache
# What of the command a drop-in's pick keeps (--keep), and the options with which the user lets each change instead.
DROP_IN_KEEP = {"precision": ("--quant", "--eval-set"), "kv": ("--kv-quant", "--eval-set"),
                "context": ("--workload", "-w", "--workload-file")}


# The options that state a goal: with none of them, a drop-in serves the most tok/s (--objective throughput);
# balanced, rigtune's own default, can pick fewer tok/s than the command for a lower time to first token. A TTFT
# ceiling or its percentile asks for balanced. A TPOT ceiling bounds every goal, a tok/s floor bounds only the goals
# that do not maximise tok/s, so neither states one. A --limit states one only on a TTFT metric (balanced's); on
# any other it bounds the throughput goal (DROP_IN_LIMITS).
DROP_IN_GOAL = ("--objective", "--optimise", "--optimize", "--ttft-ceiling", "--ttft-percentile")
# Options under which the pick can be slower than the command although the goal is the most tok/s: a stated limit
# the command may break, the accuracy gate (it can refuse the command's own precision), a power cap that ties, an
# arrangement served as forced (--phases, --layout). Under them the start line promises nothing.
DROP_IN_NO_PROMISE = ("--limit", "--eval-set", "--power", "--phases", "--layout")


def _limits(opts: Sequence[str]) -> List[str]:
    """The values of every --limit given, as `--limit V` or `--limit=V`."""
    out = []
    for i, o in enumerate(opts):
        if o.startswith("--limit="):
            out.append(o.split("=", 1)[1])
        elif o == "--limit" and i + 1 < len(opts):
            out.append(opts[i + 1])
    return out


def _option_names(opts: Sequence[str]) -> set:
    """The options given, by name: `--name=value` as --name, and a short option with its value attached (`-wlong`,
    which serve takes as -w long) as its two characters."""
    return {o.split("=", 1)[0] if o.startswith("--") else o[:2] for o in opts if o.startswith("-") and len(o) > 1}


def _drop_in_keep(named: set) -> List[str]:
    """What a drop-in's pick keeps of the command: its weight precision, KV-cache type and context, each unless the
    user's own options let it change (DROP_IN_KEEP), all as given in their own --keep."""
    if "--keep" in named:
        return []
    return [k for k, lets in DROP_IN_KEEP.items() if not named & set(lets)]


def _drop_in_start(argv: Sequence[str]) -> Optional[int]:
    """Where a server command starts in rigtune's argv (`vllm serve`, `sglang serve`, `python -m ...`), when only
    rigtune options come before it; None for any of rigtune's own commands."""
    import typer.main

    commands = set(typer.main.get_command(app).commands)
    for i, tok in enumerate(argv):
        if tok in commands and all(t in ("-v", "--verbose") for t in argv[:i]):
            return None
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if (Path(tok).name in ("vllm", "sglang") and nxt == "serve") or (_PYTHON.match(Path(tok).name) and nxt == "-m"):
            return i
    return None


class RunAsGiven(Exception):
    """A drop-in command rigtune cannot read, or can neither tune nor launch its own way: it is run untouched (the
    user asked for their command to run, and it may well be one the engine takes). `why` never repeats a secret;
    `unused` are rigtune's own options given before the command; `unguarded` names the environment variable holding
    the API key rigtune would have required, when the command itself asks for none: it is then not run."""

    def __init__(self, why: str, command: List[str], unused: List[str], unguarded: Optional[str] = None):
        super().__init__(why)
        self.why, self.command, self.unused, self.unguarded = why, command, unused, unguarded


def drop_in_argv(argv: Sequence[str], environ=os.environ, said: Optional[List[str]] = None) -> Optional[List[str]]:
    """`rigtune [options] vllm serve MODEL [flags]` as the `rigtune serve` it stands for: the command is the seed
    (measured first, so the pick is never measured below it), its engine the backend, its --host and --port where
    rigtune listens, its --api-key the key rigtune requires (set in `environ`, never in argv or the cache key). None
    when argv is not a drop-in. Raises RunAsGiven for a command rigtune cannot serve its own way (one it cannot
    read, a setting it does not launch, a launch its plan cannot see), and ValueError, never echoing a value, for a
    mistake in rigtune's own options or environment: only that stops a command that works without the prefix.
    `said`, when given, gets what to tell the user before anything starts (_drop_in_start_lines)."""
    from rigtune.seed import DEFAULT_HOST, ENV, Unmodelled

    start = _drop_in_start(argv)
    if start is None:
        return None
    before, command = [t for t in argv[:start] if t != "--"], list(argv[start:])
    if "--help" in before or "-h" in before or "--help" in command or "-h" in command:
        return ["serve", "--help"]
    envs = sorted(t.split("=", 1)[0] for t in before if ENV.match(t))
    if envs:
        raise ValueError(f"environment variables after `rigtune` ({', '.join(envs)}): set them before it, as "
                         "`NAME=value rigtune vllm serve ...`")
    verbose = [t for t in before if t in ("-v", "--verbose")]
    opts = [t for t in before if t not in ("-v", "--verbose")]
    given = sorted({o.split("=", 1)[0] for o in opts if o.split("=", 1)[0] in _DROP_IN_OWN})
    if given:
        raise ValueError(f"{', '.join(given)} before the command: the command itself says that (its engine, model, "
                         "--host and --port)")
    unused = sorted({o.split("=", 1)[0] for o in opts if o.startswith("--")})
    try:
        engine, kept, found, seed, port = _drop_in_command(command)
    except ValueError as exc:
        if "--text-only" in unused:
            raise ValueError("--text-only cannot be enforced when rigtune cannot read the command") from None
        why = exc.why if isinstance(exc, Unmodelled) else f"cannot tune this command: {exc}"
        # rigtune would have required the key in its variable; the command as given asks for one only if it says so.
        key_env = next((o.split("=", 1)[1] if "=" in o else (opts[i + 1] if i + 1 < len(opts) else "")
                        for i, o in enumerate(opts) if o.split("=", 1)[0] == "--api-key-env"), "RIGTUNE_API_KEY")
        wanted = bool(environ.get(key_env)) or "--require-api-key" in opts
        raise RunAsGiven(why, command, unused,
                         unguarded=key_env if wanted and not _gives_api_key(command) else None) from None
    _move_to_env(found.get("api-key"), "RIGTUNE_API_KEY", "--api-key", environ,
                 refuse=any(o.split("=", 1)[0] == "--api-key-env" for o in opts))
    token = found.get("hf-token") or found.get("token")
    if token:  # the command's token is the one the engine alone would use, whatever HF_TOKEN says
        environ["HF_TOKEN"] = token
    named = _option_names(opts)
    as_is = bool(named & {"--as-is", "--skip-calibration"})
    budget = [] if named & {"--budget", "--as-is", "--skip-calibration"} else ["--budget", DROP_IN_BUDGET]
    fixed = seed.fixed_args is not None
    held = [] if as_is or fixed else _drop_in_keep(named)
    fastest = not as_is and not named & set(DROP_IN_GOAL) and not any("ttft" in v.lower() for v in _limits(opts))
    promise = fastest and not named & set(DROP_IN_NO_PROMISE)
    # Every speculation method, the checkpoint's own MTP head and the Hub's drafters included: the largest measured
    # gains (Qwen3.5's MTP head, a DSpark drafter for Qwen3-8B) are among them, not in --speculative on's list.
    every_spec = not as_is and not fixed and "--speculative" not in named
    if said is not None and not {"--help", "-h"} & set(opts):  # help for rigtune's options: nothing starts
        said += _drop_in_start_lines(engine, seed, opts, as_is=as_is, held=held, fastest=promise,
                                     every_spec=every_spec)
    # Its own settings first, so a rigtune option left without its value fails as such rather than take one of them.
    return [*verbose, "serve", seed.model, "--seed", shlex.join(kept), "--backend", engine, "--port", port,
            "--host", str(found.get("host") or DEFAULT_HOST[engine]), *budget,
            *(["--objective", "throughput"] if fastest else []), *(["--keep", ",".join(held)] if held else []),
            *(["--speculative", "all"] if every_spec else []), *opts]


def _gives_api_key(command: List[str]) -> bool:
    """Whether a server command asks its clients for a key: --api-key (cut short or underscored, as the engines take
    it) with a value that is not empty."""
    for i, tok in enumerate(command):
        name, eq, value = tok.partition("=")
        name = name.replace("_", "-")
        if len(name) >= len("--api-k") and "--api-key".startswith(name):
            if not eq and i + 1 < len(command) and not command[i + 1].startswith("-"):
                value = command[i + 1]
            if value:
                return True
    return False


HELD = {"precision": "weight precision", "kv": "KV-cache type", "context": "context length (or a longer one)"}


def _drop_in_start_lines(engine: str, seed, opts: List[str], as_is: bool, held: Sequence[str] = (),
                         fastest: bool = False, every_spec: bool = False) -> List[str]:
    """What a drop-in says before anything starts: the command as read (what of it is not tuned, what is not kept),
    and what this run will do. A few lines, names only."""
    from rigtune.pipeline import ENGINE_NAMES

    lines = [f"rigtune: serving {seed.model} from your {ENGINE_NAMES.get(engine, engine)} command"]
    lines += [f"  {note}" for note in seed.notes]
    if as_is:
        return lines + ["  --as-is: your command is served as it is; nothing is measured or changed"]
    if seed.fixed_args is not None:
        return lines + ["  explicit parallel command, one trial on a cache miss, no changes to the layout",
                        "  --as-is skips measurement"]
    given = next((o.split("=", 1)[1] if "=" in o else (opts[i + 1] if i + 1 < len(opts) else "")
                  for i, o in enumerate(opts) if o.split("=", 1)[0] == "--budget"), DROP_IN_BUDGET)
    if not given or given.startswith("-"):  # --budget left without its value: serve's own error says so
        return lines
    if held:
        names = [HELD[k] for k in held]
        lets = sorted({o for k in held for o in DROP_IN_KEEP[k] if o != "-w"})
        lines.append(f"  every change keeps your command's {_and(names)}, unless {_or(lets)} says otherwise")
    served = ("the one with the most tok/s is served (--objective for another goal), never one measured slower "
              "than your command unless yours breaks the per-token latency limit" if fastest else
              "the best measured for the goal is served, your command among those measured")
    changes = ("changes to it (the model's own MTP head and the Hub's drafters among them)" if every_spec
               else "changes to it")
    return lines + [f"  first run of this command on this GPU: it and {changes} are measured for up to {given}, "
                    f"then {served}; later runs start at once",
                    f"  --as-is serves your command unchanged; `rigtune explain {seed.model}` says again what was "
                    "changed and why"]


def _and(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _or(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} or {words[-1]}"


def _drop_in_command(command: List[str]):
    """What a drop-in's server command says: its engine, the tokens that are the seed, its server flags, the seed as
    read, and its port. Raises ValueError with the reason rigtune cannot serve the command its own way, found before
    any download; the message never repeats a secret."""
    from rigtune.seed import CARRIED, DEFAULT_PORT, SECRET, is_tls, parse_command, server_flags

    engine, kept, found = server_flags(command)
    seed = parse_command(shlex.join(kept))
    tls = [f"--{name}" for name in found if is_tls(name)]
    if tls:  # rigtune's server would answer in plain HTTP on the port the command's clients reach over HTTPS
        raise ValueError(f"the command sets up HTTPS ({', '.join(tls)}), which rigtune's own server does not serve "
                         "yet")
    lost = [f"--{name}" for name in found
            if name.partition(".")[0] in SECRET[engine] and name.partition(".")[0] not in CARRIED and not is_tls(name)]
    if lost:  # an admin key, a storage credential: left out, the engine would run without what the command gave it
        raise ValueError(f"{', '.join(lost)}: a secret of the engine's own, which rigtune does not carry to it")
    if "served-model-name" in found:
        # rigtune launches the engine under the model's id; a client asking for another name would get a 404.
        raise ValueError(f"--served-model-name: rigtune serves the model under its id ({seed.model}) and cannot "
                         "rename it yet")
    if seed.revision:  # `rigtune serve` takes a model's name only; found here, not after the hardware is probed
        raise ValueError("--revision: the prefix cannot pin a model's revision yet")
    port = str(found.get("port", DEFAULT_PORT[engine]))
    if not (port.isascii() and port.isdigit() and 1 <= int(port) <= 65535):
        raise ValueError("--port: not a port number (1-65535)")
    return engine, kept, found, seed, port


def _move_to_env(value, name: str, flag: str, environ, refuse: bool = False) -> None:
    """A secret from the command, for rigtune's own process (its env var), never argv or the seed."""
    if not value:
        return
    if refuse:
        raise ValueError(f"--api-key-env before a command that gives {flag}: give the key one way")
    if environ.get(name) not in (None, "", value):
        raise ValueError(f"the command's {flag} differs from {name} in the environment")
    environ[name] = value


def run_as_given(command: Sequence[str]) -> int:
    """Run a server command untouched and return its exit status. Where the system can (POSIX), the command takes
    rigtune's place in the same process, so its signals and exit status are the engine's own, as if rigtune had not
    been typed; elsewhere it runs as a child. The command is never echoed: it may carry a secret."""
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        if os.name == "posix":
            os.execvp(command[0], list(command))
        return subprocess.call(list(command))
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        err.print(f"rigtune: could not run {command[0]}: {exc.strerror or exc}", markup=False, highlight=False)
        return 127 if isinstance(exc, FileNotFoundError) else 126


def main(argv: Optional[Sequence[str]] = None) -> None:
    """The `rigtune` command: its own commands, or a server command after it (the drop-in prefix)."""
    args = list(sys.argv[1:] if argv is None else argv)
    said: List[str] = []
    try:
        dropped = drop_in_argv(args, said=said)
    except RunAsGiven as exc:
        if exc.unguarded:  # never weaker than asked: a keyless engine where a key was set is not "as given"
            err.print(f"rigtune: {exc.why}. The command would have to run as given, and it asks for no API key, "
                      f"though rigtune was to require the one in {exc.unguarded}: add --api-key to the command, or "
                      f"leave {exc.unguarded} and --require-api-key out.",
                      markup=False, highlight=False, soft_wrap=True)
            raise SystemExit(2)
        unused = f" ({', '.join(exc.unused)} not used)" if exc.unused else ""
        err.print(f"rigtune: {exc.why}. Running your command as given: not tuned, and not behind rigtune's "
                  f"server{unused}.", markup=False, highlight=False, soft_wrap=True)  # one line in a log
        raise SystemExit(run_as_given(exc.command))
    except ValueError as exc:
        err.print(f"rigtune: {exc}", markup=False, highlight=False)
        raise SystemExit(2)
    for line in said:
        err.print(line, markup=False, highlight=False, soft_wrap=True)
    from rigtune.pipeline import FastVerificationFailed, ParallelTrialFailed

    try:
        app(args=dropped if dropped is not None else args, prog_name="rigtune")
    except FastVerificationFailed:
        if dropped is None:
            raise
        # Replay the sanitized seed, including any --language-model-only flag it carried.
        err.print("Fast verification failed. Serving your command uncalibrated.")
        retry = [arg for arg in dropped if arg not in ("--fast", "--text-only")]
        app(args=[*retry, "--as-is"], prog_name="rigtune")
    except ParallelTrialFailed:
        if dropped is None:
            raise
        # Reuse the sanitized command and rigtune's server, including any required API key.
        err.print("Parallel measurement failed. Serving your command uncalibrated.")
        app(args=[*dropped, "--as-is"], prog_name="rigtune")


if __name__ == "__main__":
    main()
