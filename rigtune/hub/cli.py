"""Typer CLI sub-application (`hub_app`) for `rigtune pull`, `rigtune push`, and `rigtune search`.

All strings originating from Hub entries or repositories are escaped with `rich.markup.escape`
(or printed as plain `rich.text.Text`) so hostile entries cannot spoof formatting or hide warnings.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from rigtune import cache, hardware
from rigtune.hub.client import HFHub, Hub
from rigtune.hub.entry import HubError, config_of, pack, pins_of, table_kind, table_line
from rigtune.hub.ops import commit_push, prepare_push, pull, search
from rigtune.models import HardwareDescriptor, ModelSpec, Profile

hub_app = typer.Typer(
    help="Pull, push, and search measured rigtune picks on the Hugging Face Hub.",
    no_args_is_help=True,
    add_completion=False,
)


def _console() -> Console:
    return Console()


def _err_console() -> Console:
    return Console(stderr=True)


def _default_hub() -> Hub:
    return HFHub()


def _probe_hardware() -> HardwareDescriptor:
    return hardware.probe()


def _load_profile(
    profile_path: Optional[Path],
    model: Optional[str],
    objective: str,
    workload: str,
) -> Profile:
    if profile_path is not None:
        if not profile_path.exists():
            raise HubError(f"profile file not found: {profile_path}")
        try:
            return Profile.model_validate_json(profile_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HubError(f"could not read profile {profile_path}: {exc}") from None
    if not model:
        raise HubError("provide either --profile PATH or --model OWNER/NAME to select a cached profile")
    hw = _probe_hardware()
    loaded = cache.load(hw, ModelSpec(hf_id=model), objective, workload=workload)
    if loaded is None:
        raise HubError(
            f"no valid cached profile found for {model} (objective={objective}, workload={workload}); "
            "pass --profile PATH or calibrate first"
        )
    return loaded


@hub_app.command("search")
def search_cmd(
    model: str = typer.Argument(..., help="Hugging Face model id to search for (e.g. Qwen/Qwen3-8B)."),
    limit: int = typer.Option(20, "--limit", min=1, max=100, help="Maximum picks to show."),
    all_hardware: bool = typer.Option(
        False, "--all-hardware", help="Skip local hardware probing and list picks across all GPUs."
    ),
    allow_third_party_draft: bool = typer.Option(
        False,
        "--allow-third-party-draft",
        help="Allow picks whose speculative draft model comes from an unknown third-party publisher.",
    ),
) -> None:
    """Search the Hugging Face Hub for measured rigtune picks."""
    out = _console()
    err = _err_console()
    hw = None if all_hardware else _probe_hardware()
    hub = _default_hub()
    try:
        found = search(
            model,
            hw,
            hub,
            limit=limit,
            allow_third_party_draft=allow_third_party_draft,
        )
    except HubError as exc:
        err.print(f"[red]error:[/] {escape(str(exc))}")
        raise typer.Exit(code=1)

    if not found:
        dl_errs = getattr(found, "download_errors", 0)
        if dl_errs > 0:
            err.print(
                f"[red]error:[/] could not reach the Hugging Face Hub while searching for "
                f"{escape(model)} ({dl_errs} download error(s))"
            )
            raise typer.Exit(code=1)
        out.print(f"No Hub picks found for {escape(model)}.")
        if getattr(found, "truncated", False):
            out.print(
                f"Note: search was cut short ({escape('; '.join(found.truncation_reasons))}); "
                "pass an explicit owner/repo:tag if your pick was not reached."
            )
        return

    table = Table(title=f"Hub picks for {escape(model)}", show_lines=False)
    for col in ("Pick", "Fit", "Hardware", "Engine", "Workload", "Reported tok/s", "Accuracy"):
        table.add_column(
            col,
            justify="right" if col == "Reported tok/s" else "left",
            no_wrap=(col == "Pick"),
            overflow="fold",
        )

    for item in found:
        e = item.entry
        fit_label = item.fit.level if item.fit is not None else "-"
        hw_str = f"{e.hardware.gpu_count}x {e.hardware.gpu_name}" if e.hardware.gpu_count else "CPU"
        eng_str = f"{e.engine.name} {e.engine.version}"
        if table_kind(e) is not None:
            eng_str += f" +{table_kind(e)} MoE table"
        wl_str = f"{e.workload.name} ({e.workload.objective})"
        tok_str = f"{e.metrics.tok_s:.1f}"
        if e.accuracy is not None:
            acc_str = f"{e.accuracy.eval_name} {e.accuracy.correct}/{e.accuracy.items}"
        else:
            acc_str = "-"
        table.add_row(
            escape(item.ref),
            escape(fit_label),
            escape(hw_str),
            escape(eng_str),
            escape(wl_str),
            escape(tok_str),
            escape(acc_str),
        )
    out.print(table)
    if getattr(found, "truncated", False):
        out.print(
            f"Note: search was cut short ({escape('; '.join(found.truncation_reasons))}); "
            "pass an explicit owner/repo:tag if your pick was not shown."
        )
    if getattr(found, "download_errors", 0) > 0:
        out.print(
            f"[yellow]Warning[/]: {found.download_errors} download error(s) occurred while contacting "
            "the Hugging Face Hub; some picks may be missing."
        )
    out.print(
        "Metrics above are self-reported by each publisher; rigtune re-measures locally before serving."
    )


@hub_app.command("pull")
def pull_cmd(
    ref: str = typer.Argument(
        ...,
        help="Model id (owner/model) to search, or pick ref (owner/repo:tag or owner/repo@commit).",
    ),
    allow_third_party_draft: bool = typer.Option(
        False,
        "--allow-third-party-draft",
        help="Accept a pick whose speculative draft model comes from an unknown third-party publisher.",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional path to save the validated canonical Hub entry JSON.",
    ),
) -> None:
    """Pull a commit-pinned pick from the Hugging Face Hub and check its fit on this machine."""
    out = _console()
    err = _err_console()
    hw = _probe_hardware()
    hub = _default_hub()
    try:
        pulled = pull(ref, hw, hub, allow_third_party_draft=allow_third_party_draft)
        cfg, replicas = config_of(pulled.entry)
        pins = pins_of(pulled.entry)
    except HubError as exc:
        err.print(f"[red]error:[/] {escape(str(exc))}")
        raise typer.Exit(code=1)

    e = pulled.entry
    out.print(f"[bold]pick[/]:     {escape(pulled.pinned_ref)}", soft_wrap=True)
    out.print(f"[bold]sha256[/]:   {escape(pulled.sha256)}", soft_wrap=True)
    if e.title:
        out.print(Text.assemble(("title", "bold"), ":    " + e.title))
    out.print(f"[bold]model[/]:    {escape(e.model.id)}")
    out.print(f"[bold]fit[/]:      {escape(pulled.fit.level)}")
    for reason in pulled.fit.reasons:
        out.print(f"           - {escape(reason)}")
    if pulled.skipped:
        out.print(f"[bold]skipped[/]:  {len(pulled.skipped)} higher-ranked pick(s) passed over:")
        for skipped_ref, why in pulled.skipped:
            out.print(f"           - {escape(skipped_ref)}: {escape(why)}", soft_wrap=True)

    cfg_desc = f"{cfg.key()} x{replicas}" if replicas > 1 else cfg.key()
    out.print(f"[bold]config[/]:   {escape(cfg_desc)}", soft_wrap=True)
    if pins:
        pin_text = ", ".join(f"{repo}@{sha}" for repo, sha in sorted(pins.items()))
        out.print(f"[bold]pins[/]:     {escape(pin_text)}", soft_wrap=True)
    if (line := table_line(e)) is not None:
        out.print(escape(line), soft_wrap=True)

    delta = ""
    if e.metrics.baseline_tok_s and e.metrics.baseline_tok_s > 0:
        pct = (e.metrics.tok_s / e.metrics.baseline_tok_s - 1.0) * 100.0
        delta = f" vs {e.metrics.baseline_tok_s:.1f} baseline ({pct:+.0f}%)"
    out.print(
        f"[bold]metrics[/]:  {e.metrics.tok_s:.1f} tok/s{escape(delta)} at {e.metrics.served_concurrency} "
        f"users ({e.metrics.requests} reqs, {e.metrics.failed} failed) — reported by {escape(pulled.author)}"
    )
    if e.accuracy is not None:
        a = e.accuracy
        out.print(
            f"[bold]accuracy[/]: {escape(a.eval_name)} {a.correct}/{a.items} "
            f"(admitted={escape(str(a.admitted))}) — reported by {escape(pulled.author)}"
        )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(pulled.raw_bytes or e.to_json())
        out.print(f"[bold]saved[/]:    {escape(str(output))}")

    out.print(
        "Note: rigtune never serves a pulled pick unverified; measure it on this machine before serving."
    )


@hub_app.command("push")
def push_cmd(
    ref: str = typer.Argument(..., help="Target dataset repository (owner/repo or owner/repo:tag)."),
    profile_path: Optional[Path] = typer.Option(
        None, "--profile", "-p", help="Path to a local rigtune Profile JSON file."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Model id to load from local rigtune profile cache."
    ),
    objective: str = typer.Option("balanced", "--objective", help="Cached profile objective."),
    workload: str = typer.Option("default", "--workload", help="Cached profile workload."),
    title: str = typer.Option("", "--title", help="Optional short human-readable title for this pick."),
    public: bool = typer.Option(
        False, "--public", help="Create or update the Hub dataset repository as PUBLIC (default: private)."
    ),
    drop_unreadable: Optional[List[str]] = typer.Option(
        None,
        "--drop-unreadable",
        help="Explicitly drop an unreadable existing pick tag from index.json and README.md (repeatable).",
    ),
) -> None:
    """Pack a local measured profile, preview every file to upload, and push after confirmation."""
    out = _console()
    err = _err_console()
    hub = _default_hub()
    try:
        profile = _load_profile(profile_path, model, objective, workload)
        entry = pack(profile, title=title)
        prepared = prepare_push(
            entry, ref, hub, public=public, drop_unreadable=drop_unreadable or ()
        )
    except HubError as exc:
        err.print(f"[red]error:[/] {escape(str(exc))}")
        raise typer.Exit(code=1)

    if prepared.existing_private is None:
        visibility = (
            "PUBLIC (new repository)"
            if prepared.public
            else "PRIVATE (new repository; pass --public to share)"
        )
    else:
        visibility = (
            "PUBLIC (existing repository)"
            if not prepared.existing_private
            else "PRIVATE (existing repository)"
        )
    out.print(f"[bold]target[/]:     {escape(prepared.repo_id)}:{escape(prepared.tag)}")
    out.print(f"[bold]visibility[/]: {visibility}")
    if prepared.overwrites_existing_tag:
        out.print(
            f"[yellow]action[/]:     OVERWRITING existing tag {escape(prepared.tag)} in {escape(prepared.repo_id)}"
        )
    if prepared.dropped_reasons:
        out.print("[yellow]dropping[/]:   missing/invalid picks removed from index.json and README.md:")
        for d_tag, d_reason in prepared.dropped_reasons:
            out.print(f"             - {escape(d_tag)}: {escape(d_reason)}", soft_wrap=True)
    elif prepared.dropped_tags:
        out.print(
            f"[yellow]dropping[/]:   {escape(', '.join(prepared.dropped_tags))} "
            "(missing/invalid picks removed from index.json and README.md)"
        )
    out.print(f"[bold]files[/]:      {len(prepared.files)} file(s) to upload (exact bytes):")
    for path in sorted(prepared.files):
        raw = prepared.files[path]
        out.print(f"\n[bold]--- {escape(path)} ({len(raw)} bytes) ---[/]")
        out.print(Text(raw.decode("utf-8").rstrip("\n")), soft_wrap=True)

    confirm_msg = (
        f"Overwrite existing tag {prepared.tag!r} and upload these exact files to the Hugging Face Hub?"
        if prepared.overwrites_existing_tag
        else "Upload these exact files to the Hugging Face Hub?"
    )
    confirmed = typer.confirm(confirm_msg, default=False)
    if not confirmed:
        out.print("Aborted; nothing was uploaded.")
        return

    try:
        url = commit_push(prepared, hub)
    except HubError as exc:
        err.print(f"[red]error:[/] {escape(str(exc))}")
        raise typer.Exit(code=1)

    out.print(f"[green]pushed[/]:     {escape(url)}")
