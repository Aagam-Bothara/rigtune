"""`rigtune pull`: a set-up somebody published, checked and then measured on this machine before anyone serves it.

rigtune.hub finds an entry, pins it to its commit and rebuilds its settings. Here it meets what any launch on this
machine meets (the engine's own refusals, the memory plan, the RAM caches of all its engines together, DCP and
attention DP, the GPUs present), then `rigtune compare`'s measuring and `rigtune verdict`'s rule, beside the command
the user runs now. A pick that wins is saved as a profile of this machine; nothing is served.

The entry comes from a stranger. What it can set is what rigtune.hub.entry.config_of builds, and the models it loads
are the commits it pins: no flag, path, environment variable or repository code is taken from it.
"""

from __future__ import annotations

import copy
import dataclasses
import re
import shlex
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from rigtune import cache, hfconfig, pairing, pipeline, speculative
from rigtune.backends.base import BaseBackend
from rigtune.bench import verdict as vd
from rigtune.bench.compare import ComparisonResult, ComparisonRow, RunRecord, compare, workload_provenance
from rigtune.bench.rows import ExtraRow
from rigtune.calibrate.objectives import CUSTOM, Constraints, capacity_level, parse_goal, resolve_goal
from rigtune.calibrate.workload import Workload
from rigtune.disagg import nvidia_gpus
from rigtune.hub.entry import _safe_error_text, config_of, pins_of, table_line
from rigtune.hub.ops import Pulled
from rigtune.memory import MemoryModel
from rigtune.models import Config, GiB, HardwareDescriptor, ModelSpec, PreparedModel, Profile, TrialResult
from rigtune.quantized import PREQUANTIZED

YOURS = "yours"  # the row of the command given with --against
# What counts as ahead: `rigtune verdict`'s rule, with calibration's own tie band for its bar. Its default bars (+20%
# over a stock row, +10% over another's pick) are for claims made in public; here the question is which to run.
BAR = Constraints().noise_tolerance
# One run is an engine start and its requests. Starts took a median of 92 s on an A100 and 132 s on an A40, 55 to 96%
# of each trial (docs/benchmarks.md, benchmarks/sessions/2026-11/startup-breakdown).
RUN_MINUTES = (1.5, 4.0)


class PullRefused(ValueError):
    """Why a pulled pick is not measured here, for the user to read."""


@dataclass
class Ready:
    """A pick that passed every check a launch here would make, and the rival it will be measured beside."""

    pulled: Pulled
    hw: HardwareDescriptor
    workload: Workload
    reg: Dict[str, BaseBackend]
    prepared: Dict[str, PreparedModel]
    profile: Profile  # the pick as this machine would serve it, not measured yet
    rival: Optional[Config] = None  # the user's command; None: the engine's stock set-up
    notes: List[str] = field(default_factory=list)  # what of the user's command rigtune does not keep
    files: Dict[str, List[str]] = field(default_factory=dict)  # what of each pinned repository is downloaded
    stored_tables: Optional[str] = None  # an MoE table set this check stored, not on this machine before it

    @property
    def rival_label(self) -> str:
        return YOURS if self.rival is not None else f"{self.profile.backend}-default"

    @property
    def rival_name(self) -> str:
        return "your command" if self.rival is not None else f"the stock {_engine(self.profile.backend)} set-up"


def _engine(name: str) -> str:
    return pipeline.ENGINE_NAMES.get(name, name)


def facts(pulled: Pulled) -> List[str]:
    """What was pulled, as `rigtune.hub.cli` words it: the publisher's numbers are marked as theirs. Plain text, to be
    printed as it is and never read as markup."""
    e, (cfg, replicas), pins = pulled.entry, config_of(pulled.entry), pins_of(pulled.entry)
    out = [f"pick:     {pulled.pinned_ref}", f"sha256:   {pulled.sha256}"]
    if e.title:
        out.append(f"title:    {e.title}")
    out += [f"model:    {e.model.id}", f"fit:      {pulled.fit.level}"]
    out += [f"           - {reason}" for reason in pulled.fit.reasons]
    if pulled.skipped:
        out.append(f"skipped:  {len(pulled.skipped)} higher-ranked pick(s) passed over:")
        out += [f"           - {ref}: {why}" for ref, why in pulled.skipped]
    out.append(f"config:   {cfg.key()}" + (f" x{replicas}" if replicas > 1 else ""))
    out.append("pins:     " + ", ".join(f"{repo}@{sha}" for repo, sha in sorted(pins.items())))
    if (line := table_line(e)) is not None:
        out.append(line)
    m, delta = e.metrics, ""
    if m.baseline_tok_s:
        delta = f" vs {m.baseline_tok_s:.1f} baseline ({(m.tok_s / m.baseline_tok_s - 1) * 100:+.0f}%)"
    out.append(f"metrics:  {m.tok_s:.1f} tok/s{delta} at {m.served_concurrency} users ({m.requests} reqs, {m.failed} "
               f"failed) — reported by {pulled.author}")
    if e.accuracy is not None:
        a = e.accuracy
        out.append(f"accuracy: {a.eval_name} {a.correct}/{a.items} (admitted={a.admitted}) — reported by "
                   f"{pulled.author}")
    return out


def goal_problem(objective: str, constraints: Constraints) -> Optional[str]:
    """Why this goal cannot decide a pull: the verdict weighs tokens per second within the limits, and no other
    metric (`rigtune compare --verdict` says the same of a custom goal)."""
    metric = (parse_goal(constraints.goal).optimise if constraints.goal is not None
              else "tok_s" if objective in ("throughput", "balanced") else objective)
    if metric == "tok_s":
        return None
    return (f"a pull is decided on tokens per second within your limits, and this goal is {metric}: use throughput or "
            "balanced, with the latency you need as a --limit")


def against_problem(command: str) -> Optional[str]:
    """Why --against cannot be measured, found before anything is asked of the Hub. Never repeats a value of it."""
    from rigtune.models import is_trust_remote_code_flag
    from rigtune.seed import parse_command

    try:
        seed = parse_command(command)
    except ValueError as exc:
        return str(exc)
    if any(is_trust_remote_code_flag(k) and v not in (None, False) for k, v in seed.extra.items()):
        return ("the command passes --trust-remote-code, and a pull never runs a model repository's own code; leave it "
                "out")
    return None


# --------------------------------------------------------------------------- before any launch


def check(pulled: Pulled, hw: HardwareDescriptor, workload: Workload, objective: str,
          against: Optional[str] = None) -> Ready:
    """The pick, its model and any draft prepared at the commits it pins, after every refusal a launch here would meet
    (PullRefused). Reads configs and file sizes; downloads no weights and starts nothing."""
    cfg, replicas = config_of(pulled.entry)
    pins, name = pins_of(pulled.entry), cfg.backend
    for repo in pins:
        if pairing.is_local(repo):  # the engines load a folder of that name before they ask the Hub
            raise PullRefused(f"a folder named {repo} here would be loaded instead of the pinned commit; run this from "
                              "another directory")
    if name.startswith("llamacpp"):
        raise PullRefused("llama.cpp loads GGUF files, which a pick cannot pin to a commit, so what would be measured "
                          "here may not be what was published")
    spec = ModelSpec(hf_id=pulled.entry.model.id, revision=pulled.entry.model.revision)
    _, reg = pipeline.select(hw, spec, force=name, workload=workload)
    be = reg[name]
    if not be.supports(hw, spec):
        raise PullRefused(f"{_engine(name)} here does not run {spec.hf_id} by itself, and a pull never turns on a "
                          "model repository's own code")
    tables = _checked_tables(pulled, cfg, hw)
    prepared = {name: _prepare(be, spec, hw, cfg.quant)}
    pm = prepared[name]
    if cfg.spec_decode:
        _pin_draft(pm, cfg, pins)
    if tables is not None:
        if why := _table_shape_problem(tables[0], pm, cfg):
            raise PullRefused(f"its MoE kernel table is not for this model: {why}")
    new_set = _store_tables(tables)
    try:
        return _checked(pulled, hw, workload, objective, against, cfg, replicas, pins, spec, reg, be, prepared,
                        new_set)
    except BaseException:  # refused (or stopped): a table stored for this pick alone goes with it
        forget_tables(new_set)
        raise


def _store_tables(tables) -> Optional[str]:
    """Store a pulled set, which the checks below need (a launch here stages it from the store), and return its
    digest when it was not on this machine before; None otherwise."""
    if tables is None:
        return None
    from rigtune import moe_tables

    dig = moe_tables.digest(tables[0])
    had = moe_tables.load(dig) is not None
    moe_tables.save(*tables)
    return None if had else dig


def forget_tables(stored: Optional[str]) -> None:
    """Remove an MoE table set a pull stored for its pick alone (Ready.stored_tables): the pull did not go on to save
    the pick (refused, --check-only, or not recommended)."""
    if stored is not None:
        from rigtune import moe_tables

        moe_tables.delete(stored)


def _checked(pulled: Pulled, hw: HardwareDescriptor, workload: Workload, objective: str, against: Optional[str],
             cfg: Config, replicas: int, pins: Dict[str, str], spec: ModelSpec, reg: Dict[str, BaseBackend],
             be: BaseBackend, prepared: Dict[str, PreparedModel], stored: Optional[str]) -> Ready:
    """check's refusals a launch here would meet, after its pick and model are prepared."""
    pm = prepared[cfg.backend]
    if why := refusal(hw, be, pm, cfg, replicas, workload):
        raise PullRefused(why)
    try:
        profile = pipeline._profile_for(hw, spec, objective, be, cfg, pm, workload=workload)
    except ValueError as exc:  # its launch refuses it
        raise PullRefused(str(exc)) from None
    profile.replicas = replicas
    if max(1, cfg.tp) * replicas > 1:
        from rigtune.layout import _tp_devices

        profile.layout = "replicas" if replicas > 1 else "tp"
        profile.split_vram_bytes = [g.vram_total_bytes for g in _tp_devices(hw)]
    refuse, _ = cache.portable_problems(profile, hw)  # what `rigtune serve --profile` will ask of it
    if refuse:
        raise PullRefused("; ".join(refuse))
    ready = Ready(pulled=pulled, hw=hw, workload=workload, reg=reg, prepared=prepared, profile=profile,
                  stored_tables=stored)
    if against:
        ready.rival, ready.notes = _rival(ready, spec, against)
        profile.prepared_all = dict(prepared)
    ready.files = {repo: _wanted_files(repo, sha, list(prepared)) for repo, sha in pins.items()}
    return ready


# What an engine reads of a repository beside its weights. Everything else stays on the Hub: code, pickled weights,
# copies for other frameworks, and folders, which hold such copies (an engine fetches one its index names).
READ_WITH_WEIGHTS = (".json", ".jinja", ".txt", ".model", ".model.v3", ".tiktoken", ".bpe")


def _checked_tables(pulled: Pulled, cfg: Config, hw: HardwareDescriptor
                    ) -> Optional[Tuple[Dict[str, Dict[str, Dict[str, int]]], Dict[str, str]]]:
    """The MoE table set a schema-2 pick carries, checked against this machine (rigtune.moe_tables.check_transport:
    each table for this card, a shipped table the listed sibling card's and rebuilt from this machine's own vLLM, the
    whole set matching its digest), as (tables, sources); None for a pick that stages none. Refused (PullRefused),
    never dropped, when it cannot be used here; nothing is stored then."""
    from rigtune import kernels, moe_tables

    staged = kernels.parse(cfg.kernels).get("moecfg") if cfg.kernels else None
    if staged is None:
        return None
    record = pulled.entry.moe_tables
    if record is None or record.get("set") != staged:
        raise PullRefused(f"it stages MoE kernel table set {staged} without carrying it")
    if hw.gpu is None:
        raise PullRefused("its MoE kernel table is for a GPU, and this machine has none")
    try:
        return moe_tables.check_transport(record, moe_tables.vllm_device_name(hw.gpu.name))
    except ValueError as exc:
        raise PullRefused(f"its MoE kernel table cannot be used here: {exc}") from None


def _table_shape_problem(tables: Dict[str, Dict[str, Dict[str, int]]], pm: PreparedModel, cfg: Config
                         ) -> Optional[str]:
    """Why the tables' MoE shape (experts, and each expert's width on one of the tensor-parallel ranks) is not the
    model's as this machine reads its config, or None; a dimension the config does not state is not judged."""
    from rigtune import moe_tables

    experts, width = pm.arch.routed_experts, pm.arch.routed_width
    for name in tables:
        parsed = moe_tables.parse_name(name)
        if parsed is None:
            return f"{name} is not a table name"
        if experts and parsed.experts != experts:
            return f"{name} is for {parsed.experts} experts, and the model has {experts}"
        if width and parsed.width != width // max(1, cfg.tp):
            return f"{name} is for experts {parsed.width} wide, and the model's are {width // max(1, cfg.tp)} here"
    return None


def _wanted_files(repo: str, sha: str, engines: List[str]) -> List[str]:
    """The files of `repo` at `sha` these engines load. Refused without safetensors weights: the older formats are
    pickles, which can run code as they are read."""
    spec = ModelSpec(hf_id=repo, revision=sha)
    listing = list(hfconfig.hub_weights(spec)[2])
    if not listing and (kept := hfconfig.snapshot_dir(spec)) is not None:  # no network: what is already here
        listing = [f.name for f in kept.iterdir()]
    if not listing:
        raise PullRefused(f"the files of {repo} at commit {sha[:12]} could not be listed")
    top = [f for f in listing if "/" not in f]
    weights = [f for f in top if f.endswith(".safetensors")]
    if not weights:
        raise PullRefused(f"{repo} has no safetensors weights at commit {sha[:12]}, and a pull does not load the older "
                          "formats, which can run code as they are read")
    # Mistral's own format: where a repository has both, vLLM loads it (0.33.0 model_loader/default_loader.py
    # _prepare_weights) and SGLang the other (0.5.23 model_loader/weight_utils.py line 768).
    single = [f for f in weights if f.startswith("consolidated")]
    shards = [f for f in weights if f not in single]
    if single and shards:
        on_vllm = [e.startswith("vllm") for e in engines]
        weights = (single if any(on_vllm) else []) + (shards if not all(on_vllm) else [])
    return [*(f for f in top if f.endswith(READ_WITH_WEIGHTS)), *weights]


def _prepare(be: BaseBackend, spec: ModelSpec, hw: HardwareDescriptor, quant: Optional[str] = None) -> PreparedModel:
    """The model as `be` plans it, at the pinned commit: its own weights only, never another repository's."""
    quants = [q for q in be.supported_quants(hw) if q not in PREQUANTIZED]
    if quant is not None and quant not in quants and not quant.startswith("ckpt-"):
        quants.append(quant)
    try:
        return be.prepare(spec, hw, quants=quants)
    except Exception as exc:
        raise PullRefused(f"{spec.hf_id} could not be read at commit {str(spec.revision)[:12]}: "
                          f"{_safe_error_text(str(exc))}") from None


def _pin_draft(pm: PreparedModel, cfg: Config, pins: Dict[str, str]) -> None:
    """Record in `pm` the second model the pick drafts with, read at the commit the pick pins, so the plan counts it
    and the launch loads that commit."""
    kind, repo, _ = speculative.parse(cfg.spec_decode or "")
    if kind in speculative.SELF_HEAD:
        speculative.record_mtp_head(pm, cfg.backend)
    if repo is None:
        return
    sha = next(sha for name, sha in pins.items() if name.lower() == repo.lower())
    try:
        files = pairing.read_files(repo, "cache" if pairing.hub_off() else "hub", revision=sha)
    except pairing.HubLookupError as exc:
        raise PullRefused(f"its draft model {repo} could not be read at commit {sha[:12]} ({exc.why})") from None
    if files.sha != sha or not files.size_bytes:
        raise PullRefused(f"the size of its draft model {repo} at commit {sha[:12]} is not known, so it cannot be "
                          "planned for")
    pm.spec_revisions[repo], pm.spec_bytes[repo], pm.spec_repos[kind] = sha, files.size_bytes, repo
    if kind in speculative.BLOCK_DRAFTERS:
        found = speculative.drafter_facts(files.config or {}, kind)
        if found is None:
            raise PullRefused(f"its draft model {repo} states no block size, so it cannot be planned for")
        pm.spec_facts[repo] = found
    else:  # what pairing.extra_weights plans a second model by
        pm.spec_pairs.append({"kind": kind, "repo": repo, "params": files.num_params, "size_bytes": files.size_bytes})


def refusal(hw: HardwareDescriptor, be: BaseBackend, pm: PreparedModel, cfg: Config, replicas: int,
            workload: Workload) -> Optional[str]:
    """Why `replicas` engines of `cfg` would not run on this machine, or None. The rules are the calibration's and the
    launch's own, asked in one place."""
    tp, gpus = max(1, cfg.tp), nvidia_gpus(hw)
    if not cfg.backend.endswith("-cpu") and len(gpus) < tp * replicas:
        shape = f"{replicas} engines of {tp} GPU(s) each" if replicas > 1 else f"one engine over {tp} GPUs"
        return f"it runs {shape}, and this machine has {len(gpus)} NVIDIA GPU(s)"
    if cfg.quant not in pm.weights_bytes:
        return (f"{_engine(cfg.backend)} cannot load this model at {cfg.quant} here (it can at "
                f"{', '.join(pm.weights_bytes) or 'no precision'})")
    if cfg.ctx > pm.arch.max_position_embeddings:
        return f"its context of {cfg.ctx:,} tokens is past the model's own {pm.arch.max_position_embeddings:,}"
    if cfg.ctx < workload.min_ctx:
        return (f"its context of {cfg.ctx:,} tokens is too short for your workload, whose longest requests may need "
                f"{workload.min_ctx:,}")
    if why := be.known_failure(cfg) or be.config_refusal(cfg, pm) or be.kernels_refusal(cfg, hw):
        return str(why)
    if cfg.kv_tier is not None and (why := pipeline.tier_refusal(hw, be, pm, cfg, engines=replicas)):
        return f"its RAM cache cannot run here: {why}"
    if why := _does_not_fit(hw, be, pm, cfg, replicas):
        return why
    return pipeline.setting_refusal(hw, be, pm, cfg)


def _for_one_request(be: BaseBackend) -> BaseBackend:
    """`be` with its memory plan holding one request of the whole context instead of a share of every slot's. vLLM and
    SGLang make requests wait for a full cache and refuse to start only without room for one (vLLM 0.33.0
    v1/core/kv_cache_utils.get_kv_cache_configs): of the trials recorded in benchmarks/, nine that ran were over the
    calibration's plan."""
    out = copy.copy(be)

    def memory_model(hw: HardwareDescriptor) -> MemoryModel:
        mm = be.memory_model(hw)
        hybrid = mm.hybrid_fn
        mm.kv_tokens_fn = lambda c: c.ctx * c.attn_dp  # one in each attention group
        if hybrid is not None:
            mm.hybrid_fn = lambda c, arch: hybrid(c.model_copy(update={"batch": 1}), arch)
        return mm

    out.memory_model = memory_model  # type: ignore[method-assign]
    return out


def _does_not_fit(hw: HardwareDescriptor, be: BaseBackend, pm: PreparedModel, cfg: Config,
                  replicas: int) -> Optional[str]:
    """The memory plan on every GPU the pick would run on, as each engine of it is launched. On vLLM and SGLang it asks
    for the weights and one request (_for_one_request), and not for a fast pick: that is what is measured."""
    from rigtune.layout import _replica_cfg, _split_fit, _tp_devices, _tp_width_reason
    from rigtune.memory import estimate

    paged = cfg.backend in ("vllm", "sglang")
    be = _for_one_request(be) if paged else be
    if cfg.dcp > 1 or cfg.attn_dp > 1:
        if replicas > 1:
            return "DCP and attention DP run as one engine, not as several"
        return _split_fit(hw, pm, be, cfg)
    if cfg.tp > 1 and (why := _tp_width_reason(pm, cfg.tp)):
        return f"the model does not split over {cfg.tp} GPUs: {why}"
    if replicas > 1:
        cfg = _replica_cfg(cfg)
    used = [] if cfg.backend.endswith("-cpu") else _tp_devices(hw)[:max(1, cfg.tp) * replicas]
    mm = be.memory_model(hw)
    for where in [hw.model_copy(update={"gpus": [g]}) for g in used] or [hw]:
        plan = estimate(where, pm, cfg, mm)
        if plan.feasible:
            continue
        gpu = where.gpu
        place = f"GPU {gpu.index} ({gpu.name})" if gpu is not None else "this machine's RAM"
        if plan.total <= plan.budget:
            if cfg.backend == "sglang":
                # It sizes its pool from what is free (0.5.23 mem_cache/kv_cache_configurator.py line 3007), where vLLM
                # refuses to start (0.33.0 v1/worker/utils.py request_memory).
                continue
            return f"it reserves more of {place} than is free now"
        held = f"one request of {cfg.ctx:,} tokens" if paged else "its KV cache"
        return (f"it does not fit {place}: its weights take {plan.weights / GiB:.1f} GiB, {held} "
                f"{plan.kv_cache / GiB:.1f} and the engine itself "
                f"{(plan.runtime_workspace + plan.safety_margin) / GiB:.1f}, and {plan.budget / GiB:.1f} GiB can be "
                "used")
    return None


def _rival(ready: Ready, spec: ModelSpec, command: str) -> Tuple[Config, List[str]]:
    """The user's command as rigtune launches it, on the same commit of the model as the pick."""
    from rigtune.seed import parse_command

    seed = parse_command(command)
    if seed.model != spec.hf_id:
        raise PullRefused(f"--against serves {seed.model}, and this pick serves {spec.hf_id}")
    if seed.revision not in (None, spec.revision):
        raise PullRefused(f"--against pins another commit of the model than the pick ({str(spec.revision)[:12]}): "
                          "leave --revision out to compare both on the pick's")
    if seed.engine not in ready.prepared:
        if not ready.hw.backend_available(seed.engine):
            raise PullRefused(f"--against runs {_engine(seed.engine)}, which is not installed here")
        ready.prepared[seed.engine] = _prepare(ready.reg[seed.engine], spec, ready.hw)
    plan = pipeline.PlanResult(hw=ready.hw, spec=spec, candidates=list(ready.prepared), prepared=ready.prepared)
    try:
        cfg, notes = pipeline.seed_for(ready.hw, spec, plan, ready.reg, command)
    except ValueError as exc:
        raise PullRefused(str(exc).replace("--seed", "--against")) from None
    assert cfg is not None
    return cfg, [n.removeprefix("seed: ") for n in notes if not n.startswith("seed measured as ")]


# --------------------------------------------------------------------------- measuring


def estimate_line(ready: Ready, repeats: int) -> str:
    """How long measuring takes, roughly, said before it starts."""
    runs = 2 * repeats
    low, high = (f"{runs * m:.0f}" for m in RUN_MINUTES)
    size = ready.profile.prepared.arch.checkpoint_bytes if ready.profile.prepared is not None else None
    weights = f"the weights ({size / 1e9:.0f} GB)" if size else "the weights"
    return (f"{runs} runs, each an engine start and its requests: roughly {low} to {high} minutes, more for long "
            f"prompts, and the download of {weights} if they are not here yet")


def download(ready: Ready) -> None:
    """The pinned weights, before the first launch: a slow download would otherwise count as an engine that did not
    start in time. The engines then load that commit from the cache. Only the files in Ready.files are fetched."""
    from huggingface_hub import snapshot_download

    for repo, sha in pins_of(ready.pulled.entry).items():
        try:
            snapshot_download(repo, revision=sha, allow_patterns=ready.files[repo])
        except Exception as exc:
            raise PullRefused(f"{repo} could not be downloaded at commit {sha[:12]}: "
                              f"{_safe_error_text(str(exc))}") from None


def measure(ready: Ready, constraints: Constraints, repeats: int,
            progress: Optional[Callable[[str, Optional[ComparisonRow]], None]] = None) -> ComparisonResult:
    """The pick beside its rival through `rigtune compare`: the same prompts, the runs interleaved, every run kept."""
    from rigtune.layout import apply_replay_fraction

    # As serving the saved pick will: an SGLang split's memory fraction fitted to this machine's free memory now.
    apply_replay_fraction(ready.profile, ready.hw)
    label = ready.rival_label
    extra = {label: ExtraRow(config=ready.rival, source="--against")} if ready.rival is not None else None
    return compare(ready.hw, ready.profile.prepared.spec, ready.profile, ready.prepared, ready.reg,
                         workload=ready.workload, constraints=constraints, include=[label], extra=extra,
                         progress=progress, repeats=repeats, record_runs=True, answers=True, rotate=True,
                         origin={"workload": workload_provenance(ready.workload)},
                         log_dir=cache.logs_dir() / ready.profile.prepared.spec.safe_id / "pull")


def _rival_row(result: ComparisonResult) -> ComparisonRow:
    return result.other_rows()[0]


def _run_text(r: RunRecord) -> str:
    if not r.ok or r.scored_tok_s is None:
        return "failed"
    return f"{r.scored_tok_s:.1f}" + ("" if r.meets_slo else " (over the limits)")


def _gpus(row: ComparisonRow) -> int:
    return max(row.gpus, row.config.tp)


def _row_line(name: str, row: ComparisonRow) -> str:
    if not any(r.ok for r in row.run_records):
        return f"{name}: failed: {_first_line(row.error)}"

    def ms(x: Optional[float], nd: int = 0) -> str:
        return "-" if x is None else f"{x:.{nd}f}"

    return (f"{name}: {ms(row.scored_tok_s, 1)} tok/s at {row.scored_concurrency} users, first token p95 "
            f"{ms(row.scored_ttft_p95_ms)} ms, {ms(row.scored_tpot_ms, 1)} ms a token, on {_gpus(row)} GPU(s); "
            f"tok/s of each run: {', '.join(map(_run_text, row.run_records))}")


def _first_line(error: Optional[str]) -> str:
    lines = (error or "").strip().splitlines()
    return _safe_error_text(lines[0]) if lines else "no error recorded"


def _judge(pick: ComparisonRow, rival: ComparisonRow, share: float = 1.0) -> vd.RowVerdict:
    """`rigtune verdict`'s rule at BAR, on speed alone, with the pick's tokens per second counted at `share`."""
    if share != 1.0:
        pick = pick.model_copy(deep=True)
        for r in pick.run_records:
            r.scored_tok_s = r.scored_tok_s * share if r.scored_tok_s is not None else None
    return vd.judge(pick, rival, vd.Thresholds(stock=BAR, tuner=BAR, expert=BAR))


def _ahead(v: vd.RowVerdict) -> bool:
    return vd.WIN in (v.outcome, v.lean)


def _bits(precision: str) -> int:
    """Bits a value of a weight or KV-cache precision, by its name: 16 for the model's own, 4 for a method that names
    none (AWQ, GPTQ)."""
    if precision == "auto":
        return 16
    found = re.search(r"\d+", precision.lower())
    return int(found.group()) if found else 4


def _lower_precision(pick: Config, rival: Config, whose: str) -> str:
    """Where the pick computes at fewer bits than its rival, which can cost answers as it gains speed; "" if nowhere."""
    out = []
    if _bits(pick.quant) < _bits(rival.quant):
        out.append(f"at {pick.quant}, against {whose} {rival.quant}")
    if _bits(pick.kv_dtype) < _bits(rival.kv_dtype):
        theirs = "16-bit" if rival.kv_dtype == "auto" else rival.kv_dtype
        out.append(f"with its KV cache at {pick.kv_dtype}, against {whose} {theirs} one")
    return ", and ".join(out)


def outcome(ready: Ready, result: ComparisonResult, repeats: int) -> Tuple[bool, List[str]]:
    """(whether the pick is recommended, what to tell the user), by `rigtune verdict`'s rule at BAR: runs that met the
    limits, medians, every round and the ranges of the runs. Stricter in one thing: each of the pick's runs must have
    met the limits. Too few runs for a firm verdict still count, and it is said. A pick on more GPUs than its rival
    must also be faster per GPU, by the same rule. One whose rival meets the limits in no run, or is a stock set-up that
    does not run here, is recommended for that, and the reason is said. A command of the user's own that does not run
    settles nothing: a mistyped flag, or their server still on the GPU, would recommend any pick."""
    judged = result.model_copy(deep=True)
    pick, rival, name = judged.rigtune_row, _rival_row(judged), ready.rival_name
    assert pick is not None
    # The verdict matches a row's answers with its engine's stock row's. The answers the pick must not change are the
    # rival's, so the rival stands there, whatever it runs.
    rival.kind, rival.label = rival.kind or "stock", vd.stock_label(pick)
    v = _judge(pick, rival)
    changed, how = vd.workload_answers(judged, pick)
    lines = [_row_line("the pick", pick), _row_line(name, rival)]
    for row, said in ((pick, "the pick"), (_rival_row(result), name)):  # levels rigtune doubts, or paced itself
        lines += [n.replace(f"doctor ({row.label},", f"{said} (", 1).replace("( ", "(", 1) for n in result.notes
                  if n.startswith(f"doctor ({row.label},")]
    met = len(vd.counted(pick))
    mine, theirs = _gpus(pick), _gpus(rival)
    each = (f"{vd.median(list(vd.counted(pick).values())) / mine:.1f} tok/s a GPU on {mine} GPUs against "
            f"{v.median_tok_s / theirs:.1f} on {theirs}" if met and v.median_tok_s and mine > theirs else "")
    lower = _lower_precision(pick.config, rival.config, "your" if ready.rival is not None else f"{name}'s")
    graded = f", {lower}; its" if lower else ". Its"
    graded += " answers were not graded: rigtune compare --check-answers does that"
    if not any(r.ok for r in pick.run_records):
        why = f"the pick did not run here: {_first_line(pick.error)}"
    elif met < repeats:
        why = f"the pick met your limits in {met} of {repeats} runs"
    elif changed == vd.CHANGED:
        why = f"the pick's answers changed on the workload {how}".replace(rival.label, name)
    elif ready.rival is not None and not any(r.ok for r in rival.run_records):
        return False, lines + [f"not recommended: your command did not run here ({_first_line(rival.error)}), so there "
                               "was nothing to compare the pick with. Nothing was saved; correct the command, stop any "
                               "server still using the GPU, or leave out --against to compare with the stock set-up"]
    elif not any(r.ok for r in rival.run_records):
        return True, lines + [f"recommended: {name} did not run here ({_first_line(rival.error)}), so there was "
                              f"nothing to compare the pick with. The pick met your limits in every run{graded}"]
    elif lost := sum(not r.ok for r in rival.run_records):
        error = _first_line(next(r.error for r in rival.run_records if not r.ok))
        why = (f"{name} failed {lost} of its {repeats} runs ({error}), so its speed is not settled: run this again "
               f"with --repeats {max(3, repeats + 1)}")
    elif not v.counted_runs:
        cards = f", on {mine} GPUs against {theirs}" if mine > theirs else ""
        return True, lines + [f"recommended: the pick is the only one that meets your limits: {name} missed them in "
                              f"every run{cards}{graded}"]
    elif _ahead(v) and each and not _ahead(_judge(pick, rival, theirs / mine)):
        why = f"the pick was faster than {name} ({v.gain * 100:+.1f}%) only because it uses more GPUs: {each}"
    elif _ahead(v):
        few = f"; {repeats} runs each are few, and --repeats 3 is firmer" if v.outcome == vd.PROVISIONAL else ""
        cards = f", and {each}" if each else ""
        return True, lines + [f"recommended: the pick was faster than {name} ({v.gain * 100:+.1f}%{cards}) by more "
                              f"than the noise between runs, and met your limits in every run{few}{graded}"]
    elif v.gain is not None and v.gain < 0:
        why = f"{name} was faster: the pick gave {v.gain * 100:+.1f}% tok/s" + (", within the noise" if v.overlap
                                                                                     else "")
    else:
        why = f"the pick was no faster than {name} by more than the noise between runs ({(v.gain or 0) * 100:+.1f}%)"
    keep = "keep your command" if ready.rival is not None else "keep what you serve with now"
    return False, lines + [f"not recommended: {why}. Nothing was saved; {keep}"]


# --------------------------------------------------------------------------- keeping a pick that won


def save(ready: Ready, result: ComparisonResult, constraints: Constraints, repeats: int,
         seconds: float) -> Path:
    """The winning pick as this machine's own profile, holding what was measured here and where it came from. It is
    filed in the profile cache under a name of its own (option `pulled`), so it never takes the place of a calibrated
    profile and `rigtune serve MODEL` alone never serves it."""
    profile, pulled = ready.profile.model_copy(deep=True), ready.pulled
    pick, rival = result.rigtune_row, _rival_row(result)
    assert pick is not None
    won = TrialResult(config=profile.config, stage="pull", metrics=pick.metrics, replicas=profile.replicas)
    profile.calibration_table = [won] + ([TrialResult(config=rival.config, stage="baseline", metrics=rival.metrics)]
                                         if rival.ok else [])
    beside = ("which did not run" if not rival.ok or rival.scored_tok_s is None
              else f"{rival.scored_tok_s:.1f}" + ("" if vd.counted(rival) else ", over the limits"))
    profile.calibration_trials, profile.calibration_seconds = 2 * repeats, seconds
    profile.served_concurrency = (capacity_level(won, profile.objective, constraints) or pick.scored_concurrency)
    profile.created_at = time.time()
    profile.workload_spec = ready.workload.spec(pick.metrics)
    ttft: Optional[float] = constraints.ttft_ceiling_ms
    if profile.objective == CUSTOM:  # as pipeline.calibrate records it: the goal's own limit, or none
        limit = resolve_goal(CUSTOM, constraints).ttft_limit
        ttft = limit.bound if limit is not None else None
    profile.workload_spec.update(ttft_ceiling_ms=ttft, tpot_ceiling_ms=constraints.tpot_ceiling_ms)
    profile.calibration_constraints = dataclasses.asdict(constraints)
    profile.options = {**pipeline.SearchOptions(ttft_percentile=constraints.ttft_percentile).key(
        profile.objective, constraints, ready.workload), "pulled": pulled.sha256[:16]}
    profile.notes = [f"pulled from {pulled.pinned_ref}, sha256 {pulled.sha256}",
                     f"measured on this machine beside {ready.rival_name} ({rival.config_key}), {repeats} runs each: "
                     f"{pick.scored_tok_s:.1f} tok/s against {beside}"]
    return cache.save(profile)


def serve_command(profile: Profile, path: Path) -> str:
    quoted = f'"{path}"' if sys.platform == "win32" else shlex.quote(str(path))
    return f"rigtune serve {profile.model_id} --profile {quoted}"
