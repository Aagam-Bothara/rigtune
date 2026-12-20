"""Orchestration: probe -> select -> prepare -> plan -> calibrate -> cache -> serve."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from rigtune import __version__, engines, selfcheck
from rigtune import cache as profile_cache
from rigtune.backends import BaseBackend, registry as backend_registry
from rigtune.backends.base import CTX_GRID
from rigtune.calibrate import doctor
from rigtune.calibrate.objectives import (
    CUSTOM,
    Constraints,
    capacity_level,
    close_call_level,
    parse_goal,
    pick,
    resolve_goal,
    strict_refusal,
)
from rigtune.calibrate.pressure import NOTE as PRESSURE_NOTE, allow_overload, polling_note, pressure_note
from rigtune.calibrate.search import ProgressFn, StagedSearch, SubprocessTrialRunner, TrialRunner
from rigtune.calibrate.workload import Workload, get_workload, with_minimum_requests
from rigtune.hardware import hardware_hash, llmtrace_version, probe
from rigtune.hfconfig import resolve_revision
from rigtune.ledger import Ledger, LedgerRunner
from rigtune.memory import MemoryModel, plan as memory_plan
from rigtune.models import (
    Config,
    GiB,
    HardwareDescriptor,
    MemoryEstimate,
    MiB,
    ModelSpec,
    PreparedModel,
    Profile,
    TrialResult,
)
from rigtune.parallel import explicit_parallel, explicit_parallel_flags
from rigtune.quantized import PREQUANTIZED, STORED, is_stored
from rigtune.selector import select_backends

logger = logging.getLogger(__name__)

AUTO_QUANT = "auto"


def allowed_quants(supported: List[str], quants: Optional[List[str]]) -> Optional[List[str]]:
    """The precisions a backend may prepare under --quant. None: the backend lists none, so it decides.

    `auto` (the default) is every supported precision except the Hub's pre-quantized checkpoints:
    4-bit AWQ and GPTQ, which on Qwen2.5 3B and 7B raised perplexity by 26-36% where fp8 cost 1-2%,
    and 8-bit W8A8, whose quality has not been measured. A server should not trade quality away
    unless asked: `--quant auto,awq` or `--quant auto,w8a8` adds them back.
    """
    if not supported:
        return None
    wanted = quants if quants is not None else [AUTO_QUANT]
    return [q for q in supported if q in wanted or (AUTO_QUANT in wanted and q not in PREQUANTIZED)
            or (is_stored(q) and any(s in wanted for s in STORED))]  # served as stored: in place of 16-bit


@dataclass
class PlanResult:
    hw: HardwareDescriptor
    spec: ModelSpec
    candidates: List[str]
    prepared: Dict[str, PreparedModel] = field(default_factory=dict)
    feasible: Dict[str, List[Tuple[Config, MemoryEstimate]]] = field(default_factory=dict)
    considered: Dict[str, int] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)  # for the profile, such as a Hub lookup that failed
    # An engine of which nothing fits on one GPU: the fewest GPUs, as tensor-parallel width, that hold the model. Its
    # configurations in `feasible` are planned at that width under a layout that may use them (`sharded`); otherwise
    # it has none, and this is what to say (`needs_gpus`).
    sharded: Dict[str, int] = field(default_factory=dict)
    needs_gpus: Dict[str, int] = field(default_factory=dict)

    @property
    def all_feasible(self) -> List[Config]:
        return [c for cfgs in self.feasible.values() for c, _ in cfgs]

    @property
    def total_considered(self) -> int:
        return sum(self.considered.values())


KEEPS = ("precision", "kv", "context")  # --keep: what of the seed command the pick keeps


def _single_language_seed(command: Optional[str]) -> bool:
    """Only a single-GPU vLLM seed can opt a multimodal model into text-only calibration."""
    if not command or command == "recipe":
        return False
    from rigtune.seed import parse_command

    try:
        seed = parse_command(command)
    except ValueError:
        return False  # seed_for supplies the ordinary actionable error
    return (seed.engine == "vllm" and bool(seed.fields.get("text_only"))
            and seed.fields.get("tp", 1) == 1 and seed.fixed_args is None)


@dataclass
class SearchOptions:
    """Switches for the optional search dimensions. The defaults explore everything that is safe."""

    # None = auto: every supported precision but 4-bit checkpoints. A list may include "auto".
    quants: Optional[List[str]] = None
    kv_quant: bool = True  # quantized KV caches
    speculative: bool = True  # n-gram and draft-model speculative decoding
    # --speculative all: also the methods that have never run on hardware (SGLang's n-gram, EAGLE3 head and draft
    # model, vLLM's EAGLE3 head, a checkpoint's own MTP head on both), the engines' choice after speculation and a
    # third speculation setting per engine.
    speculative_all: bool = False
    drafts: str = "table"
    draft: Optional[str] = None
    hub: str = "on"
    # --kernel: one engine kernel setting (rigtune.kernels) tried on each tuned engine's leader as a full trial.
    kernel: Optional[str] = None
    # --tune-kernels: minutes for tuning vLLM's fused-MoE table on this card when vLLM fell back to its default
    # (rigtune.moe_tune); needs --kernel auto. None: off.
    tune_kernels: Optional[int] = None
    prefix_cache: bool = True  # keep prefix caching on, and tune it for shared-prefix workloads
    phase_tuning: bool = True  # the prefill-knob stage
    combine: bool = True  # combinations of the strategies that were promising on their own
    budget_s: Optional[float] = None  # --budget: seconds of calibration, after which later trials are skipped
    ttft_percentile: int = 95  # --ttft-percentile: which time to first token the ceiling applies to
    confirm: bool = True  # --confirm: re-measure the best three configurations and choose on those runs
    confirm_rounds: int = 1  # --confirm-rounds: fresh runs of each of those, choosing on each one's median run
    min_requests: Optional[int] = None  # --min-requests: requests at every measured level (workload.with_minimum_requests)
    all_levels: bool = False  # --all-levels: measure every concurrency level of every trial (no early stop)
    explore: bool = False  # --explore: random draws around the leader after the stages (off: see search.py)
    # --quality-probe: measure how far each precision's answers drift from the most faithful precision that
    # runs, and record it in the profile (quality.py). It does not gate the search: the comparison saturates,
    # so there is no threshold worth enforcing. Off by default because it costs two short passes per precision.
    quality_probe: bool = False
    # --eval-set: grade each weight precision on labelled items and serve one below the most precise format only
    # when its accuracy loss is certified to be under max_accuracy_loss points (accuracy_gate.py). None = off.
    eval_set: Optional[str] = None
    max_accuracy_loss: float = 3.0  # --max-accuracy-loss, points
    eval_items: int = 300  # --eval-items: the first N items (0 = all)
    # --eval-attempts: configurations the final-quality stage may grade beyond those already graded (search.py)
    eval_attempts: int = 3
    # --report-reuse: launch engines with their per-request cached-token reports for a flat workload too (a session
    # file always has them), so a flattened control records the reuse it got. It adds a launch flag, so a profile
    # calibrated with it is cached under its own name.
    report_reuse: bool = False
    # --kv-tier auto: after the variant stages, try a host-RAM (and perhaps disk) KV-cache tier on each tuned
    # engine's leader when its session trial shows the working set outgrowing the GPU pool (tier_variants_fn).
    # Session files only. "off" (the default) changes nothing: no trial, no launch flag, no cache-key entry.
    kv_tier: str = "off"
    # --seed: the command the user (or a model's recipe) would run, measured first so the pick is never measured
    # below it, and improved from by the later stages (rigtune.seed). None = the grid alone.
    seed: Optional[str] = None
    # --keep: what of the seed every trial keeps (KEEPS): its weight precision, its KV-cache type, at least its
    # context. The drop-in prefix keeps all three unless the user's own options say otherwise. Empty = none.
    keep: Tuple[str, ...] = ()

    # --arrival-rate (efficiency only): requests per second the server will see. Trials are then scored by joules
    # per request at that rate, the card's idle draw and wind-down included (calibrate/rate.py). None = J/token.
    arrival_rate: Optional[float] = None
    # --rate-check: with an arrival rate, re-measure the pick once with Poisson arrivals at it (search.py).
    rate_check: bool = True
    text_only: bool = False
    fast: bool = False  # --fast changes the search order and verification policy, never the requested budget

    def key(self, objective: Optional[str] = None, constraints: Optional[Constraints] = None,
            workload: Optional[Workload] = None) -> Dict[str, str]:
        """Options that change the pick, recorded in the profile and in its cache path: the non-default
        ones, and for `balanced` (the objective with a TTFT ceiling) the percentile unless it is the
        median. Balanced profiles from before the percentile existed were picked by the median and
        carry no key for it, so they are served only where the median is asked for.

        Constraints that differ from the ones a calibration of this workload uses by default (a --ttft-ceiling,
        --tpot-ceiling or --tok-s-floor) add a fingerprint of the differing fields, so a pick made for one target
        is never served for another; the defaults add nothing, so their profiles keep their names.

        A custom goal (objective "custom") names what it optimises; its limits are in that fingerprint, which covers
        the goal's text. The text itself never goes into a file name: `<` and `>` are not allowed there on Windows."""
        out: Dict[str, str] = {}
        if self.text_only:
            out["text_only"] = "on"
        if self.fast:
            out["fast"] = "on"
        if self.drafts != "table" or self.draft:
            out["drafts"] = "verified"
        if self.draft:
            from rigtune.pairing import is_local, read_files
            identity = read_files(self.draft).sha if is_local(self.draft) else self.draft
            out["draft"] = hashlib.sha256(str(identity).encode()).hexdigest()[:16]
        if self.kernel:  # "auto" or one setting in its canonical spelling, hashed for safe file names
            if self.kernel == "auto":
                out["kernel"] = "auto"
            else:
                from rigtune.kernels import canonical
                out["kernel"] = hashlib.sha256(canonical(self.kernel).encode()).hexdigest()[:16]
        if self.tune_kernels:  # its minutes, as --budget keys its seconds: a shorter tuning is another pick
            out["tune_kernels"] = f"{int(self.tune_kernels)}m"
        if self.quants is not None:
            out["quant"] = "+".join(self.quants)
        if not self.kv_quant:
            out["kv"] = "off"
        if not self.speculative:
            out["spec"] = "off"
        elif self.speculative_all:
            out["spec"] = "all"
        if not self.prefix_cache:
            out["prefix"] = "off"
        if not self.phase_tuning:
            out["prefill"] = "off"
        if not self.combine:
            out["combine"] = "off"
        if not self.confirm:
            out["confirm"] = "off"
        if self.confirm_rounds != 1:
            out["rounds"] = str(self.confirm_rounds)
        if self.min_requests is not None:
            out["samples"] = str(self.min_requests)
        if self.all_levels:
            out["levels"] = "all"
        if self.explore:
            out["explore"] = "on"
        if self.quality_probe:  # the probe costs trials' time, so a probed profile is cached under its own name
            out["quality"] = "on"
        if self.budget_s is not None:  # a budgeted profile is never served where a full one was asked for
            out["budget"] = f"{int(self.budget_s)}s"
        if self.eval_set:  # a gated profile answers a different question; ungated cache paths are untouched
            out["eval"] = f"{Path(self.eval_set).stem}-{self.eval_items or 'all'}"
            out["maxloss"] = f"{self.max_accuracy_loss:g}"
            # The served configuration itself is certified (search.stage_final_quality), not only its weights:
            # gated profiles from before that were checked to a weaker contract and are not served for this one.
            # v2: a thinking template is graded with thinking off, and answers get 1024 tokens, not 512; a v1
            # profile of a thinking model was graded on answers cut off mid-thought.
            out["gate"] = "full-v2"
            if self.eval_attempts != 3:
                out["evaltries"] = str(self.eval_attempts)
        if self.report_reuse:
            out["reuse"] = "on"
        if self.seed:  # a seeded profile measured a command the grid may not hold: cached under its own name
            from rigtune.seed import RECIPE, canonical

            text = self.seed if self.seed == RECIPE else canonical(self.seed)
            if text == RECIPE:  # the recipes it may resolve to (the model and GPU are in the cache path already)
                from importlib import resources

                text += resources.files("rigtune").joinpath("data", "recipes.json").read_text(encoding="utf-8")
            out["seed"] = hashlib.sha256(text.encode()).hexdigest()[:16]
        if self.keep:  # a pick held to the seed's settings is never served where a free one was asked for
            out["keep"] = "+".join(k for k in KEEPS if k in self.keep)
        if self.kv_tier != "off":
            out["tier"] = self.kv_tier
        if workload is not None and workload.overload:  # picked among configurations the plan otherwise leaves out
            out["overload"] = f"{workload.overload:g}"
        if self.arrival_rate is not None:  # picked for one rate; J/token profiles keep their names
            out["rate"] = f"{self.arrival_rate:g}rps"
            if not self.rate_check:  # a profile without the check's evidence is not served where it was asked for
                out["ratecheck"] = "off"
        if objective == "balanced" and self.ttft_percentile != 50:
            out["ttft"] = f"p{self.ttft_percentile}"
        effective = effective_constraints(constraints, workload, self)
        if objective == CUSTOM:
            if effective.goal is None:
                raise ValueError("the custom objective needs a goal (Constraints.goal)")
            out["optimise"] = parse_goal(effective.goal).optimise
        changes = constraint_changes(effective, default_constraints(workload, self))
        if changes:
            encoded = json.dumps(changes, sort_keys=True)
            out["limits"] = hashlib.sha256(encoded.encode()).hexdigest()[:16]
        return out

    def search_quants(self) -> Optional[List[str]]:
        """The precisions calibration prepares. `auto` leaves the Hub's pre-quantized checkpoints out on quality
        measured elsewhere (4-5 GSM8K points on Qwen2.5-3B); with an eval set the gate measures that cost here and
        refuses what it cannot certify, so `auto` takes them too: on a 14B at 24 GB, GPTQ measured 3.9x the best
        fp8 configuration. An explicit list without `auto` is left as the user wrote it."""
        if not self.eval_set or (self.quants is not None and AUTO_QUANT not in self.quants):
            return self.quants
        return list(dict.fromkeys([*(self.quants or [AUTO_QUANT]), *PREQUANTIZED]))

    def allows(self, quant: str) -> bool:
        """Whether --quant permits this precision (see allowed_quants and search_quants)."""
        return quant in (allowed_quants([quant], self.search_quants()) or [])


def default_constraints(workload: Optional[Workload], opts: SearchOptions) -> Constraints:
    """The constraints calibrate() scores with when the caller gives none."""
    w = workload or get_workload("default")
    out = Constraints(ttft_ceiling_ms=w.ttft_ceiling_ms, tpot_ceiling_ms=w.tpot_ceiling_ms,
                      ttft_percentile=opts.ttft_percentile)
    return dataclasses.replace(out, arrival_rate=opts.arrival_rate) if opts.arrival_rate is not None else out


def effective_constraints(constraints: Optional[Constraints], workload: Optional[Workload],
                          opts: SearchOptions) -> Constraints:
    """The constraints a calibration with these arguments scores with (calibrate() applies the arrival rate)."""
    out = constraints or default_constraints(workload, opts)
    return dataclasses.replace(out, arrival_rate=opts.arrival_rate) if opts.arrival_rate is not None else out


def _canonical(value: Any) -> Any:
    """One form per value, so 50 and 50.0 compare and fingerprint alike."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def constraint_changes(constraints: Union[Constraints, Dict[str, Any]], baseline: Constraints) -> Dict[str, Any]:
    """The fields of `constraints` (an object, or one recorded as a dict) that differ from `baseline`, canonical.
    A field missing from a record, or added to Constraints later, counts as its default, so a new field left at
    its default changes no fingerprint and invalidates no cached profile."""
    record = constraints if isinstance(constraints, dict) else dataclasses.asdict(constraints)
    out: Dict[str, Any] = {}
    for f in dataclasses.fields(baseline if isinstance(constraints, dict) else constraints):
        default = f.default if f.default is not dataclasses.MISSING else None
        value = _canonical(record.get(f.name, default))
        if value != _canonical(getattr(baseline, f.name, default)):
            out[f.name] = value
    return out


def _cached_in_mode(opts: SearchOptions, force_backend: Optional[str], constraints: Optional[Constraints],
                    workload: Workload, load: Callable[["SearchOptions"], Optional[Profile]]) -> Optional[Profile]:
    """The usable cached profile `load` finds for these options, else None. A single-GPU language-only seed without
    --text-only is promoted to text-only by calibrate when its model is multimodal, and its profiles (and a layout or
    phases built on one) are saved under the text-only key: that key is looked up too, and each cached profile must
    match its own mode's model kind, which only a profile records (the command alone cannot tell)."""
    implicit = not opts.text_only and _single_language_seed(opts.seed)
    for mode in (opts, dataclasses.replace(opts, text_only=True)) if implicit else (opts,):
        cached = load(mode)
        if implicit and cached is not None:
            pm = cached.prepared_all.get("vllm") or cached.prepared
            if pm is None or pm.arch.multimodal_arch != mode.text_only:
                continue
        if _usable(cached, mode, force_backend, constraints, workload):
            return cached
    return None


def _usable(cached: Optional[Profile], opts: SearchOptions, force_backend: Optional[str],
            constraints: Optional[Constraints] = None, workload: Optional[Workload] = None) -> bool:
    """Serve a cached profile only if it matches the forced backend and the current --quant: a
    profile calibrated when `auto` still picked 4-bit checkpoints must not outlive that default. A gated
    profile must also have been graded on the same eval set: its name is in the cache path, its contents are not.
    It must also have been scored with today's constraints: the cache path carries a fingerprint of the non-default
    ones, and this checks the record itself, so a workload whose default ceiling has changed is not served from a
    pick made for the old one. A profile that recorded no constraints (written before they were) is recalibrated."""
    if cached is None or (force_backend is not None and cached.backend != force_backend):
        return False
    if opts.text_only and (cached.backend != "vllm" or not cached.config.text_only
                           or cached.options.get("text_only") != "on"
                           or cached.launch_args.count("--language-model-only") != 1):
        return False
    if opts.seed:
        # Older searches could carry the command's flags onto other widths or even choose
        # another engine. Keep the cache name, but only replay the actual command.
        from rigtune.seed import RECIPE, parse_command

        if opts.seed != RECIPE:
            try:
                seed = parse_command(opts.seed)
            except ValueError:
                return False
            if explicit_parallel_flags(seed.extra):
                rows = cached.calibration_table
                if (cached.replicas != 1 or cached.disagg is not None or len(rows) != 1
                        or rows[0].stage != "seed" or rows[0].config != cached.config
                        or not cached.config.fixed_parallel
                        or cached.config.tp != seed.fields.get("tp", 1) or cached.config.extra != seed.fixed_args):
                    return False
    if opts.drafts == "verified" or opts.draft:
        from rigtune.pairing import restore_local_paths
        models = list(cached.prepared_all.values()) + ([cached.prepared] if cached.prepared else [])
        if not all(restore_local_paths(pm, opts.draft) for pm in models):
            return False
    if not cached.calibration_constraints:
        logger.info("cached profile for %s records no calibration constraints (written by an earlier rigtune); "
                    "recalibrating once", cached.model_id)
        return False
    wanted = effective_constraints(constraints, workload, opts)
    differ = constraint_changes(cached.calibration_constraints, wanted)
    if differ:
        was = ", ".join(f"{k} {cached.calibration_constraints.get(k)} -> {getattr(wanted, k, None)}"
                        for k in sorted(differ))
        logger.info("cached profile for %s was calibrated for other constraints (%s); recalibrating",
                    cached.model_id, was)
        return False
    if opts.eval_set:
        from rigtune.evalset import eval_set_sha256

        if cached.eval_set is None or cached.eval_set.sha256 != eval_set_sha256(opts.eval_set):
            return False
    return opts.allows(cached.config.quant)


def level_rule(objective: str, constraints: Constraints, opts: SearchOptions,
               power_points: Optional[list] = None) -> Optional[Callable]:
    """How a calibration trial measures its concurrency levels: busiest first, stopping once one settles the
    score (objectives.enough_level), or every level (None). Every level with --all-levels, which exists to
    check that shortcut, and with a power stage, which compares energy per token over every level."""
    if power_points or opts.all_levels:
        return None
    from rigtune.calibrate.objectives import enough_level

    return enough_level(objective, constraints)


EFFICIENCY_IDLE_TAIL_S = 3.0
RATE_IDLE_TAIL_S = 6.0


def idle_tail_for(objective: str, opts: SearchOptions) -> float:
    """Seconds each trial stays measured after its last request, for the card's idle draw and wind-down.

    Only `efficiency` records them: the other objectives never look at energy beyond a tie-break, and their
    trials keep their timing exactly. 3 s holds about 30 samples at NVML's 100 ms, of which the last second gives
    idle power once a wind-down of a second or two is over. With an arrival rate the pick depends on both
    figures, so the tail is doubled to leave a slower wind-down room to finish before idle is read.
    """
    if objective != "efficiency":
        return 0.0
    return RATE_IDLE_TAIL_S if opts.arrival_rate is not None else EFFICIENCY_IDLE_TAIL_S


def spec_state_notes_for(hw: HardwareDescriptor, reg: Dict[str, BaseBackend], plan: "PlanResult", cfg: Config,
                         opts: SearchOptions, workload: Optional[Workload] = None) -> List[str]:
    """Notes for the speculation settings a hybrid model's recurrent state keeps from the pick's batch
    (rigtune.memory.spec_state_notes), drafting the lengths the speculation stage tried for the workload's busiest
    level (spec_stage_fn). Empty for models without linear-attention layers."""
    pm = plan.prepared.get(cfg.backend)
    if not opts.speculative or pm is None or not pm.arch.linear_layers:
        return []
    from rigtune.memory import spec_state_notes

    be = reg[cfg.backend]
    gmu = cfg.gmu_before_spec if cfg.gmu_before_spec is not None else cfg.gpu_memory_utilization
    base = cfg.model_copy(update={"spec_decode": None, "spec_head_quant": None,
                                  "gpu_memory_utilization": gmu, "gmu_before_spec": None})
    try:
        busiest = (max(workload.concurrencies, default=0) or None) if workload is not None else None
        variants = be.spec_variants(base, pm, hw, opts.speculative_all, min_batch=busiest)
        return spec_state_notes(hw, pm, be.memory_model(hw), base, variants)
    except Exception as exc:
        logger.debug("no speculation state notes for %s: %s", cfg.key(), exc)
        return []


_COPY_WORKLOADS = frozenset({"extract", "code-edit"})


def prioritize_spec_variants(variants: List[Config], workload: Workload) -> List[Config]:
    """Order `--speculative all` variants by expected throughput payoff so budgeted runs measure the highest-yield
    methods first (checkpoint own drafter / MTP / Hub block drafters / EAGLE3 before n-gram lookup)."""
    from rigtune import speculative as sp

    copy_heavy = workload.name in _COPY_WORKLOADS

    def rank_key(c: Config) -> Tuple[int, int]:
        spec = c.spec_decode or ""
        kind, repo, k = sp.parse(spec)
        if copy_heavy:
            order = {"suffix": 0, "dspark": 1, "dflash": 2, "mtp": 3, "eagle3": 4,
                     "draft": 5, "assist": 5, "ngram_gpu": 6, "ngram": 7}
            return order.get(kind, 9), -k
        if kind == "dspark" and repo is None:  # checkpoint's own block drafter (e.g. Inkling 2)
            return 0, -k
        order = {"mtp": 1, "dspark": 2, "dflash": 3, "eagle3": 4,
                 "draft": 5, "assist": 5, "suffix": 6, "ngram_gpu": 7, "ngram": 8}
        return order.get(kind, 9), -k

    return sorted(variants, key=rank_key)


def spec_stage_fn(hw: HardwareDescriptor, reg: Dict[str, BaseBackend], plan: "PlanResult", opts: SearchOptions,
                  workload: Workload, notes: List[str]):
    """The speculation stage's variants for a leader. The workload's busiest level is passed on, so a checkpoint's
    own MTP head that does not fit at the leader's batch can be tried at a smaller batch that still covers it; what
    the backends say about that (spec_notes) is collected in `notes`, once each, for the profile."""
    busiest = max(workload.concurrencies, default=0) or None

    def fn(c: Config) -> List[Config]:
        be, pm = reg[c.backend], plan.prepared[c.backend]
        for n in be.spec_notes(c, pm, hw, opts.speculative_all, min_batch=busiest):
            if n not in notes:
                notes.append(n)
        variants = be.spec_variants(c, pm, hw, opts.speculative_all, min_batch=busiest)
        return prioritize_spec_variants(variants, workload) if opts.speculative_all else variants

    return fn


def setting_refusal(hw: HardwareDescriptor, be: BaseBackend, pm: PreparedModel, c: Config) -> Optional[str]:
    """Why `c` leaves no room for what the engine allocates beside its pool, or for a whole batch; None when it does."""
    # SGLang 0.5.19 captures prefill CUDA graphs up to its prefill budget, outside its memory fraction: on an
    # RTX 4090 (24 GB) every trial with a budget of 8192 or 16384 ran out of memory at start-up, at 93% and
    # at 88% reserved, in four calibrations.
    if (c.backend == "sglang" and hw.gpu is not None and hw.gpu.vram_total_bytes < 32 * GiB
            and (c.prefill_budget or 0) >= 8192):
        return (f"SGLang runs out of memory at start-up with a prefill budget of {c.prefill_budget} on a GPU under "
                "32 GiB")
    # SGLang: a draft or EAGLE3 head needs its weights' room outside the reservation, a DFlash or DSpark drafter its
    # logits buffer at this batch (SglangBackend.spec_fraction); a second model of unknown size gets a limit of 0,
    # so it is never combined in.
    cap = getattr(be, "spec_fraction", None)
    limit = cap(c.spec_decode, pm, hw, c.batch) if cap is not None and c.spec_decode else None
    if limit is not None and (c.gpu_memory_utilization or 0) > limit + 1e-9:
        return f"it reserves {c.gpu_memory_utilization:.0%} of the GPU, which leaves no room for its draft model"
    if c.prefill_budget is not None and c.prefill_budget < c.batch and not c.backend.startswith("llamacpp"):
        return f"its prefill budget of {c.prefill_budget} is under its batch of {c.batch}"
    return None


def combination_fits(hw: HardwareDescriptor, reg: Dict[str, BaseBackend], plan: "PlanResult"):
    """Whether a combined config can run: it must fit in memory, and on vLLM and SGLang the prefill
    budget must cover the batch (each stage keeps that true on its own; a combination may not)."""
    from rigtune.memory import estimate

    def fn(c: Config) -> bool:
        pm = plan.prepared.get(c.backend)
        if pm is None or reg[c.backend].known_failure(c) or reg[c.backend].config_refusal(c, pm):
            return False
        if c.kv_tier is not None and tier_refusal(hw, reg[c.backend], pm, c) is not None:
            return False  # a combination may carry a tier to a config its engine or the host cannot give one
        if setting_refusal(hw, reg[c.backend], pm, c) is not None:
            return False
        try:
            return estimate(hw, pm, c, reg[c.backend].memory_model(hw)).feasible
        except Exception:
            return False

    return fn


# --------------------------------------------------------------------------- KV-cache tiers (--kv-tier auto)

# The gate and the sizing, from the design reviewed for this stage (docs/decisions.md). Starting points, not
# measurements: the GPU validation in docs/benchmarks.md is what would confirm or move them.
TIER_NOTES = ("KV-cache tier tried", "no KV-cache tier tried")  # how tier_variants_fn's notes start
TIER_WORKING_SET_GATE = 0.8  # try a tier once the working set is over 0.8x the GPU pool
TIER_HEADROOM = 1.25  # a tier sized at 1.25x the working set
TIER_OVER_POOL = 1.2  # and offered only above 1.2x the GPU pool: offloading is immediate, so a smaller tier
#                       only mirrors the pool (vLLM 0.29 docs/features/kv_offloading_usage.md)
# The gate is the working set against the pool alone. A reuse shortfall cannot open it on its own: below
# 0.8x the pool, 1.25x the working set is under 1.0x the pool, never the 1.2x a tier needs.


def _host_room(hw: HardwareDescriptor, be: BaseBackend, engines: int = 1,
               pinned: int = 0) -> Tuple[int, str]:
    """Host bytes the tiers of `engines` engines may take together on `be`, and what binds: the planner's budget with
    the reserve ("host RAM"), or the engine's own cap where that is lower (vLLM: "/dev/shm", one for the machine).
    The reserve is left once per engine: it covers the engine's own host memory, and SGLang checks its 10 GiB against
    what its siblings' pools and processes left free (0.5.23 srt/mem_cache/pool_host/base.py lines 104-107)."""
    from rigtune.memory import host_tier_budget

    room = host_tier_budget(hw, (be.tier_host_reserve() + pinned) * engines)
    cap = be.tier_host_cap()
    if cap is not None and cap < room:
        return cap, "/dev/shm, where vLLM keeps its CPU tier,"
    return room, "host RAM"


def tier_refusal(hw: HardwareDescriptor, be: BaseBackend, pm: PreparedModel, c: Config,
                 engines: int = 1) -> Optional[str]:
    """Why `c`, which carries a KV-cache tier, cannot run here, or None when it can: the engine's own rules,
    the host RAM it would take, and for a disk tier the engine's file tier, the directory rule and disk. With
    `engines` above 1 (the replicas layout) each of them gets a tier of that size, and all are budgeted together."""
    reason, need = tier_fixed_refusal(be, pm, c, replicas=engines > 1)
    return reason or tier_room_refusal(hw, be, c, need, engines, pm)


def tier_fixed_refusal(be: BaseBackend, pm: PreparedModel, c: Config,
                       replicas: bool = False) -> Tuple[Optional[str], int]:
    """The part of tier_refusal that what is free on the host does not change, and so no wait either: (why `c`'s tier
    cannot run, the host RAM one engine's tier takes where it can). It may read a model's config, from the Hub too."""
    from rigtune import kvtier

    host_gib, disk_gib = c.tier_gib
    reason, need = be.tier_check(c, pm, host_gib * GiB)
    if not reason and replicas and disk_gib:
        reason = "replicas get a tier in host RAM only"
    if not reason and disk_gib:
        reason = be.tier_disk_refusal() or kvtier.refusal(kvtier.tier_root())
    return reason, (0 if reason else need)


def tier_room_refusal(hw: HardwareDescriptor, be: BaseBackend, c: Config, need: int,
                      engines: int = 1, pm: Optional[PreparedModel] = None) -> Optional[str]:
    """The part of tier_refusal that depends on the host as it is now: its kind of memory, the host RAM and /dev/shm
    free for `engines` tiers of `need` bytes each, and the disk free for a disk tier."""
    from rigtune import kvtier
    from rigtune.memory import disk_tier_budget

    host_gib, disk_gib = c.tier_gib
    if host_gib and hw.gpu is not None and hw.gpu.unified_memory:
        # The GPU's KV cache is already in system memory: a host tier would take from the same pool it relieves.
        return (f"{hw.gpu.name} has no memory of its own (it shares the system's), so a CPU tier would take from "
                "the memory the GPU's KV cache is already in")
    need = need * engines
    pinned = pm.engram_for(c)[1] if isinstance(pm, PreparedModel) else 0
    room, binding = _host_room(hw, be, engines, pinned)
    if need > room:
        if engines > 1:
            return (f"the tiers of {engines} engines take {need / GiB:.0f} GiB of host RAM together and "
                    f"{room / GiB:.0f} GiB of {binding} is free")
        return (f"the tier takes {need / GiB:.0f} GiB of host RAM and {room / GiB:.0f} GiB of {binding} is "
                "free")
    if disk_gib:
        root = kvtier.tier_root()
        if disk_gib * GiB > disk_tier_budget(root):
            return f"{disk_gib} GiB of disk is not free under {root}"
    return None


def gpu_pool_bytes(leader: TrialResult, hw: HardwareDescriptor, pm: PreparedModel, mm) -> Tuple[int, str]:
    """The GPU KV-cache pool `leader` ran with, in bytes, and where the figure came from. "measured": what the
    engine logged it allocated (rigtune.memlog: vLLM's "Available KV cache memory", which is num_blocks x the
    page size of every KV cache group, recurrent state included; SGLang's pools summed). Not vLLM's "GPU KV
    cache size" line: that is max_concurrency x max_model_len (v1/core/kv_cache_utils
    .update_kv_cache_capacity), not tokens per pool, for a hybrid model. "planned": the memory fraction less
    weights and workspace."""
    measured = leader.memory.measured if leader.memory is not None else None
    if measured is not None and measured.kv_mb:
        return int(measured.kv_mb * MiB), "measured"
    c = leader.config
    if hw.gpu is None or c.gpu_memory_utilization is None:
        return 0, "unknown"
    reserved = int(c.gpu_memory_utilization * hw.gpu.vram_total_bytes)
    device_weights = pm.weights_for(c.quant) - pm.engram_for(c)[0]
    return max(0, reserved - device_weights - mm.runtime_workspace), "planned"


MAX_AUTO_KERNELS = 4  # cap auto kernel search trials per engine so calibration stays bounded


_TOPK_KEYS = ("num_experts_per_tok", "top_k_experts", "moe_topk", "num_experts_per_token")


def _experts_group(groups: Dict[str, Any]) -> Dict[str, Any]:
    """The compressed-tensors quantization group the routed experts use: the one whose targets name experts and not
    the shared ones (a shared expert is a plain MLP, not the fused-MoE kernel), else the only group. Raises
    ValueError saying why when the groups do not say which: failing safe, as the scale layout would be a guess."""
    groups = {str(k): g for k, g in groups.items() if isinstance(g, dict)}

    def targets(g: Dict[str, Any]) -> List[str]:
        return [str(t) for t in (g.get("targets") or [])]

    def routed(target: str) -> bool:
        return "expert" in target.lower() and "shared" not in target.lower()
    named = [k for k, g in groups.items() if any(routed(t) for t in targets(g))]
    if len(named) == 1:
        return groups[named[0]]
    if not named and len(groups) == 1:
        return next(iter(groups.values()))
    lead = "the model's quantization groups do not say which one its routed experts use"
    if len(named) > 1:
        raise ValueError(f"{lead}: {' and '.join(sorted(named))} both target routed experts")
    mixed = [(k, t) for k, g in groups.items() for t in targets(g) if "expert" in t.lower()]
    if mixed:
        k, t = mixed[0]
        raise ValueError(f"{lead}: {k} targets {t}, which names shared experts too, beside "
                         f"{len(groups) - 1} other group(s)")
    raise ValueError(f"{lead}: none of its {len(groups)} quantization groups names the experts")


def moe_shape(model_dir: str, file_name: str) -> Dict[str, Any]:
    """The tuning worker's spec for one missing MoE table (rigtune.moe_tune_worker): the expert count, width and
    weight type from the table's name, and the hidden size, top-k, activation and fp8 scale layout from the model's
    own config.json (a multimodal wrapper's text_config read first). Raises ValueError when any is not stated."""
    import json as _json

    from rigtune import moe_tables

    name = moe_tables.parse_name(file_name)
    if name is None:
        raise ValueError(f"{file_name} is not an MoE table name")
    path = Path(model_dir) / "config.json"
    try:
        outer = _json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"the model's config.json could not be read ({type(exc).__name__})") from None
    cfg = dict(outer)
    if isinstance(outer.get("text_config"), dict):
        cfg.update(outer["text_config"])
    hidden = cfg.get("hidden_size")
    topk = next((cfg[k] for k in _TOPK_KEYS if type(cfg.get(k)) is int and cfg[k] > 0), None)
    act = str(cfg.get("hidden_activation") or cfg.get("hidden_act") or "")
    if type(hidden) is not int or hidden <= 0:
        raise ValueError("the model's config states no hidden_size")
    if topk is None:
        raise ValueError(f"the model's config states no experts' top-k ({', '.join(_TOPK_KEYS)})")
    # vLLM's MoEActivation names (fused_moe/activation.py, v0.33.0): GELU's tanh approximation is "gelu_tanh"
    activation = {"silu": "silu", "gelu": "gelu", "gelu_tanh": "gelu_tanh", "gelu_new": "gelu_tanh",
                  "gelu_pytorch_tanh": "gelu_tanh"}.get(act)
    if activation is None:
        raise ValueError(f"the model's MoE activation {act!r} is not one the tuner runs (silu, gelu, gelu_tanh)")
    per_channel = per_token = False
    if name.dtype == "fp8_w8a8" and name.block_shape is None:
        quant = outer.get("quantization_config") or {}
        groups = quant.get("config_groups") if isinstance(quant, dict) else None
        group = _experts_group(groups) if isinstance(groups, dict) and groups else {}
        weights = group.get("weights") or {}
        acts = group.get("input_activations") or {}
        per_channel = weights.get("strategy") == "channel"
        per_token = acts.get("strategy") == "token" and bool(acts.get("dynamic"))
    return {"E": name.experts, "N": name.width, "K": hidden, "topk": topk, "dtype": name.dtype,
            "block_shape": list(name.block_shape) if name.block_shape else None, "activation": activation,
            "per_channel": per_channel, "per_token": per_token}


MIN_TUNE_ROOM_S = 120  # with less of the calibration budget left, --tune-kernels does not start


def moe_tuned_variant(leader: TrialResult, be: BaseBackend, pm: PreparedModel, minutes: Optional[int],
                      room: Optional[Callable[..., Optional[float]]] = None,
                      engine_version: Optional[str] = None, trials_after: int = 1
                      ) -> Tuple[Optional[Config], Optional[str]]:
    """--tune-kernels: (one config staging MoE tables tuned here for the leader's missing shapes, a note), when vLLM
    fell back to its default MoE kernel config on `leader`; (None, a note saying why not and what it cost) when
    tuning could not finish; (None, None) without the option or without a fallback. A table tuned earlier for the
    same model, revision, engine, card, shape and software is reused once it still validates. The tuning runs while
    no engine holds the GPU, inside the calibration budget (`room`: seconds left, None without a budget) and at most
    `minutes` (rigtune.moe_tune.TUNE_SECONDS)."""
    import os
    import sys
    import time

    from rigtune import hfconfig, kernels, moe_tables, moe_tune
    from rigtune.backends import vllm as vllm_mod

    c = leader.config
    missing = leader.startup.moe_default if leader.startup is not None else None
    if not minutes or c.backend != "vllm" or not missing:
        return None, None
    names = sorted({Path(p).name for p in missing
                    if Path(p).parent.name == "configs" and moe_tables.parse_name(Path(p).name)})
    if not names:
        return None, None
    lead = "MoE kernel tuning not run"
    if os.environ.get(moe_tables.ENV):
        return None, f"{lead}: {moe_tables.ENV} is set here, so vLLM would read that folder, not a tuned table"
    allowance = float(min(minutes * 60, moe_tune.TUNE_SECONDS))
    left = room(trials_after) if room is not None else None  # the MoE candidates still to be measured
    if left is not None:
        allowance = min(allowance, left)
        if allowance < MIN_TUNE_ROOM_S:
            return None, (f"{lead}: {max(0.0, left):.0f} s of the calibration budget is left, under the "
                          f"{MIN_TUNE_ROOM_S} s tuning needs")
    model_dir = pm.hf_paths.get(c.quant) or pm.hf_path
    if not model_dir or not (Path(model_dir) / "config.json").is_file():
        snap = hfconfig.snapshot_dir(pm.spec)
        model_dir = str(snap) if snap is not None else None
    if model_dir is None:
        return None, f"{lead}: the model's config.json is not on this machine"
    try:
        shapes = {name: moe_shape(model_dir, name) for name in names}
    except ValueError as exc:
        return None, f"{lead}: {exc}"
    python = vllm_mod._vllm_python() or sys.executable
    start = time.monotonic()
    deadline = start + allowance
    files: Dict[str, Any] = {}
    notes: List[str] = []
    reused = 0
    try:
        for name in names:
            spec = dict(shapes[name], reps=30)
            worker = moe_tune.WorkerClient(python, spec, deadline)
            try:
                key = moe_tune.identity(pm.spec.hf_id, pm.spec.revision, engine_version, name, int(spec["K"]),
                                        int(spec["topk"]), str(spec["activation"]), worker.software)
                hit = moe_tune.cached(key)
                if hit is not None:
                    files[name] = moe_tables.load(hit)["files"][name]  # type: ignore[index]
                    reused += 1
                    continue
                sib_files, _, _ = moe_tables.sibling_tables([p for p in missing if Path(p).name == name])
                sibling = sib_files.get(name)
                defaults = None if sibling else worker.defaults(moe_tune.GRID)

                def control(m: int, sibling=sibling, defaults=defaults):
                    return moe_tune.nearest_row(sibling, m) if sibling else (defaults or {}).get(m)
                block = tuple(spec["block_shape"]) if spec["block_shape"] else None
                res = moe_tune.tune(worker.measure, control, deadline, block_shape=block,  # type: ignore[arg-type]
                                    interrupted=(moe_tune.WorkerDeadline,))
            finally:
                worker.close()
            if not res.table:
                return None, f"{lead} for {name}: {res.note} ({time.monotonic() - start:.0f} s spent)"
            notes.append(f"{name}: {res.note}")
            files[name] = res.table
            moe_tune.remember(key, moe_tables.save({name: res.table}, {name: "tuned"}))
    except moe_tune.WorkerDeadline:  # while the worker started or gave its defaults, before any row was measured
        return None, (f"{lead}: the tuning deadline passed before any batch size was measured "
                      f"({time.monotonic() - start:.0f} s spent)")
    except moe_tune.WorkerError as exc:  # refused or failed: nothing is kept, nothing remembered
        return None, f"MoE kernel tuning failed and was discarded: {exc} ({time.monotonic() - start:.0f} s spent)"
    except (ValueError, OSError) as exc:
        return None, f"{lead}: {exc} ({time.monotonic() - start:.0f} s spent)"
    dig = moe_tables.save(files, {name: "tuned" for name in files})
    settings = {k: v for k, v in (kernels.parse(c.kernels) if c.kernels else {}).items() if k != "moecfg"}
    variant = c.model_copy(update={"kernels": kernels.format_settings({**settings, "moecfg": dig})})
    refusal = be.config_refusal(variant, pm)
    if refusal:
        return None, f"{lead}: the tuned table was refused: {refusal}"
    how = "reused" if reused == len(names) else "tuned"
    return variant, (f"MoE kernel table: {how} set {dig} for {', '.join(names)} in "
                     f"{time.monotonic() - start:.0f} s" + "".join(f"; {n}" for n in notes))


def moe_table_variant(leader: TrialResult, be: BaseBackend, pm: PreparedModel) -> Tuple[Optional[Config], Optional[str]]:
    """(one config staging a sibling card's shipped MoE tables, a note), when vLLM fell back to its default MoE kernel
    config on `leader` (StartupCost.moe_default) and rigtune.moe_tables lists a sibling card whose table vLLM ships;
    (None, a note saying why not) when it fell back without one; (None, None) when it did not fall back. The variant
    is `leader`'s config with `moecfg` added, so it costs one launch and no tuning."""
    import os

    from rigtune import kernels, moe_tables

    c = leader.config
    missing = leader.startup.moe_default if leader.startup is not None else None
    if c.backend != "vllm" or not missing:
        return None, None
    settings = kernels.parse(c.kernels) if c.kernels else {}
    if "moecfg" in settings:
        return None, None
    lead = "MoE kernel table not tried: vLLM ran its default MoE kernel config"
    if os.environ.get(moe_tables.ENV):
        return None, f"{lead}, and {moe_tables.ENV} is set here, so vLLM would read that folder, not a staged table"
    files, sources, why = moe_tables.sibling_tables(missing)
    if not files:
        return None, f"{lead}; " + ("; ".join(why) if why else "it looked outside vLLM's own configs/ folder")
    dig = moe_tables.save(files, sources)
    variant = c.model_copy(update={"kernels": kernels.format_settings({**settings, "moecfg": dig})})
    refusal = be.config_refusal(variant, pm)
    if refusal:
        return None, f"{lead}; the staged table was refused: {refusal}"
    tried = "; ".join(f"{name} from {sources[name].split(':', 1)[1]}" for name in sorted(files))
    return variant, f"MoE kernel table: vLLM ran its default MoE kernel config, so trying set {dig} ({tried})"


def kernel_variants_fn(hw: HardwareDescriptor, reg: Dict[str, BaseBackend], plan: "PlanResult", setting: str,
                       workload: Optional[Workload] = None, tune_minutes: Optional[int] = None,
                       room: Optional[Callable[..., Optional[float]]] = None):
    """--kernel: (leader trial) -> (leader configs with kernel setting(s), optional note).

    When `setting == "auto"`, proposes up to MAX_AUTO_KERNELS high-signal compiler/attention/CUDA-graph settings
    (kernels.auto_candidates), each vetted through probe confirmation, refusal rules, default equivalence, and memory
    planning. Otherwise tries the single named kernel setting exactly as before."""
    from rigtune import kernels, speculative

    fits = combination_fits(hw, reg, plan)
    busiest = max(workload.concurrencies, default=8) if workload is not None else 8
    cap = hw.gpu.compute_capability if hw.gpu is not None else None

    if setting == "auto":
        def auto_fn(leader: TrialResult) -> Tuple[List[Config], Optional[str]]:
            c = leader.config
            be, pm = reg[c.backend], plan.prepared.get(c.backend)
            if pm is None or c.backend not in ("vllm", "sglang"):
                return [], f"kernel auto not tried on {c.backend}: kernel settings are rendered for vLLM and SGLang on a GPU only"
            spec_tokens = speculative.parse(c.spec_decode)[2] if c.spec_decode else 0
            proposed = kernels.auto_candidates(c.backend, c.kv_dtype, c.batch, spec_tokens=spec_tokens,
                                               busiest_users=busiest, capability=cap)
            admitted: List[Config] = []
            skipped: List[str] = []
            moe, moe_note = moe_table_variant(leader, be, pm)  # one launch beside the cap, tried first
            tuned, tuned_note = moe_tuned_variant(leader, be, pm, tune_minutes, room, be.version(hw),
                                                  trials_after=1 + (moe is not None))
            for item in proposed:
                if len(admitted) >= MAX_AUTO_KERNELS:
                    break
                variant = c.model_copy(update={"kernels": item})
                refusal = be.config_refusal(variant, pm) or be.kernels_refusal(variant, hw)
                if refusal:
                    skipped.append(f"{item} ({refusal})")
                    continue
                same = be.kernels_same_as_default(variant, hw)
                if same:
                    skipped.append(f"{item} ({same})")
                    continue
                if not fits(variant):
                    skipped.append(f"{item} (does not fit in memory)")
                    continue
                admitted.append(variant)
            notes = [n for n in (moe_note, tuned_note) if n]
            if tuned is not None:  # fallback (the leader), sibling and tuned: each its own candidate
                admitted.insert(0, tuned)
            if moe is not None:
                admitted.insert(0, moe)
            if not admitted:
                why = "; ".join(skipped[:3]) if skipped else "no candidates generated"
                return [], "; ".join([f"kernel auto offered nothing on {c.backend}: {why}", *notes])
            tried = ", ".join(v.kernels or "" for v in admitted)
            return admitted, "; ".join([f"kernel auto on {c.backend}: trying {tried}", *notes])

        return auto_fn

    canonical = kernels.canonical(setting)

    def fn(leader: TrialResult) -> Tuple[List[Config], Optional[str]]:
        c = leader.config
        be, pm = reg[c.backend], plan.prepared.get(c.backend)
        lead = f"kernel setting {canonical} not tried on {c.backend}"
        if pm is None or c.backend not in ("vllm", "sglang"):
            return [], f"{lead}: kernel settings are rendered for vLLM and SGLang on a GPU only"
        variant = c.model_copy(update={"kernels": canonical})
        refusal = be.config_refusal(variant, pm) or be.kernels_refusal(variant, hw)
        if refusal:
            return [], f"{lead}: {refusal}"
        same = be.kernels_same_as_default(variant, hw)
        if same:
            return [], f"{lead}: {same}, so there is no change to measure"
        if not fits(variant):
            return [], f"{lead}: with it the leader's configuration no longer fits in memory"
        return [variant], None

    return fn


def tier_variants_fn(hw: HardwareDescriptor, reg: Dict[str, BaseBackend], plan: "PlanResult", objective: str,
                     constraints: Constraints, workload: Optional[Workload] = None, counter=None):
    """--kv-tier auto: (leader trial) -> (configs to try, a note saying what was tried or why nothing was).

    Gate, on the leader's own session trial at the level the objective scored it: its working set W (the live
    sessions' last prompts and answers, in the GPU pool's units: memory.working_set_bytes) is over 0.8x the
    GPU pool G (gpu_pool_bytes). Otherwise no trial at all. A system prompt the sessions share (`workload`'s,
    as session replay finds it) is one prefix in the cache, not one per session, so the working set counts it
    once. Sizing: one host point S = min(1.25 W, the host budget), offered only when S >= 1.2 G, and one
    host + disk point (disk 1.25 W) only when the host budget cannot hold W and the engine bounds its disk
    tier.

    A leader of the replicas layout (TrialResult.replicas above 1) gets a tier on every engine, sized alike: W and G
    are then one engine's, W holding the shared system prompt and an even share of the conversations, and the host
    budget is for all the engines together. One host point that holds all of W, or none: in simulation a tier short
    of the live conversations gained nothing, as the least recently used one is the next one back. No disk point."""
    import math

    from rigtune import kvtier
    from rigtune.calibrate.measure import _count, _shared_system
    from rigtune.calibrate.workload import TURN_OVERHEAD
    from rigtune.memory import disk_tier_budget, working_set_bytes
    from rigtune.models import format_kv_tier

    shared = _shared_system(workload) if workload is not None and workload.sessions else ""

    def shared_tokens(pm: PreparedModel) -> int:
        if not shared:
            return 0
        from rigtune.calibrate.tokens import TokenCounter

        return _count(shared, counter or TokenCounter.for_model(pm.spec.hf_id)) + TURN_OVERHEAD

    def fn(leader: TrialResult) -> Tuple[List[Config], Optional[str]]:
        c = leader.config
        be, pm = reg[c.backend], plan.prepared.get(c.backend)
        if c.kv_tier is not None or pm is None:
            return [], None
        engines = max(1, leader.replicas)
        where = c.backend if engines == 1 else f"{engines} {c.backend} replicas"
        lead = f"no KV-cache tier tried on {where}"
        reason = be.tier_refusal(c, pm)
        if reason:
            return [], f"{lead}: {reason}"
        m = scored_level(leader, [leader], objective, constraints)
        if not m.working_set_tokens:
            return [], f"{lead}: its trial recorded no working set"
        mm = be.memory_model(hw)
        # The sessions behind that peak; a trial recorded before they were counted has the level's mean.
        held, live = float(m.working_set_tokens), m.working_set_sessions or m.effective_pool or m.concurrency or 1
        if engines > 1:  # recorded by one load generator, of its own sessions
            from rigtune.layout import all_generators

            share = all_generators(workload, m.concurrency, engines)
            held, live = held * share, live * share
        sessions = math.ceil(live)
        once = shared_tokens(pm)
        tokens = max(once, int(held) - (sessions - 1) * once)
        if engines > 1:  # the fullest engine's, as evenly as whole conversations can be shared out
            most = math.ceil(sessions / engines)
            tokens, sessions = once + math.ceil((tokens - once) * most / sessions), most
        w = working_set_bytes(pm, c, tokens, sessions, mm)
        g, source = gpu_pool_bytes(leader, hw, pm, mm)
        if g <= 0:
            return [], f"{lead}: the GPU pool's size is not known"
        each, counted, the = (("", "counted once", "the") if engines == 1 else
                              (" on each engine", "held by each", "its"))
        seen = (f"working set {tokens:,} tokens{each} ({w / GiB:.1f} GiB, {sessions} sessions"
                + (f", a {once:,}-token shared prefix {counted}" if once else "")
                + f") is {w / g:.2f}x {the} GPU pool ({g / GiB:.1f} GiB, {source})"
                + (f", reuse {m.prefix_reuse:.2f} of {m.reuse_expected:.2f} expected"
                   if m.reuse_expected is not None and m.prefix_reuse is not None else ""))
        if w <= TIER_WORKING_SET_GATE * g:
            return [], f"{lead}: {seen}"
        room, binding = _host_room(hw, be, engines, pm.engram_for(c)[1])
        per_byte = be.tier_host_need(c, pm, GiB) * engines / GiB  # SGLang adds a second model's host pool
        least = math.ceil(max(w, TIER_OVER_POOL * g) / GiB)  # replicas: all of the working set, in whole GiB
        if engines > 1 and TIER_HEADROOM * w >= TIER_OVER_POOL * g and least * GiB * per_byte > room:
            return [], (f"{lead}: {seen}; holding all of it on {engines} engines takes {least * per_byte:.0f} GiB of "
                        f"host RAM and {room / GiB:.0f} GiB of {binding} is free for it, and a tier that holds only "
                        "part of it gained nothing in simulation")
        host = min(TIER_HEADROOM * w, room / per_byte)
        if host < TIER_OVER_POOL * g:
            short = (f"{TIER_HEADROOM}x the working set ({TIER_HEADROOM * w / GiB:.1f} GiB)"
                     if TIER_HEADROOM * w < TIER_OVER_POOL * g
                     else f"the {room / GiB:.0f} GiB of {binding} free for a tier")
            return [], (f"{lead}: {seen}; {short} is under {TIER_OVER_POOL}x the GPU pool, and a tier that "
                        "small only mirrors the pool")
        host_gib = int(host // GiB)
        if engines > 1:
            host_gib = max(host_gib, least)
            return [c.model_copy(update={"kv_tier": format_kv_tier(host_gib)})], (
                f"KV-cache tier tried on {where} (host:{host_gib} on each, {host_gib * per_byte:.0f} GiB in all): {seen}")
        if host_gib < 1:  # tiers are sized in whole GiB
            return [], f"{lead}: {seen}; a tier of {host / GiB:.2f} GiB is under the 1 GiB step tiers come in"
        out = [c.model_copy(update={"kv_tier": format_kv_tier(host_gib)})]
        disk_note = ""
        if room / per_byte < w:  # the host cannot hold the working set: a disk tier behind it
            root = kvtier.tier_root()
            disk_gib = math.ceil(TIER_HEADROOM * w / GiB)
            why = be.tier_disk_refusal() or kvtier.refusal(root)
            if why is None and disk_tier_budget(root) < disk_gib * GiB:
                why = f"{disk_gib} GiB of disk is not free under {root}"
            if why is None:
                out.append(c.model_copy(update={"kv_tier": format_kv_tier(host_gib, disk_gib)}))
            else:
                disk_note = f"; no disk tier: {why}"
        tried = ", ".join(v.kv_tier for v in out)
        return out, f"KV-cache tier tried on {c.backend} ({tried}): {seen}{disk_note}"

    return fn


def retry_floor_fn(hw: HardwareDescriptor, reg: Dict[str, BaseBackend], plan: "PlanResult"):
    """The out-of-memory retry floor for configs that reserve less on purpose (SglangBackend.spec_retry_floor)."""
    def fn(c: Config) -> Optional[float]:
        floor = getattr(reg.get(c.backend), "spec_retry_floor", None)
        pm = plan.prepared.get(c.backend)
        return floor(c, pm, hw) if floor is not None and pm is not None and c.spec_decode else None

    return fn


ENGINE_NAMES = {"vllm": "vLLM", "sglang": "SGLang"}
# Engine bugs a load failure's log line identifies: (backend, text in the line) -> what the note adds.
KNOWN_LOAD_BUGS = {("sglang", "lm_head_is_tied"): ", a known SGLang bug for Gemma 4 unified models, fixed in SGLang 0.5.21 "
                   "(sgl-project/sglang #38820, #42091)"}
TEXT_ONLY_NOTE = ("served text-only (--language-model-only): image, video and audio inputs are not accepted, and "
                  "rigtune serve answers them with HTTP 400")


def arctic_failure_note(engine: str, kind: str, line: str) -> str:
    """The profile's note for a start-up failure that Arctic Inference caused (search.SUFFIX_FAILED,
    ARCTIC_PLUGIN_FAILED) or that a suffix trial hit for another reason (SUFFIX_TRIAL_ERROR), with what to do. No
    interpreter path: the profile may be committed (the install line for vLLM's Python is in the log and the docs)."""
    from rigtune import speculative
    from rigtune.calibrate.search import ARCTIC_PLUGIN_FAILED, SUFFIX_TRIAL_ERROR, arctic_cause

    if kind == ARCTIC_PLUGIN_FAILED:
        return (f"vLLM could not start on {engine}: {line}; unset ARCTIC_INFERENCE_ENABLED (vLLM's suffix decoding "
                "does not need the plugin); not retried")
    if kind == SUFFIX_TRIAL_ERROR:
        return f"a suffix trial could not start on {engine}: {line}; not retried (the engine log has the rest)"
    cause = arctic_cause(line)
    what = {"build": "rebuild it", "import": "repair it"}.get(cause, "install it")
    return (f"suffix decoding could not start on {engine}: {line}; not retried, and not tried again in this "
            f"calibration; {what} in vLLM's Python (see {speculative.SUFFIX_DOCS}), then run `rigtune recalibrate`")


def startup_failure_fn(hw: HardwareDescriptor, reg: Dict[str, BaseBackend], plan: "PlanResult"):
    """What the search does after a start-up failure whose cause the engine log shows (search.startup_cause): a
    multimodal model whose multimodal profiling failed is retried text-only where the engine can serve it so
    (BaseBackend.text_only_refusal); anything else is noted, never retried. Returns (config to retry, note)."""
    from rigtune.calibrate.search import (
        ARCTIC_PLUGIN_FAILED,
        LOAD_FAILED,
        QUANT_REFUSED,
        SUFFIX_FAILED,
        SUFFIX_TRIAL_ERROR,
        startup_cause,
    )

    def fn(c: Config, res) -> Tuple[Optional[Config], Optional[str]]:
        be, pm = reg.get(c.backend), plan.prepared.get(c.backend)
        kind, line = startup_cause(res.error)
        if be is None or pm is None or kind is None or kind == QUANT_REFUSED:  # the search blocks and notes it
            return None, None
        engine = f"{ENGINE_NAMES.get(c.backend, c.backend)} {be.version(hw) or '(version unknown)'}"
        if kind in (SUFFIX_FAILED, ARCTIC_PLUGIN_FAILED, SUFFIX_TRIAL_ERROR):
            return None, arctic_failure_note(engine, kind, line)
        if kind == LOAD_FAILED:
            known = next((why for (b, mark), why in KNOWN_LOAD_BUGS.items() if b == c.backend and mark in line), "")
            return None, (f"{pm.spec.hf_id} could not start on {engine}: the engine's model code failed while "
                          f"loading it ({line}){known}; a load failure, not memory, so it is not retried")
        # Seen with vLLM 0.29.0 and transformers 5.23.0, a newer transformers than that vLLM was released against.
        what = (f"{pm.spec.hf_id} could not start on {engine} with its multimodal profiling ({line}), as when the "
                "engine and its transformers mismatch")
        if c.text_only:
            return None, f"{what}, even text-only"
        if not pm.arch.multimodal_arch:
            return None, f"{what}; not retried text-only: {pm.arch.architecture} is not a multimodal architecture"
        why = be.text_only_refusal()
        if why:
            return None, f"{what}; not retried text-only: {why}"
        return c.model_copy(update={"text_only": True}), f"{what}; retried text-only (--language-model-only)"

    return fn


def kv_variants_fn(hw: HardwareDescriptor, reg: Dict[str, BaseBackend], plan: "PlanResult"):
    """Leader variants with a quantized KV cache, plus the batch step that the smaller cache admits."""
    from rigtune.memory import estimate

    def fn(c: Config) -> List[Config]:
        be = reg[c.backend]
        pm = plan.prepared.get(c.backend)
        if pm is None:
            return []
        mm = be.memory_model(hw)

        def fits(x: Config) -> bool:
            if be.known_failure(x) or be.config_refusal(x, pm):
                return False
            # The batch step keeps the leader's fraction, which SGLang's cap for a DFlash or DSpark drafter may not
            # allow at the larger batch (its logits buffer grows with it: SglangBackend.spec_fraction).
            cap = getattr(be, "spec_fraction", None)
            limit = cap(x.spec_decode, pm, hw, x.batch) if cap is not None and x.spec_decode else None
            if limit is not None and (x.gpu_memory_utilization or 0) > limit + 1e-9:
                return False
            try:
                return estimate(hw, pm, x, mm).feasible
            except Exception:
                return False

        out: List[Config] = []
        for kd in be.kv_dtypes(hw):
            if kd == c.kv_dtype:
                continue
            v = c.model_copy(update={"kv_dtype": kd})
            if fits(v):
                out.append(v)
            bigger = [b for b in be.batch_ladder() if b > c.batch]
            if bigger:
                update: Dict[str, object] = {"batch": bigger[0]}
                if v.prefill_budget is not None and v.prefill_budget < bigger[0]:
                    update["prefill_budget"] = None  # vLLM: the budget must cover the batch
                vb = v.model_copy(update=update)
                if fits(vb) and not fits(vb.model_copy(update={"kv_dtype": c.kv_dtype})):
                    out.append(vb)
        return out

    return fn


def search_space(hw: HardwareDescriptor, plan: "PlanResult", reg: Dict[str, BaseBackend], workload: Workload,
                 options: Optional[SearchOptions] = None) -> List[Config]:
    """Every runnable configuration calibration could reach, each once: the planner's configurations, then each
    stage's variants of everything so far (prefill budgets, quantized KV caches with the batch step they allow,
    prefix-cache settings, speculative methods), so every combination of them is included. The explore stage
    draws from it, and so does random search in benchmarks/search_baselines.py."""
    opts = options or SearchOptions()
    stages: List[Callable[[Config], List[Config]]] = []
    if opts.phase_tuning:
        stages.append(lambda c: reg[c.backend].prefill_variants(c))
    if opts.kv_quant:
        stages.append(kv_variants_fn(hw, reg, plan))
    if opts.prefix_cache and workload.reuses_prefix:
        stages.append(lambda c: reg[c.backend].prefix_variants(c))
    if opts.speculative:
        stages.append(lambda c: reg[c.backend].spec_variants(c, plan.prepared[c.backend], hw, opts.speculative_all))
    _warn_if_only_quantized_fits(plan, opts)
    configs = list(plan.all_feasible)
    if not opts.prefix_cache:
        configs = [c.model_copy(update={"prefix_cache": False}) for c in configs]
    for stage in stages:
        configs += [v for c in configs for v in stage(c)]
    fits = combination_fits(hw, reg, plan)
    out: Dict[str, Config] = {}
    for c in configs:
        if c.key() not in out and fits(c):
            out[c.key()] = c
    return list(out.values())


def scored_level(winner, results, objective: str, constraints: Constraints):
    """The concurrency level the objective scored the winning trial at (objectives.Ranked.metrics): what a session
    profile records as served, rather than the trial's highest-throughput level, which the objective may have
    rejected for breaking a ceiling. Falls back to the trial's summary when the winner is not among the ranked."""
    from rigtune.calibrate.objectives import rank

    return next((r.metrics for r in rank(results, objective, constraints) if r.result is winner), winner.metrics)


def select(
    hw: HardwareDescriptor, spec: ModelSpec, force: Optional[str] = None, workload: Optional[Workload] = None,
    report_reuse: bool = False,
) -> Tuple[List[str], Dict[str, BaseBackend]]:
    """The candidate backends. A session `workload`, or `report_reuse` (--report-reuse), builds them to report
    per-request cached tokens, so what prefix reuse each trial achieved is measured; no other launch arguments
    change."""
    reg = backend_registry(report_reuse=report_reuse or bool(workload is not None and workload.sessions))
    allow_overload(reg, workload.overload if workload is not None else None)
    return select_backends(hw, spec, reg, force=force), reg


FULL_PRECISION = ("bf16", "fp16", "fp32")


def _warn_if_only_quantized_fits(plan, opts) -> None:
    """Say so when the card cannot hold the model at full precision and 4-bit checkpoints are not being tried.

    `--quant auto` leaves the Hub's pre-quantized checkpoints out, because they can cost answer quality, and that
    is the right default — but it is the wrong silence. On a 24 GB card a 14B fits in none of bf16, and the 4-bit
    checkpoints `auto` skips measured 3.9x the best configuration it does consider, for about 2 GSM8K points. A
    user who never hears that cannot make the trade; one who hears it can, which is why this is a message and not
    a change of default.
    """
    if opts.quants is not None or opts.eval_set:  # the user chose the list, or the gate is trying them
        return
    feasible = plan.all_feasible
    if not feasible or any(c.quant in FULL_PRECISION or is_stored(c.quant) for c in feasible):
        return
    logging.getLogger(__name__).warning(
        "%s does not fit this GPU at full precision, so calibration is limited to %s. The Hub's pre-quantized "
        "4-bit checkpoints are excluded by --quant auto because they can cost answer quality: on a 14B at 24 GB "
        "they measured 3.9x faster for about 2 GSM8K points. Add --quant auto,awq,gptq to consider them, and "
        "benchmarks/task_quality.py to grade the result, or --eval-set gsm8k to have calibration grade them.",
        plan.spec.hf_id, ", ".join(sorted({c.quant for c in feasible})))


def quality_probe_for(opts, workload):
    """The quality probe for a calibration, or None when `--quality-probe` was not asked for.

    Prompts come from a copy of the workload. File and real-text workloads carry none until the measurement
    path materialises them per concurrency level (calibrate/workload.py), and asking the original for them
    would change what the first level measures. The first version of this guard tested `workload.prompts`
    directly, which is empty here for exactly the workloads a user gates, so the gate silently did nothing on
    its first hardware run: a 14B calibration kept a 4-bit checkpoint no one had compared against anything.
    A probe that cannot be built now says so rather than disabling itself quietly.
    """
    if not opts.quality_probe:
        return None
    import logging
    from dataclasses import replace

    from rigtune.quality import QualityProbe

    # Up to 48 prompts, answered twice per precision at 32 tokens each: enough that one changed answer is about
    # 2% rather than the 6% sixteen gave, and still seconds of generation. A workload materialises one
    # concurrency level's prompts at a time (32 on the chat preset), so later levels are drawn at their own
    # offsets until there are enough; a synthetic workload regenerates the same prompts, hence the de-duplication.
    wanted, seen, prompts = 48, set(), []
    base = replace(workload, prompts=[], fitted=False)
    for k in range(4):
        level = replace(base, prompts=[], fitted=False,
                        sample_offset=base.sample_offset + k * max(1, base.n_prompts)).ensure_prompts()
        for text in level.prompts:
            if text not in seen:
                seen.add(text)
                prompts.append(text)
        if len(prompts) >= wanted:
            break
    prompts = prompts[:wanted]
    if not prompts:
        logging.getLogger(__name__).warning(
            "--quality-probe was asked for, but workload %s produced no prompts to compare answers on; "
            "no drift will be measured", workload.name)
        return None
    return QualityProbe(prompts=prompts)


def accuracy_gate_for(opts: SearchOptions, feasible: List[Config]):
    """The accuracy gate for a calibration, or None without --eval-set.

    The set is read and every item checked here, before any engine starts, so a bad line fails in seconds rather
    than after stage 1. Items are also checked against the context the feasible configurations offer: an engine
    rejects a prompt that, with its answer, does not fit, and an unanswered item narrows the comparison."""
    if not opts.eval_set:
        return None
    from rigtune.accuracy_gate import AccuracyGate, best_certifiable
    from rigtune.evalset import EvalSetError, load_eval_set
    from rigtune.models import EvalSetInfo

    if not 0 < opts.max_accuracy_loss < 100:
        raise EvalSetError(f"--max-accuracy-loss is in points and must be between 0 and 100, not "
                           f"{opts.max_accuracy_loss:g}")
    es = load_eval_set(opts.eval_set, opts.eval_items)
    gate = AccuracyGate(items=es.items, max_loss=opts.max_accuracy_loss,
                        info=EvalSetInfo(name=es.name, path=es.path, items=len(es.items), total=es.total,
                                         sha256=es.sha256, max_accuracy_loss=opts.max_accuracy_loss))
    if feasible:
        # Three characters a token undercounts English (about four), so this errs towards warning.
        longest = max(es.items, key=lambda i: i.chars)
        need = longest.chars // 3 + (longest.max_tokens or gate.max_tokens)
        smallest, largest = min(c.ctx for c in feasible), max(c.ctx for c in feasible)
        where = f"item {longest.id}" if longest.id else "the longest item"
        if need > largest:
            raise EvalSetError(f"{es.path}: {where} needs about {need} tokens with its answer, more than the largest "
                               f"feasible context ({largest}); shorten it or lower its max_tokens")
        if need > smallest:
            logger.warning("%s: %s needs about %d tokens with its answer, more than the smallest feasible context "
                           "(%d); a precision graded at that context may leave it unanswered", es.path, where, need,
                           smallest)
    logger.info("accuracy gate: %d %s items, tolerance %.1f points; with no answer changed they certify down to "
                "%.1f points", len(es.items), es.name, opts.max_accuracy_loss, best_certifiable(len(es.items)))
    if best_certifiable(len(es.items)) >= opts.max_accuracy_loss:
        logger.warning("accuracy gate: %d items cannot certify %.1f points even if no answer changes, so every "
                       "precision below the most precise one will be refused; use more items", len(es.items),
                       opts.max_accuracy_loss)
    return gate


def _candidates(backend: BaseBackend, hw: HardwareDescriptor, model: PreparedModel, min_ctx: int) -> List[Config]:
    """The backend's grid, with the context a very long workload needs instead of the model's maximum.

    Past the largest standard size, ctx_grid offers only the model's maximum: a 150k-token workload on a model that
    reaches 1M was planned at 1M, which fits on nothing, and refused."""
    grid = backend.candidate_configs(hw, model, min_ctx=min_ctx)
    if min_ctx <= CTX_GRID[-1]:
        return grid
    need = -(-min_ctx // 4096) * 4096
    return [c.model_copy(update={"ctx": min(c.ctx, need)}) for c in grid]


def _plan_grid(result: "PlanResult", name: str, backend: BaseBackend, model: PreparedModel, grid: List[Config],
               layout: str) -> List[Tuple[Config, MemoryEstimate]]:
    """What of the grid fits on one GPU; where nothing does and the layout may use several, what fits split over the
    fewest of them (layout.smallest_tp_plan)."""
    kept = memory_plan(result.hw, model, grid, backend.memory_model(result.hw))
    if kept or sum(g.vendor == "nvidia" for g in result.hw.gpus) < 2:
        return kept
    from rigtune.layout import smallest_tp_plan

    # One GPU, by its count, is the first of CUDA_VISIBLE_DEVICES' order; every later estimate reads the first NVML has.
    rows = [(c, e) for c, e in smallest_tp_plan(result.hw, model, grid, backend) if c.tp > 1]
    if not rows:
        return []
    if layout not in ("auto", "tp"):
        result.needs_gpus[name] = rows[0][0].tp
        return []
    result.sharded[name] = rows[0][0].tp
    return rows


SMALLEST_BATCH = 16  # the fewest requests at once vLLM's and SGLang's grids plan for


def _small_batches(hw: HardwareDescriptor, model: PreparedModel, grid: List[Config], mm: MemoryModel,
                   workload: Optional[Workload]) -> List[Config]:
    """The grid with batch 8 in place of 16 for each precision of which nothing fits, when the job never sends more
    than 8 requests at once: a long-context job of a few users was refused for slots it does not use. A precision
    that fits at 16 keeps its grid, since spare slots cost a trial nothing and an extra batch size would."""
    if workload is None or max(workload.concurrencies, default=0) > SMALLEST_BATCH // 2:
        return grid
    fits = {c.quant for c, _ in memory_plan(hw, model, grid, mm)}
    return [c if c.quant in fits or c.batch != SMALLEST_BATCH or c.n_gpu_layers is not None
            else c.model_copy(update={"batch": SMALLEST_BATCH // 2}) for c in grid]


def _text_backend(candidates: List[str], reg: Dict[str, BaseBackend], layout: str = "single") -> None:
    if layout != "single" or "vllm" not in candidates or "vllm" not in reg:
        raise OptionRefused("--text-only requires single-GPU vLLM")
    refusal = reg["vllm"].text_only_refusal()
    if refusal:
        raise OptionRefused(f"--text-only unavailable. {refusal}")


def _check_text_seed(command: Optional[str]) -> None:
    """A text-only seed must use the same one GPU as its comparison grid."""
    if not command:
        return
    from rigtune.seed import parse_command

    try:
        seed = parse_command(command)
    except ValueError as exc:
        raise OptionRefused(f"--seed: {exc}") from None
    if seed.fields.get("tp", 1) != 1 or seed.fixed_args is not None:
        raise OptionRefused("--text-only requires a single-GPU vLLM seed")


def _text_model(pm: Optional[PreparedModel]) -> None:
    if pm is None or not pm.arch.multimodal_arch:
        raise OptionRefused("--text-only needs a recognized multimodal model on vLLM")


def prepare_and_plan(
    hw: HardwareDescriptor,
    spec: ModelSpec,
    candidates: List[str],
    reg: Dict[str, BaseBackend],
    materialize: bool = False,
    workload: Optional[Workload] = None,
    quants: Optional[List[str]] = None,
    speculative_all: bool = False,
    drafts: str = "table",
    draft: Optional[str] = None,
    hub: str = "on",
    layout: str = "single",
    text_only: bool = False,
    language_seed: bool = False,
) -> PlanResult:
    """Prepare each candidate backend's model, enumerate its grid, keep what fits the workload. Under `layout` "auto"
    or "tp", a model that fits on no single GPU is planned split over the fewest that hold it.

    `quants` restricts weight precisions (the --quant option); None allows everything supported. With
    `speculative_all` (--speculative all), each backend also looks up its second models on the Hub; nothing is
    looked up otherwise. With `language_seed` (a single-GPU --language-model-only vLLM seed without --text-only),
    a multimodal model is calibrated on vLLM alone (calibrate's text-only promotion), so another engine is dropped
    once its prepared model shows that, before it is planned or downloaded; a text model plans every engine as before.
    """
    if text_only:
        _text_backend(candidates, reg, layout)
        candidates = ["vllm"]
    result = PlanResult(hw=hw, spec=spec, candidates=list(candidates))
    min_ctx = workload.min_ctx if workload else 0
    verified = drafts == "verified" or bool(draft)
    if verified:
        from rigtune.pairing import pin_target
        spec = pin_target(spec, draft=draft, hub=hub, notes=result.notes)
        result.spec = spec
    for name in candidates:
        backend = reg[name]
        try:
            allowed = allowed_quants(backend.supported_quants(hw), quants)
            if quants is not None and allowed == []:
                raise RuntimeError(f"none of --quant {','.join(quants)} is available on {name}")
            prepared = backend.prepare(spec, hw, quants=allowed)
            if language_seed and name != "vllm" and "vllm" in candidates and prepared.arch.multimodal_arch:
                logger.info("%s: not planned: a language-only vLLM seed calibrates this multimodal model on vLLM", name)
                continue
            if text_only:
                _text_model(prepared)
            if prepared.arch.checkpoint_quant:
                result.notes.append(f"{name}: {spec.hf_id} is stored quantized ({prepared.arch.checkpoint_quant}), "
                                    f"so it is served as stored ({prepared.arch.stored_as}) and no other precision "
                                    "was tried")
            prepared.drafts_mode = "verified" if verified else "table"
            from rigtune.pairing import hub_off
            prepared.hub_off = hub_off(hub)
            if speculative_all and not (prepared.drafts_mode == "verified" and hub_off(hub)):
                result.notes += backend.find_second_models(prepared, hw)
            elif speculative_all and prepared.drafts_mode == "verified":
                result.notes.append(f"{name}: Hub not asked for optional EAGLE3/MTP inspection; "
                                    "rigtune recalibrate with --hub on can add these methods")
            grid = _candidates(backend, hw, prepared, min_ctx)
            if text_only:
                grid = [c.model_copy(update={"text_only": True}) for c in grid]
            if not grid:
                why = ""
                if workload is not None and workload.answer_room_from and workload.min_ctx > \
                        prepared.arch.max_position_embeddings:  # name the request a model cannot hold
                    why = (f": {workload.answer_room_from} caps its answer at {workload.answer_room_cap} tokens, which "
                           f"with its own prompt needs {workload.answer_room}")
                raise RuntimeError(
                    f"model max context {prepared.arch.max_position_embeddings} < workload minimum {min_ctx}{why}"
                )
            grid = _small_batches(hw, prepared, grid, backend.memory_model(hw), workload)
            kept = _plan_grid(result, name, backend, prepared, grid, layout)
            if name in result.sharded:
                result.notes.append(f"{name}: {spec.hf_id} does not fit on one GPU, so the search runs on tp="
                                    f"{result.sharded[name]}, the fewest GPUs that hold it")
            if prepared.drafts_mode == "verified" and kept:
                from rigtune.pairing import immutable_revision, is_local
                if is_local(spec.hf_id) or immutable_revision(spec.revision):
                    result.notes += backend.find_pairs(prepared, min(c.ctx for c, _ in kept), draft=draft, hub=hub, hw=hw)
                else:
                    result.notes.append(f"{name}: second models not checked: target revision could not be pinned "
                                        "before preparation")
                    if hub_off(hub):
                        result.notes.append(f"{name}: Hub not asked; run rigtune recalibrate with --hub on to recheck")
            result.prepared[name] = prepared
            result.feasible[name] = kept
            result.considered[name] = len(grid)
            logger.info("%s: %d/%d configs feasible", name, len(kept), len(grid))
            if materialize and kept:
                survivors = sorted({c.quant for c, _ in kept})  # not `quants`: that filter applies to every backend
                backend.materialize(prepared, survivors)
                # Re-plan with true file sizes (GGUF sizes are estimates until downloaded).
                result.feasible[name] = _plan_grid(result, name, backend, prepared, grid, layout)
        except Exception as exc:
            if text_only and isinstance(exc, OptionRefused):
                raise
            logger.exception("%s: prepare/plan failed", name)
            result.errors[name] = str(exc)
    return result


def _profile_for(
    hw: HardwareDescriptor,
    spec: ModelSpec,
    objective: str,
    backend: BaseBackend,
    cfg: Config,
    prepared: PreparedModel,
    table=None,
    notes: Optional[List[str]] = None,
    workload: Optional[Workload] = None,
    prepared_all: Optional[Dict[str, PreparedModel]] = None,
    served: Optional[object] = None,
) -> Profile:
    launch = backend.launch_spec(cfg, prepared, 0)
    from rigtune.pairing import immutable_revision, redact_paths, redact_trial
    private_paths = {alias: path for pm in [prepared, *(prepared_all or {}).values()]
                     for alias, path in pm.spec_paths.items()}
    launch.args = [redact_paths(arg, private_paths) for arg in launch.args]
    workload = workload or get_workload("default")
    return Profile(
        rigtune_version=__version__,
        hardware_hash=hardware_hash(hw),
        hardware=hw,
        model_id=spec.hf_id,
        model_revision=prepared.spec.revision if immutable_revision(prepared.spec.revision) else None,
        objective=objective,
        workload=workload.name,
        workload_spec=workload.spec(served),
        backend=backend.name,
        backend_version=backend.version(hw),
        config=cfg,
        prepared=prepared,
        prepared_all=dict(prepared_all or {}),
        launch_args=launch.args,
        launch_env=launch.env,
        # The ledger keys recorded trials by object identity; keep those same results.
        calibration_table=[redact_trial(t, private_paths) for t in (table or [])],
        llmtrace_version=llmtrace_version(),
        notes=[redact_paths(n, private_paths) for n in (notes or [])],
    )


def default_profile(hw: HardwareDescriptor, spec: ModelSpec, plan: PlanResult, reg: Dict[str, BaseBackend],
                    objective: str = "balanced", workload: Optional[Workload] = None) -> Profile:
    """Uncalibrated: first candidate backend with its default config (or the largest feasible one)."""
    workload = workload or get_workload("default")
    for name in plan.candidates:
        prepared = plan.prepared.get(name)
        if prepared is None:
            continue
        backend = reg[name]
        cfg = backend.default_config(hw, prepared, min_ctx=workload.min_ctx)
        feasible = plan.feasible.get(name) or []
        if feasible and not any(c.key() == cfg.key() for c, _ in feasible):
            # Default does not fit; take the feasible config with the most headroom for ctx/batch.
            cfg = max(feasible, key=lambda ce: (ce[0].ctx, ce[0].batch))[0]
        if cfg.quant not in prepared.weights_bytes:
            cfg.quant = next(iter(prepared.weights_bytes))
        backend.materialize(prepared, [cfg.quant])
        return _profile_for(hw, spec, objective, backend, cfg, prepared, notes=["uncalibrated defaults"],
                            workload=workload, prepared_all=plan.prepared)
    raise RuntimeError(f"no usable backend for {spec.hf_id}; errors: {plan.errors}")


def seed_profile(hw: HardwareDescriptor, spec: ModelSpec, plan: PlanResult, reg: Dict[str, BaseBackend],
                 objective: str, opts: SearchOptions, workload: Optional[Workload] = None) -> Profile:
    """Uncalibrated: the --seed command itself (`--as-is`), launched as a calibration would have measured it."""
    workload = workload or get_workload("default")
    cfg, notes = seed_for(hw, spec, plan, reg, opts.seed, opts)
    backend, prepared = reg[cfg.backend], plan.prepared[cfg.backend]
    backend.materialize(prepared, [cfg.quant])
    return _profile_for(hw, spec, objective, backend, cfg, prepared,
                        notes=["uncalibrated: the seed command as given (--as-is)"] + notes,
                        workload=workload, prepared_all=plan.prepared)


def seed_for(hw: HardwareDescriptor, spec: ModelSpec, plan: "PlanResult", reg: Dict[str, BaseBackend],
             command: Optional[str], opts: Optional[SearchOptions] = None) -> Tuple[Optional[Config], List[str]]:
    """The Config a --seed command launches here, with notes on what it did not keep; (None, []) without one. Raises
    OptionRefused (a ValueError, which the CLI prints as one line) when the command cannot seed this calibration
    (another model, an engine not being calibrated or that could not prepare the model)."""
    if not command:
        return None, []
    from rigtune.seed import RECIPE, parse_command, recipe_for, seed_config

    source = None
    if command == RECIPE:
        found = recipe_for(spec.hf_id, list(plan.prepared), hw.gpu.name if hw.gpu else "")
        if found is None:
            raise OptionRefused(f"--seed recipe: rigtune ships no recipe for {spec.hf_id} on "
                             f"{' or '.join(plan.prepared)} (give the command instead)")
        command, source = found
    try:
        seed = parse_command(command)
    except ValueError as exc:
        raise OptionRefused(f"--seed: {exc}") from None
    if seed.model != spec.hf_id:
        raise OptionRefused(f"--seed serves {seed.model}, but this calibration is of {spec.hf_id}")
    if seed.engine not in plan.prepared:
        why = plan.errors.get(seed.engine)  # the model could not be prepared for it: say why, not --backend
        raise OptionRefused(f"--seed runs {seed.engine}, " + (f"which could not prepare {spec.hf_id}: {why}" if why
                                                               else "which this calibration does not (--backend)"))
    if seed.revision and seed.revision != spec.revision:
        raise OptionRefused(f"--seed pins revision {seed.revision}; give it to rigtune as the model's revision "
                            "instead")
    cfg, notes = seed_config(seed, hw, plan.prepared[seed.engine], reg[seed.engine].precisions(hw))
    # Layout checks belong to calibration. --as-is replays only the original seed.
    if opts and opts.text_only and not cfg.text_only:
        raise OptionRefused("--text-only requires a single-GPU seed with --language-model-only")
    if opts is not None and opts.quants is not None and not opts.allows(cfg.quant):
        # A pick in a precision --quant excludes would never be served (the profile is checked against --quant).
        raise OptionRefused(f"--seed runs {cfg.quant}, which --quant {'+'.join(opts.quants)} excludes")
    head = [f"seed: the recipe, {source}: {command}"] if source else []
    return cfg, head + notes + [f"seed: {n}" for n in seed.notes] + [f"seed measured as {cfg.key()}"]


def seed_keeper(seed: Config, keep: Tuple[str, ...]) -> Callable[[Config], bool]:
    """Whether a configuration keeps what --keep holds of the seed: its weight precision, its KV-cache type, a
    context at least as long."""

    def keeps(c: Config) -> bool:
        return (("precision" not in keep or c.quant == seed.quant)
                and ("kv" not in keep or c.kv_dtype == seed.kv_dtype)
                and ("context" not in keep or c.ctx >= seed.ctx))

    return keeps


def keeping_seed(hw: HardwareDescriptor, plan: PlanResult, reg: Dict[str, BaseBackend], seed: Config,
                 keep: Tuple[str, ...], workload: Workload) -> Tuple[PlanResult, List[str]]:
    """The plan held to --keep: each engine's grid given what is kept of the seed, then planned again. The grid's
    configurations carry the engine's defaults (an unquantized KV cache, its precisions, the three smallest standard
    contexts), so a seed with an fp8 cache or a long context would otherwise keep none of them and be measured alone:
    instead each of the seed's engine takes the seed's KV-cache type and precision, and each of any engine a context
    at least the seed's (from the seed's context up, or the seed's own where no standard size holds it, as with a
    stretched RoPE); another engine's precisions and KV types are its own, so its grid is filtered. A precision the engine
    did not prepare has no weight size to plan by, so that engine's grid is left out, which is said. The stages are
    held to the seed as well (calibrate)."""
    keeps = seed_keeper(seed, keep)
    feasible: Dict[str, List[Tuple[Config, Any]]] = {}
    notes: List[str] = []
    for name, kept in plan.feasible.items():
        be, pm = reg.get(name), plan.prepared.get(name)
        if be is None or pm is None:
            feasible[name] = [(c, e) for c, e in kept if keeps(c)]
            continue
        own = name == seed.backend  # another engine's precisions and KV types are its own: filtered, not translated
        if own and "precision" in keep and seed.quant not in pm.weights_bytes:
            feasible[name] = []
            notes.append(f"seed: {ENGINE_NAMES.get(name, name)} has no {seed.quant} weights planned, so only the "
                         "command and its changes are measured on it")
            continue
        if "context" in keep:
            grid = (_candidates(be, hw, pm, max(workload.min_ctx, seed.ctx))
                    or _candidates(be, hw, pm, workload.min_ctx))
        elif own and "kv" in keep and seed.kv_dtype != "auto":
            grid = _candidates(be, hw, pm, workload.min_ctx)
        else:
            grid = [c for c, _ in kept]
        update: Dict[str, Any] = {}
        if own and "precision" in keep:
            update["quant"] = seed.quant
        if own and "kv" in keep:
            update["kv_dtype"] = seed.kv_dtype
        given: Dict[str, Config] = {}
        for c in grid:
            g = c.model_copy(update={**update, "ctx": max(c.ctx, seed.ctx)} if "context" in keep else update)
            given.setdefault(g.key(), g)
        mm = be.memory_model(hw)
        feasible[name] = [(c, e) for c, e in memory_plan(
            hw, pm, _small_batches(hw, pm, list(given.values()), mm, workload), mm) if keeps(c)]
    held = []
    if "precision" in keep:
        held.append(f"weight precision ({seed.quant})")
    if "kv" in keep:
        held.append("KV-cache type (" + ("the engine's default" if seed.kv_dtype == "auto" else seed.kv_dtype) + ")")
    if "context" in keep:
        held.append(f"context of at least {seed.ctx:,} tokens")
    return (dataclasses.replace(plan, feasible=feasible),
            [f"seed: every trial keeps the command's {', '.join(held)}"] + notes)


def with_seed_flags(hw: HardwareDescriptor, plan: PlanResult, reg: Dict[str, BaseBackend],
                    seed: Config) -> Tuple[PlanResult, List[str]]:
    """The plan with the seed command's pass-through flags on every configuration of the seed's engine. A flag rigtune
    does not tune (a chat template, a tool-call parser) is the user's on every trial, so the pick has it whichever
    trial wins; a pick from rigtune's own grid would otherwise be served without it. A setting a configuration states
    itself is kept. The engine's configurations are planned again with the flags on, since a memory model may read
    one (SGLang's state slots per request). rigtune does not translate the flags for another engine: its trials run
    without them, which is noted, by name only."""
    from rigtune.seed import passed_through

    feasible = dict(plan.feasible)
    if seed.backend in feasible:
        carried = [c.model_copy(update={"extra": {**seed.extra, **c.extra}}) for c, _ in feasible[seed.backend]]
        feasible[seed.backend] = memory_plan(hw, plan.prepared[seed.backend], carried,
                                             reg[seed.backend].memory_model(hw))
    names = [ENGINE_NAMES.get(n, n) for n, cfgs in feasible.items() if n != seed.backend and cfgs]
    notes = [f"seed: the command's {ENGINE_NAMES.get(seed.backend, seed.backend)} flags rigtune does not tune "
             f"({', '.join(passed_through(seed.extra))}) are not translated for {' or '.join(names)}: its trials are "
             "measured, and served if picked, without them"] if names else []
    return dataclasses.replace(plan, feasible=feasible), notes


def seed_proposals_for(hw: HardwareDescriptor, plan: "PlanResult", reg: Dict[str, BaseBackend], seed: Optional[Config],
                       workload: Workload, opts: SearchOptions) -> Tuple[List[Tuple[str, Config, str]], List[str]]:
    """The intent rules' changes to measure against the seed (rigtune.intent): (rule, config, why) each, and notes on
    rules that held but were not tried. None without a seed."""
    if seed is None:
        return [], []
    from rigtune.intent import propose

    backend, model = reg[seed.backend], plan.prepared[seed.backend]

    busiest = max(workload.concurrencies, default=0) or None

    def offered(cfg: Config) -> Optional[List[Config]]:
        if not opts.speculative:
            return None
        try:  # what the spec stage itself would offer, at the batch it would try each at (spec_stage_fn)
            return [v for v in backend.spec_variants(cfg, model, hw, opts.speculative_all, min_batch=busiest)
                    if v.spec_decode]
        except Exception as exc:  # as the stages treat it (_offers_more): nothing offered, not a failed calibration
            logger.debug("no speculation variants for %s: %s", cfg.key(), exc)
            return []

    gib = hw.gpu.vram_total_bytes / (1 << 30) if hw.gpu else 0.0
    found, notes = propose(seed, model.arch, gib, workload.longest_sent, max(workload.concurrencies, default=0),
                           offered, refusal=lambda cfg: backend.config_refusal(cfg, model))
    return [(p.rule, p.config, p.because) for p in found], [f"seed: {n}" for n in notes]


def calibrate(
    hw: HardwareDescriptor,
    spec: ModelSpec,
    objective: str,
    plan: PlanResult,
    reg: Dict[str, BaseBackend],
    workload: Optional[Workload] = None,
    constraints: Optional[Constraints] = None,
    progress: Optional[ProgressFn] = None,
    runner: Optional[TrialRunner] = None,
    log_dir: Optional[Path] = None,
    power_mode: str = "off",
    power_controller: Optional[object] = None,
    power_points: Optional[list] = None,
    phase_tuning: bool = True,
    options: Optional[SearchOptions] = None,
    ledger: Optional[Ledger] = None,
) -> Profile:
    """Run the staged search and build the profile. Every trial is recorded in `ledger` as it ends; without one, a
    calibration that launches engines (no `runner` given) records them in the trial ledger under rigtune's home
    unless RIGTUNE_LEDGER=off, and one given a runner records nothing, since it measures nothing new."""
    opts = options or SearchOptions()
    workload = workload or get_workload("default")
    check_fast_options(opts, hw, power_mode, constraints=constraints)
    if opts.fast and power_points:
        raise OptionRefused("--fast cannot tune power settings")
    if opts.confirm_rounds < 1:
        raise ValueError("--confirm-rounds must be at least 1")
    workload = with_minimum_requests(workload, opts.min_requests)
    constraints = constraints or Constraints(ttft_ceiling_ms=workload.ttft_ceiling_ms,
                                             tpot_ceiling_ms=workload.tpot_ceiling_ms,
                                             ttft_percentile=opts.ttft_percentile)
    if opts.arrival_rate is not None:
        if objective != "efficiency":
            raise RuntimeError(f"--arrival-rate scores energy per request, so it applies to --objective efficiency "
                               f"only, not {objective}")
        # The options are the one source of the rate: the constraints score with it, the profile's workload records
        # it so the server can compare live traffic against it.
        constraints = dataclasses.replace(constraints, arrival_rate=opts.arrival_rate)
        workload = dataclasses.replace(workload, arrival_rate_rps=opts.arrival_rate)
    if not opts.text_only and _single_language_seed(opts.seed):
        pm = plan.prepared.get("vllm")
        if pm and pm.arch.multimodal_arch:
            opts = dataclasses.replace(opts, text_only=True)
    if opts.text_only:
        _check_text_seed(opts.seed)
        _text_backend(plan.candidates, reg)
        _text_model(plan.prepared.get("vllm"))
        plan = dataclasses.replace(plan, candidates=["vllm"], prepared={"vllm": plan.prepared["vllm"]},
                                   feasible={"vllm": plan.feasible.get("vllm", [])})
    seed_cfg, seed_notes = seed_for(hw, spec, plan, reg, opts.seed, opts)
    fixed = seed_cfg is not None and explicit_parallel(seed_cfg)
    if opts.fast:  # Also validate resolved recipes, candidate grids and direct API calls.
        configs = plan.all_feasible + ([seed_cfg] if seed_cfg is not None else [])
        if any(c.backend.endswith("-cpu") or c.tp != 1 or c.fixed_parallel or explicit_parallel(c) for c in configs):
            raise OptionRefused("--fast needs single-GPU configurations without parallel groups")
    if fixed:
        if opts.eval_set or opts.confirm_rounds != 1:
            raise OptionRefused("an explicit parallel command runs once. Leave out --eval-set and --confirm-rounds")
        seed_notes.append("seed: measured the explicit parallel command once, without tuning alternatives")
    keeps: Optional[Callable[[Config], bool]] = None
    if not fixed and seed_cfg is not None and opts.keep:
        plan, held = keeping_seed(hw, plan, reg, seed_cfg, opts.keep, workload)
        seed_notes += held
        keeps = seed_keeper(seed_cfg, opts.keep)

    def held_to(fn):  # a stage's variants, only those that keep what --keep holds of the seed
        return fn if keeps is None or fn is None else (lambda c: [v for v in fn(c) if keeps(v)])

    def held_after(fn):  # the same for a stage given the leader's trial, which answers (variants, note)
        if keeps is None or fn is None:
            return fn

        def held(res):
            found, note = fn(res)
            return [v for v in found if keeps(v)], note

        return held

    if not fixed and seed_cfg is not None and seed_cfg.extra:
        plan, carried = with_seed_flags(hw, plan, reg, seed_cfg)
        seed_notes += carried
    if opts.text_only:
        # Keeping a command's context may regenerate the grid. Explicit mode covers that grid too.
        rows = plan.feasible.get("vllm", [])
        if any(c.tp != 1 or c.fixed_parallel or c.backend != "vllm" for c, _ in rows):
            raise OptionRefused("--text-only requires single-GPU vLLM")
        marked = []
        for c, estimate in rows:
            cfg = c.model_copy(update={"text_only": True})
            marked.append((cfg, estimate.model_copy(update={"config_key": cfg.key()})))
        plan = dataclasses.replace(plan, feasible={"vllm": marked})
    feasible = plan.all_feasible
    if keeps is not None and opts.eval_set and not feasible:
        # The gate decides on the planned configurations' first stage, which then never runs: nothing could be
        # certified, the seed included, and the calibration would fail after the seed had run.
        raise RuntimeError("--eval-set grades the planned configurations beside the command, and none fits what "
                           f"--keep {','.join(opts.keep)} holds of it; leave out --keep (or that part of it) or "
                           "--eval-set")
    if not feasible and not opts.seed:  # a seed is the user's own command: measured whatever the plan says
        raise RuntimeError("memory planner left no feasible configuration; " + (
            "the model does not fit on one GPU here. Add --layout auto to split it over "
            f"{min(plan.needs_gpus.values())} or more" if plan.needs_gpus else "try a smaller model or quant"))
    if not opts.prefix_cache:
        feasible = [c.model_copy(update={"prefix_cache": False}) for c in feasible]
    stages = []
    if opts.kv_quant:  # under --keep kv its variants are all held back (held_to below)
        stages.append(("kv", kv_variants_fn(hw, reg, plan)))
    if opts.prefix_cache and workload.reuses_prefix:
        stages.append(("prefix", lambda c: reg[c.backend].prefix_variants(c)))
    spec_notes: List[str] = []  # an MTP setting tried at a smaller batch, or not tried (spec_stage_fn)
    if opts.speculative:
        stages.append(("spec", spec_stage_fn(hw, reg, plan, opts, workload, spec_notes)))
    stages = [(name, held_to(fn)) for name, fn in stages]
    controller, points, power_notes = None, [], []
    if power_points is not None:  # injected (tests, or a caller that already probed the GPU)
        controller, points = power_controller, list(power_points)
    elif power_mode != "off" and not fixed:
        controller, points, power_notes = setup_power(hw, power_mode, power_controller)
    from rigtune import kvtier

    kvtier.sweep()  # disk tiers a killed rigtune left behind, whatever this calibration asks for
    tier_fn, tier_notes = None, []
    if opts.kv_tier == "auto":
        if workload.sessions:
            tier_fn = tier_variants_fn(hw, reg, plan, objective, constraints, workload)
        else:  # the CLI refuses this; a caller of the API gets the note
            tier_notes.append("--kv-tier auto needs a session file (the working set it is sized from); no "
                              "KV-cache tier was tried")
    probe = quality_probe_for(opts, workload)
    gate = accuracy_gate_for(opts, feasible)
    gate_notes: List[str] = []
    if gate is not None:  # a template that thinks is graded with thinking off, or every answer runs out of tokens
        from rigtune.accuracy_gate import grading_template_kwargs

        gate.extra_body, why = grading_template_kwargs(spec)
        if why:
            logger.info("accuracy gate: %s", why)
            gate_notes.append(f"accuracy gate: {why}")
    if runner is not None and gate is not None and getattr(runner, "gate", False) is None:
        runner.gate = gate  # an injected runner that grades (tests) gets the same gate the search decides with
    version_notes = []  # an engine release rigtune was not checked with: said, never refused
    for name in plan.candidates:
        note = engines.support_note(name, hw.backend_version(name))
        if note:
            engines.warn_once(note)
            version_notes.append(note)
        launch = reg[name].launch_note() if name in reg else None  # e.g. an arctic-inference plugin refusing vLLM
        if launch and launch not in version_notes:
            logger.warning(launch)
            version_notes.append(launch)
    client_notes: List[str] = []
    if runner is None:
        busiest = max(workload.concurrencies, default=0)
        if busiest > selfcheck.CALIBRATION_ABOVE:  # can one load-generator process measure that many users here?
            note = selfcheck.cached_note(busiest, profile_cache.rigtune_home() / "selfcheck.json", hw.cpu.model_name)
            client_notes += [note] if note else []
        runner = SubprocessTrialRunner(
            backends={n: reg[n] for n in plan.candidates},
            models=plan.prepared,
            hw=hw,
            workload=workload,
            log_dir=log_dir or (profile_cache.logs_dir() / spec.safe_id),
            power=controller,
            enough=level_rule(objective, constraints, opts, points),
            close_call=close_call_level(objective, constraints),
            quality=probe,
            gate=gate,
            idle_tail_s=idle_tail_for(objective, opts),
        )
        if ledger is None:
            try:
                key = opts.key(objective, constraints, workload)
            except ValueError:  # the profile's own call below says why
                key = {}
            ledger = Ledger.for_calibration(hw, spec, workload, objective, key)
    if ledger is not None:
        runner = LedgerRunner(runner, ledger)
    from rigtune.predict import Predictor
    from rigtune.spec_length import refine as refine_lengths

    proposals, proposal_notes = seed_proposals_for(hw, plan, reg, None if fixed else seed_cfg, workload, opts)
    seed_notes += proposal_notes
    if keeps is not None:
        held_back = [p[0] for p in proposals if not keeps(p[1])]
        proposals = [p for p in proposals if keeps(p[1])]
        seed_notes += [f"seed: rule {rule} not tried: it changes what --keep holds of the command"
                       for rule in held_back]
    fits = combination_fits(hw, reg, plan)
    room_left: List[Callable[[], Optional[float]]] = []  # the search's own budget clock, once it exists
    prefill_hooks = fast_prefill_fns(hw, objective, constraints, workload, opts)
    search = StagedSearch(objective=objective, runner=runner, constraints=constraints, progress=progress, seed=seed_cfg,
                          seed_proposals=proposals,
                          block_failed_pairs=opts.drafts == "verified" or bool(opts.draft),
                          predictor=Predictor(hw), models=plan.prepared, workload=workload,
                          power_points=points, variant_stages=stages, combine=opts.combine,
                          fast=opts.fast, budget_s=opts.budget_s, confirm_top=3 if opts.confirm else 0,
                          fast_prefill=prefill_hooks[0], fast_prefill_judge=prefill_hooks[1],
                          confirm_rounds=opts.confirm_rounds, final_attempts=opts.eval_attempts,
                          feasible_fn=fits if keeps is None else (lambda c: fits(c) and keeps(c)),
                          quality=probe, gate=gate,
                          explore_space=([c for c in search_space(hw, plan, reg, workload, opts)
                                          if keeps is None or keeps(c)] if opts.explore and not fixed else []),
                          spec_first=True, spec_beam=3 if opts.speculative_all else 2, rate_check=opts.rate_check,
                          decide_after_spec=opts.speculative_all,
                          retry_floor=retry_floor_fn(hw, reg, plan) if opts.speculative_all else None,
                          prefill_variants=held_to((lambda c: reg[c.backend].prefill_variants(c))
                                                   if phase_tuning and opts.phase_tuning else None),
                          tier_variants=held_after(tier_fn), startup_failure=startup_failure_fn(hw, reg, plan),
                          kernel_variants=(held_after(kernel_variants_fn(
                              hw, reg, plan, opts.kernel, workload, tune_minutes=opts.tune_kernels,
                              room=lambda trials=1: room_left[0](trials) if room_left else None))
                                           if opts.kernel and not opts.fast else None),  # FAST_KERNEL_NOTE
                          spec_refine=((lambda trials, done: refine_lengths(trials, done, plan.prepared))
                                       if opts.speculative_all else None),
                          on_skip=ledger.trial if ledger is not None else None)
    room_left.append(search.time_left)
    t0 = time.monotonic()
    try:
        if fixed and seed_cfg is not None:
            # Even a single-candidate search can retry a startup failure with different flags.
            if progress:
                progress("seed", seed_cfg, None)
            trial = runner.run(seed_cfg, "seed")
            search.results.append(trial)
            if progress:
                progress("seed", seed_cfg, trial)
            winner, notes = pick(search.results, objective, constraints)
            if winner is None and trial.error:
                notes.append(trial.error.splitlines()[0])
            if refusal := strict_refusal(winner, search.results, objective, constraints):
                raise RuntimeError(refusal)
        else:
            winner, notes = search.run(feasible)
    finally:
        if controller is not None and getattr(controller, "applied", None) is not None:
            controller.restore()  # type: ignore[attr-defined]
    if winner is None:
        if opts.fast and search.fast_interrupted:
            raise FastVerificationFailed("calibration failed: " + "; ".join(notes))
        error = ParallelTrialFailed if fixed and not constraints.strict else RuntimeError
        raise error("calibration failed: " + "; ".join(notes))
    elapsed = time.monotonic() - t0
    notes = (power_notes + version_notes + list(plan.notes) + tier_notes + client_notes + gate_notes + seed_notes
             + notes + spec_notes)
    notes += spec_state_notes_for(hw, reg, plan, winner.config, opts, workload)
    if winner.config.text_only:
        notes.append(TEXT_ONLY_NOTE)
    notes += fast_kernel_notes(opts)
    trials =sum(1 for r in search.results if not r.metrics.open_loop)  # the rate check is a check, not a trial
    notes += doctor.findings([r.metrics for r in search.results])
    timed_levels = (level for r in search.results if r.timing for level in (r.timing.levels or {}).values())
    if polled := polling_note(timed_levels):
        notes.append(polled)
    if workload.overload and (pressed := pressure_note(winner.metrics)):
        notes.append(pressed)
    notes.append(f"calibration took {elapsed:.0f}s over {trials} trials")
    notes.append(f"workload: {workload.describe()}")
    notes += [f"workload: {line}" for line in workload.left_out]
    backend = reg[winner.config.backend]
    prepared = plan.prepared[winner.config.backend]
    served = scored_level(winner, search.results, objective, constraints)
    profile = _profile_for(hw, spec, objective, backend, winner.config, prepared, table=search.results,
                           notes=notes, workload=workload, prepared_all=plan.prepared, served=served)
    profile.served_concurrency = capacity_level(winner, objective, constraints) or getattr(served, "concurrency", None)
    profile.calibration_seconds = elapsed
    profile.calibration_trials = trials
    profile.power_mode = power_mode
    profile.options = opts.key(objective, constraints, workload)
    profile.calibration_constraints = dataclasses.asdict(constraints)
    profile.model_revision = profile.model_revision or resolve_revision(prepared.spec)
    # Drift compares live latency with the ceilings the pick was scored against, which a caller may have set. A
    # custom goal was scored against its own TTFT limit, or none.
    ttft = constraints.ttft_ceiling_ms
    if objective == CUSTOM:
        limit = resolve_goal(objective, constraints).ttft_limit
        ttft = limit.bound if limit is not None else None
    profile.workload_spec.update(ttft_ceiling_ms=ttft, tpot_ceiling_ms=constraints.tpot_ceiling_ms)
    if gate is not None:
        profile.accuracy = gate.records()
        profile.eval_set = gate.info
    if ledger is not None:  # last: the record holds the profile exactly as it is returned
        ledger.finish(profile)  # sets profile.calibration_id only once its record is written
    return profile


def setup_power(hw: HardwareDescriptor, mode: str, controller: Optional[object] = None):
    """Probe what this GPU permits and build the stage-4 points. Returns (controller, points, notes)."""
    from rigtune.power import PowerControlUnavailable, candidate_points, controller_for

    if hw.gpu is None:
        return None, [], [f"--power {mode} requested but no GPU is visible; power stage skipped"]
    ctl = controller or controller_for(hw.gpu.index)
    try:
        caps = ctl.capabilities()  # type: ignore[attr-defined]
    except PowerControlUnavailable as exc:
        return None, [], [f"--power {mode} requested but unavailable: {exc}; power stage skipped"]
    notes = []
    if mode in ("cap", "both") and not caps.can_cap:
        notes.append(f"power capping not permitted: {caps.reasons.get('cap', 'unknown reason')}")
    if mode in ("clock", "both") and not caps.can_lock:
        notes.append(f"clock locking not permitted: {caps.reasons.get('clock', 'unknown reason')}")
    points = candidate_points(caps, mode)
    trying = [p for p in points if not p.is_default]
    if not trying:
        notes.append("no power settings available to try; power stage skipped")
        return None, [], notes
    notes.append(f"power stage tried {len(trying)} settings: " + ", ".join(p.label() for p in trying))
    return ctl, points, notes


def distributed_arrangement(hw: HardwareDescriptor, layout: str = "single", phases: str = "unified") -> Optional[str]:
    """The multi-GPU arrangement a request will calibrate (`--layout tp`, ...), or None for one engine on one GPU.
    --layout auto and --phases auto serve one engine where fewer than two NVIDIA GPUs are visible."""
    two = sum(1 for g in hw.gpus if g.vendor == "nvidia") >= 2
    if layout != "single" and (layout != "auto" or two):
        return f"--layout {layout}"
    if phases != "unified" and (phases != "auto" or two):
        return f"--phases {phases}"
    return None


class FastVerificationFailed(RuntimeError):
    """No verified fast result. Only a prefixed engine command can fall back to the original seed."""


class ParallelTrialFailed(RuntimeError):
    """The one measurement of an explicit parallel command produced no usable result."""


class OptionRefused(ValueError):
    """Options a calibration could not carry out, refused before it starts."""


def user_ttft_limit(objective: str, constraints: Constraints, workload: Optional[Workload],
                   opts: SearchOptions) -> Tuple[Optional[float], List[str]]:
    """The first-token limit the user set, and the metrics a custom goal names. Every calibration scores with a
    ceiling (the workload's default when none is given), so only one that differs from that default, or a custom
    goal's own TTFT limit, counts as the user's."""
    if objective == CUSTOM and constraints.goal:
        goal = resolve_goal(objective, constraints)
        limit = goal.ttft_limit
        return (limit.bound if limit is not None else None), [goal.optimise, *(lim.metric for lim in goal.limits)]
    changes = constraint_changes(constraints, default_constraints(workload, opts))
    return (constraints.ttft_ceiling_ms if "ttft_ceiling_ms" in changes else None), []


def fast_prefill_fns(hw: Optional[HardwareDescriptor], objective: str, constraints: Constraints,
                     workload: Optional[Workload], opts: SearchOptions):
    """Part H in the fast search (calibrate/prefill_limit.py): (propose, judge) for StagedSearch.fast_prefill and
    fast_prefill_judge, or (None, None) without --fast or without a first-token limit the user set. `propose` reads
    the leader's measured requests at the selected users and offers at most one adaptive long-prefill trial with the
    step budget held fixed; `judge` compares that trial with the leader on short and long p95 first-token time,
    completed work, queue delay and errors."""
    from rigtune.calibrate import prefill_limit as pl

    if not opts.fast:
        return None, None
    limit, metrics = user_ttft_limit(objective, constraints, workload, opts)
    if limit is None and not any(m.startswith("ttft_") for m in metrics):
        return None, None
    reused = workload is not None and (workload.reuses_prefix or bool(workload.shared_system))
    proposed: Dict[str, Any] = {}

    def observations(trial: TrialResult, users: int):
        samples = trial.timing.prefill_samples.get(str(users)) if trial.timing is not None else None
        if not samples or any(p is None for p, *_ in samples):
            return None  # every request's prompt length is needed to split short from long
        if reused and any(c is None for _, c, *_ in samples):
            return None  # a cached prefix whose size the engine did not report: the uncached length is unknown
        return [pl.PrefillObservation(prompt_tokens=p, cached_tokens=c or 0, ttft_ms=t, output_tokens=o, ok=ok,
                                      error=None if ok else "failed") for p, c, t, o, ok in samples]

    def duration(trial: TrialResult, users: int) -> Optional[float]:
        level = trial.metrics.by_concurrency.get(str(users))
        return level.duration_s if level is not None and level.duration_s else None

    def propose(leader: TrialResult, users: int) -> Optional[Config]:
        obs = observations(leader, users)
        if not obs:
            return None
        proposal = pl.propose_long_prefill_trial(leader.config, concurrency=users, observations=obs,
                                                 objective=objective, ttft_limit_ms=limit, goal_metrics=metrics,
                                                 hw=hw, duration_s=duration(leader, users))
        if proposal.candidate is not None:
            proposed[proposal.candidate.key()] = proposal
        return proposal.candidate

    def judge(baseline: TrialResult, trial: TrialResult, users: int) -> Tuple[bool, str]:
        proposal = proposed.get(trial.config.key())
        before, after = observations(baseline, users), observations(trial, users)
        if proposal is None or proposal.split_tokens is None or not before or not after:
            raise ValueError("no proposal or measured requests to compare")
        b = pl.summarize_prefill_groups(before, split_tokens=proposal.split_tokens, duration_s=duration(baseline, users))
        c = pl.summarize_prefill_groups(after, split_tokens=proposal.split_tokens, duration_s=duration(trial, users))
        verdict = pl.compare_prefill_trial(b, c, ttft_limit_ms=limit)

        def ms(v: Optional[float]) -> str:
            return "?" if v is None else f"{v:.0f}"

        queue = ("queue delay p95 not measured" if b.queue_delay_p95_ms is None and c.queue_delay_p95_ms is None
                 else f"queue delay p95 {ms(b.queue_delay_p95_ms)} -> {ms(c.queue_delay_p95_ms)} ms")
        return verdict.keep_candidate, (
            f"threshold {trial.config.long_prefill_token_threshold}: {verdict.reason}; short p95 "
            f"{ms(b.short.ttft_p95_ms)} -> {ms(c.short.ttft_p95_ms)} ms, long p95 {ms(b.long.ttft_p95_ms)} -> "
            f"{ms(c.long.ttft_p95_ms)} ms, completed {b.completed_requests} -> {c.completed_requests}, errors "
            f"{b.errors} -> {c.errors}, {queue}")

    return propose, judge


FAST_KERNEL_NOTE = ("--fast: kernel candidates (--kernel, MoE kernel tables included) are not tried in fast mode; "
                    "run without --fast to try them")


def fast_kernel_notes(opts: SearchOptions) -> List[str]:
    """What a fast search leaves out of --kernel: its kernel stage would come after the optional trials fast mode
    allows, so its candidates are never launched; say so rather than drop them in silence."""
    return [FAST_KERNEL_NOTE] if opts.fast and opts.kernel else []


def check_fast_options(opts: SearchOptions, hw: HardwareDescriptor, power_mode: str, *,
                       layout: str = "single", phases: str = "unified", skip_calibration: bool = False,
                       constraints: Optional[Constraints] = None, backend: Optional[str] = None) -> None:
    """Reject incompatible requests before a cache hit or model download, including drop-in seeds."""
    if not opts.fast:
        return
    if opts.budget_s is not None:
        from rigtune.calibrate.deadline import deadline_supported

        if not deadline_supported():
            raise OptionRefused("--fast --budget requires the Linux main thread with a free, unblocked SIGALRM "
                                "and default SIGCHLD handling")
    if skip_calibration or not opts.confirm or opts.confirm_rounds < 1:
        raise OptionRefused("--fast needs calibration with fresh confirmation. Use --confirm on")
    if (not hw.gpu or hw.gpu.vendor != "nvidia" or (backend and backend.endswith("-cpu"))
            or layout != "single" or phases != "unified"):
        raise OptionRefused("--fast needs a GPU backend, --layout single and --phases unified")
    if power_mode != "off":
        raise OptionRefused("--fast cannot tune power settings. Use --power off")
    if opts.tune_kernels:
        raise OptionRefused("--fast cannot run --tune-kernels: tuning runs before any trial, outside the fast "
                            "search's per-trial deadline and the time it holds back for fresh checks. Leave out "
                            "--tune-kernels, or --fast")
    if opts.rate_check and (opts.arrival_rate is not None or
                            (constraints is not None and constraints.arrival_rate is not None)):
        raise OptionRefused("--fast cannot run the open-loop arrival test. Use --rate-check off")
    if opts.seed:
        from rigtune.seed import RECIPE, parse_command

        if opts.seed != RECIPE:
            try:
                seed = parse_command(opts.seed)
            except ValueError as exc:
                raise OptionRefused(f"--seed: {exc}") from None
            if seed.fixed_args is not None or seed.fields.get("tp", 1) != 1:
                raise OptionRefused("--fast needs a single-GPU seed without parallel groups")


def check_distributed_options(opts: SearchOptions, hw: HardwareDescriptor, layout: str = "single",
                              phases: str = "unified") -> None:
    """Refuse, before any calibration, options the multi-GPU searches do not carry out."""
    where = distributed_arrangement(hw, layout, phases)
    if where is not None and opts.eval_set:
        raise OptionRefused(f"--eval-set certifies the exact configuration served by one engine on one GPU; {where} "
                            "would serve another arrangement, which is never graded. Use --layout single and "
                            "--phases unified with --eval-set")
    if where is not None and opts.confirm_rounds != 1:
        raise OptionRefused(f"--confirm-rounds applies to one engine on one GPU; {where} measures each arrangement "
                         "once, so it would not run the rounds asked for")


def power_reading_problem(hw: HardwareDescriptor) -> Optional[str]:
    """Why NVML cannot read the power of the GPU a single-engine trial runs on, or None when one reading succeeds."""
    gpu = hw.gpu
    if gpu is None or gpu.vendor != "nvidia":
        return "no NVIDIA GPU is visible"
    try:
        import pynvml  # type: ignore
    except ImportError:
        return "pynvml is not installed (pip install nvidia-ml-py)"
    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return f"NVML did not start ({exc})"
    try:
        pynvml.nvmlDeviceGetPowerUsage(pynvml.nvmlDeviceGetHandleByIndex(gpu.index))
    except Exception as exc:
        return f"GPU {gpu.index} gives no power readings ({exc})"
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return None


def check_goal_measurable(objective: str, constraints: Optional[Constraints], opts: SearchOptions,
                          hw: HardwareDescriptor, layout: str = "single", phases: str = "unified",
                          power_probe: Optional[Callable[[HardwareDescriptor], Optional[str]]] = None,
                          power: bool = True) -> None:
    """Refuse, once the hardware is probed and before any weights download, a custom goal this machine cannot
    measure or this version cannot calibrate. The presets are never refused here: `efficiency` without power
    readings still orders by tok/s, as it always has. `power=False` leaves out the power reading, for a caller that
    may serve a cached profile and so measure nothing."""
    if objective != CUSTOM:
        return
    goal = resolve_goal(objective, effective_constraints(constraints, None, opts))
    where = distributed_arrangement(hw, layout, phases)
    if where is not None:
        raise OptionRefused(f"a custom goal is calibrated for one engine on one GPU; {where} is not offered with "
                            "one yet. Use --layout single and --phases unified, or a preset objective")
    if opts.arrival_rate is not None:
        raise OptionRefused("--arrival-rate scores energy per request under --objective efficiency only, not a "
                            "custom goal")
    needs = goal.reads_power
    if needs and power:
        problem = (power_probe or power_reading_problem)(hw)
        if problem is not None:
            raise OptionRefused(f"the goal reads the GPU's power ({', '.join(needs)}), but {problem}; "
                                "a custom goal never falls back to another metric")


def resolve_profile(
    spec: ModelSpec,
    objective: str = "balanced",
    force_backend: Optional[str] = None,
    recalibrate: bool = False,
    skip_calibration: bool = False,
    workload: Optional[Workload] = None,
    constraints: Optional[Constraints] = None,
    progress: Optional[ProgressFn] = None,
    hw: Optional[HardwareDescriptor] = None,
    on_stage: Optional[Callable[[str], None]] = None,
    power_mode: str = "off",
    phases: str = "unified",
    kv_connector: str = "nixl",
    options: Optional[SearchOptions] = None,
    layout: str = "single",
    plan_layout: str = "single",
) -> Profile:
    """Cached profile if valid, else run the full pipeline and cache the result.

    `phases` other than "unified" resolves the unified profile first, then measures disaggregated
    prefill/decode pairs built around it (see rigtune.disagg). `plan_layout` is the layout this single engine is
    measured for (_resolve_layout): it may then be split over several GPUs, when one cannot hold the model.
    """
    say = on_stage or (lambda s: None)
    workload = workload or get_workload("default")
    requested = spec  # as the user named it: what the cache is looked up and saved under
    say("probe")
    hw = hw or probe()
    opts = options or SearchOptions()
    if opts.text_only and opts.seed == "recipe":
        raise OptionRefused("--seed recipe omits --language-model-only. Use an explicit seed with --text-only")
    if opts.text_only:
        _check_text_seed(opts.seed)
        if (force_backend not in (None, "vllm") or phases != "unified" or skip_calibration
                or layout != "single" or plan_layout != "single"):
            raise OptionRefused("--text-only requires single-GPU vLLM calibration")
        force_backend = "vllm"
        _text_backend(["vllm"], backend_registry())
    check_fast_options(opts, hw, power_mode, layout=layout if layout != "single" else plan_layout,
                       phases=phases, skip_calibration=skip_calibration, constraints=constraints,
                       backend=force_backend)
    if phases != "unified" and layout != "single":
        raise RuntimeError("choose either --phases (disaggregated prefill/decode) or --layout (replicas, tp), not both")
    if opts.kernel and (phases != "unified" or layout != "single"):
        raise RuntimeError("--kernel tries one setting on a single engine's leader; it is not tried under --layout "
                           "or --phases. Calibrate the single engine with it first.")
    if not skip_calibration:
        check_distributed_options(opts, hw, layout, phases)
        check_goal_measurable(objective, constraints, opts, hw, layout, phases, power=False)
    if phases != "unified" and not skip_calibration:
        return _resolve_phased(spec, objective, force_backend, recalibrate, workload, constraints, progress, hw,
                               on_stage, power_mode, phases, kv_connector, opts)
    if layout != "single" and not skip_calibration:
        return _resolve_layout(spec, objective, force_backend, recalibrate, workload, constraints, progress, hw,
                               on_stage, power_mode, opts, layout)
    if not recalibrate and not skip_calibration:
        # A language-only seed needs the architecture, which we can read from a cached
        # profile without fetching the checkpoint. Reject older mixed-mode calibrations.
        cached = _cached_in_mode(opts, force_backend, constraints, workload, lambda mode: profile_cache.load(
            hw, spec, objective, workload.name, power_mode, options=mode.key(objective, constraints, workload)))
        if cached is not None:
            say("cache hit")
            return cached
    if not skip_calibration:  # about to measure: a goal that reads power needs it (a cache hit measures nothing)
        check_goal_measurable(objective, constraints, opts, hw)
    say("select")
    if opts.drafts == "verified" or opts.draft:
        from rigtune.pairing import pin_target
        spec = pin_target(spec, draft=opts.draft, hub=opts.hub)
    candidates, reg = select(hw, spec, force=force_backend, workload=workload, report_reuse=opts.report_reuse)
    if not candidates:
        raise RuntimeError("no backend supports this machine/model; run `rigtune probe` for details")
    if opts.fast and any(name.endswith("-cpu") for name in candidates):
        raise OptionRefused("--fast needs a GPU backend")
    say("prepare + plan")
    plan = prepare_and_plan(hw, spec, candidates, reg, materialize=not skip_calibration, workload=workload,
                            quants=opts.search_quants(), speculative_all=opts.speculative_all,
                            drafts=opts.drafts, draft=opts.draft, hub=opts.hub, layout=plan_layout,
                            **({"text_only": True} if opts.text_only and not skip_calibration else {}),
                            **({"language_seed": True} if not opts.text_only and not skip_calibration
                               and _single_language_seed(opts.seed) else {}))
    if skip_calibration and opts.seed:
        say("seed as given")
        return seed_profile(hw, spec, plan, reg, objective, opts, workload=workload)
    if skip_calibration:
        say("defaults")
        return default_profile(hw, spec, plan, reg, objective, workload=workload)
    say("calibrate")
    profile = calibrate(hw, spec, objective, plan, reg, workload=workload, constraints=constraints, progress=progress,
                        power_mode=power_mode, options=opts)
    if plan.sharded.get(profile.backend, 1) == 1:  # a split engine answers for the layout that asked, not for one GPU
        profile_cache.save(profile, requested)
    return profile


def _resolve_phased(spec: ModelSpec, objective: str, force_backend: Optional[str], recalibrate: bool,
                    workload: Workload, constraints: Optional[Constraints], progress: Optional[ProgressFn],
                    hw: HardwareDescriptor, on_stage: Optional[Callable[[str], None]], power_mode: str,
                    phases: str, kv_connector: str, options: Optional[SearchOptions] = None) -> Profile:
    from rigtune.disagg import calibrate_disaggregated, check_support

    say = on_stage or (lambda s: None)
    if not recalibrate:
        # With the objective, as the profile was saved: without it a balanced profile's percentile key was missing
        # from the lookup, so a disaggregated balanced profile was never found again.
        opts = options or SearchOptions()
        cached = _cached_in_mode(opts, force_backend, constraints, workload, lambda mode: profile_cache.load(
            hw, spec, objective, workload.name, power_mode, phases, options=mode.key(objective, constraints, workload)))
        if cached is not None:
            say("cache hit")
            return cached
    if phases == "disaggregated":
        # Refuse before spending a unified calibration on a machine that cannot disaggregate.
        reason = check_support(hw, "vllm", kv_connector)
        if reason is None and not hw.backend_available("vllm"):
            reason = f"vLLM is not available ({hw.backends.get('vllm').reason if hw.backends.get('vllm') else 'unknown'})"
        if reason:
            raise RuntimeError(f"--phases disaggregated is not possible here: {reason}")
    # Disaggregation runs on vLLM; `auto` lets the unified search choose freely and falls back if needed.
    base = resolve_profile(spec, objective, force_backend=force_backend or ("vllm" if phases == "disaggregated" else None),
                           recalibrate=recalibrate, workload=workload, constraints=constraints, progress=progress,
                           hw=hw, on_stage=on_stage, power_mode=power_mode if phases == "auto" else "off",
                           options=options)
    if explicit_parallel(base.config):
        note = "kept the explicit parallel command unified without splitting prefill and decode"
        return base.model_copy(update={"notes": [*base.notes, note]})
    _, reg = select(hw, spec, force=base.backend, workload=workload,
                    report_reuse=bool(options is not None and options.report_reuse))
    say("disaggregate")
    profile = calibrate_disaggregated(hw, spec, objective, base, reg, workload=workload, constraints=constraints,
                                      phases=phases, connector=kv_connector, progress=progress, power_mode=power_mode,
                                      log_dir=profile_cache.logs_dir() / spec.safe_id)
    _drop_pressure_note(profile, base)
    profile_cache.save(profile, spec)
    return profile


def _drop_pressure_note(profile: Profile, base: Profile) -> None:
    """Leave out what --overload noted of `base`, one engine's cache, when the profile serves another arrangement."""
    if (profile.config.key(), profile.replicas, profile.disagg) != (base.config.key(), base.replicas, base.disagg):
        profile.notes = [n for n in profile.notes if not n.startswith(PRESSURE_NOTE)]


def record_layout_tier(profile: Profile, kv_tier: str, layout: str) -> None:
    """Leave --kv-tier on a --layout profile: the option, so it is cached where it is looked up, and why no tier was
    tried where the layout stage did not get to say (--layout tp, or no layout measured)."""
    profile.options = {**profile.options, "tier": kv_tier}
    if not any(n.startswith(TIER_NOTES) for n in profile.notes):
        profile.notes.append(f"--kv-tier {kv_tier} was not tried under --layout {layout}: a KV-cache "
                             "tier's host RAM is budgeted for one engine on one GPU")


def _resolve_layout(spec: ModelSpec, objective: str, force_backend: Optional[str], recalibrate: bool,
                    workload: Workload, constraints: Optional[Constraints], progress: Optional[ProgressFn],
                    hw: HardwareDescriptor, on_stage: Optional[Callable[[str], None]], power_mode: str,
                    options: SearchOptions, layout: str) -> Profile:
    from rigtune.layout import calibrate_layout

    say = on_stage or (lambda s: None)
    if not recalibrate:
        # Under the key the layout was saved with: a language-only seed's text-only one when calibrate promoted it.
        cached = _cached_in_mode(options, force_backend, constraints, workload, lambda mode: profile_cache.load(
            hw, spec, objective, workload.name, power_mode,
            options={**mode.key(objective, constraints, workload), "layout": layout}))
        if cached is not None:
            say("cache hit")
            return cached
    gpus = [g for g in hw.gpus if g.vendor == "nvidia"]
    if layout != "auto" and len(gpus) < 2:
        raise RuntimeError(f"--layout {layout} is not possible here: multi-GPU layouts need two NVIDIA GPUs; "
                           f"{len(gpus)} visible")
    single = options
    if options.kv_tier != "off":  # one sized for one engine on one GPU is no use here: calibrate_layout tries its own
        import dataclasses

        single = dataclasses.replace(options, kv_tier="off")
    base = resolve_profile(spec, objective, force_backend=force_backend, recalibrate=recalibrate, workload=workload,
                           constraints=constraints, progress=progress, hw=hw, on_stage=on_stage,
                           power_mode=power_mode, options=single,
                           plan_layout="single" if options.seed else layout)  # a command is measured as it is given
    _, reg = select(hw, spec, force=base.backend, workload=workload, report_reuse=options.report_reuse)
    say("layout")
    profile = calibrate_layout(hw, objective, base, reg, layout, workload=workload, constraints=constraints,
                               progress=progress, log_dir=profile_cache.logs_dir() / spec.safe_id,
                               kv_tier=options.kv_tier)
    _drop_pressure_note(profile, base)
    if single is not options:
        record_layout_tier(profile, options.kv_tier, layout)
    profile_cache.save(profile, spec)
    return profile
