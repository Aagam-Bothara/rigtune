"""`rigtune pull`: a set-up somebody published, checked and then measured on this machine before anyone serves it.

rigtune.hub finds an entry, pins it to its commit and rebuilds its settings. Here it meets what any launch on this
machine meets (the engine's own refusals, the memory plan, the RAM caches of all its engines together, DCP and
attention DP, the GPUs present), then `rigtune compare`'s measuring and `rigtune verdict`'s rule, beside the command
the user runs now. A pick that wins is saved as a profile of this machine; nothing is served.

The entry comes from a stranger. What it can set is what rigtune.hub.entry.config_of builds, and the models it loads
are the commits it pins: no flag, path, environment variable or repository code is taken from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rigtune import cache, pairing, pipeline, speculative
from rigtune.backends.base import BaseBackend
from rigtune.calibrate.workload import Workload
from rigtune.disagg import nvidia_gpus
from rigtune.hub.entry import _safe_error_text, config_of, pins_of
from rigtune.hub.ops import Pulled
from rigtune.models import Config, GiB, HardwareDescriptor, ModelSpec, PreparedModel, Profile
from rigtune.quantized import PREQUANTIZED

YOURS = "yours"  # the row of the command given with --against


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

    @property
    def rival_label(self) -> str:
        return YOURS if self.rival is not None else f"{self.profile.backend}-default"

    @property
    def rival_name(self) -> str:
        return "your command" if self.rival is not None else f"the stock {_engine(self.profile.backend)} set-up"


def _engine(name: str) -> str:
    return pipeline.ENGINE_NAMES.get(name, name)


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
        raise PullRefused(f"{_engine(name)} here does not run {spec.hf_id} by itself, and a pull never turns on a model "
                          "repository's own code")
    prepared = {name: _prepare(be, spec, hw, cfg.quant)}
    pm = prepared[name]
    if cfg.spec_decode:
        _pin_draft(pm, cfg, pins)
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
    ready = Ready(pulled=pulled, hw=hw, workload=workload, reg=reg, prepared=prepared, profile=profile)
    if against:
        ready.rival, ready.notes = _rival(ready, spec, against)
        profile.prepared_all = dict(prepared)
    return ready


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
    if not pipeline.combination_fits(hw, {cfg.backend: be}, pipeline.PlanResult(
            hw=hw, spec=pm.spec, candidates=[cfg.backend], prepared={cfg.backend: pm}))(cfg):
        return (f"rigtune's memory plan for {_engine(cfg.backend)} leaves out a setting like this on this GPU: no room "
                "for its draft model or its start-up buffers, or a prefill budget under its batch")
    return None


def _does_not_fit(hw: HardwareDescriptor, be: BaseBackend, pm: PreparedModel, cfg: Config,
                  replicas: int) -> Optional[str]:
    """The memory plan on every GPU the pick would run on, as each engine of it is launched."""
    from rigtune.layout import _replica_cfg, _split_fit, _tp_devices, _tp_width_reason
    from rigtune.memory import estimate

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
            return f"it reserves more of {place} than is free now"
        return (f"it does not fit {place}: the plan needs {plan.total / GiB:.1f} GiB (weights {plan.weights / GiB:.1f}, "
                f"KV cache {plan.kv_cache / GiB:.1f}) and {plan.budget / GiB:.1f} GiB can be used")
    return None


def _rival(ready: Ready, spec: ModelSpec, command: str) -> Tuple[Config, List[str]]:
    """The user's command as rigtune launches it, on the same commit of the model as the pick."""
    from rigtune.seed import parse_command

    seed = parse_command(command)
    if seed.model != spec.hf_id:
        raise PullRefused(f"--against serves {seed.model}, and this pick serves {spec.hf_id}")
    if seed.revision not in (None, spec.revision):
        raise PullRefused(f"--against pins another commit of the model than the pick ({str(spec.revision)[:12]}): leave "
                          "--revision out to compare both on the pick's")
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
