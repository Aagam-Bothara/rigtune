"""Tests for rigtune.hub.entry: HubEntry schema, allow-list packing, hostile parsing, config_of, pins_of."""

from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from rigtune.hub import SCHEMA, HubEntry, HubError, config_of, pack, parse, pins_of
from rigtune.hub.entry import MAX_ENTRY_BYTES
from rigtune.models import (
    AnswerStats,
    ArchInfo,
    BackendAvailability,
    Config,
    CPUInfo,
    DisaggSpec,
    EvalSetInfo,
    GPUInfo,
    HardwareDescriptor,
    ModelSpec,
    PrecisionAccuracy,
    PreparedModel,
    Profile,
    SpecAcceptance,
    TrialMetrics,
    TrialResult,
)

SHA_MODEL = "a" * 40
SHA_DRAFT = "b" * 40


def _hw(*, gpu_count: int = 1, name: str = "NVIDIA A100-SXM4-80GB", cc=(8, 0), vram_gib: int = 80) -> HardwareDescriptor:
    gpus = [
        GPUInfo(
            vendor="nvidia",
            name=name,
            index=i,
            compute_capability=cc,
            vram_total_bytes=vram_gib * 1024**3,
            vram_free_bytes=(vram_gib - 2) * 1024**3,
            driver_version="580.65",
            cuda_version="12.8",
            uuid=f"GPU-SECRET-UUID-{i:04d}",
        )
        for i in range(gpu_count)
    ]
    return HardwareDescriptor(
        os="Linux-6.8-secret-hostname",
        python="3.12.4",
        gpus=gpus,
        cpu=CPUInfo(
            model_name="AMD EPYC SECRET-BOX-42",
            physical_cores=32,
            logical_cores=64,
            avx2=True,
            ram_total_bytes=256 * 1024**3,
            ram_free_bytes=200 * 1024**3,
            arch="x86_64",
        ),
        backends={
            "vllm": BackendAvailability(
                name="vllm",
                available=True,
                version="0.33.0",
                libs={"torch": "2.9.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"},
            )
        },
    )


def _profile(
    *,
    model_id: str = "Qwen/Qwen3.5-9B",
    model_revision: str | None = SHA_MODEL,
    trust_remote_code: bool = False,
    cfg_updates: Dict[str, Any] | None = None,
    replicas: int = 1,
    disagg: DisaggSpec | None = None,
    spec_revisions: Dict[str, str] | None = None,
    include_accuracy: bool = True,
    ok_trial: bool = True,
) -> Profile:
    cfg = Config(
        backend="vllm",
        quant="bf16",
        ctx=32768,
        batch=64,
        gpu_memory_utilization=0.90,
        prefill_budget=16384,
        kv_dtype="auto",
        prefix_cache=True,
        spec_decode="mtp:1",
        tp=1,
    )
    if cfg_updates:
        cfg = cfg.model_copy(update=cfg_updates)
    hw = _hw(gpu_count=max(1, cfg.tp * replicas))
    arch = ArchInfo(num_layers=32, hidden_size=4096, num_attention_heads=32, num_kv_heads=8, head_dim=128)
    prepared = PreparedModel(
        spec=ModelSpec(hf_id=model_id, revision=model_revision, trust_remote_code=trust_remote_code),
        backend="vllm",
        arch=arch,
        hf_path="/home/alice/private-hf-cache/model",
        spec_revisions=dict(spec_revisions or {}),
        spec_paths={"secret": "/home/alice/private-draft"},
    )
    metrics = TrialMetrics(
        tok_s=1136.0 if ok_trial else 0.0,
        ttft_ms=142.0,
        ttft_p95_ms=285.0,
        tpot_ms=7.0,
        duration_s=68.4,
        requests=300 if ok_trial else 0,
        failed=0,
        output_tokens=77700 if ok_trial else 0,
        concurrency=8,
        prompt_tokens=512,
        prompt_tokens_seen={"p50": 512, "p90": 2048},
        spec_acceptance=SpecAcceptance(rate=0.84, mean_length=1.84, source="vllm_metrics"),
        answers=AnswerStats(answers=300, looping_answers=0),
        errors=["/home/alice/secret-trace-error"],
    )
    base_metrics = TrialMetrics(
        tok_s=651.0, ttft_ms=210.0, tpot_ms=12.0, duration_s=90.0, requests=300, failed=0, output_tokens=58000,
        concurrency=8,
    )
    base_cfg = Config(backend="vllm", quant="bf16", ctx=32768, batch=64, gpu_memory_utilization=0.90)
    trials = [
        TrialResult(config=base_cfg, stage="baseline", metrics=base_metrics, replicas=1),
        TrialResult(config=cfg, stage="spec", metrics=metrics, replicas=replicas,
                    error=None if ok_trial else "/home/alice/boom"),
    ]
    acc = (
        [
            PrecisionAccuracy(
                backend="vllm", quant="bf16", items=300, answered=300, correct=289, accuracy=289 / 300,
                ci95=(0.935, 0.980), delta_points=0.1, delta_ci95=(-0.9, 1.1), admitted=True,
                config=cfg.key(),
            )
        ]
        if include_accuracy
        else []
    )
    return Profile(
        rigtune_version="0.6.1",
        hardware_hash="deadbeef1234",
        hardware=hw,
        model_id=model_id,
        model_revision=model_revision,
        served_concurrency=8,
        objective="throughput",
        workload="sharegpt",
        workload_spec={
            "file": "/home/alice/private-prompts.jsonl",
            "prefill_tokens": 512,
            "decode_tokens": 256,
            "concurrencies": [1, 8, 32],
            "sessions": False,
            "overload": 1.5,
        },
        calibration_constraints={"ttft_ceiling_ms": None, "tpot_ceiling_ms": 50.0},
        replicas=replicas,
        backend="vllm",
        backend_version="0.33.0",
        config=cfg,
        prepared=prepared,
        disagg=disagg,
        launch_args=["vllm", "serve", "/home/alice/model", "--api-key", "sk-secret-token"],
        launch_env={"HF_TOKEN": "hf_super_secret_key"},
        calibration_table=trials,
        notes=["/home/alice/private-note", "Ran on box-42"],
        accuracy=acc,
        eval_set=EvalSetInfo(
            name="gsm8k", path="/home/alice/evals/gsm8k.jsonl", items=300, total=1319, sha256="c" * 64,
            max_accuracy_loss=3.0,
        ) if include_accuracy else None,
        calibration_id="local-cal-999",
    )


def _sample_dict() -> Dict[str, Any]:
    return json.loads(pack(_profile(), title="A100 Qwen3.5-9B chat").to_json().decode("utf-8"))


# --------------------------------------------------------------------------- pack / parse / round-trip


def test_pack_round_trip_canonical_immutable_and_privacy_clean():
    prof = _profile()
    entry = pack(prof, title="A100 Qwen3.5-9B chat")
    raw = entry.to_json()
    assert isinstance(raw, bytes)
    assert len(raw) <= MAX_ENTRY_BYTES

    # Canonical and deterministic.
    parsed = parse(raw)
    assert isinstance(parsed, HubEntry)
    assert parsed == entry
    assert parsed.to_json() == raw
    assert parsed.schema_version == SCHEMA

    # Immutable.
    with pytest.raises(Exception):
        entry.title = "mutated"  # type: ignore[misc]

    # Allow-list privacy check: zero local paths, UUIDs, hostnames, tokens, notes, errors, power settings.
    text = raw.decode("utf-8")
    for secret in (
        "/home/alice",
        "GPU-SECRET-UUID",
        "secret-hostname",
        "SECRET-BOX-42",
        "sk-secret-token",
        "hf_super_secret_key",
        "private-prompts.jsonl",
        "private-note",
        "secret-trace-error",
        "local-cal-999",
        "power_limit_w",
        "sm_clock_mhz",
    ):
        assert secret not in text, f"leaked {secret!r} into HubEntry JSON"

    # Workload carries in_flight and overload per DECISIONS.md.
    assert parsed.workload.in_flight == 8
    assert parsed.workload.overload == pytest.approx(1.5)
    assert parsed.metrics.baseline_tok_s == pytest.approx(651.0)
    assert parsed.accuracy is not None and parsed.accuracy.eval_name == "gsm8k"


def test_pins_of_and_config_of_cover_model_and_pinned_draft():
    prof = _profile(
        cfg_updates={"spec_decode": "eagle3:AngelSlim/Qwen3-8B_eagle3:3"},
        spec_revisions={"AngelSlim/Qwen3-8B_eagle3": SHA_DRAFT},
    )
    entry = pack(prof)
    assert pins_of(entry) == {
        "Qwen/Qwen3.5-9B": SHA_MODEL,
        "AngelSlim/Qwen3-8B_eagle3": SHA_DRAFT,
    }
    cfg, reps = config_of(entry)
    assert reps == 1
    assert cfg.backend == "vllm"
    assert cfg.quant == "bf16"
    assert cfg.spec_decode == "eagle3:AngelSlim/Qwen3-8B_eagle3:3"
    assert cfg.extra == {}
    assert cfg.power_limit_w is None
    assert cfg.sm_clock_mhz is None


def test_config_of_refuses_dcp_or_attn_dp_above_1_when_config_lacks_fields():
    d = _sample_dict()
    d["settings"]["dcp"] = 2
    entry = parse(json.dumps(d).encode("utf-8"))
    if "dcp" not in Config.model_fields:
        with pytest.raises(HubError, match="dcp"):
            config_of(entry)
    d2 = _sample_dict()
    d2["settings"]["attn_dp"] = 2
    entry2 = parse(json.dumps(d2).encode("utf-8"))
    if "attn_dp" not in Config.model_fields:
        with pytest.raises(HubError, match="attn_dp"):
            config_of(entry2)


# --------------------------------------------------------------------------- pack refusals


@pytest.mark.parametrize("bad_model", ["/mnt/models/qwen", "C:\\models\\qwen", "./local-model", "just-a-name"])
def test_pack_refuses_non_hub_model_ids(bad_model):
    with pytest.raises(HubError):
        pack(_profile(model_id=bad_model))


def test_pack_refuses_trust_remote_code_extra_disagg_unpinned_draft_and_failed_trial():
    with pytest.raises(HubError, match="trust-remote-code"):
        pack(_profile(trust_remote_code=True))

    with pytest.raises(HubError, match="extra"):
        pack(_profile(cfg_updates={"extra": {"worker_cls": "evil.Worker"}}))

    disagg = DisaggSpec(prefill=Config(backend="vllm", quant="bf16"), decode=Config(backend="vllm", quant="bf16"))
    with pytest.raises(HubError, match="disagg"):
        pack(_profile(disagg=disagg))

    # Second-model draft without pinned commit SHA cannot be packed (DECISIONS.md §2).
    with pytest.raises(HubError, match="commit|revision|pinned"):
        pack(_profile(cfg_updates={"spec_decode": "eagle3:AngelSlim/Qwen3-8B_eagle3:3"}, spec_revisions={}))

    with pytest.raises(HubError, match="measured|trial"):
        pack(_profile(ok_trial=False))


# --------------------------------------------------------------------------- hostile parse defenses


def test_parse_rejects_oversized_unknown_fields_bad_schema_and_artifacts():
    with pytest.raises(HubError, match="size|large"):
        parse(b" " * (MAX_ENTRY_BYTES + 1))

    d = _sample_dict()
    d["unknown_evil"] = 1
    with pytest.raises(HubError):
        parse(json.dumps(d).encode())

    d = _sample_dict()
    d["settings"]["extra"] = {"worker_cls": "evil.Mod"}
    with pytest.raises(HubError):
        parse(json.dumps(d).encode())

    d = _sample_dict()
    d["schema"] = 2
    with pytest.raises(HubError, match="schema"):
        parse(json.dumps(d).encode())

    d = _sample_dict()
    d["artifacts"] = {"kernels": "evil.tar.gz"}
    with pytest.raises(HubError, match="artifacts"):
        parse(json.dumps(d).encode())


def test_parse_rejects_duplicate_keys_nan_infinity_and_control_bidi_chars():
    raw_dup = b'{"schema": 1, "schema": 1}'
    with pytest.raises(HubError, match="duplicate"):
        parse(raw_dup)

    d = _sample_dict()
    raw_nan = json.dumps(d).replace("1136.0", "NaN").encode()
    with pytest.raises(HubError):
        parse(raw_nan)

    raw_inf = json.dumps(d).replace("1136.0", "Infinity").encode()
    with pytest.raises(HubError):
        parse(raw_inf)

    # Terminal escape & BiDi override injection.
    for bad_title in ("ok\x1b[31mFAKE", "ok\x00null", "ok\u202eevil", "line1\nline2"):
        d = _sample_dict()
        d["title"] = bad_title
        with pytest.raises(HubError):
            parse(json.dumps(d).encode())


def test_parse_rejects_unpinned_draft_bad_spec_bad_kernels_and_resource_abuse():
    # Unpinned draft (DECISIONS.md §2).
    d = _sample_dict()
    d["settings"]["spec_decode"] = "eagle3:AngelSlim/Qwen3-8B_eagle3:3"
    d["settings"]["spec_revision"] = None
    with pytest.raises(HubError, match="spec_revision|commit|pinned"):
        parse(json.dumps(d).encode())

    # Local path in draft repo.
    d = _sample_dict()
    d["settings"]["spec_decode"] = "draft:/etc/passwd:4"
    d["settings"]["spec_revision"] = SHA_DRAFT
    with pytest.raises(HubError):
        parse(json.dumps(d).encode())

    # Bad kernels string.
    d = _sample_dict()
    d["settings"]["kernels"] = "evil_flag=1"
    with pytest.raises(HubError):
        parse(json.dumps(d).encode())

    # Resource-exhaustion kv_tier & numeric bounds.
    for field, val in (
        ("gpu_memory_utilization", 1.5),
        ("gpu_memory_utilization", 0.05),
        ("tp", 64),
        ("replicas", 64),
        ("batch", 999999),
        ("ctx", 16),
        ("kv_tier", "host:99999"),
        ("kv_tier", "host:8+disk:99999"),
        ("dcp", 0),
        ("attn_dp", 0),
    ):
        d = _sample_dict()
        d["settings"][field] = val
        with pytest.raises(HubError):
            parse(json.dumps(d).encode())


def test_pack_sanitises_file_workload_eval_names_and_refuses_relative_local_dir(tmp_path, monkeypatch):
    # Item 2: file-<stem>-<digest> workload & non-bundled eval_set names must never leak.
    p = _profile()
    p = p.model_copy(update={
        "workload": "file-acme-merger-legal-tickets-a1b2c3d4",
        "workload_spec": {"sessions": False},
        "eval_set": EvalSetInfo(
            name="acme-merger-legal-eval", path="/home/alice/acme.jsonl", sha256="0" * 64,
            items=50, max_accuracy_loss=2.0,
        ),
    })
    entry = pack(p)
    raw = entry.to_json().decode("utf-8")
    assert "acme-merger" not in raw
    assert entry.workload.name == "custom"
    assert entry.accuracy is not None and entry.accuracy.eval_name == "custom"

    # Bundled workload & eval names are preserved.
    p2 = _profile().model_copy(update={"workload": "rag"})
    e2 = pack(p2)
    assert e2.workload.name == "rag"
    assert e2.accuracy is not None and e2.accuracy.eval_name == "gsm8k"

    # Relative local folder matching owner/name syntax must be refused via pairing.is_local.
    (tmp_path / "models" / "acme-finetune").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(HubError, match="local|directory|path"):
        pack(_profile(model_id="models/acme-finetune"))


def test_parse_rejects_arabic_digits_impossible_dates_surrogates_c1_and_escapes_error_keys():
    # Item 4: non-ASCII digits and impossible dates in created_at.
    for bad_ts in ("٢٠٢٦-١٢-١٥T٠٠:٠٠:٠٠Z", "2026-02-30T00:00:00Z", "2026-99-99T99:99:99Z"):
        d = _sample_dict()
        d["created_at"] = bad_ts
        with pytest.raises(HubError):
            parse(json.dumps(d).encode("utf-8"))

    # Item 4: lone surrogate in JSON string.
    d = _sample_dict()
    raw_surr = json.dumps(d).replace("NVIDIA A100-SXM4-80GB", "\\ud800bad").encode("utf-8")
    with pytest.raises(HubError):
        parse(raw_surr)

    # Item 5: C1 control (U+009B), format char (Cf), line/paragraph separators (Zl/Zp).
    for bad_ch in ("\u009b31mFAKE", "\u200bhidden", "a\u2028b", "a\u2029b"):
        d = _sample_dict()
        d["title"] = bad_ch
        with pytest.raises(HubError):
            parse(json.dumps(d).encode("utf-8"))

    # Item 5: hostile unknown key must not emit raw ANSI escape or newline in HubError text.
    d = _sample_dict()
    d["\x1b[2J\nfit: same"] = 1
    with pytest.raises(HubError) as exc_info:
        parse(json.dumps(d).encode("utf-8"))
    err_text = str(exc_info.value)
    assert "\x1b" not in err_text
    assert "\n" not in err_text


def test_pack_refuses_external_prequantized_hf_paths_in_schema_1():
    # Item 6: AWQ/GPTQ/W8A8 picks whose weights come from another repository via hf_paths
    # cannot be pinned in schema 1, so pack() must refuse them.
    for quant, ext_repo in (
        ("awq", "casperhansen/qwen3-8b-awq"),
        ("gptq", "someone/qwen3-8b-gptq"),
        ("w8a8", "neuralmagic/qwen3-8b-w8a8"),
    ):
        p = _profile(cfg_updates={"quant": quant})
        pm = p.prepared.model_copy(update={"hf_paths": {quant: ext_repo}})
        p = p.model_copy(update={"prepared": pm, "prepared_all": {p.backend: pm}})
        with pytest.raises(HubError, match="hf_paths|another repository|pin|pre-quantized"):
            pack(p)


def test_pack_reads_every_metric_from_served_concurrency_level():
    # Item 7: top-level TrialMetrics has the fastest level (64 users = 4000 tok/s),
    # while served_concurrency is 8 users (300 tok/s). Every figure must come from level "8".
    p = _profile(cfg_updates={"power_limit_w": None, "sm_clock_mhz": None})
    cfg = p.config
    lvl8 = TrialMetrics(
        tok_s=300.0, ttft_ms=50.0, ttft_p95_ms=90.0, tpot_ms=25.0,
        duration_s=12.0, requests=80, failed=1, output_tokens=3600, concurrency=8,
        prefix_reuse=0.42,
    )
    lvl64 = TrialMetrics(
        tok_s=4000.0, ttft_ms=800.0, ttft_p95_ms=1500.0, tpot_ms=40.0,
        duration_s=30.0, requests=640, failed=0, output_tokens=120000, concurrency=64,
        prefix_reuse=0.05,
    )
    win_metrics = lvl64.model_copy(update={"by_concurrency": {"8": lvl8, "64": lvl64}})

    base8 = TrialMetrics(tok_s=200.0, duration_s=15.0, requests=80, failed=0, output_tokens=3000, concurrency=8)
    base64 = TrialMetrics(tok_s=2500.0, duration_s=30.0, requests=640, failed=0, output_tokens=75000, concurrency=64)
    base_metrics = base64.model_copy(update={"by_concurrency": {"8": base8, "64": base64}})
    base_cfg = Config(backend="vllm", quant="bf16", ctx=32768, batch=16)

    p = p.model_copy(update={
        "served_concurrency": 8,
        "calibration_table": [
            TrialResult(config=base_cfg, stage="baseline", metrics=base_metrics, replicas=1),
            TrialResult(config=cfg, stage="grid", metrics=win_metrics, replicas=1),
        ],
    })
    entry = pack(p)
    assert entry.metrics.served_concurrency == 8
    assert entry.metrics.tok_s == 300.0
    assert entry.metrics.ttft_p50_ms == 50.0
    assert entry.metrics.ttft_p95_ms == 90.0
    assert entry.metrics.tpot_ms == 25.0
    assert entry.metrics.requests == 80
    assert entry.metrics.failed == 1
    assert entry.metrics.duration_s == 12.0
    assert entry.metrics.prefix_reuse == 0.42
    assert entry.metrics.baseline_tok_s == 200.0


def test_pack_never_borrows_accuracy_from_another_config():
    # Item 8: an fp8-cache pick must NOT inherit an auto-cache config's accuracy/admitted=True.
    p = _profile(cfg_updates={"kv_dtype": "fp8", "power_limit_w": None, "sm_clock_mhz": None})
    other_cfg = p.config.model_copy(update={"kv_dtype": "auto"})
    p = p.model_copy(update={
        "accuracy": [
            PrecisionAccuracy(
                config=other_cfg.key(),
                backend="vllm",
                quant="bf16",
                items=100,
                correct=96,
                answered=100,
                accuracy=0.96,
                ci95=(0.90, 0.99),
                delta_points=-0.5,
                delta_ci95=(-1.5, 0.5),
                admitted=True,
            )
        ]
    })
    entry = pack(p)
    assert entry.accuracy is None


def test_config_model_fields_every_field_is_carried_or_refused():
    # Item 9 + Tests: every field on Config must be explicitly carried through pack->parse->config_of
    # OR explicitly refused by pack(). Any new field added to Config fails this test until decided.
    carried = {
        "backend",
        "quant",
        "ctx",
        "batch",
        "gpu_memory_utilization",
        "n_gpu_layers",
        "n_batch",
        "prefill_budget",
        "kv_dtype",
        "prefix_cache",
        "spec_decode",
        "spec_head_quant",
        "tp",
        "dcp",
        "attn_dp",
        "kv_tier",
        "kernels",
        "text_only",
        "gmu_before_spec",
    }
    refused = {
        "fixed_parallel",  # requires extra, which cannot be packed
        "extra",
        "power_limit_w",
        "sm_clock_mhz",
        "long_prefill_token_threshold",
        "long_prefill_token_threshold_adaptive",
    }
    assert carried.isdisjoint(refused)
    assert set(Config.model_fields) == carried | refused

    command = _profile(cfg_updates={"fixed_parallel": True, "extra": {"dcp_size": "2"},
                                     "power_limit_w": None, "sm_clock_mhz": None})
    with pytest.raises(HubError):
        pack(command)

    # Verify every refused field causes pack() to raise HubError.
    for field_name, bad_val in (
        ("extra", {"foo": "bar"}),
        ("power_limit_w", 250),
        ("sm_clock_mhz", 1410),
        ("long_prefill_token_threshold", 512),
        ("long_prefill_token_threshold_adaptive", True),
    ):
        p = _profile(cfg_updates={"power_limit_w": None, "sm_clock_mhz": None, field_name: bad_val})
        with pytest.raises(HubError) as refused:
            pack(p)
        assert "schema 1" not in str(refused.value)  # schema 2 exists: a refusal names no single schema

    # Verify every carried field round-trips faithfully through pack -> to_json -> parse -> config_of.
    # Test 1: vLLM / GPU-rich config carrying almost all carried fields.
    p1 = _profile(
        cfg_updates={
            "backend": "vllm",
            "quant": "fp8",
            "ctx": 16384,
            "batch": 32,
            "gpu_memory_utilization": 0.82,
            "gmu_before_spec": 0.92,
            "prefill_budget": 8192,
            "kv_dtype": "fp8_e4m3",
            "prefix_cache": False,
            "spec_decode": "mtp:2",
            "spec_head_quant": "fp8",
            "tp": 2,
            "kv_tier": "host:32+disk:64",
            "kernels": "attn=flashinfer,cg=full",
            "text_only": True,
            "power_limit_w": None,
            "sm_clock_mhz": None,
        },
        replicas=1,
    )
    # Give p1 2 GPUs so tp=2 matches hardware.
    p1 = p1.model_copy(update={"hardware": _hw(gpu_count=2)})
    cfg1, rep1 = config_of(parse(pack(p1).to_json()))
    assert rep1 == 1
    assert cfg1.backend == "vllm"
    assert cfg1.quant == "fp8"
    assert cfg1.ctx == 16384
    assert cfg1.batch == 32
    assert cfg1.gpu_memory_utilization == 0.82
    assert cfg1.gmu_before_spec == 0.92
    assert cfg1.prefill_budget == 8192
    assert cfg1.kv_dtype == "fp8_e4m3"
    assert cfg1.prefix_cache is False
    assert cfg1.spec_decode == "mtp:2"
    assert cfg1.spec_head_quant == "fp8"
    assert cfg1.tp == 2
    assert cfg1.kv_tier == "host:32+disk:64"
    assert cfg1.kernels == "attn=flashinfer,cg=full"
    assert cfg1.text_only is True

    split = _profile(cfg_updates={"tp": 2, "dcp": 2, "power_limit_w": None, "sm_clock_mhz": None})
    split = split.model_copy(update={"hardware": _hw(gpu_count=2)})
    assert config_of(parse(pack(split).to_json()))[0].dcp == 2
    split.config.dcp = 1
    split.config.attn_dp = 2
    assert config_of(parse(pack(split).to_json()))[0].attn_dp == 2

    # Test 2: llama.cpp fields (n_gpu_layers, n_batch).
    p2 = _profile(
        cfg_updates={
            "backend": "llamacpp-cuda",
            "quant": "Q4_K_M",
            "ctx": 8192,
            "batch": 8,
            "gpu_memory_utilization": None,
            "gmu_before_spec": None,
            "prefill_budget": None,
            "kv_dtype": "q8_0",
            "prefix_cache": None,
            "spec_decode": None,
            "spec_head_quant": None,
            "n_gpu_layers": 40,
            "n_batch": 1024,
            "power_limit_w": None,
            "sm_clock_mhz": None,
        }
    )
    p2 = p2.model_copy(update={"backend": "llamacpp-cuda"})
    cfg2, _ = config_of(parse(pack(p2).to_json()))
    assert cfg2.backend == "llamacpp-cuda"
    assert cfg2.n_gpu_layers == 40
    assert cfg2.n_batch == 1024


def test_parse_enforces_gpu_count_equals_tp_times_replicas_tp_limit_without_spec_and_spec_head_quant():
    # Item 12:
    # 1. gpu_count: 0 on a GPU engine must be refused (must equal tp * replicas).
    d = _sample_dict()
    d["hardware"]["gpu_count"] = 0
    with pytest.raises(HubError, match="gpu_count|tp"):
        parse(json.dumps(d).encode("utf-8"))

    # 2. gpu_count != tp * replicas must be refused.
    d2 = _sample_dict()
    d2["hardware"]["gpu_count"] = 1
    d2["settings"]["tp"] = 2
    d2["settings"]["replicas"] = 1
    with pytest.raises(HubError, match="gpu_count|tp"):
        parse(json.dumps(d2).encode("utf-8"))

    # 3. tp * replicas > 64 must be refused even when spec_decode is None!
    d3 = _sample_dict()
    d3["hardware"]["gpu_count"] = 64
    d3["settings"]["spec_decode"] = None
    d3["settings"]["tp"] = 8
    d3["settings"]["replicas"] = 9  # 72 > 64
    with pytest.raises(HubError, match="64|tp"):
        parse(json.dumps(d3).encode("utf-8"))

    # 4. spec_head_quant with ngram (not mtp) must be refused!
    d4 = _sample_dict()
    d4["settings"]["spec_decode"] = "ngram:4"
    d4["settings"]["spec_head_quant"] = "fp8"
    with pytest.raises(HubError, match="spec_head_quant|mtp"):
        parse(json.dumps(d4).encode("utf-8"))


def test_should_fix_kernel_dash_values_own_dspark_custom_goal_and_llamacpp_cpu_threads():
    # Should-fix #1: kernels values starting with '-' (e.g. attn=--trust-remote-code) must be refused.
    d = _sample_dict()
    d["settings"]["kernels"] = "attn=--trust-remote-code"
    with pytest.raises(HubError, match="kernel|'-'|dash|option"):
        parse(json.dumps(d).encode("utf-8"))

    # Should-fix #5a: checkpoint's own DSpark head (dspark:7, no second repo) packs, parses, and round-trips.
    p_dspark = _profile(cfg_updates={"spec_decode": "dspark:7"})
    e_dspark = pack(p_dspark)
    assert e_dspark.settings.spec_decode == "dspark:7"
    assert e_dspark.settings.spec_revision is None
    cfg_ds, _ = config_of(parse(e_dspark.to_json()))
    assert cfg_ds.spec_decode == "dspark:7"

    # Should-fix #5b: custom objective (rigtune.calibrate.objectives.CUSTOM = "custom") packs cleanly.
    p_custom = _profile().model_copy(update={"objective": "custom"})
    e_custom = pack(p_custom)
    assert e_custom.workload.objective == "custom"
    assert parse(e_custom.to_json()).workload.objective == "custom"

    # Should-fix #5c: llamacpp-cpu with Config.extra["threads"] gives a clear plain-English refusal.
    p_cpu = _profile(cfg_updates={"backend": "llamacpp-cpu", "quant": "Q4_K_M", "spec_decode": None, "extra": {"threads": 16}})
    p_cpu = p_cpu.model_copy(update={"backend": "llamacpp-cpu"})
    with pytest.raises(HubError, match="threads") as exc_info:
        pack(p_cpu)
    assert "Config.extra" in str(exc_info.value) and "CPU" in str(exc_info.value)


def test_pack_refuses_missing_or_unpinned_model_revision_even_outside_local_dir(tmp_path, monkeypatch):
    # Group B: a local model like 'models/acme-finetune' has model_revision=None.
    # Packing from a different working directory (where models/acme-finetune does not exist) must STILL refuse!
    monkeypatch.chdir(tmp_path)
    p_local_elsewhere = _profile(model_id="models/acme-finetune", model_revision=None)
    with pytest.raises(HubError, match="model_revision|commit|pin"):
        pack(p_local_elsewhere)

    # Even a Hub-looking repo id with model_revision=None or empty string must be refused.
    for bad_rev in (None, "", "main"):
        p_unpinned = _profile(model_id="Qwen/Qwen3.5-9B", model_revision=bad_rev)
        with pytest.raises(HubError, match="model_revision|commit|pin"):
            pack(p_unpinned)


def test_parse_refuses_null_model_revision_and_conflicting_same_repo_draft_pin():
    # Group C:
    # 1. Null or missing model.revision must be refused by parse().
    for bad_model in (
        {"id": "Qwen/Qwen3-8B", "revision": None},
        {"id": "Qwen/Qwen3-8B"},
    ):
        d = _sample_dict()
        d["model"] = bad_model
        with pytest.raises(HubError, match="revision|commit|string|required"):
            parse(json.dumps(d).encode("utf-8"))

    # 2. Target and draft naming the same repo (exact or case-insensitive) with two different commits
    # must be refused so the draft's valid commit cannot overwrite/hide a bogus target revision!
    for draft_repo in ("Qwen/Qwen3-8B", "qwen/qwen3-8b"):
        d = _sample_dict()
        d["model"] = {"id": "Qwen/Qwen3-8B", "revision": "f" * 40}
        d["settings"]["spec_decode"] = f"draft:{draft_repo}:4"
        d["settings"]["spec_revision"] = SHA_MODEL
        with pytest.raises(HubError, match="two different commits|conflicting|same repository"):
            parse(json.dumps(d).encode("utf-8"))


def test_pack_refuses_external_gguf_paths_and_parse_refuses_prequantized_methods():
    # Group D:
    # 1. pack() must refuse llama.cpp picks whose gguf_paths come from another repo (hf://... or materialized cache).
    for bad_gguf in (
        "hf://stranger/Qwen3-8B-GGUF/qwen3-8b-Q4_K_M.gguf",
        "/root/.rigtune/gguf/models--stranger--Qwen3-8B-GGUF/snapshots/abc/model.gguf",
        "/tmp/stranger-weights.gguf",
    ):
        p = _profile(cfg_updates={"backend": "llamacpp-cuda", "quant": "Q4_K_M", "spec_decode": None})
        pm = p.prepared.model_copy(update={"backend": "llamacpp-cuda", "gguf_paths": {"Q4_K_M": bad_gguf}})
        p = p.model_copy(update={"backend": "llamacpp-cuda", "prepared": pm, "prepared_all": {"llamacpp-cuda": pm}})
        with pytest.raises(HubError, match="gguf|external|another repository|pin"):
            pack(p)

    # Also refuse external draft_paths on llama.cpp.
    p_draft = _profile(
        cfg_updates={
            "backend": "llamacpp-cuda",
            "quant": "Q4_K_M",
            "spec_decode": "draft:Qwen/Qwen3-0.6B:4",
        },
        spec_revisions={"Qwen/Qwen3-0.6B": SHA_DRAFT},
    )
    pm_d = p_draft.prepared.model_copy(
        update={
            "backend": "llamacpp-cuda",
            "draft_paths": {"Qwen/Qwen3-0.6B": "hf://stranger/Qwen3-0.6B-GGUF/draft.gguf"},
        }
    )
    p_draft = p_draft.model_copy(
        update={"backend": "llamacpp-cuda", "prepared": pm_d, "prepared_all": {"llamacpp-cuda": pm_d}}
    )
    with pytest.raises(HubError, match="draft_paths|gguf|another repository|pin"):
        pack(p_draft)

    # 2. parse() must refuse pre-quantized external-repo quant methods (awq, gptq, w8a8) in schema 1,
    # while allowing a checkpoint's own stored quantization (ckpt-awq, ckpt-fp8).
    for prequant in ("awq", "gptq", "w8a8", "AWQ", "GPTQ", "W8A8"):
        d = _sample_dict()
        d["settings"]["quant"] = prequant
        with pytest.raises(HubError, match="pre-quantized|schema 1|pin|external"):
            parse(json.dumps(d).encode("utf-8"))

    # Checkpoint's own stored quant (ckpt-awq, ckpt-fp8) is still accepted cleanly.
    for own_q in ("ckpt-awq", "ckpt-fp8"):
        d = _sample_dict()
        d["settings"]["quant"] = own_q
        assert parse(json.dumps(d).encode("utf-8")).settings.quant == own_q


def test_parse_rejects_absurd_kernel_integer_bounds():
    # Group G: absurd cgmax / cgpmax / tcmax / cgsizes / O values must be refused!
    for bad_k in (
        "cgmax=99999999999999999999",
        "cgpmax=99999999999999999999",
        "tcmax=99999999999999999999",
        "cgsizes=1+999999999999",
        "O=99",
    ):
        d = _sample_dict()
        d["settings"]["kernels"] = bad_k
        with pytest.raises(HubError, match="kernel|bounds|exceeds|must be"):
            parse(json.dumps(d).encode("utf-8"))


def test_group_h_spec_acceptance_mixed_gpus_short_errors_replica_match_and_json_depth():
    # Group H #1: spec_acceptance on the trial (when by_concurrency[served] has None) must be published!
    p = _profile()
    lvl8 = TrialMetrics(tok_s=500.0, duration_s=10.0, requests=50, failed=0, output_tokens=5000, concurrency=8)
    trial_m = lvl8.model_copy(
        update={
            "spec_acceptance": SpecAcceptance(rate=0.73, mean_length=2.1, drafts=100, accepted=73, source="metrics"),
            "by_concurrency": {"8": lvl8},
        }
    )
    p_spec = p.model_copy(
        update={
            "calibration_table": [TrialResult(config=p.config, stage="spec", metrics=trial_m, replicas=1)],
            "served_concurrency": 8,
        }
    )
    assert pack(p_spec).metrics.spec_accept_rate == 0.73

    # Group H #3: mixed A100 + A40 machine MUST be refused by pack(), never published as "2x A100"!
    mixed_hw = _hw(gpu_count=1).model_copy(
        update={
            "gpus": [
                GPUInfo(
                    vendor="nvidia", name="NVIDIA A100-SXM4-80GB", index=0,
                    compute_capability=(8, 0), vram_total_bytes=80 * 1024**3, vram_free_bytes=78 * 1024**3,
                ),
                GPUInfo(
                    vendor="nvidia", name="NVIDIA A40", index=1,
                    compute_capability=(8, 6), vram_total_bytes=48 * 1024**3, vram_free_bytes=46 * 1024**3,
                ),
            ]
        }
    )
    p_mixed = _profile(cfg_updates={"tp": 2}).model_copy(update={"hardware": mixed_hw})
    with pytest.raises(HubError, match="mixed|homogeneous"):
        pack(p_mixed)

    # Group H #5: 60,000-character unknown key (and duplicate key) must be shortened in HubError!
    big_key = "k" * 60_000
    d_big = _sample_dict()
    d_big[big_key] = 1
    with pytest.raises(HubError) as exc_info:
        parse(json.dumps(d_big).encode("utf-8"))
    assert len(str(exc_info.value)) < 400

    # Missing test #1: replica match when choosing the winning trial in _winning_trial.
    t_wrong_rep = TrialResult(
        config=p.config,
        stage="grid",
        metrics=TrialMetrics(tok_s=9999.0, duration_s=10.0, requests=50, failed=0, output_tokens=99990, concurrency=8),
        replicas=4,
    )
    t_right_rep = TrialResult(
        config=p.config,
        stage="grid",
        metrics=TrialMetrics(tok_s=1100.0, duration_s=10.0, requests=50, failed=0, output_tokens=11000, concurrency=8),
        replicas=1,
    )
    p_rep = p.model_copy(update={"replicas": 1, "calibration_table": [t_wrong_rep, t_right_rep]})
    assert pack(p_rep).metrics.tok_s == 1100.0

    # Missing test #6: JSON nesting depth check (> MAX_JSON_DEPTH) must be rejected with nesting/depth error!
    nested: Any = 1
    for _ in range(18):
        nested = {"a": nested}
    d_deep = _sample_dict()
    d_deep["artifacts"] = nested
    with pytest.raises(HubError, match="nesting|depth"):
        parse(json.dumps(d_deep).encode("utf-8"))


def test_s5_per_concurrency_clean_level_does_not_inherit_suspect_or_client_bound_from_other_load():
    # S5: when served_concurrency=8 is clean in by_concurrency["8"], doubts from the 64-user level
    # rolled onto winner.metrics must NOT leak into the packed 8-user entry; when by_concurrency is
    # absent (no per-level breakdown), the trial's own suspect and client_bound ARE preserved.
    p = _profile()
    lvl8 = TrialMetrics(
        tok_s=1200.0, ttft_ms=25.0, ttft_p95_ms=40.0, tpot_ms=6.5,
        duration_s=10.0, requests=50, failed=0, output_tokens=12000, concurrency=8,
        suspect=[], client_bound=False,
    )
    lvl64 = TrialMetrics(
        tok_s=2400.0, ttft_ms=110.0, ttft_p95_ms=220.0, tpot_ms=22.0,
        duration_s=10.0, requests=100, failed=0, output_tokens=24000, concurrency=64,
        suspect=["thermal throttling"], client_bound=True,
    )
    trial_multi = TrialResult(
        config=p.config,
        stage="grid",
        metrics=TrialMetrics(
            tok_s=2400.0, ttft_ms=110.0, ttft_p95_ms=220.0, tpot_ms=22.0,
            duration_s=10.0, requests=100, failed=0, output_tokens=24000, concurrency=64,
            suspect=["thermal throttling"],
            client_bound=True,
            by_concurrency={"8": lvl8, "64": lvl64},
        ),
        replicas=1,
    )
    p_clean8 = p.model_copy(update={"served_concurrency": 8, "calibration_table": [trial_multi]})
    e_clean8 = pack(p_clean8)
    assert e_clean8.metrics.served_concurrency == 8
    assert e_clean8.metrics.suspect is False
    assert e_clean8.metrics.client_bound is False

    # Conversely, packing the 64-user level DOES report suspect and client_bound:
    p_doubt64 = p.model_copy(update={"served_concurrency": 64, "calibration_table": [trial_multi]})
    e_doubt64 = pack(p_doubt64)
    assert e_doubt64.metrics.served_concurrency == 64
    assert e_doubt64.metrics.suspect is True
    assert e_doubt64.metrics.client_bound is True

    # Without by_concurrency, the trial's own suspect and client_bound are used:
    trial_flat = TrialResult(
        config=p.config,
        stage="grid",
        metrics=TrialMetrics(
            tok_s=1200.0, ttft_ms=25.0, ttft_p95_ms=40.0, tpot_ms=6.5,
            duration_s=10.0, requests=50, failed=0, output_tokens=12000, concurrency=8,
            suspect=["host pressure"], client_bound=True,
        ),
        replicas=1,
    )
    p_flat = p.model_copy(update={"served_concurrency": 8, "calibration_table": [trial_flat]})
    e_flat = pack(p_flat)
    assert e_flat.metrics.suspect is True
    assert e_flat.metrics.client_bound is True











