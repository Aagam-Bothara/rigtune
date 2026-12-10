"""Tests for the Luminal-competitiveness strategy (Phases 1-4):
- Phase 1: high-yield spec variant ordering & expanded intent rules
- Phase 2: `--kernel auto` candidate generation & probe/refusal/fit filtering
- Phase 3: cgmax-coupled probe_tokens, graph-spill advice & multi-level batch sensitivity notes
- Phase 4: `compare --endpoint` head-to-head external OpenAI endpoint measurement, grading & verdict
"""

from __future__ import annotations

from typing import List

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from rigtune import cli, intent, kernels, spec_length
from rigtune.backends import facts as engine_facts
from rigtune.backends import vllm as vllm_mod
from rigtune.bench.answers import RowGrader
from rigtune.bench.compare import EndpointRow, compare, parse_endpoint
from rigtune.bench.verdict import score as verdict_score
from rigtune.calibrate.workload import Workload, get_workload
from rigtune.evalset import EvalItem
from rigtune.models import ArchInfo, Config, ModelSpec, PreparedModel, SpecAcceptance, TrialMetrics, TrialResult
from rigtune.pipeline import PlanResult, SearchOptions, kernel_variants_fn, prioritize_spec_variants
from tests.test_measure_and_proxy import _Server
from tests.test_objectives_and_search import FakeRunner


# --------------------------------------------------------------------------- Phase 1


def test_prioritize_spec_variants_puts_high_yield_drafters_first_on_chat_and_suffix_first_on_extract():
    base = Config(backend="vllm", quant="bf16", ctx=8192, batch=64, gpu_memory_utilization=0.95)
    raw = [
        base.model_copy(update={"spec_decode": "ngram_gpu:4"}),
        base.model_copy(update={"spec_decode": "suffix:24"}),
        base.model_copy(update={"spec_decode": "eagle3:org/e3:6"}),
        base.model_copy(update={"spec_decode": "mtp:1"}),
        base.model_copy(update={"spec_decode": "mtp:3"}),
        base.model_copy(update={"spec_decode": "dflash:org/df:15"}),
        base.model_copy(update={"spec_decode": "dspark:org/ds:7"}),
        base.model_copy(update={"spec_decode": "dspark:7"}),
    ]
    chat_order = [c.spec_decode for c in prioritize_spec_variants(raw, get_workload("chat"))]
    assert chat_order == [
        "dspark:7", "mtp:3", "mtp:1", "dspark:org/ds:7", "dflash:org/df:15",
        "eagle3:org/e3:6", "suffix:24", "ngram_gpu:4",
    ]
    extract_order = [c.spec_decode for c in prioritize_spec_variants(raw, get_workload("extract"))]
    assert extract_order[0] == "suffix:24" and extract_order[-1] == "ngram_gpu:4"


def test_intent_rules_propose_hub_block_drafter_and_high_concurrency_prefill():
    qwen3 = ArchInfo(architecture="Qwen3ForCausalLM", num_layers=36, hidden_size=4096, num_attention_heads=32,
                     num_kv_heads=8, head_dim=128, vocab_size=151936, max_position_embeddings=32768, mtp_layers=0)
    seed = Config(backend="vllm", quant="bf16", ctx=8192, batch=64, gpu_memory_utilization=0.90)

    def offered(cfg):
        return [
            cfg.model_copy(update={"spec_decode": "ngram_gpu:4"}),
            cfg.model_copy(update={"spec_decode": "dflash:z-lab/Q3-DFlash:15", "prefill_budget": 2048}),
            cfg.model_copy(update={"spec_decode": "dspark:ds/Q3-DSpark:7", "prefill_budget": 2048}),
        ]

    found, notes = intent.propose(seed, qwen3, 80.0, 512, 8, offered)
    assert [(p.rule, p.config.spec_decode) for p in found] == [("hub-block-drafter-unused", "dspark:ds/Q3-DSpark:7")]
    assert notes == []

    # Without any block drafter offered, the rule stays quiet (no noisy refusal note).
    found2, notes2 = intent.propose(seed, qwen3, 80.0, 512, 8, lambda cfg: ["ngram_gpu:4"])
    assert found2 == [] and notes2 == []

    # At 64 users the block-drafter rule (measured at 8) stays quiet, and no rule proposes an unmeasured change.
    found3, _ = intent.propose(seed, qwen3, 80.0, 512, 64, offered)
    assert found3 == []


# --------------------------------------------------------------------------- Phase 2


def test_kernel_auto_candidates_and_filtering(hw_a100, spec, prepared_vllm, monkeypatch):
    assert cli._kernel("auto") == "auto"
    assert cli._kernel("off") is None
    assert SearchOptions(kernel="auto").key() == {"kernel": "auto"}

    # 128 * (3 + 1) = 512 == default -> no cgmax; 128 * (6 + 1) = 896 -> cgmax=1024 first.
    hc = kernels.auto_candidates("vllm", "auto", batch=128, spec_tokens=3, busiest_users=128, capability=(8, 0))
    assert not any(c.startswith("cgmax=") for c in hc) and hc[0] == "cg=FULL"
    hc_spill = kernels.auto_candidates("vllm", "auto", batch=128, spec_tokens=6, busiest_users=128, capability=(8, 0))
    assert hc_spill[0] == "cgmax=1024" and "cg=FULL" in hc_spill

    # SGLang: torch.compile at low/mid load, cgmax at high load, fa3 on Hopper.
    sg_low = kernels.auto_candidates("sglang", "auto", batch=64, busiest_users=8, capability=(9, 0))
    assert any(c.startswith("tc=1") for c in sg_low) and "attn=fa3" in sg_low
    sg_hi = kernels.auto_candidates("sglang", "auto", batch=128, busiest_users=64, capability=(8, 0))
    assert not any(c.startswith("tc=1") for c in sg_hi) and "cgmax=64" in sg_hi

    # Probe-confirmed filtering inside kernel_variants_fn(..., "auto")
    fake_facts = engine_facts.EngineFacts(
        engine="vllm", version="0.33.0",
        flags={"--attention-backend": {}, "--compilation-config": {}, "--optimization-level": {}},
        kernel={
            "attention_backends": ["FLASH_ATTN", "FLASHINFER", "TRITON_ATTN"],
            "cudagraph_modes": ["NONE", "PIECEWISE", "FULL", "FULL_AND_PIECEWISE"],
            "compilation_modes": ["NONE", "VLLM_COMPILE"],
            "compilation_fields": ["cudagraph_mode", "max_cudagraph_capture_size", "use_inductor_graph_partition"],
            "opt_levels": ["O0", "O1", "O2", "O3"],
            "pass_fields": [],
        },
    )
    monkeypatch.setattr(vllm_mod, "_engine_facts", lambda: fake_facts)
    be = vllm_mod.VllmBackend()
    plan = PlanResult(hw=hw_a100, spec=spec, candidates=["vllm"], prepared={"vllm": prepared_vllm})
    fn = kernel_variants_fn(hw_a100, {"vllm": be}, plan, "auto", workload=get_workload("high-concurrency"))
    leader = TrialResult(
        config=Config(backend="vllm", quant="bf16", ctx=4096, batch=128, gpu_memory_utilization=0.90,
                      spec_decode="eagle3:org/h:6"),
        stage="spec", metrics=TrialMetrics(tok_s=500.0),
    )
    admitted, note = fn(leader)
    assert 1 <= len(admitted) <= 4
    assert admitted[0].kernels == "cgmax=1024"
    assert note and note.startswith("kernel auto on vllm: trying ")


# --------------------------------------------------------------------------- Phase 3


def test_spec_length_cgmax_coupling_and_batch_sensitivity():
    cfg_plain = Config(backend="vllm", quant="bf16", ctx=4096, batch=128, gpu_memory_utilization=0.90)
    cfg_big_cg = cfg_plain.model_copy(update={"kernels": "cgmax=1024"})
    assert spec_length.graph_cap_for(cfg_plain) == 512
    assert spec_length.graph_cap_for(cfg_big_cg) == 1024
    assert spec_length.probe_tokens("eagle3", 128, 2048, graph_tokens=512) == 3
    assert spec_length.probe_tokens("eagle3", 128, 2048, graph_tokens=1024) == 6
    assert spec_length.exceeds_graph_cap(128, "eagle3:org/h:6", 512) == 896
    assert spec_length.exceeds_graph_cap(128, "eagle3:org/h:6", 1024) is None

    # Compute-bound at 128 users with CUDA-graph spill: emits both spill advice and batch-sensitivity note.
    curve = [0.30, 0.15, 0.08, 0.04, 0.02, 0.01]
    plain = TrialResult(
        config=cfg_plain, stage="quant", launched=True,
        metrics=TrialMetrics(tok_s=1000.0, concurrency=128, requests=16, output_tokens=1600, by_concurrency={
            "8": TrialMetrics(tok_s=300.0, concurrency=8, requests=8, output_tokens=800),
            "128": TrialMetrics(tok_s=1000.0, concurrency=128, requests=16, output_tokens=1600),
        }),
    )
    draft_cfg = cfg_plain.model_copy(update={"spec_decode": "eagle3:org/h:6"})
    drafting = TrialResult(
        config=draft_cfg, stage="spec", launched=True,
        metrics=TrialMetrics(
            tok_s=600.0, concurrency=128, requests=16, output_tokens=1600,
            spec_acceptance=SpecAcceptance(rate=0.1, mean_length=1.60, source="vllm_metrics",
                                           per_position=curve, full_drafts=True),
            by_concurrency={
                "8": TrialMetrics(tok_s=480.0, concurrency=8, requests=8, output_tokens=800),
                "128": TrialMetrics(tok_s=600.0, concurrency=128, requests=16, output_tokens=1600),
            },
        ),
    )
    arch = ArchInfo(num_layers=32, hidden_size=4096, num_attention_heads=32, num_kv_heads=8, head_dim=128)
    models = {"vllm": PreparedModel(spec=ModelSpec(hf_id="org/m"), backend="vllm", arch=arch, weights_bytes={"bf16": 1})}
    todo = spec_length.refine([drafting], {plain.config.key(): plain, draft_cfg.key(): drafting}, models)
    notes = [msg for cfg, msg in todo if cfg is None]
    assert any("CUDA-graph cap (512)" in n and "--kernel auto" in n for n in notes)
    assert any("gained 1.60x at 8 users but dropped to 0.60x at 128 users" in n for n in notes)


# --------------------------------------------------------------------------- Phase 4


def test_parse_endpoint_validation_and_secret_safety():
    ep = parse_endpoint("luminal=https://api.luminal.ai/v1@Qwen/Qwen3-8B",
                        key_envs={"luminal": "LUM_KEY"}, environ={"LUM_KEY": "sk-lum-secret"})
    assert ep.label == "luminal" and ep.base_url == "https://api.luminal.ai/v1"
    assert ep.model_name == "Qwen/Qwen3-8B" and ep.api_key == "sk-lum-secret"
    assert "sk-lum-secret" not in ep.safe_url

    for bad in ("no-equals", "rigtune=http://127.0.0.1:8000", "vllm-default=http://127.0.0.1:8000",
                "luminal=ftp://bad"):
        with pytest.raises(ValueError):
            parse_endpoint(bad)
    with pytest.raises(ValueError, match="unset or empty"):
        parse_endpoint("luminal=http://127.0.0.1:9000", key_envs={"*": "MISSING_VAR"}, environ={})


def test_compare_with_external_endpoint_runs_interleaved_grades_and_verdicts(hw_a100, spec, prepared_vllm, monkeypatch):
    import json

    from rigtune.backends import get_backend
    from rigtune.calibrate.tokens import TokenCounter
    from tests.test_cache_and_pipeline import _profile

    monkeypatch.setattr(TokenCounter, "for_model", classmethod(lambda cls, hf_id, token=None, trust_remote_code=False: cls()))

    seen_auth: List[str] = []
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        seen_auth.append(req.headers.get("authorization", ""))
        await req.json()
        return JSONResponse({
            "choices": [{"message": {"role": "assistant", "content": "The answer is 42"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 5},
        })

    @app.post("/v1/completions")
    async def completions(req: Request):
        seen_auth.append(req.headers.get("authorization", ""))
        await req.json()

        async def gen():
            chunk1 = {"choices": [{"text": "hello world", "finish_reason": "stop"}]}
            chunk2 = {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 16}}
            yield f"data: {json.dumps(chunk1)}\n\n"
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    with _Server(app) as srv:
        ep = EndpointRow(label="luminal", base_url=srv.url,
                         model_name=spec.hf_id, api_key="sk-lum-secret-999")
        p = _profile(hw_a100, spec, prepared_vllm)
        wl = Workload(name="tiny", n_prompts=2, prefill_tokens=8, decode_tokens=16, concurrencies=(1,),
                      prompts=["hi", "there"])
        items = [EvalItem(messages=[{"role": "user", "content": "q"}], answer="42", grader="number")]
        grader = RowGrader(items=items, set_name="mini", sha256="abc")

        class GradingFakeRunner(FakeRunner):
            def run(self, cfg, stage):
                res = super().run(cfg, stage)
                # Record matching grades for local rows so fallback_ref (vllm-default) has grades
                grader.grades[cfg.key()] = "1"
                if cfg.key() in grader.twice:
                    grader.again[cfg.key()] = "1"
                return res

        res = compare(
            hw_a100, spec, p, {"vllm": prepared_vllm}, {"vllm": get_backend("vllm")},
            workload=wl, runner=GradingFakeRunner(), repeats=2, record_runs=True,
            grader=grader, endpoints=[ep],
        )

    lum = next(r for r in res.rows if r.label == "luminal")
    assert lum.ok and lum.kind == "tuner" and len(lum.run_records) == 2
    assert lum.answer_check is not None and lum.answer_check.reference == "vllm-default"
    assert lum.answer_check.answered == 1 and lum.answer_check.correct == 1
    assert seen_auth and all(h == "Bearer sk-lum-secret-999" for h in seen_auth)
    assert "sk-lum-secret-999" not in res.model_dump_json()

    v = verdict_score(res)
    assert any(r.label == "luminal" for r in v.rows)
