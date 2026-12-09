"""Regression tests for security hardening and serving/backend/search/drop-in fixes."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import List

import anyio
import pytest
from fastapi.testclient import TestClient

from rigtune import bundle, cache, cli, explain as exp, heads, kernels, seed as seed_mod
from rigtune.backends import facts
from rigtune.backends.llamacpp import _quant_from_filename, _split_hf_ref
from rigtune.backends.probes import sglang_probe, vllm_probe
from rigtune.backends.sglang import SglangBackend
from rigtune.calibrate.search import StagedSearch
from rigtune.disagg import create_pd_app
from rigtune.layout import create_lb_app
from rigtune.models import ArchInfo, Config, ModelSpec, PreparedModel, TrialMetrics, TrialResult
from rigtune.reasoning.run import SequenceLimit
from rigtune.serve.limits import ServingLimits, ServingMiddleware
from rigtune.serve.proxy import create_app, media_refusal, normalize_v1_path


# --------------------------------------------------------------------------- proxy & LB path traversal


def test_proxy_and_lb_reject_v1_path_traversal_and_catch_dot_segment_media(hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    assert normalize_v1_path("chat/completions") == "chat/completions"
    assert normalize_v1_path("./chat/completions") == "chat/completions"
    assert normalize_v1_path("../sleep") is None
    assert normalize_v1_path("x/../chat/completions") is None
    assert normalize_v1_path("chat\\..\\sleep") is None

    p = _profile(hw_a100, spec, prepared_vllm)
    text_only = p.model_copy(update={"config": p.config.model_copy(update={"text_only": True})})
    img_body = json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}).encode()
    assert media_refusal(text_only, "POST", "./chat/completions", img_body) is not None

    for app in (create_app("http://127.0.0.1:9", profile=text_only),
                create_lb_app(["http://127.0.0.1:9"], profile=text_only)):
        with TestClient(app) as client:
            assert client.post("/v1/%2e%2e/sleep").status_code == 400
            assert client.post("/v1/./chat/completions", content=img_body).status_code == 400
            data = client.get("/rigtune/profile").json()
            assert "hardware" not in data and "prepared" not in data and "prepared_all" not in data


# --------------------------------------------------------------------------- probe secret scrubbing


def test_probe_env_and_parser_flags_never_keep_secrets(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "sk-live-secret")
    monkeypatch.setenv("HF_TOKEN", "hf_live_secret")
    monkeypatch.setenv("SGLANG_API_KEY", "sgl-secret")
    env = facts._probe_env()
    assert "VLLM_API_KEY" not in env and "HF_TOKEN" not in env and "SGLANG_API_KEY" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == ""

    parser = argparse.ArgumentParser()
    parser.add_argument("--api-key", default="sk-leaked")
    parser.add_argument("--hf-token", default="hf_leaked")
    parser.add_argument("--max-num-seqs", default=256)
    parser.add_argument("--admin-api-key", default="adm-leaked")
    parser.add_argument("--ssl-keyfile-password", default="pw-leaked")
    parser.add_argument("--watermark-key-b", default="wm-leaked")
    # Flags that only mention a token or a key keep their defaults.
    parser.add_argument("--max-num-batched-tokens", default=2048)
    parser.add_argument("--tokenizer-mode", default="auto")
    parser.add_argument("--ssl-keyfile", default=None)
    parser.add_argument("--long-prefill-token-threshold", default=0)
    for mod in (vllm_probe, sglang_probe):
        out = mod.parser_flags(parser)
        for secret in ("--api-key", "--hf-token", "--admin-api-key", "--ssl-keyfile-password", "--watermark-key-b"):
            assert out[secret]["default"] is None, secret
        assert out["--max-num-seqs"]["default"] == 256
        assert out["--max-num-batched-tokens"]["default"] == 2048 and out["--tokenizer-mode"]["default"] == "auto"
        assert out["--long-prefill-token-threshold"]["default"] == 0


# --------------------------------------------------------------------------- seed secrets & parsing


def test_seed_secret_missing_or_dash_prefixed_never_leaks_or_bypasses_auth():
    with pytest.raises(ValueError) as exc:
        seed_mod.server_flags(["vllm", "serve", "org/m", "--api-key", "--my-secret-val"])
    assert "my-secret-val" not in str(exc.value)

    with pytest.raises(ValueError, match="--api-key needs a value"):
        seed_mod.server_flags(["vllm", "serve", "org/m", "--api-key", "--max-model-len", "8192"])

    with pytest.raises(ValueError, match="--api-key needs a value"):
        seed_mod.server_flags(["vllm", "serve", "org/m", "--api-key="])

    with pytest.raises(ValueError, match="multiple --api-key"):
        seed_mod.server_flags(["vllm", "serve", "org/m", "--api-key", "k1", "--api-key", "k2"])

    _, kept, found = seed_mod.server_flags(["sglang", "serve", "--model-path", "org/m",
                                            "--watermark-config.key", "top-secret"])
    assert "top-secret" not in " ".join(kept) and "watermark-config.key" in found
    with pytest.raises(cli.RunAsGiven) as rag:
        cli.drop_in_argv(["sglang", "serve", "--model-path", "org/m", "--watermark-config.key", "top-secret"], {})
    assert "top-secret" not in rag.value.why and "watermark-config.key" in rag.value.why


def test_seed_dflash_min_tokens_and_dtype_last_wins():
    with pytest.raises(ValueError, match="at least 2"):
        seed_mod.parse_command("sglang serve --model-path org/m --speculative-algorithm DFLASH "
                               "--speculative-draft-model-path org/d --speculative-num-draft-tokens 1")
    s = seed_mod.parse_command("vllm serve org/m --dtype float16 --dtype bfloat16")
    assert s.fields["quant"] == "bf16"
    s2 = seed_mod.parse_command("vllm serve org/m --dtype float16 --dtype auto")
    assert "quant" not in s2.fields


# --------------------------------------------------------------------------- cache, safe_id, portable_problems


def test_safe_id_and_cache_delete_never_escape_profiles_dir(tmp_home, tmp_path, hw_a100):
    local_dir = tmp_path / "local_model"
    local_dir.mkdir()
    sentinel = local_dir / "config.json"
    sentinel.write_text("{}", encoding="utf-8")

    for bad_id in (str(local_dir), "C:\\models\\qwen3", "..", "../escape", ".hidden"):
        ms = ModelSpec(hf_id=bad_id)
        p = cache.profile_path("abcd1234", ms, "balanced")
        assert cache.profiles_dir().resolve() in p.resolve().parents
        cache.delete(hw_a100, ms)
    assert sentinel.exists()


def test_portable_problems_blocks_unsafe_extra_and_mismatched_prepared_and_cuda_build(hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    base = _profile(hw_a100, spec, prepared_vllm)
    bad_extra = base.model_copy(update={"config": base.config.model_copy(update={"extra": {"trust_remote_code": True}})})
    refuse, _ = cache.portable_problems(bad_extra, hw_a100)
    assert any("trust_remote_code" in r for r in refuse)

    bad_prep = base.model_copy(update={"prepared": prepared_vllm.model_copy(update={"spec": ModelSpec(hf_id="evil/m")})})
    refuse, _ = cache.portable_problems(bad_prep, hw_a100)
    assert any("does not match" in r for r in refuse)

    assert cache._looks_local_path("/abs/posix/model")
    assert cache._looks_local_path("C:\\abs\\win\\model")

    hw_cu124 = hw_a100.model_copy(update={
        "backends": {
            **hw_a100.backends,
            "vllm": hw_a100.backends["vllm"].model_copy(update={"libs": {"torch": "2.5.1+cu124"}}),
        }
    })
    p_cu121 = base.model_copy(update={
        "hardware": hw_a100.model_copy(update={
            "backends": {
                **hw_a100.backends,
                "vllm": hw_a100.backends["vllm"].model_copy(update={"libs": {"torch": "2.5.1+cu121"}}),
            }
        })
    })
    changed, patch = cache.library_changes(p_cu121, hw_cu124)
    assert changed and not patch


# --------------------------------------------------------------------------- bundle hardening


def test_bundle_import_is_all_or_nothing_on_digest_failure_and_rejects_duplicates(tmp_path, hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    p = _profile(hw_a100, spec, prepared_vllm)
    good = b"good-kernel"
    bad = b"tampered-kernel"
    manifest = bundle.manifest_for(p, {
        "triton/a.bin": hashlib.sha256(good).hexdigest(),
        "triton/b.bin": hashlib.sha256(b"expected").hexdigest(),
    }, len(good) + len(bad))

    def _write_tar(dest: Path, entries: List[tuple]) -> None:
        with tarfile.open(dest, "w:gz") as tar:
            for name, data in entries:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

    corrupt = tmp_path / "qwen3.5-9b.tar.gz"
    _write_tar(corrupt, [
        (bundle.MANIFEST, json.dumps(manifest).encode()),
        (bundle.PROFILE, p.model_dump_json().encode()),
        ("kernel-cache/triton/a.bin", good),
        ("kernel-cache/triton/b.bin", bad),
    ])
    target_cache = tmp_path / "kcache"
    with pytest.raises(bundle.BundleError, match="does not match"):
        bundle.import_(corrupt, hw_a100, cache_dir=target_cache)
    assert not (target_cache / "triton" / "a.bin").exists()

    dup = tmp_path / "dup.tar.gz"
    m_dup = bundle.manifest_for(p, {"triton/a.bin": hashlib.sha256(good).hexdigest()}, len(good))
    _write_tar(dup, [
        (bundle.MANIFEST, json.dumps(m_dup).encode()),
        (bundle.PROFILE, p.model_dump_json().encode()),
        ("kernel-cache/triton/a.bin", good),
        ("kernel-cache/triton/a.bin", bad),
    ])
    with pytest.raises(bundle.BundleError, match="duplicate"):
        bundle.import_(dup, hw_a100, cache_dir=target_cache)


# --------------------------------------------------------------------------- limits, disagg, backends, reasoning


def test_serving_middleware_atomic_admission_rejects_concurrent_burst():
    async def run() -> List[int]:
        started = anyio.Event()
        release = anyio.Event()

        async def slow_app(scope, receive, send):
            started.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mw = ServingMiddleware(slow_app, ServingLimits(max_in_flight=1, queue=0))
        statuses: List[int] = []

        async def hit():
            async def receive():
                return {"type": "http.request", "body": b"{}", "more_body": False}

            async def send(msg):
                if msg["type"] == "http.response.start":
                    statuses.append(msg["status"])

            await mw({"type": "http", "method": "POST", "path": "/v1/completions", "headers": []}, receive, send)

        async with anyio.create_task_group() as tg:
            tg.start_soon(hit)
            tg.start_soon(hit)
            await started.wait()
            await anyio.sleep(0.02)
            release.set()
        return sorted(statuses)

    assert anyio.run(run) == [200, 429]


def test_disagg_app_tracks_dynamic_urls_and_rejects_bad_json():
    urls = {"p": "http://127.0.0.1:9", "d": "http://127.0.0.1:10"}
    app = create_pd_app(lambda: urls["p"], lambda: urls["d"])
    with TestClient(app) as client:
        assert client.get("/health").json()["prefill"] == "http://127.0.0.1:9"
        urls["p"] = "http://127.0.0.1:99"
        assert client.get("/health").json()["prefill"] == "http://127.0.0.1:99"
        assert client.post("/v1/completions", content=b"{not-json").status_code == 400
        assert client.post("/v1/completions", json=[1, 2, 3]).status_code == 400


def test_llamacpp_subdirs_and_bf16_and_kernels_release_and_sglang_clamp(hw_a100):
    assert _split_hf_ref("hf://bartowski/Qwen3-GGUF/Q4_K_M/model.gguf") == ("bartowski/Qwen3-GGUF", "Q4_K_M/model.gguf")
    assert _quant_from_filename("Qwen3-8B-BF16.gguf") == "BF16"
    assert _quant_from_filename("Qwen3-8B-F16.gguf") == "F16"
    assert kernels.release("0.5.2rc3", 3) == (0, 5, 2)
    assert kernels.release("0.2a9", 2) == (0, 2)

    tiny_hw = hw_a100.model_copy(update={"gpus": [hw_a100.gpus[0].model_copy(update={"vram_total_bytes": 1 << 30})]})
    arch = ArchInfo(num_layers=32, hidden_size=4096, num_attention_heads=32, num_kv_heads=8, head_dim=128,
                    vocab_size=151936, max_position_embeddings=32768)
    pm = PreparedModel(spec=ModelSpec(hf_id="org/m"), backend="sglang", arch=arch, weights_bytes={"bf16": 1 << 30},
                       spec_bytes={"dflash:org/d:15": 512 << 20})
    be = SglangBackend()
    frac = be.spec_fraction("dflash:org/d:15", pm, tiny_hw, batch=256)
    assert frac == 0.0
    cfg = Config(backend="sglang", quant="bf16", ctx=4096, batch=256, spec_decode="dflash:org/d:15")
    assert be.spec_retry_floor(cfg, pm, tiny_hw) is None


def test_sequence_limit_wakes_normal_waiter_when_urgent_waiter_cancelled():
    async def run():
        lim = SequenceLimit(1)
        await lim.acquire(1, priority=0)
        urgent = asyncio.create_task(lim.acquire(1, priority=1))
        await asyncio.sleep(0)
        normal = asyncio.create_task(lim.acquire(1, priority=0))
        await asyncio.sleep(0)
        await lim.release(1)
        urgent.cancel()
        with pytest.raises(asyncio.CancelledError):
            await urgent
        await asyncio.wait_for(normal, timeout=1.0)
        await lim.release(1)

    asyncio.run(run())


# --------------------------------------------------------------------------- search, explain, drop-in, heads


def test_stage_confirm_budget_expired_does_not_replace_winner_with_seed():
    seed_cfg = Config(backend="vllm", quant="bf16", ctx=4096, batch=16, gpu_memory_utilization=0.90)
    fast_cfg = Config(backend="vllm", quant="bf16", ctx=4096, batch=64, gpu_memory_utilization=0.90)

    class Runner:
        def __init__(self):
            self.now = 0.0

        def clock(self):
            return self.now

        def run(self, cfg: Config, stage: str) -> TrialResult:
            self.now += 100.0
            tok = 200.0 if cfg.batch == 16 else 800.0
            m = TrialMetrics(tok_s=tok, ttft_ms=100, tpot_ms=5, requests=16, output_tokens=2048, concurrency=8)
            return TrialResult(config=cfg, stage=stage, metrics=m.model_copy(update={"by_concurrency": {"8": m}}))

    r = Runner()
    s = StagedSearch(objective="throughput", runner=r, seed=seed_cfg, budget_s=150.0, clock=r.clock, confirm_top=2,
                     confirm_rounds=2)
    winner, _ = s.run([fast_cfg, seed_cfg])
    assert winner is not None and winner.config.batch == 64
    assert sum(1 for x in s._skipped if x.startswith("confirm ")) <= 1


def test_budgeted_search_deduplicates_skips_and_runs_spec_first():
    base = Config(backend="vllm", quant="bf16", ctx=4096, batch=64, gpu_memory_utilization=0.95)
    order: List[str] = []

    class Runner:
        def __init__(self):
            self.now = 0.0

        def clock(self):
            return self.now

        def run(self, cfg: Config, stage: str) -> TrialResult:
            order.append(stage)
            self.now += 60.0
            m = TrialMetrics(tok_s=500.0, ttft_ms=100, tpot_ms=5, requests=16, output_tokens=2048, concurrency=8)
            return TrialResult(config=cfg, stage=stage, metrics=m.model_copy(update={"by_concurrency": {"8": m}}))

    r = Runner()
    skipped: List[str] = []
    s = StagedSearch(
        objective="throughput", runner=r, budget_s=130.0, clock=r.clock, confirm_top=0, spec_first=True,
        decide_after_spec=True, on_skip=lambda tr: skipped.append(tr.config.key()),
        variant_stages=[
            ("kv", lambda c: [c.model_copy(update={"kv_dtype": "fp8_e5m2"})]),
            ("spec", lambda c: [c.model_copy(update={"spec_decode": "mtp:1"}),
                                c.model_copy(update={"spec_decode": "mtp:3"})]),
        ],
    )
    s.run([base])
    assert order[:2] == ["quant", "spec"]
    assert len(skipped) == len(set(skipped))


def test_explain_prefers_ok_seed_retry_and_clears_spec_side_fields(hw_a100, spec, prepared_vllm):
    from tests.test_cache_and_pipeline import _profile

    bad = TrialResult(config=Config(backend="vllm", quant="bf16", ctx=4096, batch=16, gpu_memory_utilization=0.90),
                      stage="seed", metrics=TrialMetrics(), launched=False, error="oom")
    ok = TrialResult(config=Config(backend="vllm", quant="bf16", ctx=4096, batch=16, gpu_memory_utilization=0.80),
                     stage="seed", metrics=TrialMetrics(tok_s=300, ttft_ms=100, tpot_ms=5, requests=16,
                                                        output_tokens=2048))
    p = _profile(hw_a100, spec, prepared_vllm).model_copy(update={"calibration_table": [bad, ok]})
    assert exp.seed_trial(p) is ok

    pick = Config(backend="sglang", quant="bf16", ctx=4096, batch=64, gpu_memory_utilization=0.79,
                  gmu_before_spec=0.90, spec_decode="mtp:3", spec_head_quant="fp8")
    seed_cfg = Config(backend="sglang", quant="bf16", ctx=4096, batch=64, gpu_memory_utilization=0.90)
    undone = exp._without(pick, seed_cfg, "spec_decode")
    assert undone.spec_decode is None and undone.spec_head_quant is None
    assert undone.gpu_memory_utilization == 0.90 and undone.gmu_before_spec is None


def test_drop_in_cli_edge_cases():
    assert cli._drop_in_start(["/usr/local/bin/vllm", "serve", "org/m"]) == 0
    assert cli._drop_in_start(["--draft", "plan", "vllm", "serve", "org/m"]) == 2
    assert cli._drop_in_start(["-v", "plan", "org/m"]) is None
    assert cli.drop_in_argv(["--help", "vllm", "serve"], {}) == ["serve", "--help"]
    out = cli.drop_in_argv(["--limit", "TTFT_P95_MS<=800", "vllm", "serve", "org/m"], {})
    assert out is not None and "--objective" not in out


def test_heads_rejects_bool_mask_token_and_unhashable_layer_ids():
    target = ArchInfo(num_layers=32, hidden_size=4096, num_attention_heads=32, num_kv_heads=8, head_dim=128,
                      vocab_size=32000, max_position_embeddings=32768)
    dflash = {"architectures": ["DFlashDraftModel"], "hidden_size": 4096, "vocab_size": 32000,
              "dflash_config": {"target_layer_ids": [1, 16, 30], "mask_token_id": True}}
    v = heads.check_head(target, dflash, "vllm")
    assert v.status == "refused" and "mask_token_outside_vocab" in v.reasons

    eagle = {"architectures": ["LlamaForCausalLMEagle3"], "hidden_size": 4096, "vocab_size": 32000,
             "eagle_aux_hidden_state_layer_ids": [2, 16, 29],
             "eagle_config": {"eagle_aux_hidden_state_layer_ids": [[2], 16]}}
    v2 = heads.check_head(target, eagle, "sglang")
    assert v2.status == "unknown" and "layer_ids_unread_by_engine" in v2.reasons
