"""Exercise the fast policy with evidence available before the proposed launch."""

import pytest

from rigtune.calibrate.fast_proposal import propose
from rigtune.calibrate.workload import Workload
from rigtune.models import Config, SpecAcceptance, TrialMetrics, TrialResult, TrialTiming


def winner(*, users=64, out=256, prompt=8192, **changes):
    n = users * 2
    config = Config(backend="vllm", quant="bf16", ctx=16384, gpu_memory_utilization=.85).model_copy(update=changes)
    level = TrialMetrics(tok_s=500, requests=n, output_tokens=out * n, prompt_tokens=prompt, concurrency=users,
                         duration_s=3, token_count_source="usage", ttft_samples_ms=[600.] * n)
    window = dict(valid=True, requested=users, completed=n, attempted=n, failed=0, time_at_target_s=1.)
    window["input_tokens"] = n * prompt
    timing = TrialTiming(levels={str(users): {"windows": [window], "pressure": {}}})
    return TrialResult(config=config, stage="batch", timing=timing,
                       metrics=level.model_copy(update={"by_concurrency": {str(users): level}}))


def choose(leader, workload=None, **options):
    variants = {stage: [leader.config.model_copy(update=kw) for kw in prompts]
                for stage, prompts in options.items()}
    return propose(leader, 64, workload or Workload(concurrencies=(64,)), variants)


def test_long_inputs_choose_largest_legal_budget_without_changing_leader():
    leader = winner()
    original = leader.model_copy(deep=True)
    stage, candidate, reason = choose(leader, prefill=[dict(prefill_budget=2048), dict(prefill_budget=16384)],
                                      spec=[dict(spec_decode="mtp:1")])
    assert (stage, candidate.prefill_budget) == ("prefill", 16384)
    assert "8192" in reason and leader == original


@pytest.mark.parametrize("pressure", [dict(samples=3, high_and_waiting=1),
                                      dict(samples=3, high_and_waiting=0, preempted=1)])
def test_cache_pressure_takes_priority_over_prompt_shape(pressure):
    leader = winner(batch=256)
    leader.timing.levels["64"]["pressure"] = pressure
    result = choose(leader, batch=[dict(batch=128), dict(batch=16), dict(batch=32)],
                    prefill=[dict(prefill_budget=8192)])
    assert result[0] == "batch" and result[1].batch == 32


def test_disjoint_peaks_and_other_levels_do_not_count():
    leader = winner(prompt=512)
    leader.timing.levels["8"] = {"pressure": dict(samples=5, high_and_waiting=4)}
    leader.timing.levels["64"]["pressure"] = dict(samples=5, high_and_waiting=0)
    leader.metrics.by_concurrency["64"].cache_pressure = dict(waiting_peak=50, cache_peak=.99)
    assert choose(leader, kv=[dict(kv_dtype="fp8")]) is None


def test_never_pair_a_cache_change_with_batch_or_forced_attention_backend():
    leader = winner()
    leader.timing.levels["64"]["pressure"] = dict(samples=2, high_and_waiting=1)
    variants = [dict(kv_dtype="fp8", batch=256), dict(kv_dtype="fp8_e5m2"), dict(kv_dtype="int8_per_token_head")]
    assert choose(leader, kv=variants) is None
    stage, cfg, _ = choose(leader, kv=variants + [dict(kv_dtype="fp8")])
    assert stage == "kv" and cfg == leader.config.model_copy(update={"kv_dtype": "fp8"})


def test_small_answers_with_shared_input_try_prefix_changes_first():
    leader = winner(out=2, prompt=12500, prefix_cache=False)
    workload = Workload(shared_prefix_tokens=10000, decode_tokens=2, concurrencies=(64,))
    options = dict(prefix=[dict(prefix_cache=True)], prefill=[dict(prefill_budget=8192)])
    assert choose(leader, workload, **options)[0] == "prefix"
    assert choose(leader, workload, spec=[dict(spec_decode="mtp:1")]) is None


def test_generation_needs_evidence_after_first_token_and_only_tries_mtp_one():
    leader = winner(prompt=512)
    options = dict(spec=[dict(spec_decode="mtp:3"), dict(spec_decode="mtp:1")])
    assert choose(leader, **options) is None
    times = leader.metrics.by_concurrency["64"].ttft_samples_ms
    times[:] = [10.] * len(times)
    assert choose(leader, **options)[1].spec_decode == "mtp:1"
    times.pop()
    assert choose(leader, **options) is None


def test_zero_acceptance_shortens_mtp_only_at_a_single_measured_level():
    leader = winner(prompt=512, spec_decode="mtp:3")
    leader.metrics.spec_acceptance = SpecAcceptance(source="vllm_metrics", rate=0, mean_length=1,
                                                   accepted_tokens=0, drafted_tokens=128)
    options = dict(spec=[dict(spec_decode="mtp:1")])
    assert choose(leader, **options)[0] == "spec"
    leader.metrics.by_concurrency["8"] = TrialMetrics()
    assert choose(leader, **options) is None


@pytest.mark.parametrize("mutate", [
    dict(ctx=8192), dict(quant="fp8"), dict(gpu_memory_utilization=.851), dict(extra={"x": 1}),
    dict(backend="sglang"), dict(text_only=True), dict(batch=16), dict(spec_decode="mtp:1"),
    dict(kernels="attn=FLASH_ATTN"), dict(kv_dtype="fp8"), dict(tp=2),
])
def test_reject_second_setting_even_if_rounded_config_keys_match(mutate):
    assert choose(winner(), prefill=[dict(prefill_budget=8192, **mutate)]) is None


@pytest.mark.parametrize("field, value", [
    ("failed", 1), ("client_bound", True), ("sessions_cut", 1), ("suspect", ["slow"]),
    ("token_count_source", "chunks"), ("concurrency", 8),
])
def test_insufficient_or_dubious_measurement_preserves_order(field, value):
    leader = winner()
    setattr(leader.metrics.by_concurrency["64"], field, value)
    assert choose(leader, prefill=[dict(prefill_budget=8192)]) is None


@pytest.mark.parametrize("valid", [None, False])
def test_no_verified_load_no_reorder(valid):
    leader = winner()
    leader.timing.levels["64"]["windows"][0]["valid"] = valid
    assert choose(leader, prefill=[dict(prefill_budget=8192)]) is None
    leader.timing = None
    assert choose(leader, prefill=[dict(prefill_budget=8192)]) is None


def test_sglang_pressure_allows_its_native_fp8_variant():
    leader = winner(backend="sglang")
    leader.timing.levels["64"]["pressure"] = dict(samples=2, high_and_waiting=1)
    assert choose(leader, kv=[dict(kv_dtype="fp8_e5m2")])[0] == "kv"


def test_contradictory_zero_accepted_tokens_and_positive_rate_keep_ordinary_order():
    leader = winner(prompt=512, spec_decode="mtp:3")
    leader.metrics.spec_acceptance = SpecAcceptance(source="vllm_metrics", rate=.5, mean_length=2.5,
                                                   accepted_tokens=0, drafted_tokens=128)
    assert choose(leader, spec=[dict(spec_decode="mtp:1")]) is None


def test_no_diagnosis_from_inconsistent_level_and_sent_counts():
    leader = winner()
    leader.timing.levels["64"]["windows"][0]["completed"] = 32
    assert choose(leader, prefill=[dict(prefill_budget=8192)]) is None


@pytest.mark.parametrize("measured", [128, 0, None])
def test_workload_average_cannot_substitute_for_this_levels_prompt_measurements(measured):
    leader = winner(prompt=8192)
    window = leader.timing.levels["64"]["windows"][0]
    window["input_tokens"] = measured * 128 if measured is not None else None
    assert choose(leader, prefill=[dict(prefill_budget=8192)]) is None


def test_count_only_this_levels_complete_engine_usage():
    from rigtune.calibrate.load_evidence import evidence
    from rigtune.calibrate.measure import RequestOutcome

    rows = [RequestOutcome(ok=True, duration_s=1, started_s=i, prompt_tokens=2000 + i) for i in range(2)]
    assert evidence(1, rows, 0, 2)["input_tokens"] == 4001
    rows[0].prompt_tokens = None
    assert evidence(1, rows, 0, 2).get("input_tokens") is None


def test_a_files_shared_system_prompt_counts_as_shared_input():
    leader = winner(out=2, prompt=12500, prefix_cache=False)
    options = dict(prefix=[dict(prefix_cache=True)], prefill=[dict(prefill_budget=8192)])
    from_file = Workload(shared_system="You label government reports by agency. " * 4, decode_tokens=2,
                         concurrencies=(64,))
    assert choose(leader, from_file, **options)[0] == "prefix"
    # Shorter than one KV block (16 tokens at about 4 characters each): nothing an engine can cache is shared.
    tiny = Workload(shared_system="You label reports.", decode_tokens=2, concurrencies=(64,))
    assert choose(leader, tiny, **options)[0] != "prefix"
    neither = Workload(decode_tokens=2, concurrencies=(64,))
    assert choose(leader, neither, **options)[0] != "prefix"


def test_the_shared_input_floor_is_one_kv_block_of_the_engine_and_model():
    from rigtune.calibrate.fast_proposal import prefix_block_tokens
    from tests.test_hybrid_memory import gemma4, qwen25, qwen35

    plain = Config(backend="vllm", quant="bf16", ctx=4096, batch=64, gpu_memory_utilization=.9)
    assert prefix_block_tokens(plain, qwen25().arch) == 16
    assert prefix_block_tokens(plain, None) == 16  # unknown model: vLLM's default block
    hybrid = prefix_block_tokens(plain, qwen35().arch)  # Gated DeltaNet layers raise the attention block
    assert hybrid > 16 and hybrid % 16 == 0
    assert prefix_block_tokens(plain, gemma4().arch) >= 16
    mla = qwen25().arch.model_copy(update={"mla_head_dim": 576})
    assert prefix_block_tokens(plain, mla) == 64
    assert prefix_block_tokens(plain.model_copy(update={"backend": "sglang"}), qwen25().arch) == 1


def test_a_shared_prompt_under_the_models_block_is_not_shared_input():
    leader = winner(out=2, prompt=12500, prefix_cache=False)
    variants = {"prefix": [leader.config.model_copy(update={"prefix_cache": True})],
                "prefill": [leader.config.model_copy(update={"prefill_budget": 8192})]}
    # ~100 tokens of system prompt: a whole block of plain attention, not of a 528-token hybrid block.
    system = Workload(shared_system="x" * 400, decode_tokens=2, concurrencies=(64,))
    assert propose(leader, 64, system, variants, block_tokens=16)[0] == "prefix"
    assert propose(leader, 64, system, variants, block_tokens=528)[0] != "prefix"
    synthetic = Workload(shared_prefix_tokens=100, decode_tokens=2, concurrencies=(64,))
    assert propose(leader, 64, synthetic, variants, block_tokens=16)[0] == "prefix"
    assert propose(leader, 64, synthetic, variants, block_tokens=528)[0] != "prefix"
