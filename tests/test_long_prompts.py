"""What a --workload-file asks for and calibration does not send is said, and --max-prompt-tokens raises the limit."""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from rigtune.calibrate.measure import _level_workload
from rigtune.calibrate.tokens import TokenCounter
from rigtune.calibrate.workload import MAX_FILE_PREFILL, Workload, get_workload, workload_from_file

CHAT_FINGERPRINT = "c522c38d67e28fd1eee9fc3e0fee39b61a8a01e70df9c942df7e632dfd21f9a4"  # at 0.6.0
LONG = "word " * 80_000  # 400,000 characters: about 100,000 tokens


def _flat(tmp_path, prompts, name="prompts.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps({"prompt": x}) + "\n" for x in prompts), encoding="utf-8")
    return p


def _chats(tmp_path, n=60, turns=3, words=20, name="chats.jsonl", long_ones=0, long_words=40_000):
    lines = []
    for i in range(n):
        size = long_words if i < long_ones else words
        messages = []
        for t in range(turns):
            messages += [{"role": "user", "content": f"session {i} question {t} " + "word " * size},
                         {"role": "assistant", "content": "answer " * 20}]
        lines.append(json.dumps({"session": f"c{i}", "messages": messages}) + "\n")
    p = tmp_path / name
    p.write_text("".join(lines), encoding="utf-8")
    return p


def _said(caplog):
    return [r.getMessage() for r in caplog.records if "--max-prompt-tokens" in r.getMessage()
            or "--session-turns N" in r.getMessage()]


def test_prompts_past_the_limit_are_counted_out_loud_and_recorded(tmp_path, caplog):
    p = _flat(tmp_path, [f"short {i}" for i in range(57)] + [f"{i} " + LONG for i in range(3)])
    with caplog.at_level(logging.WARNING):
        wl = workload_from_file(p)
    assert wl.prefill_tokens == MAX_FILE_PREFILL == 32768
    [line] = wl.left_out
    assert line.startswith("at 4 characters a token, 3 of its 60 prompts are longer than 32768 tokens (the longest about 100000)")
    assert _said(caplog) == [f"prompts.jsonl: {line}"]
    assert wl.spec()["left_out"] == [line]


def test_a_file_within_the_limits_is_as_it_was(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        flat = workload_from_file(_flat(tmp_path, ["word " * 100] * 60))
        chats = workload_from_file(_chats(tmp_path, turns=8))
    for wl in (flat, chats):
        assert wl.left_out == [] and "left_out" not in wl.spec() and "-p" not in wl.name.split("-", 2)[2]
    assert flat.prefill_tokens == 256 and not _said(caplog)


def test_a_prompt_of_exactly_the_limit_is_not_called_cut(tmp_path):
    at = "x" * (4 * MAX_FILE_PREFILL)
    assert workload_from_file(_flat(tmp_path, [at] * 4)).left_out == []
    assert workload_from_file(_flat(tmp_path, [at + "x"] * 4, "over.jsonl")).left_out


def test_max_prompt_tokens_sends_the_whole_prompt_under_a_name_of_its_own(tmp_path, caplog):
    p = _flat(tmp_path, [f"{i} " + LONG for i in range(8)])
    cut = workload_from_file(p)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        whole = workload_from_file(p, max_prompt_tokens=120_000)
    assert whole.prefill_tokens == 120_000 and whole.min_ctx > 120_000
    assert whole.name == cut.name + "-p120000" and whole.left_out == [] and not _said(caplog)
    assert all(len(x) > 400_000 for x in whole.ensure_prompts().prompts)
    assert all(len(x) <= 4 * 32768 for x in cut.ensure_prompts().prompts)


def test_a_lower_limit_cuts_and_says_so(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        wl = workload_from_file(_flat(tmp_path, ["word " * 1000] * 5), max_prompt_tokens=500)
    assert wl.prefill_tokens == 500 and "5 of its 5 prompts are longer than 500 tokens" in caplog.text
    assert wl.longest_sent == 500
    assert wl.left_out == [] and all(len(x) <= 2000 for x in wl.ensure_prompts().prompts)
    wl.fit_prompts(TokenCounter())
    assert "no tokenizer was at hand" in wl.left_out[0] and "5 of its 5 prompts" in wl.left_out[0]
    with pytest.raises(ValueError, match="--max-prompt-tokens"):
        workload_from_file(tmp_path / "prompts.jsonl", max_prompt_tokens=63)


def test_text_denser_than_the_estimate_is_said_once_when_the_tokenizer_cuts_it(tmp_path, caplog):
    """Sized at 4 characters a token; a tokenizer giving one a character finds every prompt over the limit."""
    dense = TokenCounter(encode=len, name="characters")
    wl = workload_from_file(_flat(tmp_path, [f"{i:04d}" * 250 for i in range(60)]))
    assert wl.left_out == [] and wl.prefill_tokens == 256
    with caplog.at_level(logging.WARNING):
        levels = [_level_workload(wl, k, dense) for k in (1, 2)]  # level 0 is the workload itself
    assert all(level.prompts for level in levels)
    assert all(len(x) <= 256 for level in levels for x in level.prompts)
    [line] = wl.left_out  # on the workload the profile is written from, not only on the level's copy
    assert "by the model's own tokenizer" in line and len(_said(caplog)) == 1
    assert workload_from_file(tmp_path / "prompts.jsonl").left_out == []  # nothing carried to the next one


def test_a_preset_cut_by_the_tokenizer_says_nothing(tmp_path, monkeypatch, caplog):
    """A preset's long articles are cut by design, and the option does not apply to it."""
    from rigtune.calibrate import datasets

    monkeypatch.setitem(datasets.LOADERS, "cnn-extract", lambda: [("word " * 500, " Extract.")] * 8)
    datasets.pool.cache_clear()
    try:
        wl = Workload(name="x", source="cnn-extract", n_prompts=2, prefill_tokens=100)
        with caplog.at_level(logging.WARNING):
            wl.fit_prompts(TokenCounter(encode=len, name="characters"))
        assert wl.left_out == [] and not _said(caplog)
    finally:
        datasets.pool.cache_clear()


def test_sessions_that_reach_the_limit_are_counted_and_the_option_raises_it(tmp_path, caplog):
    p = _chats(tmp_path, long_ones=2)  # two sessions of about 150,000 tokens by their third turn
    with caplog.at_level(logging.WARNING):
        wl = workload_from_file(p)
    assert wl.prefill_tokens == 32768
    [line] = wl.left_out
    assert "2 of its 60 sessions reach prompts longer than 32768 tokens" in line and len(_said(caplog)) == 1
    whole = workload_from_file(p, max_prompt_tokens=160_000)
    assert whole.prefill_tokens == 160_000 and whole.left_out == [] and whole.name == wl.name + "-p160000"


def test_turns_past_the_default_are_counted_unless_the_turns_were_chosen(tmp_path, caplog):
    p = _chats(tmp_path, turns=60)
    with caplog.at_level(logging.WARNING):
        wl = workload_from_file(p)
    [line] = wl.left_out
    assert line.startswith("60 of its 60 sessions have more than 8 turns (up to 60)") and len(_said(caplog)) == 1
    assert workload_from_file(p, turns_cap=8).left_out == []
    assert workload_from_file(p, turns_cap=60).left_out == []


def test_a_file_of_recorded_requests_counts_its_long_sessions_not_its_turns(tmp_path):
    def session(i, words):
        return {"session": f"a{i}", "requests": [{"messages": [{"role": "user", "content": f"{i} {k} " + "word " * words}]}
                                                 for k in range(12)]}
    p = tmp_path / "agent.jsonl"
    p.write_text("".join(json.dumps(session(i, 40_000 if i == 0 else 20)) + "\n" for i in range(40)), encoding="utf-8")
    wl = workload_from_file(p)
    [line] = wl.left_out
    assert "-explicit" in wl.name and "1 of its 40 sessions reach prompts longer than 32768 tokens" in line


def test_the_copies_calibration_makes_keep_what_was_left_out(tmp_path):
    wl = workload_from_file(_flat(tmp_path, [LONG] * 4))
    assert replace(wl, prompts=[], fitted=False).left_out == wl.left_out
    assert get_workload("chat").left_out == []


def test_the_option_reaches_the_workload_and_needs_a_file(tmp_path):
    from rigtune.cli import _workload, app

    p = _flat(tmp_path, [LONG] * 4)
    assert _workload("chat", p, max_prompt_tokens=120_000).prefill_tokens == 120_000
    for command in ("plan", "bench", "serve", "compare"):
        r = CliRunner().invoke(app, [command, "x/y", "--max-prompt-tokens", "100000"])
        assert r.exit_code == 2 and "--workload-file" in r.output, (command, r.output)


@pytest.mark.usefixtures("no_network")
def test_the_profile_carries_what_was_left_out(tmp_path, hw_a100, spec):
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_objectives_and_search import FakeRunner

    wl = workload_from_file(_flat(tmp_path, [LONG] * 60))
    candidates, reg = select(hw_a100, spec, force="vllm")
    result = prepare_and_plan(hw_a100, spec, candidates, reg, workload=wl)
    p = calibrate(hw_a100, spec, "throughput", result, reg, runner=FakeRunner(), workload=wl)
    assert f"workload: {wl.left_out[0]}" in p.notes and p.workload_spec["left_out"] == wl.left_out


def test_with_a_tokenizer_only_its_count_cuts_prompts_under_a_limit_asked_for(tmp_path):
    """English runs past 4 characters a token: cut at that, a prompt under the limit lost its end."""
    fives = TokenCounter(encode=lambda t: len(t) // 5, name="fives")
    p = _flat(tmp_path, [f"{i:04d} " + "word " * 99_999 for i in range(60)])  # 100,000 tokens, 125,000 by characters
    wl = workload_from_file(p, max_prompt_tokens=110_000).fit_prompts(fives)
    assert {len(x) for x in wl.prompts} == {499_999}  # whole
    assert wl.left_out == [] and wl.longest_sent == 99_999  # nothing was cut, whatever its length suggested
    short = workload_from_file(p, max_prompt_tokens=50_000).fit_prompts(fives)
    assert all(49_000 <= fives.count(x) <= 50_000 for x in short.prompts) and "own tokenizer" in short.left_out[0]
    cut = workload_from_file(p).fit_prompts(fives)  # without the option, what is sent has not changed
    assert all(len(x) <= 4 * 32768 for x in cut.prompts)


def test_a_generous_limit_does_not_lengthen_the_warm_up_or_the_prediction(tmp_path, monkeypatch):
    from rigtune.backends.base import LlmtraceHooks
    from rigtune.calibrate import measure as M

    sent = []

    async def drive(base_url, hooks, workload, concurrency, timeout, counter=None, **kw):
        sent.append(workload)
        return [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=4, token_source="usage")]

    monkeypatch.setattr(M, "_drive", drive)
    wl = workload_from_file(_flat(tmp_path, ["word " * 200] * 60), max_prompt_tokens=120_000)
    assert wl.longest_sent == 256 and wl.min_ctx > 120_000
    M.run_trial("http://x", LlmtraceHooks(), wl, counter=TokenCounter())
    assert sent[0].prefill_tokens == 256  # the warm-up
    assert workload_from_file(_flat(tmp_path, [LONG] * 4)).longest_sent == MAX_FILE_PREFILL
    assert get_workload("chat").longest_sent == get_workload("chat").prefill_tokens


def test_sessions_the_tokenizer_stops_are_said_once_and_kept(tmp_path, monkeypatch, caplog):
    """Chinese runs about a character a token: sized at 4, sessions stopped after a turn and nothing was said."""
    from rigtune.backends.base import LlmtraceHooks
    from rigtune.calibrate import measure as M

    cut = [M.RequestOutcome(ok=True, ttft_s=0.01, duration_s=0.05, tokens=4, token_source="usage", session="a", turn=1),
           M.RequestOutcome(ok=False, skipped="cut", session="a", turn=2)]

    async def drive(*a, **kw):
        return list(outcomes)

    monkeypatch.setattr(M, "_drive_sessions", drive)
    monkeypatch.setattr(M, "_drive", drive)
    p = _chats(tmp_path)
    for outcomes, said in ((cut[:1], 0), (cut, 1)):
        wl = workload_from_file(p)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            M.run_trial("http://x", LlmtraceHooks(), wl, warmup=False, counter=TokenCounter())
        assert len(wl.left_out) == len(_said(caplog)) == said
    assert "some sessions stopped before a prompt longer than" in wl.left_out[0]


def test_a_context_past_the_standard_sizes_is_planned_as_needed_not_at_the_models_maximum(hw_a100, prepared_vllm):
    from rigtune.backends.vllm import VllmBackend
    from rigtune.memory import plan
    from rigtune.pipeline import _candidates

    be = VllmBackend()
    big = prepared_vllm.model_copy(update={"arch": prepared_vllm.arch.model_copy(
        update={"max_position_embeddings": 1_048_576})})
    grid = _candidates(be, hw_a100, big, 150_576)
    assert {c.ctx for c in grid} == {151_552} and len({c.key() for c in grid}) == len(grid)
    assert plan(hw_a100, big, grid, be.memory_model(hw_a100))
    assert not plan(hw_a100, big, be.candidate_configs(hw_a100, big, min_ctx=150_576), be.memory_model(hw_a100))
    near = prepared_vllm.model_copy(update={"arch": prepared_vllm.arch.model_copy(
        update={"max_position_embeddings": 151_000})})
    assert {c.ctx for c in _candidates(be, hw_a100, near, 150_576)} == {151_000}
    assert _candidates(be, hw_a100, near, 151_001) == []
    for need in (0, 30_000, 131_072):
        assert _candidates(be, hw_a100, big, need) == be.candidate_configs(hw_a100, big, min_ctx=need)


def test_every_command_passes_the_option_on(tmp_path, monkeypatch):
    from rigtune import cli

    p = _flat(tmp_path, ["hello"])
    got = []

    class Stop(Exception):
        pass

    def workload(name, file=None, *a):
        got.append((file, a[-1]))
        if len(got) == want:
            raise Stop
        return get_workload("chat")

    monkeypatch.setattr(cli, "_workload", workload)
    for command in ("plan", "bench", "recalibrate", "predict", "serve", "compare"):
        got, want = [], 1
        CliRunner().invoke(cli.app, [command, "x/y", "--workload-file", str(p), "--max-prompt-tokens", "90000"])
        assert got == [(p, 90000)], command
    got, want = [], 2  # for compare's held-out file alone, the calibration's preset is not handed an option it refuses
    CliRunner().invoke(cli.app, ["compare", "x/y", "--eval-workload-file", str(p), "--max-prompt-tokens", "90000"])
    assert got == [(None, None), (p, 90000)]


def test_the_spec_is_a_snapshot_and_a_limit_is_used_as_given(tmp_path):
    wl = workload_from_file(_flat(tmp_path, [LONG] * 4))
    spec = wl.spec()
    wl.leave_out("later")
    assert len(spec["left_out"]) == 1 and len(wl.spec()["left_out"]) == 2
    chats = _chats(tmp_path)
    assert workload_from_file(chats, max_prompt_tokens=1001).prefill_tokens == 1001


def test_a_session_of_exactly_the_limit_is_not_called_over_it(tmp_path):
    p = _chats(tmp_path, long_ones=1)
    line = workload_from_file(p).left_out[0]
    longest = int(line.split("the longest about ")[1].split(")")[0])
    assert workload_from_file(p, max_prompt_tokens=longest).left_out == []
    assert workload_from_file(p, max_prompt_tokens=longest - 1).left_out


@pytest.mark.usefixtures("no_network")
def test_a_comparison_records_what_was_found_cut_while_it_measured(tmp_path, hw_a100, spec):
    from rigtune.bench import compare
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_compare import CompareRunner
    from tests.test_objectives_and_search import FakeRunner

    candidates, reg = select(hw_a100, spec, force="vllm")
    planned = prepare_and_plan(hw_a100, spec, candidates, reg)
    profile = calibrate(hw_a100, spec, "throughput", planned, reg, runner=FakeRunner())
    wl = workload_from_file(_flat(tmp_path, ["word " * 200] * 60))

    class Runner(CompareRunner):
        def run(self, cfg, stage):
            wl.leave_out("cut while measuring")
            return super().run(cfg, stage)

    result = compare(hw_a100, spec, profile, planned.prepared, reg, workload=wl, runner=Runner())
    assert result.workload_spec["left_out"] == ["cut while measuring"]


def test_measure_endpoint_takes_the_option_and_records_what_is_left_out(tmp_path):
    from tests.test_measure_and_proxy import _Server, fake_upstream
    from tests.test_measure_endpoint import _script

    p = _flat(tmp_path, ["word " * 1000] * 8)
    out = tmp_path / "x.json"
    with _Server(fake_upstream(token_delay_s=0.0)) as s:
        _script().main(["--label", "x", "--url", s.url, "--model", "fake", "--tokenizer", "none", "--levels", "1",
                        "--workload-file", str(p), "--max-prompt-tokens", "100", "--out", str(out)])
    [run] = json.loads(out.read_text(encoding="utf-8"))["runs"]
    assert "8 of its 8 prompts are longer than 100 tokens" in run["left_out"][0]


def test_the_predictor_prices_the_prompts_sent_not_the_limit(tmp_path):
    from types import SimpleNamespace

    from rigtune.calibrate.search import StagedSearch
    from rigtune.models import Config

    priced = []

    class Predictor:
        def is_fitted(self, backend):
            return True

        def best_level(self, model, cfg, prefill, *a, **kw):
            priced.append(prefill)
            return SimpleNamespace(tok_s=100.0)

    wl = workload_from_file(_flat(tmp_path, ["word " * 200] * 60), max_prompt_tokens=120_000)
    search = StagedSearch(objective="throughput", runner=None, predictor=Predictor(), models={"vllm": object()},
                          workload=wl)
    assert search._predicted_tok_s(Config(backend="vllm", quant="bf16", ctx=131072, batch=16)) == 100.0
    assert priced == [256]


@pytest.mark.usefixtures("no_network")
def test_a_job_past_the_standard_contexts_gets_a_plan(tmp_path, hw_a100, spec, monkeypatch):
    from rigtune.backends.vllm import VllmBackend
    from rigtune.pipeline import prepare_and_plan, select

    prepare = VllmBackend.prepare

    def long_model(self, *a, **kw):
        pm = prepare(self, *a, **kw)
        return pm.model_copy(update={"arch": pm.arch.model_copy(update={"max_position_embeddings": 1_048_576})})

    monkeypatch.setattr(VllmBackend, "prepare", long_model)
    candidates, reg = select(hw_a100, spec, force="vllm")
    wl = workload_from_file(_flat(tmp_path, ["word " * 200] * 60), max_prompt_tokens=150_000)
    result = prepare_and_plan(hw_a100, spec, candidates, reg, workload=wl)
    assert {c.ctx for c, _ in result.feasible["vllm"]} == {151_552}, result.errors


def test_a_cut_holds_the_limit_whatever_the_text_s_density(tmp_path):
    """English, then base64: scaled by the whole text's density, 29k tokens were sent where 80k were allowed."""
    from rigtune.calibrate.workload import longest_start

    mixed = TokenCounter(encode=lambda t: t.count(" ") + t.count("="), name="mixed")  # a word, or a character
    text = "word " * 70_000 + "=" * 200_000
    for body in (text, text[::-1]):
        start, n = longest_start(body, 80_000, mixed)
        assert body.startswith(start) and 78_400 <= n == mixed.count(start) <= 80_000
    assert longest_start("word " * 10, 80_000, mixed) == ("word " * 10, 10)


def test_a_very_long_prompt_is_not_tokenized_whole_nor_again_for_the_next_trial(tmp_path):
    seen = []

    def encode(text):
        seen.append(len(text))
        return len(text) // 4 + 1

    p = _flat(tmp_path, [f"{i:04d} " + "word " * 400_000 for i in range(6)])  # 2 MB each
    wl = workload_from_file(p, max_prompt_tokens=2000)
    counter = TokenCounter(encode=encode, name="counting")
    _level_workload(wl, 1, counter)
    assert seen and max(seen) <= 4 * 2000 * 2
    n = len(seen)
    _level_workload(wl, 1, counter)
    assert len(seen) == n


def test_a_tokenizer_that_fails_leaves_the_cut_by_length(tmp_path):
    from rigtune.calibrate.workload import longest_start

    def broken(text):
        raise RuntimeError

    assert longest_start("x" * 10_000, 100, TokenCounter(encode=broken, name="broken")) == ("x" * 400, None)
    later = TokenCounter(encode=len, name="broken")  # a failure is not remembered
    assert longest_start("x" * 10_000, 100, later)[1] in (98, 99, 100)


def test_each_level_gets_prompts_of_its_own_under_the_option_too(tmp_path):
    words = TokenCounter(encode=lambda t: len(t.split()), name="words")
    wl = workload_from_file(_flat(tmp_path, [f"number {i}" for i in range(60)]), max_prompt_tokens=1000)
    levels = [set(_level_workload(wl.fit_prompts(words), k, words).prompts) for k in range(3)]
    assert all(levels) and not (levels[0] & levels[1] or levels[1] & levels[2] or levels[0] & levels[2])


def test_the_prompts_recorded_fingerprint_is_as_before_without_the_option(tmp_path):
    from rigtune.ledger import workload_summary

    chat = get_workload("chat")
    assert workload_summary(chat)["fingerprint"] == CHAT_FINGERPRINT
    p = _flat(tmp_path, ["word " * 200] * 60)
    wl = workload_from_file(p, max_prompt_tokens=1000)
    before = workload_summary(wl)["fingerprint"]
    assert before != workload_summary(workload_from_file(p))["fingerprint"]
    assert workload_summary(wl.fit_prompts(TokenCounter(encode=len, name="chars")))["fingerprint"] == before


@pytest.mark.usefixtures("no_network")
def test_predict_assumes_the_prompts_sent(tmp_path, hw_a100, spec, monkeypatch):
    import rigtune.hardware as hwmod
    from rigtune import cli, predict

    priced = []

    def best_level(self, model, cfg, prefill, *a, **kw):
        priced.append(prefill)
        raise RuntimeError("enough")

    monkeypatch.setattr(predict.Predictor, "best_level", best_level)
    monkeypatch.setattr(hwmod, "probe", lambda: hw_a100)
    r = CliRunner().invoke(cli.app, ["predict", spec.hf_id, "--backend", "vllm", "--workload-file",
                                     str(_flat(tmp_path, ["word " * 200] * 60)), "--max-prompt-tokens", "90000"])
    assert priced == [256], r.output


def _long_plan(hw, prepared_vllm, seed):
    from rigtune.pipeline import PlanResult

    long = prepared_vllm.model_copy(update={"arch": prepared_vllm.arch.model_copy(
        update={"max_position_embeddings": 1_048_576})})
    plan = PlanResult(hw=hw, spec=prepared_vllm.spec, candidates=["vllm"])
    plan.prepared["vllm"], plan.feasible["vllm"] = long, [(seed, None)]
    return plan


def test_seed_proposals_assume_the_prompts_sent(tmp_path, hw_a100, prepared_vllm, monkeypatch):
    from rigtune import intent
    from rigtune.backends import registry
    from rigtune.models import Config
    from rigtune.pipeline import SearchOptions, seed_proposals_for

    told = []
    monkeypatch.setattr(intent, "propose", lambda seed, arch, gib, prompt, *a, **kw: (told.append(prompt), ([], []))[1])
    seed = Config(backend="vllm", quant="bf16", ctx=131072, batch=16)
    wl = workload_from_file(_flat(tmp_path, ["word " * 200] * 60), max_prompt_tokens=90_000)
    seed_proposals_for(hw_a100, _long_plan(hw_a100, prepared_vllm, seed), registry(), seed, wl, SearchOptions())
    assert told == [256]


def test_a_kept_seed_context_past_the_standard_sizes_is_planned_at_that(hw_a100, prepared_vllm):
    from rigtune.backends import registry
    from rigtune.models import Config
    from rigtune.pipeline import keeping_seed

    seed = Config(backend="vllm", quant="bf16", ctx=140_000, batch=16)
    for keep, ctx in ((("context",), {143_360}), (("kv",), {151_552})):
        seed = seed.model_copy(update={"kv_dtype": "fp8"})
        wl = Workload(name="x", prefill_tokens=150_000) if keep == ("kv",) else get_workload("chat")
        plan, _ = keeping_seed(hw_a100, _long_plan(hw_a100, prepared_vllm, seed), registry(), seed, keep, wl)
        assert {c.ctx for c, _ in plan.feasible["vllm"]} == ctx, keep


@pytest.mark.usefixtures("no_network")
def test_a_pick_calibrated_for_a_shorter_context_is_noted_in_a_comparison(tmp_path, hw_a100, spec):
    from rigtune.bench import compare
    from rigtune.pipeline import calibrate, prepare_and_plan, select
    from tests.test_compare import CompareRunner
    from tests.test_objectives_and_search import FakeRunner

    candidates, reg = select(hw_a100, spec, force="vllm")
    planned = prepare_and_plan(hw_a100, spec, candidates, reg)
    profile = calibrate(hw_a100, spec, "throughput", planned, reg, runner=FakeRunner())
    p = _flat(tmp_path, ["word " * 200] * 60)
    for limit, noted in ((None, False), (60_000, True)):
        result = compare(hw_a100, spec, profile, planned.prepared, reg, runner=CompareRunner(),
                         workload=workload_from_file(p, max_prompt_tokens=limit))
        assert any("may refuse its longest requests" in n for n in result.notes) is noted
