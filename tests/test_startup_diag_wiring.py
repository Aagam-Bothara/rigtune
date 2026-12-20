"""Part J's passive start-up diagnostics are read from each timed trial's engine log and kept beside its timing."""

import pytest

from rigtune import ledger
from tests.test_failure_kind import _Live
from tests.test_startup_record import CFG, _ledger
from tests.test_trial_timing import runner_for

# vLLM 0.33 lines (v1/engine/core.py:140; config/vllm.py:2822): the loader is named only here when the progress bar
# is off.
LOG = ("(EngineCore pid=1) INFO 12-18 00:00:00 [core.py:140] Initializing a V1 LLM engine (v0.33.0) with config: "
       "model='m', load_format=fastsafetensors, tensor_parallel_size=1\n")


@pytest.mark.usefixtures("no_network")
def test_a_timed_trial_records_its_start_up_diagnostics(monkeypatch, tmp_path, hw_a100, spec):
    monkeypatch.setattr(_Live, "tail_log", lambda self, n=50: LOG)
    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1")
    book = _ledger(hw_a100, spec, tmp_path)
    result = runner_for(monkeypatch, ["on"]).run(CFG, "batch")
    diag = result.timing.startup_diagnostics
    assert diag["weight_loader"] == "fastsafetensors" and diag["backend"] == "vllm"
    assert diag["time_to_ready_s"] == 10  # launch start to health, on the trial's own clock
    assert diag["time_to_first_useful_answer_s"] is None  # no successful request was timed
    book.trial(result, 38)
    record = list(ledger.read(book.path))[-1]
    assert record["timing"]["startup_diagnostics"]["weight_loader"] == "fastsafetensors"


@pytest.mark.usefixtures("no_network")
def test_untimed_trials_and_empty_logs_record_none(monkeypatch):
    monkeypatch.setattr(_Live, "tail_log", lambda self, n=50: LOG)
    monkeypatch.delenv("RIGTUNE_TRIAL_TIMING", raising=False)
    assert runner_for(monkeypatch, ["off"]).run(CFG, "batch").timing is None
    monkeypatch.setattr(_Live, "tail_log", lambda self, n=50: "")
    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1")
    timed = runner_for(monkeypatch, ["on"]).run(CFG, "batch")
    assert timed.timing.startup_diagnostics is None
    assert "startup_diagnostics" not in timed.timing.model_dump(exclude_none=True)


@pytest.mark.usefixtures("no_network")
def test_a_parser_failure_costs_the_diagnostics_not_the_trial(monkeypatch):
    from rigtune.backends import startup_diag

    def broken(*a, **k):
        raise ValueError("unexpected line")

    monkeypatch.setattr(_Live, "tail_log", lambda self, n=50: LOG)
    monkeypatch.setattr(startup_diag, "parse_startup_diagnostics", broken)
    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1")
    result = runner_for(monkeypatch, ["on"]).run(CFG, "batch")
    assert result.ok and result.timing.startup_diagnostics is None


@pytest.mark.usefixtures("no_network")
def test_the_start_up_log_is_parsed_once_per_trial(monkeypatch):
    from rigtune import memlog
    from rigtune.calibrate import search

    calls = []
    real = memlog.parse_startup

    def counted(backend, text):
        calls.append(backend)
        return real(backend, text)

    monkeypatch.setattr(memlog, "parse_startup", counted)
    monkeypatch.setattr(search, "parse_startup", counted)
    monkeypatch.setattr(_Live, "tail_log", lambda self, n=50: LOG)
    monkeypatch.setenv("RIGTUNE_TRIAL_TIMING", "1")
    result = runner_for(monkeypatch, ["on"]).run(CFG, "batch")
    assert result.timing.startup_diagnostics["weight_loader"] == "fastsafetensors"
    assert calls == ["vllm"]
