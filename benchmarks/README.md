# Benchmark matrix

> Current results, with methods and caveats, are in [docs/benchmarks.md](../docs/benchmarks.md); their raw files are in [strategies/](strategies/). This page describes the matrix runner (`run_matrix.py` and `rigtune report`). The RTX 3090 row was measured with an early harness that sent the same prompts at every concurrency level, which let prefix caching inflate throughput. Its numbers were withdrawn; its files stay in [results/](results/) only for the memory-planner figures, which caching does not affect.

Every cell is one or more `rigtune compare` runs: rigtune's calibrated pick against each installed backend's stock defaults (and real Ollama when installed), measured on the same workload with the same driver within minutes of each other.

## Matrix

| GPU | Model | vLLM | SGLang | llama.cpp | Ollama | rigtune |
|---|---|---|---|---|---|---|
| A40 48 GB | Qwen2.5-3B-Instruct | ✓ | ✓ (one workload) | ✓ | | ✓ |
| A40 48 GB | Qwen2.5-7B-Instruct | ✓ (`chat`) | | ✓ (`chat`) | | ✓ |
| L4 24 GB | Qwen2.5-7B-Instruct | ✓ | | ✓ | | ✓ |
| 2× A40, PCIe | Qwen2.5-3B-Instruct | ✓ (layouts, disaggregated) | | | | ✓ |
| CPU container, 7.65 cores | Qwen2.5-0.5B-Instruct | n/a | n/a | ✓ | | ✓ |
| RTX 3090 24 GB | Qwen2.5-3B-Instruct | withdrawn | not installed | withdrawn | withdrawn | withdrawn |
| A100 80 GB | Llama-3.2-3B / Llama-3.1-8B | | | | | |
| A30 | Llama-3.2-3B-Instruct | | | | | |
| GTX 1080 8 GB | Qwen2.5-1.5B-Instruct | n/a (cc 6.1) | n/a | | | |

A ✓ means at least one comparison exists for that pair; which workloads each covers is listed in [docs/benchmarks.md](../docs/benchmarks.md).

## Running a machine

```bash
pip install "rigtune[nvml]" "vllm==0.29.0"   # driver 580+; older drivers: "vllm==0.11.0" "transformers>=4.56,<5"
export LLAMA_SERVER=/path/to/llama-server       # optional
export SGLANG_PYTHON=/path/to/sglang-env/bin/python   # optional: SGLang in its own environment
python benchmarks/run_matrix.py --models meta-llama/Llama-3.2-3B-Instruct meta-llama/Llama-3.1-8B-Instruct
```

`run_matrix.py` runs `rigtune compare` for every (model, workload) pair that does not already have a results file, so it is safe to re-run after a crash. Pass `--workloads chat rag` to narrow it, `--ollama` to include Ollama rows (needs the `ollama` binary), `--objective latency` for a different objective. For claims under about 10%, run `rigtune compare --repeats 3` instead, which measures each row three times interleaved and flags differences within noise.

Then, on any machine with the results directory:

```bash
rigtune report                   # writes benchmarks/RESULTS.md + benchmarks/throughput_vs_ttft.svg
```

## What each row means

- **rigtune**: the profile `rigtune serve` would use (cached if present, calibrated otherwise), re-measured alongside the references. Its `calib` column is the one-time calibration cost.
- **`<backend>-default`**: the backend launched as its docs launch it, no flags beyond the model: `vllm serve <model>`, `sglang.launch_server --model-path`, `llama-server -m <Q4_K_M.gguf>`.
- **`ollama-default`**: the real `ollama serve` with `ollama pull <tag>`, Ollama's own quant and settings.
- **SLO**: whether the row's TTFT at its scored concurrency is under the workload's ceiling. `rigtune report` compares rigtune against the *best default that meets the SLO*; defaults that miss it are shown but do not count as the baseline.


## Opt-in launch timing

Set `RIGTUNE_TRIAL_TIMING=1` for a single-GPU vLLM, SGLang or llama.cpp CUDA calibration to add a
`timing` sibling to individual runner attempts in the local ledger. CPU, layout and compare runs are excluded.
Fast trials enable timing automatically. For a comparison, set `RIGTUNE_TRIAL_TIMING=1` for both runs.
Timed vLLM and SGLang trials poll local cache metrics during closed-loop levels, waiting 0.5 seconds
between polls. This adds no inference requests. Observation and the release check can affect a close cutoff.
The calibration notes and timed replay report whether the sampler started. A level's `cache_polling`
marker does not guarantee a usable sample. Missing metrics or a failed start leave pressure unknown.

Top-level values ending in `_s` are monotonic offsets in seconds from the start of that attempt. Subtract the start of a
call from its end for elapsed time. Memory is the pre-launch memory-floor check including any wait. Launch is
the backend launch call. Health follows its return, with `healthy` recording the answer. A raised exception
has its own offset. Stop is the process stop call. None of these proves that GPU memory was released.
The older `startup` engine timers, including process-to-ready and stop duration, overlap these observations.

Measurement includes prompt preparation, the short warm-up drive, normal traffic and any retries or idle tail.
The first request pair belongs to the first successful workload completion, even on a level later remeasured.
Its start follows client admission. Its end is client-observed completion, including parsing. Only single-process
closed-loop non-session measurements have that pair. The quality and gate offsets cover calls that can do no
work. Absent markers are unknown. Never add nested intervals to runner time. Profiles and scores omit this data.

After stop, `release_start_s` and `release_end_s` enclose a bounded check against the prelaunch memory floor
(with 512 MiB tolerance). `released` is true for a return to the current floor, false for a timeout, absent if unknown.
Even a failed health check can have these markers. After a 60-second timeout, the last reading
on a GPU still above its floor becomes that GPU's new floor. The next launch checks again
without waiting another minute for the same rise. A lower reading still lowers the floor.

The release check counts against the fast trial's wall-clock limit. A timeout alone leaves
a valid measurement intact. If the trial reaches its cleanup reserve first, the deadline can
interrupt the release check and disqualify that trial even after successful measurement.
An interrupted check has no release verdict and cannot establish a new floor.

For closed-loop measurements, `timing.levels[str(users)]` records the kept level only. Its `windows` separate
the original requests from any close-call repeat. Counts include all sent traffic. Overlap counts successful
requests in flight between first send and last completion. `time_at_target_s` is a duration. The load check needs
two requests per user, a peak reaching the requested users and at least 90% overlap for half the middle 80%.
`TrialTiming.valid_load(users)` requires every window to pass. Missing evidence is unknown.
`pressure.samples` counts complete in-window polls and `high_and_waiting` counts simultaneous KV use
of at least 90% and queued work. Each peak is paired with the other gauge in that poll
(`waiting_at_peak_cache` and `cache_at_peak_waiting`). An empty object means no usable evidence.

For loader diagnostics (J), extend the existing `parse_startup(backend, log)` call in `SubprocessTrialRunner.run`
with bounded aggregate fields. It sees the stopped process log even on failed starts. Keep engine timers
under `startup`, separate from parent offsets under `timing`. Never persist log lines or local paths.

## Compare one startup change

On a dedicated Linux GPU set `RIGTUNE_TRIAL_TIMING=1` for a control. Repeat the same calibration
with exactly one `RIGTUNE_STARTUP_TRIAL` value from the list below. Match cold and warm cache state,
model revision, traffic, available memory and engine version. Only attempts with `timing.startup_trial`
received the change. Check the engine log for overrides. Skips and failed checks earn no credit.

- `fork` requests a vLLM 0.33.0 worker start method on a small allowlist of known-safe configurations.
  Caller settings win. An unknown device, launcher or IPC mode keeps the ordinary command.
- `offline` limits Hub access in a later child only after a successful control of that model and precision
  and a complete local text checkpoint check. Use a local snapshot or an immutable revision.
  For pinned vLLM Hub IDs compare against `RIGTUNE_STARTUP_TRIAL=offline-control`.
  Both arms use the verified snapshot path, including the initial online launch.
  `timing.compile_key_changed` marks a change from the ordinary repo-ID compile key.
  Compare only matched cache states and identical launch arguments between these arms.
- `prefetch` requires network-mounted safetensors and at least twice the weight footprint available in RAM.
  vLLM already considers NFS and Lustre automatically. On SGLang 0.5.23 prefetch may change loading
  parallelism. Compare end-to-end time and peak memory.
- `drain` tests shorter SGLang shutdown after scoring. The private server must appear idle and acknowledge
  a synchronous cache flush. Verify both `group_exited` and `released`. Count probe time in teardown.

Applied trials also carry a small `startup_experiment` record in the profile's calibration
table and in the ledger. A failed experimental start disables that experiment for the
remaining calibration. Count its time and failure against the experiment. A late exit
or release check leaves a valid measurement intact and the drain experiment unverified.
Only compare measured arms with matched checks. A recorded measurement alone does not
prove the requested change took effect. A logged vLLM override to spawn marks the fork
experiment `overridden` and clears the treatment from the timing comparison.

All four are calibration experiments. None changes the saved serving command. Before adopting one, verify
identical answers, cache capacity and steady-state performance on fresh launches.

### Fast proposal interface

`StagedSearch.fast_prefill(leader, users) -> Config | None` is the optional H hook. It sees a measured
`TrialResult` and the concurrency actually scored, after a clear same-load win, with one comparable turn
left. Return only a legal change to `long_prefill_token_threshold` after the mixed-prompt and first-token
eligibility checks. Return `None` on insufficient evidence. Do not run an engine or change the leader.
Search rechecks identity, fit, locks, deadline and deduplication. The ordinary fast proposer receives
only generated variants. Never read a subsequent ledger row to justify a proposal.

## Manual vLLM admission comparison

Only after hardware time is authorized, run on a dedicated Linux GPU from the checkout.

```sh
python -m benchmarks.active_seqs --profile pick.json --trace arrivals.jsonl --ttft-ms 500 --tpot-ms 22 --budget 1800
```

This separate experiment needs a matching single-GPU vLLM 0.33.0 profile and the installed
`--max-num-active-seqs` flag. Use a local checkpoint or a recorded immutable revision.
It skips extra flags, manual caps, host KV tiers, speculative decoding, labelled accuracy gates,
and settings that cannot be reproduced. The budget is in seconds. The Linux worker timer
covers startup through shutdown. Use a local JSONL file containing one flat completion per line,
for example `{"at_s":0,"prompt":"Summarize this function","max_tokens":128}`. Start at zero,
use nondecreasing seconds, include enough requests to sustain concurrent decoding and schedule
arrivals over several seconds. The same requests and fixed output lengths run each time.
The temporary engine log is local and may contain private data. Do not upload it.

The baseline must spend most aggregate request time after first tokens and exceed the p95
per-token limit. Try 75% of median observed running requests, rounded down, keeping
`--max-num-seqs`, memory settings and graph configuration unchanged. Running includes prefill.
Median running and the queue-growth test use polls in the middle 80% of the arrival span.
An arrival more than 50 ms late, any request failure, missing metrics, deferred queueing,
changed graph settings or unverified cleanup invalidates a comparison.

Latency and TTFT include dispatch delay and engine waiting. TPOT measures time after first token
divided by remaining output tokens for each request. Report the nearest-rank p95 across requests.
Throughput includes the drain. A cap needs two polls with queued work at the cap, no growing
queue, both limits met, a clear TPOT improvement and no loss in output rate or p95 completion
time. Repeat a promising pair on fresh launches in reverse order. Exit 0 recommends the measured
engine flag, 1 keeps the control and 2 means incomplete evidence. No profile is overwritten.
Use the same command with that flag as a manual seed. The automatic search never proposes it.
Schema 1 Hub exports refuse these extra flags.

## Explain a budget cutoff without launching an engine

Run `python -m benchmarks.decision_replay` from the checkout. The defaults are the December drop-in ledgers
in sorted path order (PCIe, SXM) and 600, 900, 1200 and 1500 runner seconds. Pass ledger paths in order and
repeat `--budget SECONDS` to override. Input and calibration numbers start at one. Event numbers start at zero.

This fixes the historical proposal order. Each decision uses earlier runner durations, including failed calls.
The displayed mean and confirmation hold explain the original gate. They exclude time outside the runner.
At a changed admission the report stops before consuming that result. A longer budget opens a possibility,
with eligibility still to check. A shorter one needs the continuation measured again. Neither predicts a winner.
A separate retrospective checks the original table and sums the precision baseline, seed, discovery of the
recorded pick and fresh confirmations of pick and seed. Subtracting compile timers assumes all else unchanged.
Missing timers stay unknown. Incomplete or unsupported histories return a nonzero exit status.

## Timed replay on a CPU

Run `python -m benchmarks.timed_replay` from the checkout for the two December drop-in ledgers and four HC logs.
Pass paths to inspect other single-GPU ledgers or a matching `calibrate.log`. For example,

```
python -m benchmarks.timed_replay --budget 1200 benchmarks/sessions/2026-12/dropin-qwen9b-a100/ledger.jsonl
```

The first check fixes event order, uses the search's admission rule and re-derives the pick from the complete
table. The second runs today's staged search with a virtual clock and stops at the first different request.
A budget override tests how far the recorded decisions still hold. It cannot supply missing measurements.
An incomplete historical check returns a nonzero exit status. Divergence of today's search is reported separately.

- Runner seconds include failed starts and each fresh confirmation. The ledger rounds them to milliseconds.
  The clock excludes time between calls. Original slack uses the full recorded calibration wall time and can
  be negative. A missing timer prints as `?`.
- A stage's peak is eligible output tokens per second at that load, even for a different scoring objective.
  Parentheses show improvements to the running maximum at that same load. Confirmation scores stand alone.
  Legacy HC logs show only printed levels and rounded elapsed time. They cannot reconstruct a timed schedule.
- Startup totals omit overlapping engine init and teardown. Initial profiling is a proxy for kernel warm-up.
  A compile-cache hit is matched only to an earlier miss of the same configuration in the same run.
  Repeated starts may also benefit from other caches. These observations do not isolate a causal speedup.
