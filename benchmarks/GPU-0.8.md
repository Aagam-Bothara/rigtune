# 0.8 GPU pilot

Run from the checkout root. **Not yet run on a GPU.** Rehearse locally first; start a paid run only after Aagam
approves it, and read the base pilot's results before starting the MoE block. The plan behind every number here is
"Paid pilot proposal" in PLAN-0.8.md. Paid runs need the Modal SDK, logged in, and the Modal secret
`rigtune-07-hub` with `HF_TOKEN` (the model and the reports are public; the token only lifts download rate limits
and is scrubbed from everything saved).

## Rehearse (free, offline, about a second each)

```powershell
python -m benchmarks.modal_pilot08 --dry-run
python -m benchmarks.modal_pilot08 --dry-run --fault telemetry   # diagnostics missing: reported unknown
python -m benchmarks.modal_pilot08 --dry-run --fault timeout     # a validation level times out: INCONCLUSIVE
python -m benchmarks.modal_pilot08 --dry-run --fault start       # an engine never starts: INCONCLUSIVE
python -m benchmarks.modal_pilot08 --dry-run --fault overrun     # a search runs past budget + 4 min: no pick
python -m benchmarks.modal_moe08 --dry-run
python -m benchmarks.modal_moe08 --dry-run --fault table         # vLLM never logs loading a table: not credited
python -m benchmarks.modal_moe08 --dry-run --fault timeout       # no time to tune: skipped, with the reason
python -m benchmarks.modal_moe08 --dry-run --fault start         # the control never starts: INCONCLUSIVE
python -m pytest tests/test_gpu08.py tests/test_modal_pilot08.py tests/test_modal_moe08.py tests/test_pilot08_labels.py
```

A dry run uses rigtune's own code for everything but the card: the workload files it writes are read back by
rigtune's parser, the MoE tables go through rigtune's real store and load-evidence check, and the pass rules are the
ones the paid run applies. A container killed mid-run is rehearsed in `tests/test_gpu08.py`: the worker's progress
is kept and the run reports FAIL.

## The paid runs (only after approval)

```powershell
python -m benchmarks.modal_pilot08 --execute     # 135 min cap, $10.99 at the cap
# it prints a folder and returns once the GPU run is started; pull when it ends:
modal volume get rigtune-triton-cache runs/08-pilot-<id> .
# read its results, then, only if approved:
python -m benchmarks.modal_moe08 --execute       # 47 min cap, $3.83 at the cap
```

Each `--execute` first runs a CPU-only function that fetches the pinned weights, tokenizer and reports into the
volume (no GPU is held while it downloads; this part does wait for its answer, so keep the terminal open for it).
Only if that fetch is READY does it start the GPU function, **detached**: from then on the run goes on to its end or
its cap even if this machine sleeps or loses its connection, and the command returns at once with the folder name.

Both use one RTX PRO 6000 Blackwell Server Edition, 10 physical CPU cores and 128 GiB RAM, vLLM 0.33.0 and
RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic pinned at revision `24225d6fc3613bb4367d1b48953d2c35722c9135`.

**Base pilot** (`modal_pilot08.py`): a classifier with a 9,932-token shared system prompt
(`pilot08_system.txt`), 2,500 tokens of a public US government report and a one-letter topic label capped at 2
tokens, at 64 users. The reports are read inside the container from ccdv/govreport-summarization and split once
into search lines and 300 held-out lines; no report text is committed or saved to the volume.

1. Setup and startup controls, hard-capped at 10 min: the card, engine and pin (a Hub revision that moved stops the
   run here, before anything is tuned); the weights, tokenizer and reports read from the volume, where the CPU
   fetch put them; the weights read once, so both startup controls find them in the page cache; then the stock
   command's start to healthy timed with spawn and, where rigtune's fork policy calls it safe, with fork, in a random
   order, each from its own empty rigtune home so both compile cold.
2. The default search (30 min) and `--fast` (15 min), in a random order, each from an empty rigtune home and the
   same command, both `--text-only --optimise req_s --workload classify-shared --max-prompt-tokens 12800` on the
   search lines (12,800 keeps the planned context inside the seed's 16,384; the prompts are about 12,451 tokens).
   Each must save exactly one profile. Kernel tables, tuning, long-prefill and admission work stay off, and a pick
   carrying any of them is refused. Both picks are frozen and hashed before the held-out lines exist. Each search is
   stopped at its budget plus 4 minutes, the time `rigtune bench` spends outside its budget (probing, preparing,
   tokenizing the reports, saving); validation's need is never touched.
3. Validation, 68 min: stock, then three fresh pairs of the two picks in alternating order, each sending
   all 300 held-out lines at 64 users with no re-measure. Each launch also answers every held-out line once for
   label agreement; stock (twice) and each pick's first launch answer GSM8K.

After every engine the run starts, whatever is left of it is killed and the run waits for the card's memory to
drop; a card that stays full stops the run INCONCLUSIVE.

It **passes** when all of these hold on complete measurements:

| Rule | Threshold |
|---|---|
| `--fast` actual wall time over the default's | at most 0.55 |
| Median over the three pairs of the fast pick's valid labels/s over the default pick's | at least 0.97 |
| Each pick's labels agreeing with stock's valid labels on the held-out lines | at least 97% |
| Each pick's GSM8K against stock (paired) | certified within 3 points (95% lower bound); a point estimate past −3 fails; a bound this many items cannot settle is INCONCLUSIVE |

The wall-time rule is end to end, what a user waits for, including the time `rigtune bench` spends outside its budget
(probing, preparing, tokenizing, saving). Because that overhead O is about the same for both searches, the end-to-end
ratio is (900 + O) / (1800 + O): at O = 180 s it is exactly 55%, and above that the rule can be missed on fixed
overhead alone. So the result also reports each search's measured O (its wall time less the calibration time rigtune
records) and the search-only ratio with O taken out, as a diagnostic, never the verdict; when the end-to-end rule is
missed but the search-only ratio meets 55%, the summary says the miss comes from fixed overhead.

Valid labels/s, not requests/s, so invalid, missing or late answers cannot raise a ratio. Anything incomplete is
INCONCLUSIVE, never a pass or a loss. Agreement is not accuracy, and one model on one card cannot make `--fast` the
default; that needs the wider runs after 0.8.

**MoE block** (`modal_moe08.py`): on one locked configuration (the pilot's command, text-only, 64 users, the held-out
lines), the control as vLLM runs it, which must log its default-MoE-config fallback; the sibling card's shipped
table (G1); a table tuned here for the missing shapes, with its whole 10 minutes (G2); then the better
of the two that vLLM is shown to have loaded, on valid labels/s, if it beat the control by more than 2%, against a
fresh control in a random order. PASS:
the finalist held in the fresh pair. FAIL: no table helped, or the fresh pair did not hold. INCONCLUSIVE: no
fallback, no load evidence or no time, each with its reason. It never feeds the `--fast` claim.

## What it costs

[Modal list prices](https://modal.com/pricing), checked 17 December 2026, per second: $0.000942 for the RTX PRO 6000,
$0.0000131 per physical core, $0.00000222 per GiB of RAM. `0.000942 + 10 x 0.0000131 + 128 x 0.00000222 =
$0.00135716` a second.

| Run | Cap | GPU | CPU | RAM | Compute at the cap |
|---|---:|---:|---:|---:|---:|
| Base pilot | 8,100 s (135 min) | $7.6302 | $1.0611 | $2.3017 | **$10.99** |
| MoE block | 2,820 s (47 min) | $2.6564 | $0.3694 | $0.8013 | **$3.83** |
| Both | 182 min | | | | **$14.82** |
| CPU fetch before each run (2 cores, 8 GiB) | 1,800 s cap | | $0.0472 | $0.0320 | $0.08 each |
| **Both, with their fetches** | | | | | **$14.98** |

The base pilot's 135 minutes: setup 10, the two searches 30 and 15 plus 4 minutes each of rigtune's own overhead,
validation 68 and the watchdog's 45 s, 7,905 of 8,100 s. The MoE block's 47: setup 150 s, five trials of 400 s each
(a cold start every time, as the block starts from an empty rigtune home), 10 minutes of tuning and the 45 s grace,
2,795 of 2,820 s. Each run's clock starts in its container when the GPU function starts, as Modal's execution timeout
does, so queueing and container start-up never come out of it.

The fetch is `1,800 x (2 x 0.0000131 + 8 x 0.00000222) = $0.0791` at its cap; it usually ends in minutes.
The command prints the worst case beside the cap: the fetch at its cap plus the GPU run's 600 s start-up allowance,
which Modal does not count in the execution cap: `0.0791 + (8,100 + 600) x 0.00135716 =` **$11.89** for the base
pilot and `0.0791 + (2,820 + 600) x 0.00135716 =` **$4.72** for the MoE block, **$16.61** for both.

With the three 0.7 checks ($37.10, `GPU-0.7.md` on the 0.7 test branch), on the same worst-case basis as the lines
above, the session is **$53.71**: the 0.7 checks' $37.10 and the two 0.8 runs' $16.61, their start-up allowances
included. At the caps alone it is $52.08 ($51.92 for the GPU runs and $0.16 for the two fetches). Image builds,
storage, transfer, the 0.7 checks' own start-up and any refused restart after a preemption (about $0.81 each) are on
top, so a cap does not guarantee the invoice: a $57 budget leaves about $3.29 (6.1%) above the worst case for them.

## How it stops

- **On its own:** the container has a hard execution timeout, zero retries and is single-use; an independent
  watchdog in the container stops the worker 45 seconds before the cap and saves what it has.
- **By hand:** the GPU run is detached, so closing the terminal does not stop it. `modal app list` shows it as
  `rigtune-08-pilot` or `rigtune-08-moe`; `modal app stop <app id>` stops it. Ctrl+C during the CPU fetch stops
  before any GPU starts.
- A GPU run that only starts more than an hour after it was submitted (a long queue, say) does nothing: it writes
  why to its `summary.json` and stops, since nobody is waiting for it. Submit it again when you are.
- A preemption or crash never runs the pilot twice. Modal may start a preempted run's input again whatever the
  retry setting says; the restarted container finds the run's `summary.json`, which the first one writes and commits
  within seconds of starting, and stops without doing anything. That refused restart still pays its container
  start-up, up to 600 s, about **$0.81** each time.
- **Running the command again never pays twice:** before anything starts, `--execute` lists the running Modal apps
  (`modal app list`, no cost) and refuses while a run of the same kind is still going (`rigtune-08-pilot` for the
  base pilot, `rigtune-08-moe` for the MoE block; one of each may run at once), or when the list cannot be read. Any failure after the launch began prints how to stop a run that may have started.

## What comes back

Each run prints a folder under the Modal volume `rigtune-triton-cache`, `runs/08-pilot-<id>` or `runs/08-moe-<id>`.
Fetch it with `modal volume get rigtune-triton-cache runs/08-pilot-<id> .` and read:

- `fetch.json`: what the CPU fetch did (READY, or why the GPU was never started).
- `summary.json`: PASS, FAIL or INCONCLUSIVE and one line per claim; `result.json`: everything measured, including
  every reap after an engine (`reaps`); `progress.json`: the last stage reached, kept even when the container was
  killed.
- Base pilot: `pick-default.json` and `pick-fast.json` (the frozen picks, hashes in the result),
  `search-default.log`, `search-fast.log`, each search's rigtune home (profiles, ledgers, engine logs, no kernel
  caches), and `engine-logs/` for the startup controls and validation launches.
- MoE block: each trial's row, with the tables vLLM reported loading or falling back from, and `engine-logs/`.

Everything is copied through a scrubber that removes the token, account names and credential-shaped strings; the
report lines (`prompts/`), rigtune's `kernel-cache` and model weights are never copied. A file that could not be read
whole when the run ended (cut short by the kill, say) is left out and named in `snapshot-skipped.json`, rather than
failing the run.

## Before anything paid

`--execute` checks on this machine that the model's Hub revision is still the pinned one and refuses otherwise; the
CPU fetch checks again, and so does setup. The report dataset is pinned too
(`4e21184e01ae8017e2c036e180fe5e541fef60a0`).

## Not verified until it runs

The engine's real start-up and MoE log lines on this card, the Hub and dataset downloads in the container, vLLM's
behaviour with `--language-model-only` on Gemma 4 under load, the GSM8K and agreement passes against a live engine,
and every number above other than the costs.
