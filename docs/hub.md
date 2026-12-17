# rigtune Hub

Share and reuse measured serving picks on the Hugging Face Hub (`rigtune.hub`: search, pull, and push).

> **Status (not yet proven on live infrastructure):** All hub code and security defenses are verified
> by unit tests against an in-memory `FakeHub` and a signature-checked mock of `HfApi`. Nothing in
> this document has been run against the live Hugging Face Hub or measured on real GPUs yet, `rigtune pull`'s
> measuring included.

## Repository layout

Picks live in standard Hugging Face **dataset** repositories (`repo_type="dataset"`), one repository
per publisher and model (for example `alice/rigtune-qwen3-8b`):

```text
owner/rigtune-qwen3-8b/
├── README.md          # YAML frontmatter tags (<= 15) + escaped Markdown summary table
├── index.json         # Summary of every tag in the repo (<= 512 KiB, <= 200 picks)
└── picks/
    ├── a100-vllm.json # Canonical schema-1 HubEntry (<= 64 KiB)
    └── h200-sglang.json
```

All three files are updated together in one atomic commit (`HfApi.create_commit` with
`parent_commit` optimistic concurrency, including on a first push). Repositories are created
**private by default** (`--public` is required to publish publicly). Pushing checks the repository's
real visibility both before the preview and again right after `create_repo`, refusing a mismatch
(including a visibility flip during confirmation) and refusing existing dataset repositories that
hold unrelated files without a rigtune `index.json`.

## Reference grammar

- `owner/name` (no `:tag`, no `@commit`): a model id to search for on the Hub.
- `owner/repo:tag`: a specific pick tag from a dataset repository.
- `owner/repo@<40-char-sha>` or `owner/repo:tag@<40-char-sha>`: an immutable commit-pinned pick.

`pull` prints full 40-character commit SHAs without line wrapping (`soft_wrap=True`), so long
printed references do not break mid-hash at 80 columns and can be copied back into `pull` verbatim.

## Entry schema (`SCHEMA = 1`) and privacy

`pack(profile, title="")` builds an immutable `HubEntry` from an explicit **allow-list** of fields
on `Profile`. Every field on `Config` is either carried explicitly (including `gmu_before_spec`,
`kv_tier`, `kernels`, `text_only`, `tp`, `prefix_cache`, `prefill_budget`, `spec_decode`,
`spec_head_quant`) or refused explicitly:

- Every shared pick requires a pinned 40-character `model_revision` (in both `pack()` and `parse()`),
  so local models (including relative paths such as `models/acme-finetune`, from any working
  directory) and unpinned checkpoints are refused.
- Non-bundled workload names (including `file-<stem>-<digest>`) and non-bundled eval-set names are
  replaced with `"custom"` / `"custom-sessions"` so private file names never leak into `picks/`,
  `index.json`, or `README.md`.
- Hostnames, GPU UUIDs, local cache paths, error tracebacks, and environment tokens never enter the
  entry.
- `Config.extra` arbitrary flags (including `llamacpp-cpu` `extra["threads"]` in schema 1),
  `--trust-remote-code` profiles, disaggregated prefill/decode profiles, mixed-GPU multi-GPU
  profiles (e.g. A100 + A40), NVML `power_limit_w` / `sm_clock_mhz` locks, external pre-quantized
  weight repositories (`awq`, `gptq`, `w8a8`, `hf_paths`), and external/unpinned llama.cpp GGUFs
  (`gguf_paths`, `draft_paths`) are refused in schema 1.
- Metrics (including `suspect` and `client_bound`) are read strictly from
  `by_concurrency[served_concurrency]` when per-concurrency metrics exist (preserving trial-level
  `spec_acceptance` when absent per-level), and accuracy is attached only for an exact
  `Config.key()` match.
- Custom goals (`objective="custom"`) and a checkpoint's own DSpark head (`dspark:<k>`) are
  supported cleanly.

Before uploading, `push` builds all files (`picks/<tag>.json`, `index.json`, `README.md`), prints
the target visibility, warns when overwriting an existing tag or dropping missing/invalid tags via
`--drop-unreadable` (with the reason printed beside each dropped tag), prints the exact bytes of
every file, requires interactive confirmation (there is no `--yes` bypass), and uploads those exact
bytes. Existing picks are never dropped silently, and `--drop-unreadable` only drops picks that are
missing on the Hub or read and invalid at schema 1 — transient download errors tell the user to try
again and newer-schema entries tell the user to update rigtune (neither can be dropped). If a first
push fails after `create_repo` runs, the error notes that nothing was uploaded and an empty
repository may have been left on the Hub.

## Security model

Every file pulled from the Hub is treated as hostile input:

1. **No arbitrary engine flags:** `Config.extra` is forbidden; `config_of()` always returns
   `extra={}`. Kernel values starting with `-` (e.g. `attn=--trust-remote-code`) and out-of-bounds
   integer kernel settings (`cgmax`/`cgpmax`/`tcmax`/`cgsizes` > `65536`, `O` > `3`) are refused.
2. **Every commit pin verified on `main`:** `pull()` resolves a 40-character commit SHA before
   downloading any file (preventing TOCTOU swaps on floating `main`), verifies explicit `@<sha>`
   dataset commits against the pick repository's `main` branch history (skipping redundant history
   fetches when the commit was just resolved directly from `main`), requires non-null 40-character
   commits for the target model and every second-model drafter (refusing conflicting commits for
   the same repository), checks each against that repository's `main` branch history (caching each
   repository's history for the whole pull and capping paginated history reads at 10 pages / 500
   commits), tries every collected candidate during `pull OWNER/MODEL` (not capped at `search`'s
   20-row display limit) while ignoring transient network errors and dropping a publisher after 3
   invalid/unpinned picks (reporting which picks were passed over and why), and writes the exact
   verified bytes when `--output` is passed so the saved file's `sha256` matches the printed
   digest.
3. **Third-party draft refusal:** A pick naming a second-model drafter whose owner is neither the
   target model's owner nor listed in `rigtune.speculative` (`candidates_for` / `eagle3_heads_for`)
   is refused unless the user passes `--allow-third-party-draft`.
4. **Strict parsing:** Size caps are enforced both before download (`get_paths_info`) and after
   reading from disk (`64 KiB` entry, `128 KiB` index during `search`, `512 KiB` index on `push`
   and direct `@<sha>` pull); duplicate JSON keys, `NaN`/`Infinity`, deep nesting, unknown fields
   (`extra="forbid"`), non-ASCII/invalid dates, lone surrogates, C0/C1 control chars, format/BiDi
   chars, and line/paragraph separators (`Cc`, `Cf`, `Cs`, `Zl`, `Zp`) are all rejected.
   Validation errors escape and shorten echoed keys and text.
5. **Terminal & Markdown safety:** Every Hub-supplied string, fit reason, and error message is
   escaped with `rich.markup.escape` (or printed as plain `Text`) before reaching the terminal;
   generated `README.md` table cells escape backslashes, HTML brackets, Markdown links, pipes, and
   backticks.
6. **Fair anti-spam search & attribution:** `search()` queries `HfApi.list_datasets(filter=...)`
   (including a GPU-tagged query when local hardware has a GPU), interleaves repositories
   round-robin across publishers (`<= 3` repos/author), reads `index.json` first (`<= 128 KiB` per
   index during search) and uses its GPU, engine, and engine-version metadata to choose which
   `picks/<tag>.json` files to download round-robin across publishers (`<= 12` downloads/author,
   `<= 60` repos scanned, `<= 120` downloads, separate byte budgets of `2 MiB` for indexes / `2 MiB`
   for picks and `256 KiB` per publisher for each), isolates bad repositories without confusing
   oversized/invalid files with network errors (reporting partial download errors in `search` and
   unreachable Hub when all downloads fail), never ranks by self-reported `tok/s`, and reports when
   a search was cut short by any cap (including per-publisher caps and passed-over `pull` errors).
   `search` prints a footer stating that all metrics are self-reported by each publisher, and
   `pull` attributes metrics explicitly as *"reported by `<author>`"*.
7. **Always measure locally:** `rigtune` treats a pulled pick as a candidate to re-measure on the
   user's own GPU before serving, never as trusted truth.

## Hardware and engine fit (`fit()`)

`fit(entry, hw, versions, *, allow_third_party_draft=False)` returns `Fit(level, reasons)` where
`level` is `"same"`, `"close"`, or `"no"`:

- Requires `hardware.gpu_count == tp * replicas` for GPU engines (and `0` for CPU engines).
- Checks **every** local GPU used by the pick (vendor, compute capability, VRAM, model name,
  backend capabilities), so mixed-GPU machines (e.g. A100 + A40) are never marked `"same"`.
- Defers realistic VRAM differences — and large paged `ctx * batch` footprints on vLLM/SGLang —
  to `"close"` so rigtune's memory planner decides exact fit on pull, while refusing impossible
  up-front `ctx * batch` allocations on llama.cpp and ranking matching GPU + VRAM picks ahead of
  higher-download picks from other GPUs.
- Never labels `llamacpp-*` GGUF picks as `"same"` in schema 1: returns `"close"` with a warning
  that llama.cpp resolves GGUF weights locally and they may differ from the measured GGUF file.
- Delegates precision (`supported_quants`), KV-cache dtype (`kv_dtypes`), speculative method rules
  (`speculative.vllm_config` / `sglang_config`, including refusing checkpoint's own `dspark` on
  vLLM `<= 0.34`), kernel keys and rules (`kernels.VLLM_KEYS` / `SGLANG_KEYS` / `vllm_refusal` /
  `kernels_refusal`), KV-tier checks (`parse_kv_tier`, refusing `tp > 1` on both vLLM and SGLang,
  `prefix_cache=False` on SGLang, and disk tier across multiple replica engines, while multiplying
  the tier's host RAM plus `tier_host_reserve` by replica engine count and checking
  `tier_disk_refusal`, `kvtier.refusal`, and `disk_tier_budget`), and known failures
  (`known_failure`) directly to rigtune's own backend modules.
- Compares engine library versions (`torch`, `transformers`, `tokenizers`, `flashinfer`) using
  `rigtune.cache.LIBRARY_MATCH`.
- Refuses a `dcp` or `attn_dp` split the engine cannot run; pulling checks it again with the model at hand.

## Commands

```bash
rigtune search Qwen/Qwen3-8B                                  # published picks, the best fit for this machine first
rigtune pull Qwen/Qwen3-8B --check-only                       # could the best match run here? Starts nothing
rigtune pull alice/rigtune-qwen3-8b:a100-vllm --against "vllm serve Qwen/Qwen3-8B --max-model-len 32768"
rigtune push alice/rigtune-qwen3-8b:a100-vllm --profile ./profile.json   # shows every byte, asks, private by default
```

`rigtune pull` never serves what it pulls. It:

1. resolves, downloads and checks the pick, and prints what it is, with the publisher's numbers marked as theirs;
2. reads the model and any draft at the pinned commits, and refuses, before any launch, what a launch here would meet:
   the engine's own refusals, the memory plan on each GPU, the RAM caches of all its engines together, DCP and
   attention DP, and the GPUs present. vLLM and SGLang queue what their cache cannot hold, so for them the plan asks for
   the weights and one request of the pick's full context. A llama.cpp pick is refused, since its GGUF file has no pinned
   commit, and so is a model the engine cannot run without the repository's own code, or one without safetensors
   weights. `--check-only` stops here;
3. downloads the weights (only the files the engines load) and measures the pick beside one rival: the command given with `--against`, or the engine's
   stock set-up. Both run on the same commit of the model and get the same prompts (`--workload`, `--workload-file`,
   and the limits `rigtune serve` takes), in turn, twice each (`--repeats`), through `rigtune compare`;
4. recommends the pick only if each of its runs met the limits and it was faster by more than the noise: the rule of
   `rigtune verdict`, with a bar of 2%. On more GPUs than the rival, it must be faster per GPU too. It is also
   recommended when the stock set-up did not run here at all, or the rival met the limits in no run, and the
   reason is said; if your own `--against` command did not run, nothing is recommended; a
   rival that failed only some of its runs settles nothing. The pick's answers must not have changed in length or begun
   to loop against the rival's, but they are not graded: `rigtune compare --check-answers` does that, and a weight or
   KV-cache precision lower than the rival's is named. Otherwise it says which was better and saves nothing, with exit
   status 1;
5. saves a pick that won as a profile of this machine, with what was measured here and the repository, commit and
   sha256 it came from, and prints the `rigtune serve MODEL --profile FILE` that serves it. It has a file name of its
   own in the profile cache, so it never replaces a calibrated profile, and `rigtune serve MODEL` alone never picks it.
   Commands that take a model's name (`explain`, `tradeoffs`, `bundle export`, `profiles --trace`, `ledger verify`)
   leave it out too: give its file. `bundle export` then says whose set-up it is.

The goal must be tokens per second (`throughput`, `balanced`, or `--optimise tok_s`), with any latency you need as a
limit.
