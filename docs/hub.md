# rigtune Hub

Share and reuse measured serving picks on the Hugging Face Hub (`rigtune pull`, `rigtune push`, `rigtune search`).

> **Status (not yet proven on live infrastructure):** All hub code and security defenses are verified
> by unit tests against an in-memory `FakeHub` and a signature-checked mock of `HfApi`. Nothing in
> this document has been run against the live Hugging Face Hub or measured on real GPUs yet.

## Repository layout

Picks live in standard Hugging Face **dataset** repositories (`repo_type="dataset"`), one repository
per publisher and model (for example `alice/rigtune-qwen3-8b`):

```text
owner/rigtune-qwen3-8b/
├── README.md          # YAML frontmatter tags (<= 15) + escaped Markdown summary table
├── index.json         # Summary of every tag in the repo (<= 256 KiB, <= 200 picks)
└── picks/
    ├── a100-vllm.json # Canonical schema-1 HubEntry (<= 64 KiB)
    └── h200-sglang.json
```

All three files are updated together in one atomic commit (`HfApi.create_commit` with
`parent_commit` optimistic concurrency). Repositories are created **private by default**
(`--public` is required to publish publicly). Pushing checks the repository's real visibility on
the Hub first and refuses a mismatch (e.g. pushing privately to an existing public repository, or
pushing `--public` to an existing private repository). Pushing also refuses existing dataset
repositories that hold unrelated files without a rigtune `index.json`.

## Reference grammar

- `owner/name` (no `:tag`, no `@commit`): a model id to search for on the Hub.
- `owner/repo:tag`: a specific pick tag from a dataset repository.
- `owner/repo@<40-char-sha>` or `owner/repo:tag@<40-char-sha>`: an immutable commit-pinned pick.

`rigtune pull` prints full 40-character commit SHAs so every printed reference can be copied back
into `rigtune pull` verbatim.

## Entry schema (`SCHEMA = 1`) and privacy

`pack(profile, title="")` builds an immutable `HubEntry` from an explicit **allow-list** of fields
on `Profile`. Every field on `Config` is either carried explicitly (including `gmu_before_spec`,
`kv_tier`, `kernels`, `text_only`, `tp`, `prefix_cache`, `prefill_budget`, `spec_decode`,
`spec_head_quant`) or refused explicitly:

- Local model paths (including relative directories matching `owner/name` via `pairing.is_local`)
  are refused.
- Non-bundled workload names (including `file-<stem>-<digest>`) and non-bundled eval-set names are
  replaced with `"custom"` / `"custom-sessions"` so private file names never leak into `picks/`,
  `index.json`, or `README.md`.
- Hostnames, GPU UUIDs, local cache paths, error tracebacks, and environment tokens never enter the
  entry.
- `Config.extra` arbitrary flags (including `llamacpp-cpu` `extra["threads"]` in schema 1),
  `--trust-remote-code` profiles, disaggregated prefill/decode profiles, NVML `power_limit_w` /
  `sm_clock_mhz` locks, and external pre-quantized weight repositories (`hf_paths` for AWQ/GPTQ/W8A8)
  are refused by `pack()`.
- Metrics are read strictly from `by_concurrency[served_concurrency]` (never mixing another
  concurrency's `tok_s`), and accuracy is attached only for an exact `Config.key()` match.
- Custom goals (`objective="custom"`) and a checkpoint's own DSpark head (`dspark:<k>`) are
  supported cleanly.

Before uploading, `push` builds all files (`picks/<tag>.json`, `index.json`, `README.md`), prints
the target visibility and exact bytes of every file, requires interactive confirmation (there is no
`--yes` bypass), and uploads those exact bytes.

## Security model

Every file pulled from the Hub is treated as hostile input:

1. **No arbitrary engine flags:** `Config.extra` is forbidden; `config_of()` always returns
   `extra={}`. Kernel values starting with `-` (e.g. `attn=--trust-remote-code`) are refused.
2. **Pinned commits verified on `main`:** `pull()` resolves a 40-character commit SHA before
   downloading any file (preventing TOCTOU swaps on floating `main`), verifies that every pinned
   model and draft commit in `pins_of(entry)` is in that repository's `main` branch history
   (`HfApi.list_repo_commits`), and writes the exact verified bytes when `--output` is passed so
   the saved file's `sha256` matches the printed digest.
3. **Third-party draft refusal:** A pick naming a second-model drafter whose owner is neither the
   target model's owner nor listed in `rigtune.speculative` (`candidates_for` / `eagle3_heads_for`)
   is refused unless the user passes `--allow-third-party-draft`.
4. **Strict parsing:** Size caps are enforced both before download (`get_paths_info`) and after
   reading from disk (`64 KiB` entry, `256 KiB` index); duplicate JSON keys, `NaN`/`Infinity`, deep
   nesting, unknown fields (`extra="forbid"`), non-ASCII/invalid dates, lone surrogates, C0/C1
   control chars, format/BiDi chars, and line/paragraph separators (`Cc`, `Cf`, `Cs`, `Zl`, `Zp`)
   are all rejected. Validation errors escape echoed keys and text with `ascii()` / safe escaping.
5. **Terminal & Markdown safety:** Every Hub-supplied string and error message is escaped with
   `rich.markup.escape` (or printed as plain `Text`) before reaching the terminal; generated
   `README.md` table cells escape backslashes, HTML brackets, Markdown links, pipes, and backticks.
6. **Anti-spoofing & anti-spam:** `search()` queries `HfApi.list_datasets(filter=...)`, verifies
   `entry.model.id` inside each parsed JSON, counts every attempted repository (including invalid
   ones) against the per-author cap (`3` repos, `12` downloads per author), enforces hard search
   caps (`30` repos, `60` downloads, `4 MiB` total bytes), isolates bad repositories so one hostile
   entry never aborts a search, never ranks by self-reported `tok/s`, and labels every metric as
   *"reported by `<author>`"*.
7. **Always measure locally:** `rigtune` treats a pulled pick as a candidate to re-measure on the
   user's own GPU before serving, never as trusted truth.

## Hardware and engine fit (`fit()`)

`fit(entry, hw, versions, *, allow_third_party_draft=False)` returns `Fit(level, reasons)` where
`level` is `"same"`, `"close"`, or `"no"`:

- Requires `hardware.gpu_count == tp * replicas` for GPU engines (and `0` for CPU engines).
- Checks **every** local GPU used by the pick (vendor, compute capability, VRAM, model name,
  backend capabilities), so mixed-GPU machines (e.g. A100 + A40) are never marked `"same"`.
- Defers VRAM size differences to `"close"` rather than guessing an OOM cutoff, so rigtune's real
  memory planner decides exact fit on pull.
- Delegates precision (`supported_quants`), KV-cache dtype (`kv_dtypes`), speculative method rules
  (`speculative.vllm_config` / `sglang_config`), kernel keys and rules (`kernels.VLLM_KEYS` /
  `SGLANG_KEYS` / `kernels_refusal`), KV-tier checks (`parse_kv_tier`, host RAM reserve,
  `tier_disk_refusal`, `kvtier.refusal`, `disk_tier_budget`), and known failures (`known_failure`)
  directly to rigtune's own backend modules.
- Compares engine library versions (`torch`, `transformers`, `tokenizers`, `flashinfer`) using
  `rigtune.cache.LIBRARY_MATCH`.
- Refuses entries requiring `dcp > 1` or `attn_dp > 1` until `Config` supports them.

## CLI commands

```bash
# Search public picks for a model (ranked for local hardware)
rigtune hub search Qwen/Qwen3-8B

# Pull the best-fitting pick for a model or an exact commit-pinned pick
rigtune hub pull Qwen/Qwen3-8B
rigtune hub pull alice/rigtune-qwen3-8b:a100-vllm
rigtune hub pull alice/rigtune-qwen3-8b:a100-vllm@<40-char-sha>

# Preview all files and push a local measured profile (private by default; always confirms)
rigtune hub push alice/rigtune-qwen3-8b:a100-vllm --profile ./profile.json
rigtune hub push alice/rigtune-qwen3-8b:a100-vllm --model Qwen/Qwen3-8B --public
```
