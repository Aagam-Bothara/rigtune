# rigtune Hub

Share and reuse measured serving picks on the Hugging Face Hub (`rigtune pull`, `rigtune push`, `rigtune search`).

> **Status (not yet proven on live infrastructure):** All hub code and security defenses are verified
> by unit tests against an in-memory `FakeHub` and a mocked `HfApi`. Nothing in this document has
> been run against the live Hugging Face Hub or measured on real GPUs yet.

## Repository layout

Picks live in standard Hugging Face **dataset** repositories (`repo_type="dataset"`), one repository
per publisher and model (for example `alice/rigtune-qwen3-8b`):

```text
owner/rigtune-qwen3-8b/
├── README.md          # YAML frontmatter tags (<= 15) + human-readable table
├── index.json         # Lightweight summary of every tag in the repo (<= 256 KiB)
└── picks/
    ├── a100-vllm.json # Canonical schema-1 HubEntry (<= 64 KiB)
    └── h200-sglang.json
```

All three files are updated together in one atomic commit (`HfApi.create_commit`). Repositories are
created **private by default** (`--public` is required to publish publicly).

## Reference grammar

- `owner/name` (no `:tag`, no `@commit`): a model id to search for on the Hub.
- `owner/repo:tag`: a specific pick tag from a dataset repository.
- `owner/repo@<40-char-sha>` or `owner/repo:tag@<40-char-sha>`: an immutable commit-pinned pick.

## Entry schema (`SCHEMA = 1`) and privacy

`pack(profile, title="")` builds an immutable `HubEntry` from an explicit **allow-list** of fields
on `Profile`. Machine-local and private fields never enter the JSON:

- Local file paths (`hf_path`, `gguf_paths`, `spec_paths`, `file:` prompt paths)
- Hostnames, GPU UUIDs, error tracebacks, or environment tokens
- `Config.extra` arbitrary flags (forbidden in both `pack()` and `parse()`)
- `--trust-remote-code` profiles (refused by `pack()`)
- Disaggregated prefill/decode profiles (refused in schema 1)
- NVML power/clock limits (`power_limit_w`, `sm_clock_mhz`)

Before uploading, `push` prints the exact canonical JSON bytes and target visibility (`PRIVATE` or
`PUBLIC`) and asks for explicit confirmation.

## Security model

Every file pulled from the Hub is treated as hostile input:

1. **No arbitrary engine flags:** `Config.extra` is forbidden; `config_of()` always returns `extra={}`.
2. **Pinned commits everywhere:** `pull()` resolves a 40-character commit SHA before downloading any
   file (preventing TOCTOU swaps on floating `main`) and records the downloaded bytes' `sha256`.
   Entries with a second-model speculative drafter (`draft`, `eagle3`, `assist`, `dflash`, `dspark`)
   must pin its 40-character `spec_revision`; `pins_of(entry)` returns every repo -> commit pin.
3. **Third-party draft refusal:** A pick naming a second-model drafter whose owner is neither the
   target model's owner nor listed in `rigtune.speculative` (`candidates_for` / `eagle3_heads_for`)
   is refused unless the user passes `--allow-third-party-draft`.
4. **Strict parsing:** Size caps enforced before download and before parsing (`64 KiB` entry,
   `256 KiB` index), duplicate JSON keys rejected, `NaN`/`Infinity` rejected, deep nesting rejected,
   unknown fields rejected (`extra="forbid"`), and ASCII control characters / Unicode BiDi overrides
   rejected.
5. **Terminal safety:** Every Hub-supplied string is escaped with `rich.markup.escape` (or printed
   as plain `Text`) before reaching the terminal.
6. **Anti-spoofing & anti-spam:** `search()` verifies `entry.model.id` inside each parsed JSON
   (ignoring tag-spoofed repos), caps repositories per author, never ranks by self-reported `tok/s`,
   and displays metrics explicitly as *"reported by `<author>`"*.
7. **Always measure locally:** `rigtune` treats a pulled pick as a candidate to re-measure on the
   user's own GPU before serving, never as trusted truth.

## Hardware and engine fit (`fit()`)

`fit(entry, hw, versions, *, allow_third_party_draft=False)` returns `Fit(level, reasons)` where
`level` is `"same"`, `"close"`, or `"no"`:

- Delegates precision (`supported_quants`), KV-cache dtype (`kv_dtypes`), known failures
  (`known_failure`), and kernel rules (`kernels_refusal`) directly to rigtune's own backend classes.
- Compares engine library versions (`torch`, `transformers`, `tokenizers`, `flashinfer`) using
  `rigtune.cache.LIBRARY_MATCH`.
- Refuses entries requiring `dcp > 1` or `attn_dp > 1` with a clear error while `Config` does not
  carry those fields.

## CLI commands

```bash
# Search public picks for a model (ranked for local hardware)
rigtune hub search Qwen/Qwen3-8B

# Pull the best-fitting pick for a model or an exact commit-pinned pick
rigtune hub pull Qwen/Qwen3-8B
rigtune hub pull alice/rigtune-qwen3-8b:a100-vllm
rigtune hub pull alice/rigtune-qwen3-8b:a100-vllm@<40-char-sha>

# Preview and push a local measured profile (private by default)
rigtune hub push alice/rigtune-qwen3-8b:a100-vllm --profile ./profile.json
rigtune hub push alice/rigtune-qwen3-8b:a100-vllm --model Qwen/Qwen3-8B --public
```
