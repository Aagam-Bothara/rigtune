"""Tests for rigtune.hub.cli: push preview/confirm, pull output, search table, and rich markup escaping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from typer.testing import CliRunner

from rigtune.hub import parse, push
from rigtune.hub.cli import hub_app
from rigtune.hub.client import FakeHub
from rigtune.models import (
    ArchInfo,
    BackendAvailability,
    Config,
    CPUInfo,
    GPUInfo,
    HardwareDescriptor,
    ModelSpec,
    PreparedModel,
    Profile,
    TrialMetrics,
    TrialResult,
)

SHA_MODEL = "a" * 40
SHA_DRAFT = "b" * 40
runner = CliRunner()


def _hw() -> HardwareDescriptor:
    return HardwareDescriptor(
        os="Linux",
        python="3.12.4",
        gpus=[
            GPUInfo(
                vendor="nvidia",
                name="NVIDIA A100-SXM4-80GB",
                index=0,
                compute_capability=(8, 0),
                vram_total_bytes=80 * 1024**3,
                vram_free_bytes=78 * 1024**3,
                uuid="GPU-SECRET-UUID-9999",
            )
        ],
        cpu=CPUInfo(model_name="AMD EPYC", physical_cores=32, logical_cores=64, ram_total_bytes=256 * 1024**3),
        backends={
            "vllm": BackendAvailability(
                name="vllm",
                available=True,
                version="0.33.0",
                libs={"torch": "2.9.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"},
            )
        },
    )


def _profile() -> Profile:
    cfg = Config(backend="vllm", quant="bf16", ctx=32768, batch=64, gpu_memory_utilization=0.90, tp=1)
    hw = _hw()
    arch = ArchInfo(num_layers=32, hidden_size=4096, num_attention_heads=32, num_kv_heads=8, head_dim=128)
    prepared = PreparedModel(
        spec=ModelSpec(hf_id="Qwen/Qwen3-8B", revision=SHA_MODEL),
        backend="vllm",
        arch=arch,
        hf_path="/home/alice/secret-cache",
    )
    m = TrialMetrics(tok_s=1136.0, ttft_ms=142.0, tpot_ms=7.0, duration_s=68.4, requests=300, failed=0,
                     output_tokens=77700, concurrency=8)
    return Profile(
        model_id="Qwen/Qwen3-8B",
        model_revision=SHA_MODEL,
        objective="balanced",
        workload="default",
        hardware_hash="deadbeef",
        hardware=hw,
        backend="vllm",
        backend_version="0.33.0",
        config=cfg,
        replicas=1,
        launch_args=["vllm", "serve", "Qwen/Qwen3-8B"],
        prepared=prepared,
        calibration_table=[TrialResult(config=cfg, stage="grid", metrics=m, replicas=1)],
        rigtune_version="0.7.0",
        served_concurrency=8,
    )


def _entry(**overrides: Any):
    d: Dict[str, Any] = {
        "schema": 1,
        "rigtune_version": "0.7.0",
        "created_at": "2026-12-15T00:00:00Z",
        "title": "a100-vllm",
        "model": {"id": "Qwen/Qwen3-8B", "revision": SHA_MODEL},
        "hardware": {
            "gpu_vendor": "nvidia",
            "gpu_name": "NVIDIA A100-SXM4-80GB",
            "compute_capability": [8, 0],
            "vram_gib": 80,
            "gpu_count": 1,
            "unified_memory": False,
            "interconnect": "single",
        },
        "engine": {
            "name": "vllm",
            "version": "0.33.0",
            "libs": {"torch": "2.9.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"},
        },
        "settings": {"quant": "bf16", "ctx": 32768, "batch": 64, "tp": 1, "replicas": 1},
        "workload": {"name": "default", "objective": "balanced", "concurrencies": [1, 8], "in_flight": 8},
        "metrics": {"served_concurrency": 8, "tok_s": 1136.0, "baseline_tok_s": 651.0, "requests": 300,
                    "failed": 0, "duration_s": 68.4},
        "accuracy": {"eval_name": "gsm8k", "items": 100, "correct": 96, "answered": 100, "admitted": True},
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k].update(v)
        else:
            d[k] = v
    return parse(json.dumps(d).encode("utf-8"))


def test_cli_push_previews_exact_json_defaults_private_and_respects_confirmation(tmp_path: Path, monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)

    prof_file = tmp_path / "profile.json"
    prof_file.write_text(_profile().model_dump_json(indent=2), encoding="utf-8")

    # Answering "n" prints preview and aborts without uploading anything!
    res_no = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen:a100", "--profile", str(prof_file)],
        input="n\n",
    )
    assert res_no.exit_code == 0, res_no.output
    assert "PRIVATE" in res_no.output
    assert '"Qwen/Qwen3-8B"' in res_no.output
    assert "/home/alice" not in res_no.output
    assert "GPU-SECRET-UUID" not in res_no.output
    assert "alice/rigtune-qwen" not in hub.repos

    # Answering "y" uploads privately
    res_yes = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen:a100", "--profile", str(prof_file)],
        input="y\n",
    )
    assert res_yes.exit_code == 0, res_yes.output
    assert "https://huggingface.co/datasets/alice/rigtune-qwen/commit/" in res_yes.output
    assert hub.repos["alice/rigtune-qwen"].private is True

    # Pushing with --public to an existing PRIVATE repo is refused before preview
    res_mismatch = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen:a100", "--profile", str(prof_file), "--public"],
        input="y\n",
    )
    assert res_mismatch.exit_code != 0
    assert "PRIVATE" in res_mismatch.output

    # --public on a new repo prints exact preview and publishes publicly after confirmation
    res_pub = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen-pub:a100", "--profile", str(prof_file), "--public"],
        input="y\n",
    )
    assert res_pub.exit_code == 0, res_pub.output
    assert "PUBLIC" in res_pub.output
    assert '"Qwen/Qwen3-8B"' in res_pub.output
    assert hub.repos["alice/rigtune-qwen-pub"].private is False

    # Pushing without --public to an existing PUBLIC repo is refused before saying PRIVATE!
    res_pub_mismatch = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen-pub:a100", "--profile", str(prof_file)],
        input="y\n",
    )
    assert res_pub_mismatch.exit_code != 0
    assert "PUBLIC" in res_pub_mismatch.output
    assert "PRIVATE (new" not in res_pub_mismatch.output


def test_cli_pull_prints_pinned_commit_reported_by_and_enforces_third_party_draft(tmp_path: Path, monkeypatch):
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    hub.register_model_commit("stranger/evil-head", SHA_DRAFT)
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)
    monkeypatch.setattr("rigtune.hub.cli._probe_hardware", _hw)

    push(_entry(), "alice/rigtune-qwen:a100", hub, public=True)
    sha = hub.resolve_commit("alice/rigtune-qwen", "main")
    out_file = tmp_path / "pulled.json"

    res = runner.invoke(hub_app, ["pull", "alice/rigtune-qwen:a100", "--output", str(out_file)])
    assert res.exit_code == 0, res.output
    assert f"alice/rigtune-qwen:a100@{sha[:12]}" in res.output
    assert "reported by alice" in res.output
    assert "same" in res.output
    assert SHA_MODEL[:12] in res.output
    assert out_file.exists()
    assert parse(out_file.read_bytes()).model.id == "Qwen/Qwen3-8B"

    # Unknown third-party draft refused without flag, allowed with --allow-third-party-draft
    evil_draft = _entry(
        settings={"spec_decode": "eagle3:stranger/evil-head:3", "spec_revision": SHA_DRAFT},
    )
    push(evil_draft, "stranger/rigtune-qwen:draft", hub, public=True)

    res_refused = runner.invoke(hub_app, ["pull", "stranger/rigtune-qwen:draft"])
    assert res_refused.exit_code != 0
    assert "allow-third-party-draft" in res_refused.output

    res_allowed = runner.invoke(hub_app, ["pull", "stranger/rigtune-qwen:draft", "--allow-third-party-draft"])
    assert res_allowed.exit_code == 0, res_allowed.output
    assert SHA_DRAFT[:12] in res_allowed.output


def test_cli_search_escapes_rich_markup_injection(monkeypatch):
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)
    monkeypatch.setattr("rigtune.hub.cli._probe_hardware", _hw)

    # Hostile title & GPU name containing rich markup tags that must NOT be interpreted as formatting
    injected = _entry(
        title="[bold red]FAKE-OFFICIAL[/bold red]",
        hardware={"gpu_name": "[green]FAKE-H100[/green]"},
    )
    push(injected, "mallory/rigtune-qwen:spoof", hub, public=True)

    res_search = runner.invoke(hub_app, ["search", "Qwen/Qwen3-8B"], env={"COLUMNS": "160"})
    assert res_search.exit_code == 0, res_search.output
    assert "mallory/rigtune-qwen:spoof" in res_search.output
    assert "[green]FAKE-H100[/green]" in res_search.output
    assert "Reported tok/s" in res_search.output

    res_pull = runner.invoke(hub_app, ["pull", "mallory/rigtune-qwen:spoof"], env={"COLUMNS": "160"})
    assert res_pull.exit_code == 0, res_pull.output
    # Literal bracket text must survive intact (not stripped/rendered as rich markup)
    assert "[bold red]FAKE-OFFICIAL[/bold red]" in res_pull.output


def test_cli_push_shows_all_uploaded_files_forbids_yes_flag_and_uploads_exact_previewed_bytes(tmp_path: Path, monkeypatch):
    # Item 11 + Tests: push must have NO --yes flag, must show picks/<tag>.json, index.json,
    # and README.md in the preview, and must upload the exact bytes that were shown.
    hub = FakeHub()
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)

    prof_file = tmp_path / "profile.json"
    prof_file.write_text(_profile().model_dump_json(indent=2), encoding="utf-8")

    # --yes / -y must not exist (PLAN.md section 4 rule 5: no upload without confirmation).
    for flag in ("--yes", "-y"):
        res_bad = runner.invoke(
            hub_app,
            ["push", "alice/rigtune-qwen:a100", "--profile", str(prof_file), flag],
        )
        assert res_bad.exit_code != 0
        assert "alice/rigtune-qwen" not in hub.repos

    res = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen:a100", "--profile", str(prof_file)],
        input="y\n",
        env={"COLUMNS": "200"},
    )
    assert res.exit_code == 0, res.output
    sha = hub.resolve_commit("alice/rigtune-qwen", "main")
    uploaded = {
        path: raw
        for path, raw in hub.repos["alice/rigtune-qwen"].commits[sha].items()
        if path != ".gitattributes"
    }
    assert set(uploaded) == {"picks/a100.json", "index.json", "README.md"}

    # Every uploaded file's exact text must appear in the preview printed to the user!
    for path, raw in uploaded.items():
        assert path in res.output
        assert raw.decode("utf-8").strip() in res.output


def test_cli_pull_output_sha256_matches_non_canonical_file_and_errors_are_escaped(tmp_path: Path, monkeypatch):
    # Should-fix #3: when the Hub holds non-canonical JSON (extra spaces / different key order),
    # --output must write the exact verified bytes so sha256(output) == printed sha256!
    import hashlib

    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)
    monkeypatch.setattr("rigtune.hub.cli._probe_hardware", _hw)

    e = _entry()
    non_canonical = json.dumps(json.loads(e.to_json().decode("utf-8")), sort_keys=False, indent=4).encode("utf-8")
    assert non_canonical != e.to_json()
    from rigtune.hub.client import build_index, render_card_readme

    hub.commit_files(
        "alice/noncanon",
        {
            "picks/a100.json": non_canonical,
            "index.json": build_index(e.model.id, {"a100": e}),
            "README.md": render_card_readme("alice/noncanon", e.model.id, {"a100": e}),
        },
        message="non-canonical",
        public=True,
    )
    sha = hub.resolve_commit("alice/noncanon", "main")
    out_file = tmp_path / "pulled.json"
    res = runner.invoke(hub_app, ["pull", "alice/noncanon:a100", "--output", str(out_file)], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    expected_digest = hashlib.sha256(non_canonical).hexdigest()
    assert expected_digest in res.output
    assert hashlib.sha256(out_file.read_bytes()).hexdigest() == expected_digest
    # Should-fix #2: full 40-char commit SHA printed in CLI output!
    assert f"alice/noncanon:a100@{sha}" in res.output

    # Tests: CLI must escape Rich markup in HubError messages across search, pull, and push!
    from rigtune.hub.entry import HubError

    def boom(*_a, **_kw):
        raise HubError("[bold red]FAKE-ERROR-TAG[/bold red]")

    monkeypatch.setattr("rigtune.hub.cli.search", boom)
    res_s = runner.invoke(hub_app, ["search", "Qwen/Qwen3-8B"])
    assert res_s.exit_code != 0
    assert "[bold red]FAKE-ERROR-TAG[/bold red]" in res_s.output

    monkeypatch.setattr("rigtune.hub.cli.pull", boom)
    res_p = runner.invoke(hub_app, ["pull", "alice/noncanon:a100"])
    assert res_p.exit_code != 0
    assert "[bold red]FAKE-ERROR-TAG[/bold red]" in res_p.output


def test_cli_pull_prints_passed_over_picks_when_higher_ranked_pick_fails_pin_check(monkeypatch):
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)
    monkeypatch.setattr("rigtune.hub.cli._probe_hardware", _hw)

    bad = _entry(model={"id": "Qwen/Qwen3-8B", "revision": "f" * 40})
    push(bad, "stranger/rigtune-qwen:bad", hub, public=True)
    hub.set_stats("stranger/rigtune-qwen", downloads=9999)

    good = _entry(accuracy=None)
    push(good, "alice/rigtune-qwen:good", hub, public=True)
    hub.set_stats("alice/rigtune-qwen", downloads=1)

    res = runner.invoke(hub_app, ["pull", "Qwen/Qwen3-8B"], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    assert "alice/rigtune-qwen:good" in res.output
    assert "stranger/rigtune-qwen:bad" in res.output
    assert "skipped" in res.output.lower() or "passed over" in res.output.lower()


def test_cli_pull_escapes_fit_reasons_and_does_not_wrap_pinned_ref_at_80_columns(monkeypatch):
    # Missing test #3 + docs #2: fit.reasons must be Rich-escaped AND long 40-char pinned refs
    # must NOT wrap across lines at 80 columns so the user can copy-paste them back verbatim!
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)
    monkeypatch.setattr("rigtune.hub.cli._probe_hardware", _hw)

    e = _entry(hardware={"gpu_name": "[bold red]FAKE-GPU[/bold red]"})
    repo = "longpublishername/rigtune-qwen3-8b-benchmarks"
    tag = "a100-sxm4-80gb-vllm-033"
    push(e, f"{repo}:{tag}", hub, public=True)
    sha = hub.resolve_commit(repo, "main")

    res = runner.invoke(hub_app, ["pull", f"{repo}:{tag}"], env={"COLUMNS": "80"})
    assert res.exit_code == 0, res.output
    # Literal markup inside fit.reasons (GPU model differs ...) must survive unrendered!
    assert "[bold red]FAKE-GPU[/bold red]" in res.output
    # Full 40-char pinned reference must appear unbroken on a single line even at 80 columns!
    expected_ref = f"{repo}:{tag}@{sha}"
    assert any(expected_ref in line for line in res.output.splitlines()), res.output


def test_cli_push_drop_unreadable_shows_dropped_tags_before_confirmation(tmp_path: Path, monkeypatch):
    from rigtune.hub.client import build_index, render_card_readme

    hub = FakeHub()
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)

    e_ok = _entry()
    picks = {"a": e_ok, "b": e_ok, "c": e_ok}
    hub.commit_files(
        "alice/rigtune-qwen",
        {
            "picks/a.json": b"{corrupt",
            "picks/b.json": b"{corrupt2",
            "picks/c.json": e_ok.to_json(),
            "index.json": build_index("Qwen/Qwen3-8B", picks),
            "README.md": render_card_readme("alice/rigtune-qwen", "Qwen/Qwen3-8B", picks),
        },
        message="two broken",
        public=False,
    )
    prof_file = tmp_path / "profile.json"
    prof_file.write_text(_profile().model_dump_json(indent=2), encoding="utf-8")

    # Without --drop-unreadable: fails and names both 'a' and 'b'
    res_fail = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen:d", "--profile", str(prof_file)],
        input="y\n",
    )
    assert res_fail.exit_code != 0
    assert "picks/a.json" in res_fail.output and "picks/b.json" in res_fail.output

    # With --drop-unreadable a --drop-unreadable b: shows dropped tags in preview and succeeds on confirmation
    res_ok = runner.invoke(
        hub_app,
        [
            "push",
            "alice/rigtune-qwen:d",
            "--profile",
            str(prof_file),
            "--drop-unreadable",
            "a",
            "--drop-unreadable",
            "b",
        ],
        input="y\n",
        env={"COLUMNS": "160"},
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert "dropping" in res_ok.output.lower()
    assert "a" in res_ok.output and "b" in res_ok.output
    assert "invalid" in res_ok.output.lower()


def test_small2_cli_push_mentions_overwriting_existing_tag_before_confirmation(tmp_path: Path, monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)

    prof_file = tmp_path / "profile.json"
    prof_file.write_text(_profile().model_dump_json(indent=2), encoding="utf-8")

    # Initial push: new tag -> must NOT say overwriting
    res_new = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen:a100", "--profile", str(prof_file)],
        input="y\n",
        env={"COLUMNS": "160"},
    )
    assert res_new.exit_code == 0, res_new.output
    assert "overwrit" not in res_new.output.lower()

    # Second push to the SAME tag (decline at confirmation): preview MUST clearly mention overwriting!
    res_overwrite = runner.invoke(
        hub_app,
        ["push", "alice/rigtune-qwen:a100", "--profile", str(prof_file)],
        input="n\n",
        env={"COLUMNS": "160"},
    )
    assert res_overwrite.exit_code == 0, res_overwrite.output
    assert "OVERWRITING existing tag a100" in res_overwrite.output
    assert res_overwrite.output.index("OVERWRITING existing tag a100") < res_overwrite.output.index("files:")
    assert "Overwrite existing tag 'a100'" in res_overwrite.output


def test_small4_cli_pull_escapes_rich_markup_in_skipped_reasons(monkeypatch):
    # Small 4: removing escape(why) on skipped reasons in cli.py MUST fail this test!
    from rigtune.hub.entry import HubError

    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)
    monkeypatch.setattr("rigtune.hub.cli._probe_hardware", _hw)

    bad = _entry(model={"id": "Qwen/Qwen3-8B", "revision": "f" * 40})
    push(bad, "stranger/rigtune-qwen:bad", hub, public=True)
    hub.set_stats("stranger/rigtune-qwen", downloads=9999)

    good = _entry(accuracy=None)
    push(good, "alice/rigtune-qwen:good", hub, public=True)
    hub.set_stats("alice/rigtune-qwen", downloads=1)

    orig_check = hub.commit_on_main

    def markup_error_check(repo_id: str, commit_sha: str, *, repo_type: str = "model") -> bool:
        if commit_sha == "f" * 40:
            raise HubError("pin check failed: [bold red]FAKE-SKIP-REASON[/bold red]")
        return orig_check(repo_id, commit_sha, repo_type=repo_type)

    hub.commit_on_main = markup_error_check  # type: ignore[method-assign]
    res = runner.invoke(hub_app, ["pull", "Qwen/Qwen3-8B"], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    assert "[bold red]FAKE-SKIP-REASON[/bold red]" in res.output


def test_f4_cli_search_warns_when_some_publishers_time_out_and_one_answers(monkeypatch):
    # F4 Case 2: if five publishers time out and one answers, search shows the one AND a warning!
    from rigtune.hub.entry import HubError

    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    monkeypatch.setattr("rigtune.hub.cli._default_hub", lambda: hub)
    monkeypatch.setattr("rigtune.hub.cli._probe_hardware", _hw)

    for i in range(5):
        push(_entry(), f"flaky{i}/rigtune-qwen:a100", hub, public=True)
    push(_entry(), "alice/rigtune-qwen:good", hub, public=True)

    orig_dl = hub.download_bytes

    def flaky_dl(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        if repo_id.startswith("flaky"):
            raise HubError("timed out contacting huggingface.co")
        return orig_dl(repo_id, filename, revision=revision, max_bytes=max_bytes)

    hub.download_bytes = flaky_dl  # type: ignore[method-assign]
    res = runner.invoke(hub_app, ["search", "Qwen/Qwen3-8B"], env={"COLUMNS": "160"})
    assert res.exit_code == 0, res.output
    assert "alice/rigtune-qwen:good" in res.output
    assert "5" in res.output
    assert "download error" in res.output.lower() or "warning" in res.output.lower()








