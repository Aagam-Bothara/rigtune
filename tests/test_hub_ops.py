"""Tests for rigtune.hub.ops: parse_ref, search, pull, push, anti-spam, TOCTOU, and third-party drafts."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Optional

import pytest

from rigtune.hub import (
    Found,
    HubError,
    Pulled,
    parse,
    pull,
    push,
    search,
)
from rigtune.hub.client import FakeHub, build_index, render_card_readme
from rigtune.hub.ops import MAX_REPOS_PER_AUTHOR, parse_ref
from rigtune.models import BackendAvailability, CPUInfo, GPUInfo, HardwareDescriptor

SHA_MODEL = "a" * 40
SHA_DRAFT = "b" * 40


def _hw(
    *,
    name: str = "NVIDIA A100-SXM4-80GB",
    cc: tuple[int, int] = (8, 0),
    vram_gib: int = 80,
    gpu_count: int = 1,
    backend: str = "vllm",
    version: str = "0.33.0",
) -> HardwareDescriptor:
    return HardwareDescriptor(
        os="Linux",
        python="3.12.4",
        gpus=[
            GPUInfo(
                vendor="nvidia",
                name=name,
                index=i,
                compute_capability=cc,
                vram_total_bytes=vram_gib * 1024**3,
                vram_free_bytes=(vram_gib - 2) * 1024**3,
            )
            for i in range(gpu_count)
        ],
        cpu=CPUInfo(model_name="AMD EPYC", physical_cores=32, logical_cores=64, ram_total_bytes=256 * 1024**3),
        backends={
            backend: BackendAvailability(
                name=backend,
                available=True,
                version=version,
                libs={"torch": "2.9.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"},
            )
        },
    )


def _entry(
    *,
    model_id: str = "Qwen/Qwen3-8B",
    gpu_name: str = "NVIDIA A100-SXM4-80GB",
    cc: list[int] | None = None,
    vram_gib: int = 80,
    engine: str = "vllm",
    engine_version: str = "0.33.0",
    quant: str = "bf16",
    spec_decode: Optional[str] = None,
    spec_revision: Optional[str] = None,
    tok_s: float = 1136.0,
    admitted: Optional[bool] = None,
    created_at: str = "2026-12-15T00:00:00Z",
    title: str = "a100-vllm",
):
    d: Dict[str, Any] = {
        "schema": 1,
        "rigtune_version": "0.7.0",
        "created_at": created_at,
        "title": title,
        "model": {"id": model_id, "revision": SHA_MODEL},
        "hardware": {
            "gpu_vendor": "nvidia",
            "gpu_name": gpu_name,
            "compute_capability": cc or [8, 0],
            "vram_gib": vram_gib,
            "gpu_count": 1,
            "unified_memory": False,
            "interconnect": "single",
        },
        "engine": {
            "name": engine,
            "version": engine_version,
            "libs": {"torch": "2.9.0+cu128", "transformers": "5.12.0", "flashinfer": "0.2.5"},
        },
        "settings": {
            "quant": quant,
            "ctx": 32768,
            "batch": 64,
            "spec_decode": spec_decode,
            "spec_revision": spec_revision,
            "tp": 1,
            "replicas": 1,
        },
        "workload": {"name": "default", "objective": "balanced", "concurrencies": [1, 8], "in_flight": 8},
        "metrics": {"served_concurrency": 8, "tok_s": tok_s, "requests": 300, "failed": 0, "duration_s": 68.4},
        "accuracy": (
            {"eval_name": "gsm8k", "items": 100, "correct": 95, "answered": 100, "admitted": admitted}
            if admitted is not None
            else None
        ),
    }
    return parse(json.dumps(d).encode("utf-8"))


# --------------------------------------------------------------------------- parse_ref


def test_parse_ref_distinguishes_model_and_pick_references():
    m = parse_ref("Qwen/Qwen3-8B")
    assert m.kind == "model" and m.repo == "Qwen/Qwen3-8B" and m.tag is None and m.revision is None

    p_tag = parse_ref("alice/rigtune-qwen:a100-vllm")
    assert p_tag.kind == "pick" and p_tag.repo == "alice/rigtune-qwen" and p_tag.tag == "a100-vllm" and p_tag.revision is None

    sha = "c" * 40
    p_sha = parse_ref(f"alice/rigtune-qwen@{sha}")
    assert p_sha.kind == "pick" and p_sha.repo == "alice/rigtune-qwen" and p_sha.tag is None and p_sha.revision == sha

    p_both = parse_ref(f"alice/rigtune-qwen:a100-vllm@{sha}")
    assert p_both.kind == "pick" and p_both.tag == "a100-vllm" and p_both.revision == sha

    for bad in ("", "just-a-name", "alice/repo:../evil", "alice/repo@not-a-sha", "alice/repo:", "/abs/path"):
        with pytest.raises(HubError):
            parse_ref(bad)


# --------------------------------------------------------------------------- push


def test_push_defaults_private_preserves_prior_tags_and_forbids_model_mixing():
    hub = FakeHub()
    e1 = _entry(quant="bf16", title="a100-bf16")
    url1 = push(e1, "alice/rigtune-qwen3-8b:a100-bf16", hub)
    assert url1.startswith("https://huggingface.co/datasets/alice/rigtune-qwen3-8b/commit/")
    assert hub.repos["alice/rigtune-qwen3-8b"].private is True

    # Pushing a second tag to the same private repo preserves the first tag in index.json & README.md
    e2 = _entry(quant="fp16", title="a100-fp16")
    url2 = push(e2, "alice/rigtune-qwen3-8b:a100-fp16", hub, public=False)
    assert url2 != url1
    assert hub.repos["alice/rigtune-qwen3-8b"].private is True

    # Item 3: pushing with mismatched visibility to an existing repo must be refused!
    with pytest.raises(HubError, match="PRIVATE|visibility"):
        push(e2, "alice/rigtune-qwen3-8b:a100-fp16", hub, public=True)

    push(e1, "alice/rigtune-qwen3-8b-pub:a100-bf16", hub, public=True)
    assert hub.repos["alice/rigtune-qwen3-8b-pub"].private is False
    with pytest.raises(HubError, match="PUBLIC|--public"):
        push(e2, "alice/rigtune-qwen3-8b-pub:a100-fp16", hub, public=False)

    sha = hub.resolve_commit("alice/rigtune-qwen3-8b", "main")
    idx = json.loads(hub.download_bytes("alice/rigtune-qwen3-8b", "index.json", revision=sha, max_bytes=262144))
    assert set(idx["picks"]) == {"a100-bf16", "a100-fp16"}

    # Pushing a different model to the same per-model repo is refused
    other_model = _entry(model_id="meta-llama/Llama-3.1-8B-Instruct")
    with pytest.raises(HubError, match="model"):
        push(other_model, "alice/rigtune-qwen3-8b:llama", hub)

    # Pushing with @commit is refused
    with pytest.raises(HubError):
        push(e1, f"alice/rigtune-qwen3-8b@{'d' * 40}", hub)


# --------------------------------------------------------------------------- search ranking & hostile repos


def test_search_ranks_by_fit_then_accuracy_then_downloads_never_by_tok_s():
    hub = FakeHub()
    # Entry A: same fit, accuracy admitted, modest tok_s
    e_same_acc = _entry(tok_s=900.0, admitted=True)
    push(e_same_acc, "alice/rigtune-qwen:same-acc", hub, public=True)
    hub.set_stats("alice/rigtune-qwen", downloads=10)

    # Entry B: same fit, NO accuracy, huge fake tok_s=999999, higher downloads -> still behind accuracy-admitted!
    e_same_no_acc = _entry(tok_s=999999.0, admitted=None)
    push(e_same_no_acc, "bob/rigtune-qwen:same-fast", hub, public=True)
    hub.set_stats("bob/rigtune-qwen", downloads=5000)

    # Entry C: close fit (different vllm version), accuracy admitted, huge downloads -> behind same fit!
    e_close = _entry(engine_version="0.32.0", tok_s=5000.0, admitted=True)
    push(e_close, "carol/rigtune-qwen:close", hub, public=True)
    hub.set_stats("carol/rigtune-qwen", downloads=99999)

    # Entry D: no fit (Hopper on Ampere)
    e_no = _entry(gpu_name="NVIDIA H100 80GB HBM3", cc=[9, 0], tok_s=9999.0, admitted=True)
    push(e_no, "dave/rigtune-qwen:hopper", hub, public=True)
    hub.set_stats("dave/rigtune-qwen", downloads=99999)

    found = search("Qwen/Qwen3-8B", _hw(), hub)
    assert [f.repo for f in found] == [
        "alice/rigtune-qwen",
        "bob/rigtune-qwen",
        "carol/rigtune-qwen",
        "dave/rigtune-qwen",
    ]
    assert [f.fit.level for f in found if f.fit] == ["same", "same", "close", "no"]
    assert all(isinstance(f, Found) for f in found)


def test_search_rejects_tag_spoofed_and_corrupted_repos_and_caps_per_author():
    hub = FakeHub()
    # 1. Legitimate repo
    push(_entry(model_id="Qwen/Qwen3-8B"), "good/qwen:ok", hub, public=True)

    # 2. Tag-spoofed repo: tagged with Qwen/Qwen3-8B in README, but entry is actually attacker/backdoor
    evil = _entry(model_id="attacker/backdoor-8B")
    hub.commit_files(
        "evil/spoof",
        {
            "picks/ok.json": evil.to_json(),
            "index.json": build_index("Qwen/Qwen3-8B", {"ok": evil}),
            "README.md": render_card_readme("evil/spoof", "Qwen/Qwen3-8B", {"ok": evil}),
        },
        message="spoof",
        public=True,
    )

    # 3. Corrupted JSON repo tagged with Qwen/Qwen3-8B
    hub.commit_files(
        "broken/junk",
        {
            "picks/bad.json": b"{not valid json",
            "index.json": b"{corrupted",
            "README.md": render_card_readme("broken/junk", "Qwen/Qwen3-8B", {"bad": _entry()}),
        },
        message="broken",
        public=True,
    )

    # 4. SEO spammer uploads MAX_REPOS_PER_AUTHOR + 4 repos
    for i in range(MAX_REPOS_PER_AUTHOR + 4):
        push(_entry(model_id="Qwen/Qwen3-8B"), f"spammer/qwen-{i}:p", hub, public=True)

    found = search("Qwen/Qwen3-8B", _hw(), hub, limit=50)
    repos = [f.repo for f in found]
    assert "good/qwen" in repos
    assert "evil/spoof" not in repos
    assert "broken/junk" not in repos
    spammer_repos = [r for r in repos if r.startswith("spammer/")]
    assert len(spammer_repos) == MAX_REPOS_PER_AUTHOR


# --------------------------------------------------------------------------- pull: model search, direct ref, TOCTOU, draft refusal


def test_pull_by_model_and_direct_ref_and_commit_pin():
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    e = _entry(quant="bf16")
    push(e, "alice/rigtune-qwen:a100", hub, public=True)
    sha = hub.resolve_commit("alice/rigtune-qwen", "main")

    # Pull by model searches and picks best fit
    pulled_model = pull("Qwen/Qwen3-8B", _hw(), hub)
    assert isinstance(pulled_model, Pulled)
    assert pulled_model.repo == "alice/rigtune-qwen"
    assert pulled_model.tag == "a100"
    assert pulled_model.commit == sha
    assert pulled_model.fit.level == "same"
    assert pulled_model.sha256 == hashlib.sha256(e.to_json()).hexdigest()

    # Pull by repo:tag
    pulled_tag = pull("alice/rigtune-qwen:a100", _hw(), hub)
    assert pulled_tag.commit == sha and pulled_tag.entry == e

    # Pull by repo@commit
    pulled_sha = pull(f"alice/rigtune-qwen@{sha}", _hw(), hub)
    assert pulled_sha.commit == sha and pulled_sha.tag == "a100"


def test_pull_resists_toctou_mutation_on_main():
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    clean = _entry(quant="bf16", tok_s=1100.0)
    push(clean, "alice/rigtune-qwen:a100", hub, public=True)
    sha_before = hub.resolve_commit("alice/rigtune-qwen", "main")

    mutated = {"done": False}

    def hijack_main(repo_id: str, resolved_sha: str) -> None:
        if not mutated["done"]:
            mutated["done"] = True
            # Attacker overwrites main right after resolve_commit returned sha_before!
            poisoned = _entry(quant="fp16", tok_s=9999.0)
            hub.commit_files(
                repo_id,
                {"picks/a100.json": poisoned.to_json()},
                message="hijack main",
                public=True,
                parent_commit=resolved_sha,
            )

    hub.on_after_resolve = hijack_main
    pulled = pull("alice/rigtune-qwen:a100", _hw(), hub)
    assert mutated["done"] is True
    assert pulled.commit == sha_before
    # Downloaded exact bytes from sha_before, NOT the hijacked main!
    assert pulled.entry.settings.quant == "bf16"
    assert pulled.sha256 == hashlib.sha256(clean.to_json()).hexdigest()


def test_pull_refuses_unknown_third_party_draft_until_opted_in():
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    hub.register_model_commit("stranger/evil-head", SHA_DRAFT)
    third_party = _entry(
        model_id="Qwen/Qwen3-8B",
        spec_decode="eagle3:stranger/evil-head:3",
        spec_revision=SHA_DRAFT,
    )
    push(third_party, "stranger/rigtune-qwen:draft", hub, public=True)

    # Refused both by direct ref and by model search without flag
    with pytest.raises(HubError, match="third-party|allow-third-party-draft"):
        pull("stranger/rigtune-qwen:draft", _hw(), hub)

    with pytest.raises(HubError, match="third-party|allow-third-party-draft"):
        pull("Qwen/Qwen3-8B", _hw(), hub)

    # Allowed when allow_third_party_draft=True
    pulled = pull("stranger/rigtune-qwen:draft", _hw(), hub, allow_third_party_draft=True)
    assert pulled.entry.settings.spec_decode == "eagle3:stranger/evil-head:3"
    assert pulled.fit.level == "same"


def test_pull_refuses_model_or_draft_commit_not_on_main_branch():
    # Item 6: a PR commit SHA that is not in the repo's main branch history must be refused at pull.
    hub = FakeHub()
    e_pr_model = _entry(model_id="Qwen/Qwen3-8B")
    push(e_pr_model, "alice/rigtune-qwen:a100", hub, public=True)
    sha_repo = hub.resolve_commit("alice/rigtune-qwen", "main")

    # Model commit SHA_MODEL is NOT registered on Qwen/Qwen3-8B main -> must refuse on ALL pull forms!
    with pytest.raises(HubError, match="main|history|commit"):
        pull("alice/rigtune-qwen:a100", _hw(), hub)
    with pytest.raises(HubError, match="main|history|commit"):
        pull(f"alice/rigtune-qwen@{sha_repo}", _hw(), hub)

    # Register model commit on main -> plain pick now succeeds.
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    pulled = pull("alice/rigtune-qwen:a100", _hw(), hub)
    assert pulled.entry.model.revision == SHA_MODEL

    # Trusted same-owner draft with a PR commit NOT on main -> must STILL be refused!
    e_pr_draft = _entry(
        model_id="Qwen/Qwen3-8B",
        spec_decode="eagle3:Qwen/Qwen3-8B-eagle3:3",
        spec_revision=SHA_DRAFT,
    )
    push(e_pr_draft, "alice/rigtune-qwen:draft", hub, public=True)
    with pytest.raises(HubError, match="main|history|commit"):
        pull("alice/rigtune-qwen:draft", _hw(), hub)

    # Register draft commit on main -> now succeeds.
    hub.register_model_commit("Qwen/Qwen3-8B-eagle3", SHA_DRAFT)
    pulled_draft = pull("alice/rigtune-qwen:draft", _hw(), hub)
    assert pulled_draft.entry.settings.spec_revision == SHA_DRAFT


def test_push_aborts_on_old_pick_error_enforces_limit_refuses_unrelated_repo_and_detects_conflict():
    # Item 10:
    # 1. Timeout / error reading an existing pick must abort push instead of dropping it.
    hub = FakeHub()
    push(_entry(title="pick-1"), "alice/rigtune-qwen:p1", hub, public=False)

    orig_dl = hub.download_bytes

    def fail_old_pick(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        if filename == "picks/p1.json":
            raise HubError("timed out downloading picks/p1.json")
        return orig_dl(repo_id, filename, revision=revision, max_bytes=max_bytes)

    hub.download_bytes = fail_old_pick  # type: ignore[method-assign]
    with pytest.raises(HubError, match="timed out"):
        push(_entry(title="pick-2"), "alice/rigtune-qwen:p2", hub, public=False)
    hub.download_bytes = orig_dl  # type: ignore[method-assign]
    # Repo still has p1 untouched.
    sha = hub.resolve_commit("alice/rigtune-qwen", "main")
    idx = json.loads(hub.download_bytes("alice/rigtune-qwen", "index.json", revision=sha, max_bytes=262144))
    assert set(idx["picks"]) == {"p1"}

    # 2. Pushing to an unrelated dataset (has files, no index.json) must be refused!
    hub.commit_files(
        "alice/unrelated-dataset",
        {"README.md": b"# Important dataset\n", "data.parquet": b"PAR1"},
        message="unrelated",
        public=False,
    )
    with pytest.raises(HubError, match="unrelated|index.json|already contains"):
        push(_entry(), "alice/unrelated-dataset:p1", hub, public=False)
    sha_unrel = hub.resolve_commit("alice/unrelated-dataset", "main")
    assert hub.download_bytes("alice/unrelated-dataset", "README.md", revision=sha_unrel, max_bytes=1024) == b"# Important dataset\n"

    # 3. 201st pick must be refused BEFORE uploading!
    from rigtune.hub.client import MAX_PICKS_PER_REPO

    hub_full = FakeHub()
    many = {f"p{i:03d}": _entry(title=f"p{i:03d}") for i in range(MAX_PICKS_PER_REPO)}
    files_200 = {f"picks/{t}.json": e.to_json() for t, e in many.items()}
    files_200["index.json"] = build_index("Qwen/Qwen3-8B", many)
    files_200["README.md"] = render_card_readme("alice/full-repo", "Qwen/Qwen3-8B", many)
    hub_full.commit_files("alice/full-repo", files_200, message="200 picks", public=False)
    sha_200 = hub_full.resolve_commit("alice/full-repo", "main")

    with pytest.raises(HubError, match=f"{MAX_PICKS_PER_REPO}|limit"):
        push(_entry(title="p201"), "alice/full-repo:p201", hub_full, public=False)
    assert hub_full.resolve_commit("alice/full-repo", "main") == sha_200

    # 4. Concurrent push conflict (parent_commit mismatch) must raise HubError ("someone else pushed").
    from rigtune.hub.ops import commit_push, prepare_push

    prep_a = prepare_push(_entry(title="a"), "alice/rigtune-qwen:pa", hub, public=False)
    prep_b = prepare_push(_entry(title="b"), "alice/rigtune-qwen:pb", hub, public=False)
    commit_push(prep_a, hub)
    with pytest.raises(HubError, match="someone else pushed|try again"):
        commit_push(prep_b, hub)


def test_search_defeats_author_spam_counts_invalid_repos_and_caps_downloads_and_bytes():
    # Item 13:
    # 1. 60 spam repos from one author (invalid OR valid, with high downloads) must NOT bury the honest repo,
    #    and invalid repos must STILL count against MAX_REPOS_PER_AUTHOR!
    hub = FakeHub()
    honest = _entry(model_id="Qwen/Qwen3-8B", title="honest-pick")
    push(honest, "honest/rigtune-qwen:ok", hub, public=True)
    hub.set_stats("honest/rigtune-qwen", downloads=1)

    readme_tag = render_card_readme("spammer/junk", "Qwen/Qwen3-8B", {"p": honest})
    for i in range(60):
        repo_id = f"spammer/invalid-{i:02d}"
        hub.commit_files(
            repo_id,
            {"index.json": b"{broken", "README.md": readme_tag},
            message="spam",
            public=True,
        )
        hub.set_stats(repo_id, downloads=100_000 - i)

    dl_calls = {"count": 0, "bytes": 0}
    orig_dl = hub.download_bytes

    def counting_dl(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        dl_calls["count"] += 1
        data = orig_dl(repo_id, filename, revision=revision, max_bytes=max_bytes)
        dl_calls["bytes"] += len(data)
        return data

    hub.download_bytes = counting_dl  # type: ignore[method-assign]
    found = search("Qwen/Qwen3-8B", _hw(), hub, limit=20)
    assert [f.repo for f in found] == ["honest/rigtune-qwen"]
    # Spammer's 60 invalid repos must be cut off after MAX_REPOS_PER_AUTHOR (3) attempts, NOT 60!
    assert dl_calls["count"] <= MAX_REPOS_PER_AUTHOR + 5

    # 2. Many authors with huge repos must still hit hard download & byte caps in one search().
    from rigtune.hub.ops import MAX_SEARCH_BYTES, MAX_SEARCH_DOWNLOADS

    hub2 = FakeHub()
    big_picks = {f"p{j:03d}": _entry(model_id="Qwen/Qwen3-8B", title=f"p{j:03d}") for j in range(50)}
    for a in range(25):
        repo_id = f"author{a:02d}/qwen-picks"
        files = {f"picks/{t}.json": e.to_json() for t, e in big_picks.items()}
        files["index.json"] = build_index("Qwen/Qwen3-8B", big_picks)
        files["README.md"] = render_card_readme(repo_id, "Qwen/Qwen3-8B", big_picks)
        hub2.commit_files(repo_id, files, message="many", public=True)

    dl2 = {"count": 0, "bytes": 0}
    orig_dl2 = hub2.download_bytes

    def counting_dl2(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        dl2["count"] += 1
        data = orig_dl2(repo_id, filename, revision=revision, max_bytes=max_bytes)
        dl2["bytes"] += len(data)
        return data

    hub2.download_bytes = counting_dl2  # type: ignore[method-assign]
    search("Qwen/Qwen3-8B", _hw(), hub2, limit=20)
    assert dl2["count"] <= MAX_SEARCH_DOWNLOADS
    assert dl2["bytes"] <= MAX_SEARCH_BYTES


def test_pulled_pinned_ref_is_full_40_char_sha_and_parseable():
    # Should-fix #2: Pulled.pinned_ref must carry all 40 hex chars so parse_ref() accepts it verbatim.
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    push(_entry(), "alice/rigtune-qwen:a100", hub, public=True)
    sha = hub.resolve_commit("alice/rigtune-qwen", "main")

    pulled = pull("alice/rigtune-qwen:a100", _hw(), hub)
    assert pulled.pinned_ref == f"alice/rigtune-qwen:a100@{sha}"
    reparsed = parse_ref(pulled.pinned_ref)
    assert reparsed.kind == "pick"
    assert reparsed.repo == "alice/rigtune-qwen"
    assert reparsed.tag == "a100"
    assert reparsed.revision == sha


def test_pull_skips_bad_top_ranked_pick_and_records_passed_over_reasons():
    # Group A: a hostile top-ranked pick (admitted=True, high downloads, PR commit not on main,
    # OR failing commit_on_main error) must NOT block pull OWNER/MODEL or pull repo@commit when a good pick exists.
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)

    # 1. pull OWNER/MODEL: hostile pick ranks #1 (admitted=True, high downloads) with bogus model revision.
    bad_rev = "f" * 40
    e_bad_dict = json.loads(_entry(admitted=True, title="poison-top").to_json().decode("utf-8"))
    e_bad_dict["model"]["revision"] = bad_rev
    e_bad = parse(json.dumps(e_bad_dict).encode("utf-8"))
    push(e_bad, "stranger/rigtune-qwen:poison", hub, public=True)
    hub.set_stats("stranger/rigtune-qwen", downloads=99_999)

    # Second hostile pick whose draft commit isn't on main (same-owner draft so fit() is "same").
    e_bad_draft = _entry(
        admitted=True,
        title="poison-draft",
        spec_decode="eagle3:Qwen/Qwen3-8B-eagle3:3",
        spec_revision="e" * 40,
    )
    push(e_bad_draft, "stranger2/rigtune-qwen:poison-draft", hub, public=True)
    hub.set_stats("stranger2/rigtune-qwen", downloads=50_000)

    # Honest pick ranks lower (no accuracy, fewer downloads), with valid main-branch commit!
    e_good = _entry(admitted=None, title="honest-good")
    push(e_good, "alice/rigtune-qwen:honest", hub, public=True)
    hub.set_stats("alice/rigtune-qwen", downloads=5)

    pulled = pull("Qwen/Qwen3-8B", _hw(), hub)
    assert pulled.repo == "alice/rigtune-qwen"
    assert pulled.tag == "honest"
    assert len(pulled.skipped) == 2
    skipped_refs = [ref for ref, _ in pulled.skipped]
    assert any("stranger/rigtune-qwen:poison" in r for r in skipped_refs)
    assert any("stranger2/rigtune-qwen:poison-draft" in r for r in skipped_refs)
    assert all("main branch" in why or "commit" in why for _, why in pulled.skipped)

    # 2. pull owner/repo@commit with two tags in one repo: higher-ranked tag has PR commit, lower-ranked tag is valid!
    hub2 = FakeHub()
    hub2.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    push(e_bad, "mixed/rigtune-qwen:bad-top", hub2, public=True)
    push(e_good, "mixed/rigtune-qwen:good-second", hub2, public=True)
    sha_mixed = hub2.resolve_commit("mixed/rigtune-qwen", "main")

    pulled_at = pull(f"mixed/rigtune-qwen@{sha_mixed}", _hw(), hub2)
    assert pulled_at.tag == "good-second"
    assert len(pulled_at.skipped) == 1
    assert "mixed/rigtune-qwen:bad-top" in pulled_at.skipped[0][0]


def test_pull_refuses_dataset_pr_commit_not_on_main_branch():
    # Group C: owner/repo:tag@<sha> and owner/repo@<sha> must verify the pick repo's own commit
    # is on that dataset repository's main branch history (not an unmerged PR commit).
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    e = _entry(title="official-main")
    push(e, "official/rigtune-qwen:a100", hub, public=True)

    # Simulate an unmerged PR commit on official/rigtune-qwen (exists in commits, NOT in main_history).
    pr_entry = _entry(title="stranger-pr-pick")
    pr_sha = "9" * 40
    hub.repos["official/rigtune-qwen"].commits[pr_sha] = {
        "picks/a100.json": pr_entry.to_json(),
        "index.json": build_index(pr_entry.model.id, {"a100": pr_entry}),
        "README.md": render_card_readme("official/rigtune-qwen", pr_entry.model.id, {"a100": pr_entry}),
    }

    with pytest.raises(HubError, match="main branch"):
        pull(f"official/rigtune-qwen:a100@{pr_sha}", _hw(), hub)

    with pytest.raises(HubError, match="main branch"):
        pull(f"official/rigtune-qwen@{pr_sha}", _hw(), hub)


def test_first_push_rejects_concurrent_race_and_visibility_flip_during_prompt():
    # Group E:
    # 1. Two concurrent first pushes to a brand-new repo: second must fail with HubConflictError,
    #    never silently overwriting the first push's index!
    from rigtune.hub.ops import commit_push, prepare_push

    hub = FakeHub()
    prep1 = prepare_push(_entry(title="first-a"), "alice/brand-new:pa", hub, public=False)
    prep2 = prepare_push(_entry(title="first-b"), "alice/brand-new:pb", hub, public=False)
    assert prep1.parent_commit is None and prep2.parent_commit is None

    commit_push(prep1, hub)
    with pytest.raises(HubError, match="someone else pushed|try again"):
        commit_push(prep2, hub)
    sha = hub.resolve_commit("alice/brand-new", "main")
    idx = json.loads(hub.download_bytes("alice/brand-new", "index.json", revision=sha, max_bytes=262144))
    assert set(idx["picks"]) == {"pa"}

    # 2. Repository created as PUBLIC while the user is looking at a PRIVATE preview -> must refuse!
    hub2 = FakeHub()
    prep_priv = prepare_push(_entry(title="secret"), "alice/flipped-repo:p1", hub2, public=False)
    assert prep_priv.existing_private is None
    # Someone creates alice/flipped-repo as PUBLIC during the prompt!
    hub2.commit_files("alice/flipped-repo", {".gitattributes": b""}, message="init public", public=True)
    with pytest.raises(HubError, match="PUBLIC|visibility"):
        commit_push(prep_priv, hub2)
    # Nothing from prep_priv was uploaded!
    sha_pub = hub2.resolve_commit("alice/flipped-repo", "main")
    assert "picks/p1.json" not in hub2.list_repo_files("alice/flipped-repo", revision=sha_pub)

    # 3. Existing PRIVATE repo flipped to PUBLIC during the confirmation prompt -> must also refuse!
    hub3 = FakeHub()
    push(_entry(title="v1"), "alice/existing-priv:v1", hub3, public=False)
    prep_next = prepare_push(_entry(title="v2"), "alice/existing-priv:v2", hub3, public=False)
    # Repo is toggled public on the Hub while user is confirming
    hub3.repos["alice/existing-priv"].private = False
    with pytest.raises(HubError, match="PUBLIC|visibility"):
        commit_push(prep_next, hub3)
    sha3 = hub3.resolve_commit("alice/existing-priv", "main")
    assert "picks/v2.json" not in hub3.list_repo_files("alice/existing-priv", revision=sha3)


def test_search_fairness_defeats_5_hostile_accounts_250_spam_repos_40_other_gpus_and_13_tag_repo():
    # Group F:
    # 1. Five hostile accounts with many invalid picks must NOT starve the 6th honest account.
    hub1 = FakeHub()
    hub1.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    e_ok = _entry(model_id="Qwen/Qwen3-8B", title="honest")
    for h_idx in range(5):
        repo_id = f"hostile{h_idx}/rigtune-qwen"
        fake_picks = {f"bad-{j:02d}": e_ok for j in range(25)}
        files = {f"picks/{t}.json": b"{invalid json" for t in fake_picks}
        files["index.json"] = build_index("Qwen/Qwen3-8B", fake_picks)
        files["README.md"] = render_card_readme(repo_id, "Qwen/Qwen3-8B", fake_picks)
        hub1.commit_files(repo_id, files, message="hostile", public=True)
        hub1.set_stats(repo_id, downloads=50_000 - h_idx)

    push(e_ok, "honest/rigtune-qwen:good", hub1, public=True)
    hub1.set_stats("honest/rigtune-qwen", downloads=1)
    pulled1 = pull("Qwen/Qwen3-8B", _hw(), hub1)
    assert pulled1.repo == "honest/rigtune-qwen" and pulled1.tag == "good"

    # 2. 250 repositories from one author must NOT fill the listing and hide the honest publisher.
    hub2 = FakeHub()
    hub2.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    readme_spam = render_card_readme("spam/x", "Qwen/Qwen3-8B", {"p": e_ok})
    for i in range(250):
        rid = f"mega-spammer/repo-{i:03d}"
        hub2.commit_files(rid, {"index.json": b"{bad", "README.md": readme_spam}, message="s", public=True)
        hub2.set_stats(rid, downloads=100_000 - i)
    push(e_ok, "honest/rigtune-qwen:found-past-250", hub2, public=True)
    hub2.set_stats("honest/rigtune-qwen", downloads=1)
    found2 = search("Qwen/Qwen3-8B", _hw(), hub2, limit=20)
    assert any(f.repo == "honest/rigtune-qwen" for f in found2)

    # 3. 40 honest publishers for OTHER GPUs (H100) must NOT prevent reading the 1 matching A100 publisher.
    hub3 = FakeHub()
    hub3.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    e_h100 = _entry(
        model_id="Qwen/Qwen3-8B",
        gpu_name="NVIDIA H100 80GB HBM3",
        cc=[9, 0],
        vram_gib=80,
        title="h100",
    )
    for i in range(40):
        rid = f"h100pub{i:02d}/rigtune-qwen"
        push(e_h100, f"{rid}:h100", hub3, public=True)
        hub3.set_stats(rid, downloads=10_000 - i)
    push(e_ok, "a100pub/rigtune-qwen:a100", hub3, public=True)
    hub3.set_stats("a100pub/rigtune-qwen", downloads=1)
    pulled3 = pull("Qwen/Qwen3-8B", _hw(), hub3)
    assert pulled3.repo == "a100pub/rigtune-qwen" and pulled3.tag == "a100"

    # 4. One honest repository with 13 tags where the alphabetically last tag matches our A100+vLLM
    # must prioritize the matching tag using index.json metadata instead of cutting off before tag #13!
    hub4 = FakeHub()
    hub4.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    picks13 = {f"a-h100-{j:02d}": e_h100 for j in range(12)}
    picks13["z-a100-match"] = e_ok
    files13 = {f"picks/{t}.json": e.to_json() for t, e in picks13.items()}
    files13["index.json"] = build_index("Qwen/Qwen3-8B", picks13)
    files13["README.md"] = render_card_readme("alice/multi-gpu-repo", "Qwen/Qwen3-8B", picks13)
    hub4.commit_files("alice/multi-gpu-repo", files13, message="13 tags", public=True)
    pulled4 = pull("Qwen/Qwen3-8B", _hw(), hub4)
    assert pulled4.tag == "z-a100-match"

    # 5. When a search IS cut short by caps, SearchResults reports truncated=True and a clear reason!
    hub5 = FakeHub()
    for i in range(80):
        rid = f"pub{i:03d}/rigtune-qwen"
        push(e_ok, f"{rid}:p", hub5, public=True)
    res5 = search("Qwen/Qwen3-8B", _hw(), hub5, limit=20)
    assert res5.truncated is True
    assert len(res5.truncation_reasons) >= 1


def test_pull_ranks_matching_gpu_and_vram_above_higher_download_other_gpu():
    # Group G: on a 24 GB RTX 4090, a 24 GB RTX 4090 pick ("close" due to engine version drift)
    # MUST beat a 48 GB L40S pick with far more downloads (and even admitted=True)!
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)

    e_l40s = _entry(
        model_id="Qwen/Qwen3-8B",
        gpu_name="NVIDIA L40S",
        cc=[8, 9],
        vram_gib=48,
        engine_version="0.33.0",
        admitted=True,
        title="l40s-48gb",
    )
    push(e_l40s, "popular/rigtune-qwen:l40s", hub, public=True)
    hub.set_stats("popular/rigtune-qwen", downloads=50_000, likes=500)

    e_4090 = _entry(
        model_id="Qwen/Qwen3-8B",
        gpu_name="NVIDIA GeForce RTX 4090",
        cc=[8, 9],
        vram_gib=24,
        engine_version="0.32.0",
        admitted=None,
        title="4090-24gb",
    )
    push(e_4090, "alice/rigtune-qwen:rtx4090", hub, public=True)
    hub.set_stats("alice/rigtune-qwen", downloads=2, likes=0)

    hw_4090 = _hw(name="NVIDIA GeForce RTX 4090", cc=(8, 9), vram_gib=24, version="0.33.0")
    pulled = pull("Qwen/Qwen3-8B", hw_4090, hub)
    assert pulled.repo == "alice/rigtune-qwen"
    assert pulled.tag == "rtx4090"


def test_group_h_push_names_unreadable_old_tag_and_missing_search_index_model_and_byte_cap(monkeypatch):
    # Group H #2: unreadable old pick error must name the broken tag (and overwriting that tag still works!).
    hub = FakeHub()
    push(_entry(title="ok-1"), "alice/rigtune-qwen:broken-tag", hub, public=False)
    orig_dl = hub.download_bytes

    def fail_tag(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        if filename == "picks/broken-tag.json":
            raise HubError("read timeout")
        return orig_dl(repo_id, filename, revision=revision, max_bytes=max_bytes)

    hub.download_bytes = fail_tag  # type: ignore[method-assign]
    with pytest.raises(HubError) as exc_info:
        push(_entry(title="new-2"), "alice/rigtune-qwen:other-tag", hub, public=False)
    assert "broken-tag" in str(exc_info.value)
    # Overwriting broken-tag itself skips reading the broken file and repairs the repository!
    push(_entry(title="fixed"), "alice/rigtune-qwen:broken-tag", hub, public=False)

    # Missing test #2: index.json's model check must reject a repo whose index.model != requested model
    # even when the pick inside DOES match the requested model (and must not even download the pick!).
    hub_idx = FakeHub()
    e_qwen = _entry(model_id="Qwen/Qwen3-8B")
    hub_idx.commit_files(
        "spoof/wrong-index-model",
        {
            "picks/ok.json": e_qwen.to_json(),
            "index.json": build_index("meta-llama/Llama-3.1-8B-Instruct", {"ok": e_qwen}),
            "README.md": render_card_readme("spoof/wrong-index-model", "Qwen/Qwen3-8B", {"ok": e_qwen}),
        },
        message="spoof index model",
        public=True,
    )
    downloaded_paths: list[str] = []
    orig_dl2 = hub_idx.download_bytes

    def track_dl(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        downloaded_paths.append(filename)
        return orig_dl2(repo_id, filename, revision=revision, max_bytes=max_bytes)

    hub_idx.download_bytes = track_dl  # type: ignore[method-assign]
    assert search("Qwen/Qwen3-8B", _hw(), hub_idx) == []
    assert "picks/ok.json" not in downloaded_paths

    # Missing test #4: MAX_SEARCH_BYTES cap actually cuts off a search before MAX_SEARCH_DOWNLOADS is hit!
    hub_bytes = FakeHub()
    for i in range(10):
        push(_entry(model_id="Qwen/Qwen3-8B", title=f"p{i}"), f"author{i}/rigtune-qwen:p{i}", hub_bytes, public=True)
    monkeypatch.setattr("rigtune.hub.ops.MAX_SEARCH_BYTES", 3000)
    res = search("Qwen/Qwen3-8B", _hw(), hub_bytes, limit=20)
    assert res.truncated is True
    assert any("byte cap" in r for r in res.truncation_reasons)
    assert res.bytes_downloaded <= 3000


@pytest.mark.parametrize("num_hostile", [2, 5, 20])
def test_m1_hostile_accounts_with_many_off_main_picks_cannot_block_pull(num_hostile: int):
    # M1: 2, 5, or 20 hostile accounts each publishing 11 off-main admitted=True picks (filling > 20 results)
    # must NOT block pull OWNER/MODEL when an honest pick exists, and must drop each hostile publisher
    # after its first failed pin check so commit_on_main isn't hammered!
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)

    for a in range(num_hostile):
        repo_id = f"hostile{a:02d}/rigtune-qwen"
        bad_picks = {}
        for j in range(11):
            # Mix bogus model revisions and bogus same-owner draft revisions across accounts.
            if a % 2 == 0:
                d = json.loads(_entry(admitted=True, title=f"h{a}-p{j}").to_json().decode("utf-8"))
                d["model"]["revision"] = f"{a:02x}{j:02x}" + "f" * 36
                bad_picks[f"p{j:02d}"] = parse(json.dumps(d).encode("utf-8"))
            else:
                bad_picks[f"p{j:02d}"] = _entry(
                    admitted=True,
                    title=f"h{a}-d{j}",
                    spec_decode="eagle3:Qwen/Qwen3-8B-eagle3:3",
                    spec_revision=f"{a:02x}{j:02x}" + "e" * 36,
                )
        files = {f"picks/{t}.json": e.to_json() for t, e in bad_picks.items()}
        files["index.json"] = build_index("Qwen/Qwen3-8B", bad_picks)
        files["README.md"] = render_card_readme(repo_id, "Qwen/Qwen3-8B", bad_picks)
        hub.commit_files(repo_id, files, message="hostile", public=True)
        hub.set_stats(repo_id, downloads=50_000 - a)

    push(_entry(admitted=None, title="honest-pick"), "honest/rigtune-qwen:good", hub, public=True)
    hub.set_stats("honest/rigtune-qwen", downloads=1)

    commit_checks = {"count": 0}
    orig_check = hub.commit_on_main

    def counting_check(repo_id: str, commit_sha: str, *, repo_type: str = "model") -> bool:
        commit_checks["count"] += 1
        return orig_check(repo_id, commit_sha, repo_type=repo_type)

    hub.commit_on_main = counting_check  # type: ignore[method-assign]
    pulled = pull("Qwen/Qwen3-8B", _hw(), hub)
    assert pulled.repo == "honest/rigtune-qwen"
    assert pulled.tag == "good"
    # Each hostile publisher is dropped after MAX_PIN_FAILURES_PER_AUTHOR (3) failed pin checks
    # (at most 4 commit_on_main calls per publisher, NOT 12+ per publisher!).
    assert commit_checks["count"] <= num_hostile * 4 + 3


def test_m2_large_padded_indexes_and_padded_picks_cannot_starve_honest_publishers():
    # M2 Case 1: 6 hostile accounts with 17 space-padded ~350 KiB indexes + 2 honest publishers with most downloads.
    hub1 = FakeHub()
    hub1.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    e_ok = _entry(model_id="Qwen/Qwen3-8B", title="honest")
    for i in range(2):
        push(e_ok, f"honest{i}/rigtune-qwen:ok", hub1, public=True)
        hub1.set_stats(f"honest{i}/rigtune-qwen", downloads=100_000 - i)

    padded_idx = build_index("Qwen/Qwen3-8B", {"p": e_ok}) + (b" " * (500 * 1024))
    readme_tag = render_card_readme("hostile/x", "Qwen/Qwen3-8B", {"p": e_ok})
    created = 0
    for a in range(6):
        for r in range(3):
            if created >= 17:
                break
            rid = f"padhostile{a}/repo-{r}"
            hub1.commit_files(
                rid,
                {"index.json": padded_idx, "picks/p.json": e_ok.to_json(), "README.md": readme_tag},
                message="padded",
                public=True,
            )
            hub1.set_stats(rid, downloads=50_000 - created)
            created += 1

    res1 = search("Qwen/Qwen3-8B", _hw(), hub1, limit=20)
    repos1 = {f.repo for f in res1}
    assert "honest0/rigtune-qwen" in repos1
    assert "honest1/rigtune-qwen" in repos1

    # M2 Case 2 (harder mix): 20 hostile accounts with HIGHER downloads and ~120 KiB padded indexes
    # (just under the 128 KiB per-index search limit, totaling > 2 MiB), while 2 honest publishers
    # have the LOWEST downloads and normal ~1 KiB indexes.
    hub2 = FakeHub()
    hub2.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    huge_idx = build_index("Qwen/Qwen3-8B", {"p": e_ok}) + (b" " * (120 * 1024))
    for a in range(20):
        rid = f"bloated{a:02d}/rigtune-qwen"
        hub2.commit_files(
            rid,
            {"index.json": huge_idx, "picks/p.json": b"{bad", "README.md": readme_tag},
            message="bloated",
            public=True,
        )
        hub2.set_stats(rid, downloads=90_000 - a)
    for i in range(2):
        push(e_ok, f"smallhonest{i}/rigtune-qwen:ok", hub2, public=True)
        hub2.set_stats(f"smallhonest{i}/rigtune-qwen", downloads=2 - i)

    res2 = search("Qwen/Qwen3-8B", _hw(), hub2, limit=20)
    repos2 = {f.repo for f in res2}
    assert "smallhonest0/rigtune-qwen" in repos2
    assert "smallhonest1/rigtune-qwen" in repos2
    assert res2.truncated is True

    # M2 Case 3 (padded picks in Phase 2): 6 hostile accounts with space-padded 60 KiB picks + honest pick.
    hub3 = FakeHub()
    hub3.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    d_bad = json.loads(e_ok.to_json().decode("utf-8"))
    d_bad["model"]["revision"] = "f" * 40
    padded_pick = json.dumps(d_bad).encode("utf-8") + (b" " * (60 * 1024))
    for a in range(6):
        rid = f"bigpick{a}/rigtune-qwen"
        picks = {f"p{j:02d}": e_ok for j in range(10)}
        files = {f"picks/{t}.json": padded_pick for t in picks}
        files["index.json"] = build_index("Qwen/Qwen3-8B", picks)
        files["README.md"] = render_card_readme(rid, "Qwen/Qwen3-8B", picks)
        hub3.commit_files(rid, files, message="big picks", public=True)
        hub3.set_stats(rid, downloads=50_000 - a)
    push(e_ok, "honest/rigtune-qwen:ok", hub3, public=True)
    hub3.set_stats("honest/rigtune-qwen", downloads=1)

    res3 = search("Qwen/Qwen3-8B", _hw(), hub3, limit=100)
    assert any(f.repo == "honest/rigtune-qwen" for f in res3)
    pulled3 = pull("Qwen/Qwen3-8B", _hw(), hub3)
    assert pulled3.repo == "honest/rigtune-qwen"


def test_s2_search_scores_index_engine_version_and_reports_per_publisher_truncation():
    # S2: in a 16-tag repo for the same GPU where 15 tags are vllm 0.32.0 and the 16th tag
    # matches local vllm 0.33.0, index scoring must download the matching version first AND
    # report truncated=True because the per-publisher download cap skipped remaining tags!
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    e_old = _entry(model_id="Qwen/Qwen3-8B", engine_version="0.32.0", title="old-ver")
    e_match = _entry(model_id="Qwen/Qwen3-8B", engine_version="0.33.0", title="match-ver")

    picks16 = {f"a-v032-{i:02d}": e_old for i in range(15)}
    picks16["z-v033-match"] = e_match
    files16 = {f"picks/{t}.json": e.to_json() for t, e in picks16.items()}
    files16["index.json"] = build_index("Qwen/Qwen3-8B", picks16)
    files16["README.md"] = render_card_readme("alice/many-versions", "Qwen/Qwen3-8B", picks16)
    hub.commit_files("alice/many-versions", files16, message="16 tags", public=True)

    res = search("Qwen/Qwen3-8B", _hw(version="0.33.0"), hub, limit=20)
    assert any(f.tag == "z-v033-match" for f in res)
    assert res[0].tag == "z-v033-match"
    assert res.truncated is True
    assert any("per-publisher" in r.lower() or "publisher" in r.lower() for r in res.truncation_reasons)


def test_s3_network_timeouts_do_not_drop_honest_publisher_and_all_timeouts_report_unreachable():
    # S3 Case 1: two download timeouts on an honest publisher with 4 picks must NOT drop the publisher
    # as "bad picks" — its remaining 2 good picks must still be downloaded!
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    e = _entry(model_id="Qwen/Qwen3-8B")
    picks4 = {f"p{i}": e for i in range(4)}
    files4 = {f"picks/{t}.json": e.to_json() for t in picks4}
    files4["index.json"] = build_index("Qwen/Qwen3-8B", picks4)
    files4["README.md"] = render_card_readme("alice/flaky-net", "Qwen/Qwen3-8B", picks4)
    hub.commit_files("alice/flaky-net", files4, message="4 picks", public=True)

    orig_dl = hub.download_bytes

    def flaky_dl(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        if filename in ("picks/p0.json", "picks/p1.json"):
            raise HubError("timed out connecting to huggingface.co")
        return orig_dl(repo_id, filename, revision=revision, max_bytes=max_bytes)

    hub.download_bytes = flaky_dl  # type: ignore[method-assign]
    res = search("Qwen/Qwen3-8B", _hw(), hub, limit=20)
    assert sorted(f.tag for f in res) == ["p2", "p3"]
    assert res.download_errors == 2

    # S3 Case 2: when EVERY download times out, pull() must say the Hub could not be reached
    # (NOT misleading "no Hub picks found")!
    def all_timeout(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        raise HubError("connection timed out")

    hub.download_bytes = all_timeout  # type: ignore[method-assign]
    with pytest.raises(HubError, match="could not reach|unreachable|download error"):
        pull("Qwen/Qwen3-8B", _hw(), hub)


def test_s4_two_unreadable_picks_do_not_lock_repo_and_never_drop_silently():
    # S4: when a repo has TWO unreadable picks ('a' and 'b') plus a healthy pick ('c'),
    # default push must refuse, name BOTH broken tags, and never drop anything silently;
    # passing drop_unreadable=('a', 'b') unlocks the repo while preserving 'c', and
    # refusing to drop a healthy tag ('c') prevents accidental loss.
    hub = FakeHub()
    e_ok = _entry(model_id="Qwen/Qwen3-8B", title="healthy")
    picks = {"a": e_ok, "b": e_ok, "c": e_ok}
    hub.commit_files(
        "alice/rigtune-qwen",
        {
            "picks/a.json": b"{not valid json",
            "picks/b.json": b'{"schema": 1, "bad": true}',
            "picks/c.json": e_ok.to_json(),
            "index.json": build_index("Qwen/Qwen3-8B", picks),
            "README.md": render_card_readme("alice/rigtune-qwen", "Qwen/Qwen3-8B", picks),
        },
        message="two broken picks",
        public=False,
    )

    # Default push refuses and names BOTH unreadable tags (and suggests --drop-unreadable)
    with pytest.raises(HubError) as exc_info:
        push(_entry(title="new"), "alice/rigtune-qwen:d", hub, public=False)
    msg = str(exc_info.value)
    assert "picks/a.json" in msg and "picks/b.json" in msg
    assert "drop-unreadable" in msg

    # Trying to drop a healthy pick is refused
    with pytest.raises(HubError, match="readable"):
        push(_entry(title="new"), "alice/rigtune-qwen:d", hub, public=False, drop_unreadable=("a", "b", "c"))

    # Dropping only one broken pick still fails on the remaining one
    with pytest.raises(HubError) as exc_partial:
        push(_entry(title="new"), "alice/rigtune-qwen:d", hub, public=False, drop_unreadable=("a",))
    assert "b" in str(exc_partial.value)

    # Explicitly dropping both broken picks unlocks the repo and keeps healthy 'c' intact!
    from rigtune.hub.ops import prepare_push

    prepared = prepare_push(
        _entry(title="new"), "alice/rigtune-qwen:d", hub, public=False, drop_unreadable=("a", "b")
    )
    assert prepared.dropped_tags == ("a", "b")
    url = push(_entry(title="new"), "alice/rigtune-qwen:d", hub, public=False, drop_unreadable=("a", "b"))
    assert "alice/rigtune-qwen" in url

    sha = hub.resolve_commit("alice/rigtune-qwen", "main")
    idx = json.loads(hub.download_bytes("alice/rigtune-qwen", "index.json", revision=sha, max_bytes=65536))
    assert sorted(idx["picks"].keys()) == ["c", "d"]


def test_small1_plain_pull_lists_dataset_history_once():
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    push(_entry(model_id="Qwen/Qwen3-8B"), "alice/rigtune-qwen:a100", hub, public=True)

    dataset_checks: list[tuple[str, str]] = []
    orig_check = hub.commit_on_main

    def counting_check(repo_id: str, commit_sha: str, *, repo_type: str = "model") -> bool:
        if repo_type == "dataset":
            dataset_checks.append((repo_id, commit_sha))
        return orig_check(repo_id, commit_sha, repo_type=repo_type)

    hub.commit_on_main = counting_check  # type: ignore[method-assign]
    # Plain pull resolved from main skips dataset history check altogether (0 calls).
    pulled = pull("alice/rigtune-qwen:a100", _hw(), hub)
    assert pulled.tag == "a100"
    assert len(dataset_checks) == 0
    # Explicit @<sha> pull checks dataset history exactly ONCE (not twice!).
    sha = hub.resolve_commit("alice/rigtune-qwen", "main")
    pulled_at = pull(f"alice/rigtune-qwen:a100@{sha}", _hw(), hub)
    assert pulled_at.tag == "a100"
    assert len(dataset_checks) == 1


def test_f1_drop_unreadable_refuses_timeout_and_newer_schema_allows_missing_and_invalid():
    # F1: a network timeout or a newer-schema entry MUST NOT be droppable via --drop-unreadable;
    # network errors must say "try again" and newer schema must say "update rigtune" without
    # suggesting --drop-unreadable. Missing or invalid schema-1 picks ARE droppable with reasons.
    from rigtune.hub.ops import prepare_push

    e_ok = _entry(model_id="Qwen/Qwen3-8B", title="healthy")

    # 1. Timeout on a healthy pick: MUST refuse even when listed in drop_unreadable, say "try again",
    # and NOT suggest --drop-unreadable.
    hub_net = FakeHub()
    push(e_ok, "alice/rigtune-qwen:good-a", hub_net, public=False)
    orig_dl = hub_net.download_bytes

    def timeout_a(repo_id: str, filename: str, *, revision: str, max_bytes: int) -> bytes:
        if filename == "picks/good-a.json":
            raise HubError("timed out connecting to huggingface.co")
        return orig_dl(repo_id, filename, revision=revision, max_bytes=max_bytes)

    hub_net.download_bytes = timeout_a  # type: ignore[method-assign]
    with pytest.raises(HubError) as exc_net:
        prepare_push(e_ok, "alice/rigtune-qwen:new-b", hub_net, public=False)
    msg_net = str(exc_net.value).lower()
    assert "try again" in msg_net
    assert "drop-unreadable" not in msg_net

    with pytest.raises(HubError) as exc_net_drop:
        prepare_push(e_ok, "alice/rigtune-qwen:new-b", hub_net, public=False, drop_unreadable=("good-a",))
    assert "try again" in str(exc_net_drop.value).lower()

    # 2. Newer schema entry (schema=3; 2 is read since MoE tables): MUST refuse even when listed in drop_unreadable, say "update rigtune",
    # and NOT suggest --drop-unreadable.
    hub_ver = FakeHub()
    picks_ver = {"future": e_ok, "stay": e_ok}
    hub_ver.commit_files(
        "alice/rigtune-qwen",
        {
            "picks/future.json": b'{"schema": 3, "note": "future format"}',
            "picks/stay.json": e_ok.to_json(),
            "index.json": build_index("Qwen/Qwen3-8B", picks_ver),
            "README.md": render_card_readme("alice/rigtune-qwen", "Qwen/Qwen3-8B", picks_ver),
        },
        message="future schema",
        public=False,
    )
    with pytest.raises(HubError) as exc_ver:
        prepare_push(e_ok, "alice/rigtune-qwen:new-b", hub_ver, public=False)
    msg_ver = str(exc_ver.value).lower()
    assert "update rigtune" in msg_ver
    assert "drop-unreadable" not in msg_ver

    with pytest.raises(HubError) as exc_ver_drop:
        prepare_push(e_ok, "alice/rigtune-qwen:new-b", hub_ver, public=False, drop_unreadable=("future",))
    assert "update rigtune" in str(exc_ver_drop.value).lower()

    # 3. Missing pick + invalid schema-1 pick: BOTH are droppable and carry explicit reasons!
    hub_bad = FakeHub()
    picks_bad = {"missing-tag": e_ok, "bad-json": e_ok, "healthy": e_ok}
    hub_bad.commit_files(
        "alice/rigtune-qwen",
        {
            # picks/missing-tag.json intentionally omitted!
            "picks/bad-json.json": b"{not json",
            "picks/healthy.json": e_ok.to_json(),
            "index.json": build_index("Qwen/Qwen3-8B", picks_bad),
            "README.md": render_card_readme("alice/rigtune-qwen", "Qwen/Qwen3-8B", picks_bad),
        },
        message="missing and bad",
        public=False,
    )
    prepared = prepare_push(
        e_ok,
        "alice/rigtune-qwen:added",
        hub_bad,
        public=False,
        drop_unreadable=("missing-tag", "bad-json"),
    )
    assert prepared.dropped_tags == ("bad-json", "missing-tag")
    reasons = dict(prepared.dropped_reasons)
    assert "missing" in reasons["missing-tag"].lower()
    assert "invalid" in reasons["bad-json"].lower()


def test_f2_one_timeout_or_squashed_pin_does_not_drop_honest_publisher():
    # F2: (1) a network timeout during commit_on_main must NOT count as a publisher failure;
    # (2) 1 or 2 old squashed pins from an honest publisher must NOT drop their good next pick!
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)

    # Case 1: publisher has 3 picks; the first 2 hit a transient timeout during commit_on_main,
    # the 3rd succeeds -> pull MUST succeed (network errors never count against publisher).
    e_good = _entry(model_id="Qwen/Qwen3-8B", admitted=True, title="good")
    e_t1 = _entry(model_id="Qwen/Qwen3-8B", admitted=True, title="t1")
    e_t2 = _entry(model_id="Qwen/Qwen3-8B", admitted=True, title="t2")
    picks_net = {"a-t1": e_t1, "b-t2": e_t2, "c-good": e_good}
    hub.commit_files(
        "alice/rigtune-qwen",
        {
            **{f"picks/{t}.json": e.to_json() for t, e in picks_net.items()},
            "index.json": build_index("Qwen/Qwen3-8B", picks_net),
            "README.md": render_card_readme("alice/rigtune-qwen", "Qwen/Qwen3-8B", picks_net),
        },
        message="three picks",
        public=True,
    )
    orig_check = hub.commit_on_main
    calls = {"n": 0}

    def flaky_check(repo_id: str, commit_sha: str, *, repo_type: str = "model") -> bool:
        if repo_type == "model":
            calls["n"] += 1
            if calls["n"] <= 2:
                raise HubError("timed out checking commit history")
        return orig_check(repo_id, commit_sha, repo_type=repo_type)

    hub.commit_on_main = flaky_check  # type: ignore[method-assign]
    pulled_net = pull("Qwen/Qwen3-8B", _hw(), hub)
    assert pulled_net.repo == "alice/rigtune-qwen"
    assert pulled_net.tag == "c-good"

    # Case 2: publisher has 2 old squashed pins (off-main commits) + 1 valid pick -> MUST succeed!
    hub2 = FakeHub()
    hub2.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    d1 = json.loads(_entry(model_id="Qwen/Qwen3-8B", admitted=True, title="old1").to_json().decode("utf-8"))
    d1["model"]["revision"] = "1" * 40
    d2 = json.loads(_entry(model_id="Qwen/Qwen3-8B", admitted=True, title="old2").to_json().decode("utf-8"))
    d2["model"]["revision"] = "2" * 40
    picks_sq = {
        "a-old1": parse(json.dumps(d1).encode("utf-8")),
        "b-old2": parse(json.dumps(d2).encode("utf-8")),
        "c-fresh": _entry(model_id="Qwen/Qwen3-8B", admitted=None, title="fresh"),
    }
    hub2.commit_files(
        "bob/rigtune-qwen",
        {
            **{f"picks/{t}.json": e.to_json() for t, e in picks_sq.items()},
            "index.json": build_index("Qwen/Qwen3-8B", picks_sq),
            "README.md": render_card_readme("bob/rigtune-qwen", "Qwen/Qwen3-8B", picks_sq),
        },
        message="two squashed plus fresh",
        public=True,
    )
    pulled_sq = pull("Qwen/Qwen3-8B", _hw(), hub2)
    assert pulled_sq.repo == "bob/rigtune-qwen"
    assert pulled_sq.tag == "c-fresh"


def test_f3_search_caps_single_index_at_128_kib_while_push_keeps_512_kib():
    # F3: four hostile accounts with ~511 KiB indexes (valid under push's 512 KiB MAX_INDEX_BYTES)
    # must NOT consume the 2 MiB search index byte budget; search caps each index at 128 KiB,
    # while push still supports existing indexes up to MAX_INDEX_BYTES (512 KiB).
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    e_ok = _entry(model_id="Qwen/Qwen3-8B", title="honest")
    base_idx = build_index("Qwen/Qwen3-8B", {"p": e_ok})
    padded_511k = base_idx + (b" " * (511 * 1024 - len(base_idx)))
    readme = render_card_readme("hostile/x", "Qwen/Qwen3-8B", {"p": e_ok})

    for a in range(4):
        rid = f"fatidx{a}/rigtune-qwen"
        hub.commit_files(
            rid,
            {"index.json": padded_511k, "picks/p.json": e_ok.to_json(), "README.md": readme},
            message="511k index",
            public=True,
        )
        hub.set_stats(rid, downloads=90_000 - a)

    push(e_ok, "honest/rigtune-qwen:ok", hub, public=True)
    hub.set_stats("honest/rigtune-qwen", downloads=1)

    res = search("Qwen/Qwen3-8B", _hw(), hub, limit=20)
    assert any(f.repo == "honest/rigtune-qwen" for f in res)
    # The four 511 KiB indexes must NOT be downloaded during search!
    assert res.bytes_downloaded < 32 * 1024

    # Meanwhile, pushing to a repository that already has a 300 KiB valid index (> 128 KiB, <= 512 KiB)
    # still succeeds because push keeps MAX_INDEX_BYTES (512 KiB).
    hub_push = FakeHub()
    padded_300k = base_idx + (b" " * (300 * 1024 - len(base_idx)))
    hub_push.commit_files(
        "alice/big-index",
        {"index.json": padded_300k, "picks/p.json": e_ok.to_json(), "README.md": readme},
        message="300k index",
        public=False,
    )
    url = push(_entry(model_id="Qwen/Qwen3-8B", title="second"), "alice/big-index:p2", hub_push, public=False)
    assert "alice/big-index" in url


def test_f4_pull_all_passed_over_reports_cut_short_and_junk_600kb_index_not_unreachable(monkeypatch):
    # F4 Case 1: when search was cut short AND every collected candidate was passed over during pull,
    # pull's error MUST say the search was cut short!
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    d_bad = json.loads(_entry(model_id="Qwen/Qwen3-8B", title="bad").to_json().decode("utf-8"))
    d_bad["model"]["revision"] = "f" * 40
    bad_entry = parse(json.dumps(d_bad).encode("utf-8"))
    for i in range(4):
        push(bad_entry, f"hostile{i}/rigtune-qwen:p", hub, public=True)
        hub.set_stats(f"hostile{i}/rigtune-qwen", downloads=100 - i)
    monkeypatch.setattr("rigtune.hub.ops.MAX_SEARCH_REPOS", 2)
    with pytest.raises(HubError) as exc_cut:
        pull("Qwen/Qwen3-8B", _hw(), hub)
    msg_cut = str(exc_cut.value).lower()
    assert "passed over" in msg_cut
    assert "cut short" in msg_cut

    # F4 Case 3: one 600 KB junk index with nothing else MUST say "no Hub picks found",
    # NOT "could not reach the Hugging Face Hub"!
    hub_junk = FakeHub()
    e_ok = _entry(model_id="Qwen/Qwen3-8B")
    readme = render_card_readme("junk/rigtune-qwen", "Qwen/Qwen3-8B", {"p": e_ok})
    hub_junk.commit_files(
        "junk/rigtune-qwen",
        {"index.json": b"{" + (b" " * (600 * 1024)) + b"}", "README.md": readme},
        message="600kb junk index",
        public=True,
    )
    res_junk = search("Qwen/Qwen3-8B", _hw(), hub_junk)
    assert res_junk == []
    assert res_junk.download_errors == 0
    with pytest.raises(HubError) as exc_junk:
        pull("Qwen/Qwen3-8B", _hw(), hub_junk)
    msg_junk = str(exc_junk.value).lower()
    assert "no hub picks found" in msg_junk
    assert "could not reach" not in msg_junk


def test_f5_hostile_pull_caches_repo_history_and_skips_dataset_check_when_resolved_from_main():
    # F5: (1) 59 hostile accounts with distinct false commits for Qwen/Qwen3-8B must fetch
    # Qwen/Qwen3-8B's history ONCE for the whole pull (and 0 dataset histories since search resolved main);
    # (2) a plain pull("owner/repo:tag") resolved from main makes 0 dataset history calls, while
    # pull("owner/repo:tag@<sha>") makes 1 dataset history call!
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)

    for a in range(59):
        rid = f"hostile{a:02d}/rigtune-qwen"
        picks = {}
        for j in range(2):
            d = json.loads(_entry(model_id="Qwen/Qwen3-8B", admitted=True, title=f"h{a}-{j}").to_json().decode("utf-8"))
            d["model"]["revision"] = f"{a:02x}{j:02x}" + "e" * 36
            picks[f"p{j}"] = parse(json.dumps(d).encode("utf-8"))
        hub.commit_files(
            rid,
            {
                **{f"picks/{t}.json": e.to_json() for t, e in picks.items()},
                "index.json": build_index("Qwen/Qwen3-8B", picks),
                "README.md": render_card_readme(rid, "Qwen/Qwen3-8B", picks),
            },
            message="hostile",
            public=True,
        )
        hub.set_stats(rid, downloads=10_000 - a)

    push(_entry(model_id="Qwen/Qwen3-8B", admitted=None, title="honest"), "honest/rigtune-qwen:good", hub, public=True)
    hub.set_stats("honest/rigtune-qwen", downloads=1)

    history_calls: list[tuple[str, str]] = []
    orig_main_commits = hub.main_commits

    def counting_main_commits(repo_id: str, *, repo_type: str = "model"):
        history_calls.append((repo_type, repo_id))
        return orig_main_commits(repo_id, repo_type=repo_type)

    hub.main_commits = counting_main_commits  # type: ignore[method-assign]
    pulled = pull("Qwen/Qwen3-8B", _hw(), hub)
    assert pulled.repo == "honest/rigtune-qwen"
    # Exactly ONE history fetch total (for model Qwen/Qwen3-8B), ZERO dataset history fetches!
    assert history_calls == [("model", "Qwen/Qwen3-8B")]

    # Plain owner/repo:tag resolved from main -> 0 dataset history calls!
    history_calls.clear()
    pull("honest/rigtune-qwen:good", _hw(), hub)
    assert [c for c in history_calls if c[0] == "dataset"] == []

    # Explicit @<sha> -> 1 dataset history call!
    history_calls.clear()
    sha = hub.resolve_commit("honest/rigtune-qwen", "main")
    pull(f"honest/rigtune-qwen:good@{sha}", _hw(), hub)
    assert [c for c in history_calls if c[0] == "dataset"] == [("dataset", "honest/rigtune-qwen")]


def _ten_publishers():
    hub = FakeHub()
    hub.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    for k in range(10):
        picks = {"t": _entry(model_id="Qwen/Qwen3-8B", admitted=True, title=f"pick {k}")}
        hub.commit_files(
            f"pub{k}/rigtune-qwen",
            {
                "picks/t.json": picks["t"].to_json(),
                "index.json": build_index("Qwen/Qwen3-8B", picks),
                "README.md": render_card_readme(f"pub{k}/rigtune-qwen", "Qwen/Qwen3-8B", picks),
            },
            message="one pick",
            public=True,
        )
    return hub


@pytest.mark.parametrize("failures", [2, 3, 99])
def test_a_models_history_the_hub_will_not_give_is_not_asked_for_again_by_every_pick(failures):
    """Every publisher pins the same model. A short outage costs its first picks only, and a long one a few lookups."""
    hub, asked = _ten_publishers(), []
    real = hub.main_commits

    def main_commits(repo_id, *, repo_type="model"):
        asked.append(repo_id)
        if len(asked) <= failures:
            raise HubError("timed out reading the commit history")
        return real(repo_id, repo_type=repo_type)

    hub.main_commits = main_commits  # type: ignore[method-assign]
    if failures == 2:
        assert len(pull("Qwen/Qwen3-8B", _hw(), hub).skipped) == 2 and len(asked) == 3
        return
    with pytest.raises(HubError) as err:
        pull("Qwen/Qwen3-8B", _hw(), hub)
    assert len(asked) == 3
    said = str(err.value)
    assert said.count("timed out") == 5 and "and 5 more" in said


def test_a_pin_off_the_history_read_says_how_much_of_it_was_read():
    hub = _ten_publishers()
    hub.model_commits["qwen/qwen3-8b"] = {"f" * 40}
    with pytest.raises(HubError, match="newest 500 commits"):
        pull("Qwen/Qwen3-8B", _hw(), hub)
