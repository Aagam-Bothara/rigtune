"""Tests for rigtune.hub.client: Hub protocol, FakeHub, HFHub (mocked HfApi), index, and card rendering."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from huggingface_hub import HfApi, hf_hub_download

from rigtune.hub import HubError, parse
from rigtune.hub.client import (
    MAX_INDEX_BYTES,
    FakeHub,
    HFHub,
    Hub,
    build_index,
    default_pick_tag,
    model_tag,
    parse_index,
    render_card_readme,
    slugify,
    validate_tag,
)

SHA_MODEL = "a" * 40
SHA_COMMIT_1 = "1" * 40
SHA_COMMIT_2 = "2" * 40


def _sample_entry(model_id: str = "Qwen/Qwen3.5-9B", quant: str = "bf16"):
    d = {
        "schema": 1,
        "rigtune_version": "0.7.0",
        "created_at": "2026-12-15T00:00:00Z",
        "title": "a100-bf16",
        "model": {"id": model_id, "revision": SHA_MODEL},
        "hardware": {
            "gpu_vendor": "nvidia",
            "gpu_name": "NVIDIA A100-SXM4-80GB",
            "compute_capability": [8, 0],
            "vram_gib": 80,
            "gpu_count": 1,
            "unified_memory": False,
            "interconnect": "single",
        },
        "engine": {"name": "vllm", "version": "0.33.0", "libs": {"torch": "2.9.0+cu128"}},
        "settings": {"quant": quant, "ctx": 32768, "batch": 64, "tp": 1, "replicas": 1},
        "workload": {"name": "default", "objective": "balanced", "concurrencies": [1, 8], "in_flight": 8},
        "metrics": {"served_concurrency": 8, "tok_s": 1136.0, "requests": 300, "failed": 0, "duration_s": 68.4},
        "accuracy": None,
    }
    return parse(json.dumps(d).encode("utf-8"))


# --------------------------------------------------------------------------- tags, index, and README


def test_slugify_model_tag_and_validate_tag():
    assert slugify("NVIDIA A100-SXM4-80GB") == "nvidia-a100-sxm4-80gb"
    assert model_tag("Qwen/Qwen3.5-9B") == "rigtune-model-qwen--qwen3.5-9b"
    assert validate_tag("a100-vllm-0.33") == "a100-vllm-0.33"

    for bad in ("", "../evil", "a/b", "a\\b", "UPPER", "has space", "-leading", "x" * 65, "a..b"):
        with pytest.raises(HubError):
            validate_tag(bad)

    tag = default_pick_tag(_sample_entry())
    assert validate_tag(tag) == tag


def test_build_and_parse_index_rejects_hostile_inputs():
    entry = _sample_entry()
    raw = build_index(entry.model.id, {"a100-bf16": entry})
    parsed = parse_index(raw)
    assert parsed["model"] == "Qwen/Qwen3.5-9B"
    assert "a100-bf16" in parsed["picks"]
    assert parsed["picks"]["a100-bf16"]["path"] == "picks/a100-bf16.json"

    # Size limit
    with pytest.raises(HubError, match="size|large"):
        parse_index(b" " * (MAX_INDEX_BYTES + 1))

    # Duplicate keys
    with pytest.raises(HubError, match="duplicate"):
        parse_index(b'{"schema": 1, "model": "Qwen/Qwen3.5-9B", "picks": {"a": {}, "a": {}}}')

    # Bad tag key (path traversal)
    bad = json.dumps({"schema": 1, "model": "Qwen/Qwen3.5-9B", "picks": {"../evil": {}}}).encode()
    with pytest.raises(HubError):
        parse_index(bad)

    # Wrong schema
    bad_schema = json.dumps({"schema": 99, "model": "Qwen/Qwen3.5-9B", "picks": {}}).encode()
    with pytest.raises(HubError, match="schema"):
        parse_index(bad_schema)


def test_render_card_readme_contains_yaml_frontmatter_and_bounded_tags():
    entry = _sample_entry()
    md = render_card_readme("alice/rigtune-qwen3.5-9b", entry.model.id, {"a100-bf16": entry}).decode("utf-8")
    assert md.startswith("---\n")
    frontmatter = md.split("---\n", 2)[1]
    assert "- rigtune" in frontmatter
    assert "- rigtune-v1" in frontmatter
    assert f"- {model_tag(entry.model.id)}" in frontmatter
    tag_lines = [ln for ln in frontmatter.splitlines() if ln.strip().startswith("- ")]
    assert len(tag_lines) <= 15
    assert "a100-bf16" in md
    assert "1136" in md


# --------------------------------------------------------------------------- FakeHub


def test_fake_hub_commits_immutably_resolves_and_searches_by_tags():
    hub = FakeHub()
    assert isinstance(hub, Hub)
    entry1 = _sample_entry(quant="bf16")
    entry2 = _sample_entry(quant="fp8")

    files1 = {
        "picks/v1.json": entry1.to_json(),
        "index.json": build_index(entry1.model.id, {"v1": entry1}),
        "README.md": render_card_readme("alice/rigtune-qwen", entry1.model.id, {"v1": entry1}),
    }
    sha1 = hub.commit_files("alice/rigtune-qwen", files1, message="add v1", public=True)
    assert len(sha1) == 40
    assert hub.repos["alice/rigtune-qwen"].private is False

    # Mutate main in a second commit; sha1 MUST keep serving v1's original bytes,
    # and FakeHub MUST refuse a mismatched visibility flag on an existing repo!
    files2 = {
        "picks/v1.json": entry2.to_json(),
        "index.json": build_index(entry2.model.id, {"v1": entry2}),
        "README.md": render_card_readme("alice/rigtune-qwen", entry2.model.id, {"v1": entry2}),
    }
    with pytest.raises(HubError, match="PUBLIC|visibility"):
        hub.commit_files("alice/rigtune-qwen", files2, message="mismatch", public=False, parent_commit=sha1)
    assert hub.repos["alice/rigtune-qwen"].private is False

    sha2 = hub.commit_files("alice/rigtune-qwen", files2, message="update v1", public=True, parent_commit=sha1)
    assert sha2 != sha1
    assert hub.repos["alice/rigtune-qwen"].private is False
    assert hub.repo_private("alice/rigtune-qwen") is False
    assert hub.repo_private("alice/does-not-exist") is None
    assert hub.resolve_commit("alice/rigtune-qwen", "main") == sha2

    b1 = hub.download_bytes("alice/rigtune-qwen", "picks/v1.json", revision=sha1, max_bytes=65536)
    b2 = hub.download_bytes("alice/rigtune-qwen", "picks/v1.json", revision=sha2, max_bytes=65536)
    assert parse(b1).settings.quant == "bf16"
    assert parse(b2).settings.quant == "fp8"

    # Floating revision refused by download_bytes
    with pytest.raises(HubError, match="40-character|commit"):
        hub.download_bytes("alice/rigtune-qwen", "picks/v1.json", revision="main", max_bytes=65536)

    # Size limit enforced
    with pytest.raises(HubError, match="size|limit"):
        hub.download_bytes("alice/rigtune-qwen", "picks/v1.json", revision=sha2, max_bytes=10)

    # Search by tags finds the public repo (private repos excluded from search!)
    found = hub.search_repos(["rigtune", "rigtune-v1", model_tag("Qwen/Qwen3.5-9B")])
    assert [r.repo_id for r in found] == ["alice/rigtune-qwen"]

    # A private repo is NOT returned by search_repos
    hub.commit_files("bob/private-qwen", files1, message="private", public=False)
    found2 = hub.search_repos(["rigtune", "rigtune-v1", model_tag("Qwen/Qwen3.5-9B")])
    assert [r.repo_id for r in found2] == ["alice/rigtune-qwen"]


# --------------------------------------------------------------------------- HFHub (mocked HfApi, zero network)


def _bind_hf(method_name: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Bind arguments against the real `huggingface_hub.HfApi` signature so any wrong kwarg raises TypeError."""
    sig = inspect.signature(getattr(HfApi, method_name))
    bound = sig.bind(object(), *args, **kwargs)
    return dict(bound.arguments)


class _MockHfApi:
    """Signature-checked fake for huggingface_hub.HfApi verifying exact kwargs and zero network."""

    def __init__(self, *, file_size: int = 120):
        self.file_size = file_size
        self.calls: List[tuple[str, Dict[str, Any]]] = []

    def list_datasets(self, *args: Any, **kwargs: Any):
        bound = _bind_hf("list_datasets", *args, **kwargs)
        self.calls.append(("list_datasets", bound))
        return [
            SimpleNamespace(
                id="alice/rigtune-qwen",
                author="alice",
                sha=SHA_COMMIT_1,
                tags=["rigtune", "rigtune-v1", model_tag("Qwen/Qwen3.5-9B")],
                downloads=42,
                likes=5,
                last_modified="2026-12-15T00:00:00Z",
                private=False,
            )
        ]

    list_datasets.__signature__ = inspect.signature(HfApi.list_datasets)  # type: ignore[attr-defined]

    def repo_info(self, *args: Any, **kwargs: Any):
        bound = _bind_hf("repo_info", *args, **kwargs)
        self.calls.append(("repo_info", bound))
        return SimpleNamespace(id=bound["repo_id"], sha=SHA_COMMIT_1, private=True)

    def get_paths_info(self, *args: Any, **kwargs: Any):
        bound = _bind_hf("get_paths_info", *args, **kwargs)
        self.calls.append(("get_paths_info", bound))
        paths = bound["paths"]
        if isinstance(paths, str):
            paths = [paths]
        return [SimpleNamespace(path=p, size=self.file_size) for p in paths]

    def list_repo_files(self, *args: Any, **kwargs: Any):
        bound = _bind_hf("list_repo_files", *args, **kwargs)
        self.calls.append(("list_repo_files", bound))
        return ["README.md", "index.json", "picks/v1.json"]

    def create_repo(self, *args: Any, **kwargs: Any):
        bound = _bind_hf("create_repo", *args, **kwargs)
        self.calls.append(("create_repo", bound))
        return f"https://huggingface.co/datasets/{bound['repo_id']}"

    def create_commit(self, *args: Any, **kwargs: Any):
        bound = _bind_hf("create_commit", *args, **kwargs)
        self.calls.append((
            "create_commit",
            {
                **bound,
                "paths": [op.path_in_repo for op in bound["operations"]],
            },
        ))
        repo_id = bound["repo_id"]
        return SimpleNamespace(oid=SHA_COMMIT_2, commit_url=f"https://huggingface.co/datasets/{repo_id}/commit/{SHA_COMMIT_2}")


def test_hf_hub_adapter_uses_dataset_repos_commit_pins_private_default_and_size_checks(tmp_path: Path):
    entry = _sample_entry()
    local_file = tmp_path / "pick.json"
    local_file.write_bytes(entry.to_json())

    api = _MockHfApi(file_size=len(entry.to_json()))
    downloads: List[Dict[str, Any]] = []

    def fake_download(*args: Any, **kwargs: Any):
        bound = inspect.signature(hf_hub_download).bind(*args, **kwargs)
        downloads.append(dict(bound.arguments))
        return str(local_file)

    hf = HFHub(api=api, download_fn=fake_download)
    assert isinstance(hf, Hub)

    # Search uses filter= (real HfApi.list_datasets kwarg) + expand (not cardData!)
    repos = hf.search_repos(["rigtune", "rigtune-v1"], limit=10)
    assert len(repos) == 1 and repos[0].repo_id == "alice/rigtune-qwen" and repos[0].downloads == 42
    call_name, call_kw = api.calls[-1]
    assert call_name == "list_datasets"
    assert call_kw["filter"] == ["rigtune", "rigtune-v1"]
    assert call_kw["expand"] is not None
    assert "cardData" not in call_kw

    # Resolve commit
    sha = hf.resolve_commit("alice/rigtune-qwen", "main")
    assert sha == SHA_COMMIT_1
    assert api.calls[-1][1]["repo_type"] == "dataset"

    # Download requires 40-char commit SHA and enforces pre-download size check
    with pytest.raises(HubError, match="40-character|commit"):
        hf.download_bytes("alice/rigtune-qwen", "picks/v1.json", revision="main", max_bytes=65536)

    with pytest.raises(HubError, match="path|invalid"):
        hf.download_bytes("alice/rigtune-qwen", "../secret", revision=SHA_COMMIT_1, max_bytes=65536)

    got = hf.download_bytes("alice/rigtune-qwen", "picks/v1.json", revision=SHA_COMMIT_1, max_bytes=65536)
    assert got == entry.to_json()
    assert downloads[-1]["repo_type"] == "dataset"
    assert downloads[-1]["revision"] == SHA_COMMIT_1

    # Oversized file rejected BEFORE calling hf_hub_download!
    big_api = _MockHfApi(file_size=100_000)
    big_downloads: List[Any] = []
    hf_big = HFHub(api=big_api, download_fn=lambda **kw: big_downloads.append(kw))
    with pytest.raises(HubError, match="size|limit"):
        hf_big.download_bytes("alice/rigtune-qwen", "picks/v1.json", revision=SHA_COMMIT_1, max_bytes=65536)
    assert big_downloads == []

    # Atomic commit defaults to private=True and forwards parent_commit when given
    assert hf.list_repo_files("alice/rigtune-qwen", revision=SHA_COMMIT_1) == [
        "README.md",
        "index.json",
        "picks/v1.json",
    ]
    sha_new = hf.commit_files(
        "alice/rigtune-qwen",
        {"picks/v1.json": entry.to_json(), "index.json": b"{}", "README.md": b"hi"},
        message="add pick",
        public=False,
        parent_commit=SHA_COMMIT_1,
    )
    assert sha_new == SHA_COMMIT_2
    create_repo_call = [kw for name, kw in api.calls if name == "create_repo"][-1]
    assert create_repo_call["repo_type"] == "dataset"
    assert create_repo_call["private"] is True
    commit_call = [kw for name, kw in api.calls if name == "create_commit"][-1]
    assert commit_call["paths"] == ["README.md", "index.json", "picks/v1.json"]
    assert commit_call["parent_commit"] == SHA_COMMIT_1
    assert hf.commit_url("alice/rigtune-qwen", sha_new) == (
        f"https://huggingface.co/datasets/alice/rigtune-qwen/commit/{SHA_COMMIT_2}"
    )


def test_commit_on_main_checks_real_list_repo_commits_signature_and_ancestry():
    # Item 6: Hub.commit_on_main verifies a model or draft commit lives in main's history.
    fake = FakeHub()
    assert fake.commit_on_main("Qwen/Qwen3-8B", SHA_MODEL, repo_type="model") is False
    fake.register_model_commit("Qwen/Qwen3-8B", SHA_MODEL)
    assert fake.commit_on_main("Qwen/Qwen3-8B", SHA_MODEL, repo_type="model") is True
    assert fake.commit_on_main("Qwen/Qwen3-8B", "9" * 40, repo_type="model") is False

    # HFHub uses HfApi.list_repo_commits(repo_id=..., repo_type="model", revision="main")
    class _CommitsApi(_MockHfApi):
        def list_repo_commits(self, *args: Any, **kwargs: Any):
            bound = _bind_hf("list_repo_commits", *args, **kwargs)
            self.calls.append(("list_repo_commits", bound))
            return [SimpleNamespace(commit_id=SHA_MODEL), SimpleNamespace(commit_id=SHA_COMMIT_1)]

    api = _CommitsApi()
    hf = HFHub(api=api)
    assert hf.commit_on_main("Qwen/Qwen3-8B", SHA_MODEL, repo_type="model") is True
    assert api.calls[-1][0] == "list_repo_commits"
    assert api.calls[-1][1]["repo_id"] == "Qwen/Qwen3-8B"
    assert api.calls[-1][1]["repo_type"] == "model"
    assert api.calls[-1][1]["revision"] == "main"
    assert hf.commit_on_main("Qwen/Qwen3-8B", "f" * 40, repo_type="model") is False


def test_translate_hf_error_uses_status_or_type_not_404_substring():
    # Item 10: a 503 whose message happens to contain '67404abc' MUST NOT become HubNotFoundError!
    from rigtune.hub.client import HubNotFoundError, _translate_hf_error

    class _Fake503(Exception):
        response = SimpleNamespace(status_code=503)

    err = _translate_hf_error("downloading index.json", _Fake503("503 Service Unavailable req=67404abc"))
    assert not isinstance(err, HubNotFoundError)
    assert isinstance(err, HubError)

    # Status 412 conflict translates to a clear retry message (and is not HubNotFoundError).
    class _Fake412(Exception):
        response = SimpleNamespace(status_code=412)

    err412 = _translate_hf_error("committing", _Fake412("Precondition Failed"))
    assert not isinstance(err412, HubNotFoundError)
    assert "someone else pushed" in str(err412).lower() or "try again" in str(err412).lower()


def test_readme_cell_escapes_html_markdown_links_and_backslash_pipe():
    # Should-fix #4: README table cells must neutralize HTML tags, Markdown links, and `\|` cell breakouts.
    e = _sample_entry()
    # Build an entry with adversarial-but-printable punctuation in gpu_name.
    raw_d = json.loads(e.to_json().decode("utf-8"))
    raw_d["hardware"]["gpu_name"] = r"<img src=x>[click](https://evil.test)foo\|bar`code`"
    hostile_entry = parse(json.dumps(raw_d).encode("utf-8"))

    md = render_card_readme("alice/rigtune-qwen", hostile_entry.model.id, {"t1": hostile_entry}).decode("utf-8")
    row = [ln for ln in md.splitlines() if ln.startswith("| `t1` |")][0]
    assert "<img" not in row
    assert "[click](" not in row
    # Unescaped backslash+pipe breakout must not split the 7-column row into extra cells!
    # Every literal pipe inside cells is preceded by an odd number of backslashes, so counting unescaped pipes:
    assert r"\\\|" in row


def test_hf_hub_enforces_post_download_size_limit_when_metadata_lies(tmp_path: Path):
    # Tests: removing the post-download size check must fail this test even if get_paths_info lies or omits size.
    oversized = tmp_path / "huge.json"
    oversized.write_bytes(b"x" * 2048)

    for reported_size in (None, 100):
        class _LyingApi(_MockHfApi):
            def get_paths_info(self, *args: Any, **kwargs: Any):
                bound = _bind_hf("get_paths_info", *args, **kwargs)
                self.calls.append(("get_paths_info", bound))
                paths = bound["paths"] if isinstance(bound["paths"], list) else [bound["paths"]]
                return [SimpleNamespace(path=p, size=reported_size) for p in paths]

        def fake_dl(*args: Any, **kwargs: Any):
            inspect.signature(hf_hub_download).bind(*args, **kwargs)
            return str(oversized)

        hf = HFHub(api=_LyingApi(), download_fn=fake_dl)
        with pytest.raises(HubError, match="size|limit"):
            hf.download_bytes("alice/rigtune-qwen", "picks/v1.json", revision=SHA_COMMIT_1, max_bytes=1024)


def test_hf_hub_first_push_rechecks_visibility_files_and_sends_parent_commit():
    # Group E: HFHub.commit_files with parent_commit=None must call create_repo, then re-read
    # repo_info (visibility + initial SHA) and list_repo_files, then pass parent_commit=initial_sha.
    entry = _sample_entry()

    class _FirstPushApi(_MockHfApi):
        def __init__(self, *, private: bool = True, files: List[str] | None = None):
            super().__init__()
            self._private = private
            self._files = [".gitattributes"] if files is None else files

        def repo_info(self, *args: Any, **kwargs: Any):
            bound = _bind_hf("repo_info", *args, **kwargs)
            self.calls.append(("repo_info", bound))
            return SimpleNamespace(id=bound["repo_id"], sha=SHA_COMMIT_1, private=self._private)

        def list_repo_files(self, *args: Any, **kwargs: Any):
            bound = _bind_hf("list_repo_files", *args, **kwargs)
            self.calls.append(("list_repo_files", bound))
            return list(self._files)

    # Fresh private repo -> succeeds and sends parent_commit=SHA_COMMIT_1!
    api_ok = _FirstPushApi(private=True, files=[".gitattributes"])
    hf_ok = HFHub(api=api_ok)
    sha = hf_ok.commit_files(
        "alice/new-repo",
        {"picks/v1.json": entry.to_json(), "index.json": b"{}", "README.md": b"hi"},
        message="first",
        public=False,
        parent_commit=None,
    )
    assert sha == SHA_COMMIT_2
    commit_call = [kw for name, kw in api_ok.calls if name == "create_commit"][-1]
    assert commit_call["parent_commit"] == SHA_COMMIT_1

    # Repo turned PUBLIC during prompt -> refused BEFORE create_commit!
    api_pub = _FirstPushApi(private=False, files=[".gitattributes"])
    hf_pub = HFHub(api=api_pub)
    with pytest.raises(HubError, match="PUBLIC|visibility"):
        hf_pub.commit_files("alice/new-repo", {"picks/v1.json": b"{}"}, message="first", public=False)
    assert not any(name == "create_commit" for name, _ in api_pub.calls)

    # Concurrent first push already landed files -> refused with HubConflictError BEFORE create_commit!
    api_raced = _FirstPushApi(private=True, files=[".gitattributes", "index.json", "picks/other.json"])
    hf_raced = HFHub(api=api_raced)
    with pytest.raises(HubError, match="someone else pushed|try again"):
        hf_raced.commit_files("alice/new-repo", {"picks/v1.json": b"{}"}, message="first", public=False)
    assert not any(name == "create_commit" for name, _ in api_raced.calls)


def test_largest_valid_200_pick_index_fits_under_max_index_bytes():
    # Group H #4: 200 valid worst-case picks (max-length tags, gpu_name, engine_version, quant, workload)
    # must produce an index.json that parse_index() accepts without hitting MAX_INDEX_BYTES!
    from rigtune.hub.client import MAX_PICKS_PER_REPO

    d = json.loads(_sample_entry().to_json().decode("utf-8"))
    # Include non-ASCII chars that JSON ensure_ascii=True expands to \uXXXX (worst-case valid index size).
    d["hardware"]["gpu_name"] = "é" * 120
    d["engine"]["version"] = "1." + "0" * 62
    d["settings"]["quant"] = "Q" * 32
    d["workload"]["name"] = "W" * 64
    worst_entry = parse(json.dumps(d).encode("utf-8"))

    picks = {f"t{i:03d}-{'x' * 59}": worst_entry for i in range(MAX_PICKS_PER_REPO)}
    raw_idx = build_index(worst_entry.model.id, picks)
    assert len(raw_idx) > 256 * 1024
    assert len(raw_idx) <= MAX_INDEX_BYTES
    parsed = parse_index(raw_idx)
    assert len(parsed["picks"]) == MAX_PICKS_PER_REPO


def test_small3_first_push_refused_halfway_reports_empty_repository():
    # Small 3: if a first push (parent_commit=None) fails after create_repo ran (e.g. create_commit
    # or repo_info or list_repo_files fails, or visibility mismatches), the error must tell the user
    # that nothing was uploaded and an empty repository may have been left on the Hub.
    # Also invalid file paths must be rejected BEFORE create_repo is called!
    class _HalfwayFailApi(_MockHfApi):
        def __init__(self, fail_at: str):
            super().__init__()
            self._fail_at = fail_at

        def repo_info(self, *args: Any, **kwargs: Any):
            bound = _bind_hf("repo_info", *args, **kwargs)
            self.calls.append(("repo_info", bound))
            if self._fail_at == "repo_info":
                raise RuntimeError("503 service unavailable")
            priv = False if self._fail_at == "visibility" else True
            return SimpleNamespace(id=bound["repo_id"], sha=SHA_COMMIT_1, private=priv)

        def list_repo_files(self, *args: Any, **kwargs: Any):
            bound = _bind_hf("list_repo_files", *args, **kwargs)
            self.calls.append(("list_repo_files", bound))
            if self._fail_at == "list_repo_files":
                raise RuntimeError("connection reset")
            return [".gitattributes"]

        def create_commit(self, *args: Any, **kwargs: Any):
            bound = _bind_hf("create_commit", *args, **kwargs)
            self.calls.append(("create_commit", bound))
            if self._fail_at == "create_commit":
                raise RuntimeError("403 write denied")
            return SimpleNamespace(oid=SHA_COMMIT_2)

    for where in ("repo_info", "visibility", "list_repo_files", "create_commit"):
        api = _HalfwayFailApi(fail_at=where)
        hf = HFHub(api=api)
        with pytest.raises(HubError) as exc_info:
            hf.commit_files("alice/halfway-repo", {"picks/v1.json": b"{}"}, message="first", public=False)
        msg = str(exc_info.value).lower()
        assert "empty" in msg and "nothing was uploaded" in msg, f"{where}: {exc_info.value}"

    # Invalid file path must fail BEFORE create_repo is called at all
    api_bad = _HalfwayFailApi(fail_at="none")
    hf_bad = HFHub(api=api_bad)
    with pytest.raises(HubError):
        hf_bad.commit_files("alice/bad-path-repo", {"../escape.json": b"{}"}, message="bad", public=False)
    assert not any(name == "create_repo" for name, _ in api_bad.calls)


def test_f5_hf_hub_caps_commit_history_pages():
    # F5: a repository with 500 pages of commit history MUST NOT cause 500 HTTP requests!
    from rigtune.hub.client import MAX_COMMIT_HISTORY_PAGES

    class _FakeResponse:
        def __init__(self, page: int, total_pages: int):
            self.status_code = 200
            self._page = page
            self._total_pages = total_pages
            self.links = (
                {"next": {"url": f"https://huggingface.co/api/models/org/huge/commits/main?p={page + 1}"}}
                if page < total_pages
                else {}
            )

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return [{"id": f"{self._page:04x}{i:04x}" + "a" * 32} for i in range(50)]

    pages_fetched = {"n": 0}

    class _FakeSession:
        def get(self, url: str, *, headers: Dict[str, str] | None = None, **kwargs: Any):
            pages_fetched["n"] += 1
            return _FakeResponse(pages_fetched["n"], total_pages=500)

    from huggingface_hub import HfApi

    api = HfApi(token="hf_test_unused")
    hf = HFHub(api=api, session_fn=lambda: _FakeSession())
    found = hf.commit_on_main("org/huge", "00010000" + "a" * 32, repo_type="model")
    assert found is True
    assert pages_fetched["n"] <= MAX_COMMIT_HISTORY_PAGES

    pages_fetched["n"] = 0
    missing = hf.commit_on_main("org/huge", "f" * 40, repo_type="model")
    assert missing is False
    assert pages_fetched["n"] == MAX_COMMIT_HISTORY_PAGES







