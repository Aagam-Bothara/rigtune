"""Hub storage protocol, in-memory FakeHub, and Hugging Face dataset adapter (HFHub).

Every pick repository on the Hugging Face Hub is a dataset repository (`repo_type="dataset"`)
holding:
  - `picks/<tag>.json`: one validated `HubEntry` per tag
  - `index.json`: lightweight index of all tags in the repository
  - `README.md`: dataset card with YAML `tags:` for Hub discovery and a human-readable summary

Downloads always pin to a resolved 40-character commit SHA and enforce byte limits before parsing.
Uploads default to private repositories (`public=False`) and write all files in one atomic commit.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable

from rigtune.hub.entry import (
    SCHEMA,
    HubEntry,
    HubError,
    _check_commit,
    _check_hub_repo,
    _no_duplicate_keys,
    _reject_constant,
    _short_repr,
    table_kind,
)

MAX_INDEX_BYTES = 512 * 1024  # 512 KiB cap before parsing index.json (comfortably fits 200 max-length picks)
MAX_PICKS_PER_REPO = 200
MAX_CARD_TAGS = 15
MAX_COMMIT_HISTORY_PAGES = 10  # cap paginated commit history fetches (~500 commits)
MAX_COMMIT_HISTORY_ITEMS = 500

TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SLUG_BAD_RE = re.compile(r"[^a-z0-9._-]+")
_DASH_RUN_RE = re.compile(r"-{2,}")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


class HubNotFoundError(HubError):
    """A Hub repository, revision, or file was not found (404)."""


class HubConflictError(HubError):
    """A Hub push conflicted with a newer commit on the remote branch (412)."""


class HubSizeError(HubError):
    """A Hub file exceeded the allowed byte limit."""


# --------------------------------------------------------------------------- tags, slugs, index, card


def slugify(text: str) -> str:
    """Normalise free text into a lowercase Hub-safe tag fragment."""
    s = _SLUG_BAD_RE.sub("-", text.strip().lower())
    s = _DASH_RUN_RE.sub("-", s).strip("-._")
    return s or "pick"


def validate_tag(tag: str) -> str:
    """Validate a pick tag name (`picks/<tag>.json`), rejecting traversal and unsafe chars."""
    if not isinstance(tag, str) or ".." in tag or not TAG_RE.fullmatch(tag):
        raise HubError(
            f"invalid pick tag {_short_repr(tag)}: use 1-64 lowercase letters, digits, '.', '_', or '-' "
            "(starting with a letter or digit, no '..')"
        )
    return tag


def model_tag(model_id: str) -> str:
    """Deterministic HF dataset discovery tag for a model repo id (`owner/name`)."""
    owner, _, name = model_id.partition("/")
    owner_s = slugify(owner)
    name_s = slugify(name) if name else ""
    body = f"{owner_s}--{name_s}" if name_s else owner_s
    return f"rigtune-model-{body}"[:96]


def gpu_tag(gpu_name: str) -> str:
    """Concise discovery tag for a GPU model name."""
    return f"rigtune-gpu-{slugify(gpu_name)[:40]}"


def default_pick_tag(entry: HubEntry) -> str:
    """Build a readable, valid default tag for `entry` when the user omits `:tag` on push."""
    if entry.title:
        candidate = slugify(entry.title)[:64].strip("-._")
        if candidate and ".." not in candidate and TAG_RE.fullmatch(candidate):
            return candidate
    gpu_part = slugify(entry.hardware.gpu_name)[:24]
    parts = [gpu_part, slugify(entry.engine.name), slugify(entry.settings.quant)]
    if entry.hardware.gpu_count > 1:
        parts.insert(0, f"{entry.hardware.gpu_count}x")
    tag = "-".join(p for p in parts if p)[:64].strip("-._")
    if not tag or ".." in tag or not TAG_RE.fullmatch(tag):
        return "default"
    return tag


def _validate_rel_path(filename: str) -> str:
    """Ensure a repo-relative filename has no traversal, backslashes, or leading slash."""
    if not filename or "\\" in filename or filename.startswith("/") or ".." in filename.split("/"):
        raise HubError(f"refused invalid Hub file path {filename!r}")
    norm = PurePosixPath(filename)
    if norm.is_absolute() or ".." in norm.parts:
        raise HubError(f"refused invalid Hub file path {filename!r}")
    return norm.as_posix()


def _require_commit_sha(revision: str) -> str:
    try:
        sha = _check_commit(revision, "revision")
    except ValueError as exc:
        raise HubError(str(exc)) from None
    if not sha:
        raise HubError("Hub downloads require a 40-character lowercase hex commit SHA")
    return sha


def build_index(model_id: str, picks: Dict[str, HubEntry]) -> bytes:
    """Build canonical `index.json` bytes summarizing all validated picks in one repo."""
    try:
        _check_hub_repo(model_id, "model_id")
    except ValueError as exc:
        raise HubError(str(exc)) from None
    rows: Dict[str, Dict[str, Any]] = {}
    for tag in sorted(picks):
        t = validate_tag(tag)
        e = picks[tag]
        rows[t] = {
            "path": f"picks/{t}.json",
            "gpu_name": e.hardware.gpu_name,
            "vram_gib": e.hardware.vram_gib,
            "gpu_count": e.hardware.gpu_count,
            "engine": e.engine.name,
            "engine_version": e.engine.version,
            "quant": e.settings.quant,
            "ctx": e.settings.ctx,
            "tp": e.settings.tp,
            "replicas": e.settings.replicas,
            "workload": e.workload.name,
            "objective": e.workload.objective,
            "tok_s": e.metrics.tok_s,
            "accuracy_admitted": e.accuracy.admitted if e.accuracy is not None else None,
            "created_at": e.created_at,
        }
        kind = table_kind(e)
        if kind is not None:  # only for a schema-2 pick: an index of schema-1 picks is written as before
            rows[t]["moe_table"] = kind
    payload = {"schema": SCHEMA, "model": model_id, "picks": rows}
    return (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")


def parse_index(data: bytes) -> Dict[str, Any]:
    """Strictly parse untrusted `index.json` bytes; raises HubError on malformed/hostile input."""
    if not isinstance(data, (bytes, bytearray)):
        raise HubError("refused Hub index: expected raw bytes")
    if len(data) > MAX_INDEX_BYTES:
        raise HubError(f"refused Hub index: size {len(data)} bytes exceeds {MAX_INDEX_BYTES}-byte limit")
    if not data:
        raise HubError("refused Hub index: empty file")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HubError(f"refused Hub index: not valid UTF-8 ({exc})") from None
    try:
        raw = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
    except HubError:
        raise
    except (ValueError, RecursionError) as exc:
        raise HubError(f"refused Hub index: invalid JSON ({exc})") from None
    if not isinstance(raw, dict):
        raise HubError("refused Hub index: top-level JSON must be an object")
    if raw.get("schema") != SCHEMA:
        raise HubError(
            f"refused Hub index: schema {raw.get('schema')!r} is not supported (expected {SCHEMA})"
        )
    model = raw.get("model")
    if not isinstance(model, str):
        raise HubError("refused Hub index: missing 'model' string")
    try:
        _check_hub_repo(model, "index.model")
    except ValueError as exc:
        raise HubError(f"refused Hub index: {exc}") from None
    picks = raw.get("picks")
    if not isinstance(picks, dict):
        raise HubError("refused Hub index: 'picks' must be an object")
    if len(picks) > MAX_PICKS_PER_REPO:
        raise HubError(f"refused Hub index: more than {MAX_PICKS_PER_REPO} picks in one repository")
    clean_picks: Dict[str, Dict[str, Any]] = {}
    for tag, meta in picks.items():
        valid_tag = validate_tag(tag)
        if not isinstance(meta, dict):
            raise HubError(f"refused Hub index: metadata for pick {valid_tag!r} must be an object")
        clean_picks[valid_tag] = dict(meta)
    return {"schema": SCHEMA, "model": model, "picks": clean_picks}


def _md_cell(text: object) -> str:
    s = str(text).replace("\r", " ").replace("\n", " ")
    s = s.replace("\\", "\\\\")
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = s.replace("|", "\\|").replace("[", "\\[").replace("]", "\\]").replace("`", "\\`")
    return s


def render_card_readme(repo_id: str, model_id: str, picks: Dict[str, HubEntry]) -> bytes:
    """Render a Hugging Face dataset card README.md with YAML discovery tags and pick table."""
    tags: List[str] = ["rigtune", f"rigtune-v{SCHEMA}", model_tag(model_id)]
    seen = set(tags)
    for tag in sorted(picks):
        e = picks[tag]
        for candidate in (f"rigtune-engine-{slugify(e.engine.name)}", gpu_tag(e.hardware.gpu_name)):
            if candidate not in seen and len(tags) < MAX_CARD_TAGS:
                seen.add(candidate)
                tags.append(candidate)

    lines = ["---", "tags:"]
    lines.extend(f"  - {t}" for t in tags)
    lines.extend([
        "---",
        "",
        f"# rigtune picks for `{_md_cell(model_id)}`",
        "",
        f"Measured serving picks published to `{_md_cell(repo_id)}` (schema {SCHEMA}).",
        "rigtune always re-measures a pulled pick on your own machine before serving.",
        "",
        "| Tag | Hardware | Engine | Settings | Workload | Reported tok/s | Accuracy |",
        "|---|---|---|---|---|---:|---|",
    ])
    for tag in sorted(picks):
        e = picks[tag]
        hw_s = f"{e.hardware.gpu_count}x {e.hardware.gpu_name}" if e.hardware.gpu_count else "CPU"
        eng_s = f"{e.engine.name} {e.engine.version}"
        set_s = f"{e.settings.quant}, ctx={e.settings.ctx}, batch={e.settings.batch}"
        if e.settings.tp > 1:
            set_s += f", tp={e.settings.tp}"
        if e.settings.replicas > 1:
            set_s += f", replicas={e.settings.replicas}"
        if e.settings.spec_decode:
            set_s += f", spec={e.settings.spec_decode}"
        if table_kind(e) is not None:
            set_s += f", MoE table: {table_kind(e)}"
        wl_s = f"{e.workload.name} ({e.workload.objective})"
        tok_s = f"{e.metrics.tok_s:.1f}"
        if e.accuracy is not None:
            acc_s = f"{e.accuracy.eval_name}: {e.accuracy.correct}/{e.accuracy.items}"
        else:
            acc_s = "-"
        lines.append(
            f"| `{_md_cell(tag)}` | {_md_cell(hw_s)} | {_md_cell(eng_s)} | {_md_cell(set_s)} "
            f"| {_md_cell(wl_s)} | {tok_s} | {_md_cell(acc_s)} |"
        )
    lines.append("")
    return "\n".join(lines).encode("utf-8")


def _extract_card_tags(readme_bytes: bytes) -> Tuple[str, ...]:
    """Parse simple YAML frontmatter `tags:` list from README.md bytes (used by FakeHub)."""
    try:
        text = readme_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return ()
    if not text.startswith("---\n"):
        return ()
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        return ()
    out: List[str] = []
    in_tags = False
    for line in parts[1].splitlines():
        stripped = line.strip()
        if stripped == "tags:":
            in_tags = True
            continue
        if in_tags:
            if stripped.startswith("- "):
                val = stripped[2:].strip().strip("\"'")
                if val:
                    out.append(val)
            elif stripped and not line.startswith((" ", "\t")):
                in_tags = False
    return tuple(out)


# --------------------------------------------------------------------------- Hub protocol


@dataclass(frozen=True)
class HubRepo:
    """Lightweight repository listing record returned by `Hub.search_repos`."""

    repo_id: str
    author: str
    sha: Optional[str] = None
    tags: Tuple[str, ...] = ()
    downloads: int = 0
    likes: int = 0
    last_modified: Optional[str] = None
    private: bool = False


@runtime_checkable
class Hub(Protocol):
    """Minimal storage interface separating Hub logic from huggingface_hub network calls."""

    def search_repos(self, tags: Sequence[str], limit: int = 50) -> List[HubRepo]: ...

    def repo_private(self, repo_id: str) -> Optional[bool]: ...

    def commit_on_main(self, repo_id: str, commit_sha: str, *, repo_type: str = "model") -> bool: ...

    def resolve_commit(self, repo_id: str, revision: str = "main") -> str: ...

    def list_repo_files(self, repo_id: str, *, revision: str) -> List[str]: ...

    def download_bytes(
        self, repo_id: str, filename: str, *, revision: str, max_bytes: int
    ) -> bytes: ...

    def commit_files(
        self,
        repo_id: str,
        files: Dict[str, bytes],
        *,
        message: str,
        public: bool = False,
        parent_commit: Optional[str] = None,
    ) -> str: ...

    def commit_url(self, repo_id: str, commit_sha: str) -> str: ...


# --------------------------------------------------------------------------- FakeHub (in-memory)


@dataclass
class FakeRepoState:
    repo_id: str
    author: str
    private: bool = True
    commits: Dict[str, Dict[str, bytes]] = field(default_factory=dict)
    main_history: List[str] = field(default_factory=list)
    refs: Dict[str, str] = field(default_factory=dict)
    tags: Tuple[str, ...] = ()
    downloads: int = 0
    likes: int = 0
    last_modified: str = "2026-12-15T00:00:00Z"


class FakeHub:
    """In-memory Git-like dataset Hub for deterministic, zero-network tests.

    Stores immutable commit snapshots so TOCTOU tests can mutate `main` mid-pull and verify that
    commit-pinned downloads still read the exact snapshot resolved earlier.
    """

    def __init__(self) -> None:
        self.repos: Dict[str, FakeRepoState] = {}
        self.model_commits: Dict[str, Set[str]] = {}
        self._seq = 0
        self.on_after_resolve: Optional[Callable[[str, str], None]] = None

    def register_model_commit(self, repo_id: str, commit_sha: str) -> None:
        """Record `commit_sha` as belonging to `repo_id`'s main branch history (for tests)."""
        sha = _require_commit_sha(commit_sha)
        self.model_commits.setdefault(repo_id.lower(), set()).add(sha)

    def set_stats(
        self,
        repo_id: str,
        *,
        downloads: int = 0,
        likes: int = 0,
        last_modified: str = "2026-12-15T00:00:00Z",
        extra_tags: Sequence[str] = (),
    ) -> None:
        state = self.repos[repo_id]
        state.downloads = downloads
        state.likes = likes
        state.last_modified = last_modified
        if extra_tags:
            state.tags = tuple(dict.fromkeys([*state.tags, *extra_tags]))

    def search_repos(self, tags: Sequence[str], limit: int = 50) -> List[HubRepo]:
        wanted = set(tags)
        out: List[HubRepo] = []
        for state in self.repos.values():
            if state.private:
                continue
            if wanted.issubset(set(state.tags)):
                out.append(
                    HubRepo(
                        repo_id=state.repo_id,
                        author=state.author,
                        sha=state.refs.get("main"),
                        tags=state.tags,
                        downloads=state.downloads,
                        likes=state.likes,
                        last_modified=state.last_modified,
                        private=state.private,
                    )
                )
        out.sort(key=lambda r: (-r.downloads, r.repo_id))
        return out[:limit]

    def repo_private(self, repo_id: str) -> Optional[bool]:
        state = self.repos.get(repo_id)
        return state.private if state is not None else None

    def main_commits(self, repo_id: str, *, repo_type: str = "model") -> Set[str]:
        try:
            _check_hub_repo(repo_id, "repo_id")
        except ValueError as exc:
            raise HubError(str(exc)) from None
        if repo_type == "dataset":
            state = self.repos.get(repo_id)
            if state is None:
                return set()
            return set(state.main_history[-MAX_COMMIT_HISTORY_ITEMS:])
        return set(self.model_commits.get(repo_id.lower(), set()))

    def commit_on_main(self, repo_id: str, commit_sha: str, *, repo_type: str = "model") -> bool:
        sha = _require_commit_sha(commit_sha)
        return sha in self.main_commits(repo_id, repo_type=repo_type)

    def resolve_commit(self, repo_id: str, revision: str = "main") -> str:
        state = self.repos.get(repo_id)
        if state is None:
            raise HubNotFoundError(f"Hub repository {repo_id!r} was not found")
        if _HEX40_RE.fullmatch(revision):
            if revision not in state.commits:
                raise HubNotFoundError(f"commit {revision} was not found in {repo_id!r}")
            sha = revision
        elif revision in state.refs:
            sha = state.refs[revision]
        else:
            raise HubNotFoundError(f"revision {revision!r} was not found in {repo_id!r}")
        if self.on_after_resolve is not None:
            self.on_after_resolve(repo_id, sha)
        return sha

    def list_repo_files(self, repo_id: str, *, revision: str) -> List[str]:
        sha = _require_commit_sha(revision)
        state = self.repos.get(repo_id)
        if state is None:
            raise HubNotFoundError(f"Hub repository {repo_id!r} was not found")
        tree = state.commits.get(sha)
        if tree is None:
            raise HubNotFoundError(f"commit {sha} was not found in {repo_id!r}")
        return sorted(tree.keys())

    def download_bytes(
        self, repo_id: str, filename: str, *, revision: str, max_bytes: int
    ) -> bytes:
        sha = _require_commit_sha(revision)
        clean_path = _validate_rel_path(filename)
        state = self.repos.get(repo_id)
        if state is None:
            raise HubNotFoundError(f"Hub repository {repo_id!r} was not found")
        tree = state.commits.get(sha)
        if tree is None:
            raise HubNotFoundError(f"commit {sha} was not found in {repo_id!r}")
        if clean_path not in tree:
            raise HubNotFoundError(f"file {clean_path!r} was not found in {repo_id}@{sha[:12]}")
        data = tree[clean_path]
        if len(data) > max_bytes:
            raise HubSizeError(
                f"refused {repo_id}:{clean_path}: size {len(data)} bytes exceeds {max_bytes}-byte limit"
            )
        return data

    def commit_files(
        self,
        repo_id: str,
        files: Dict[str, bytes],
        *,
        message: str,
        public: bool = False,
        parent_commit: Optional[str] = None,
    ) -> str:
        try:
            _check_hub_repo(repo_id, "repo_id")
        except ValueError as exc:
            raise HubError(str(exc)) from None
        clean_files = {_validate_rel_path(path): bytes(data) for path, data in files.items()}
        author = repo_id.split("/", 1)[0]
        state = self.repos.get(repo_id)
        if state is None:
            if parent_commit is not None:
                raise HubConflictError(f"someone else modified {repo_id}; try again")
            state = FakeRepoState(repo_id=repo_id, author=author, private=not public)
            # Like Hugging Face Hub create_repo, a new repo starts with an initial empty commit on main.
            init_sha = hashlib.sha1(f"{repo_id}\0init\0{self._seq}".encode("utf-8")).hexdigest()
            state.commits[init_sha] = {".gitattributes": b""}
            state.main_history.append(init_sha)
            state.refs["main"] = init_sha
            self.repos[repo_id] = state
        # Like HfApi.create_repo(exist_ok=True), committing never mutates an existing repo's visibility;
        # re-verify real visibility right before committing to catch races during confirmation.
        if state.private != (not public):
            actual = "PRIVATE" if state.private else "PUBLIC"
            wanted = "PUBLIC" if public else "PRIVATE"
            note = (
                f" (nothing was uploaded; an empty dataset repository {repo_id} may have been left on the Hub)"
                if parent_commit is None
                else ""
            )
            raise HubError(
                f"repository {repo_id} is {actual} on the Hub, which does not match expected "
                f"visibility ({wanted}); aborting upload{note}"
            )
        parent_sha = state.refs.get("main")
        if parent_commit is not None:
            want = _require_commit_sha(parent_commit)
            if parent_sha != want:
                raise HubConflictError(f"someone else pushed to {repo_id}; try again")
            effective_parent = want
        else:
            existing_tree = state.commits.get(parent_sha or "", {})
            meaningful = [f for f in existing_tree if f != ".gitattributes"]
            if meaningful:
                raise HubConflictError(f"someone else pushed to {repo_id}; try again")
            effective_parent = parent_sha
        snapshot = dict(state.commits[effective_parent]) if effective_parent else {}
        for path, data in clean_files.items():
            snapshot[path] = data

        self._seq += 1
        h = hashlib.sha1()
        h.update(f"{repo_id}\0{effective_parent or ''}\0{message}\0{self._seq}\0".encode("utf-8"))
        for path in sorted(snapshot):
            h.update(path.encode("utf-8"))
            h.update(b"\0")
            h.update(snapshot[path])
            h.update(b"\0")
        sha = h.hexdigest()

        state.commits[sha] = snapshot
        state.main_history.append(sha)
        state.refs["main"] = sha
        if "README.md" in snapshot:
            card_tags = _extract_card_tags(snapshot["README.md"])
            if card_tags:
                state.tags = card_tags
        return sha

    def commit_url(self, repo_id: str, commit_sha: str) -> str:
        return f"https://huggingface.co/datasets/{repo_id}/commit/{commit_sha}"


# --------------------------------------------------------------------------- HFHub (huggingface_hub)


_NOT_FOUND_ERROR_NAMES = frozenset({
    "RepositoryNotFoundError",
    "EntryNotFoundError",
    "RevisionNotFoundError",
    "RemoteEntryNotFoundError",
})


def _translate_hf_error(action: str, exc: Exception) -> HubError:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    exc_name = type(exc).__name__
    msg = str(exc)
    if status in (401, 403) or exc_name in ("GatedRepoError",):
        return HubError(
            f"Hugging Face Hub refused {action} (authentication or permission error): "
            "run `hf auth login` or set HF_TOKEN with write access"
        )
    if status == 412:
        return HubConflictError(f"someone else pushed while {action}; try again")
    if status == 404 or exc_name in _NOT_FOUND_ERROR_NAMES:
        return HubNotFoundError(f"not found on Hugging Face Hub while {action}: {msg}")
    return HubError(f"Hugging Face Hub failed while {action}: {msg}")


class HFHub:
    """Hugging Face Hub adapter storing rigtune picks in dataset repositories.

    Compatible with `huggingface_hub>=0.23` through `1.33+`: uses `expand=[...]` when `list_datasets`
    accepts it and falls back to `full=True` on older releases (never passing removed `cardData=`).
    """

    def __init__(
        self,
        *,
        token: Optional[str] = None,
        api: Any = None,
        download_fn: Optional[Callable[..., str]] = None,
        session_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._token = token
        self._api = api
        self._download_fn = download_fn
        self._session_fn = session_fn

    def _get_api(self) -> Any:
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self._token)
        return self._api

    def _get_download_fn(self) -> Callable[..., str]:
        if self._download_fn is None:
            from huggingface_hub import hf_hub_download

            self._download_fn = hf_hub_download
        return self._download_fn

    def search_repos(self, tags: Sequence[str], limit: int = 50) -> List[HubRepo]:
        api = self._get_api()
        params = inspect.signature(api.list_datasets).parameters
        kwargs: Dict[str, Any] = {"filter": list(tags), "limit": limit}
        if "expand" in params:
            kwargs["expand"] = ["tags", "sha", "downloads", "likes", "lastModified", "author"]
        elif "full" in params:
            kwargs["full"] = True
        try:
            items = list(api.list_datasets(**kwargs))
        except Exception as exc:
            raise _translate_hf_error("searching repositories", exc) from None
        out: List[HubRepo] = []
        for item in items:
            repo_id = getattr(item, "id", None)
            if not isinstance(repo_id, str) or "/" not in repo_id:
                continue
            author = getattr(item, "author", None) or repo_id.split("/", 1)[0]
            raw_tags = getattr(item, "tags", None) or ()
            sha = getattr(item, "sha", None)
            last_mod = getattr(item, "last_modified", None)
            out.append(
                HubRepo(
                    repo_id=repo_id,
                    author=str(author),
                    sha=sha if isinstance(sha, str) and _HEX40_RE.fullmatch(sha) else None,
                    tags=tuple(str(t) for t in raw_tags),
                    downloads=int(getattr(item, "downloads", 0) or 0),
                    likes=int(getattr(item, "likes", 0) or 0),
                    last_modified=str(last_mod) if last_mod is not None else None,
                    private=bool(getattr(item, "private", False)),
                )
            )
        return out

    def repo_private(self, repo_id: str) -> Optional[bool]:
        api = self._get_api()
        try:
            info = api.repo_info(repo_id=repo_id, repo_type="dataset")
        except Exception as exc:
            err = _translate_hf_error(f"checking visibility of {repo_id}", exc)
            if isinstance(err, HubNotFoundError):
                return None
            raise err from None
        priv = getattr(info, "private", None)
        if priv is None:
            raise HubError(f"Hugging Face Hub did not report visibility for {repo_id}")
        return bool(priv)

    def _uses_paginated_history(self, api: Any) -> bool:
        if self._session_fn is not None:
            return True
        if not (hasattr(api, "endpoint") and hasattr(api, "_build_hf_headers")):
            return False
        try:
            from huggingface_hub import HfApi

            return isinstance(api, HfApi) and type(api).list_repo_commits is HfApi.list_repo_commits
        except Exception:
            return False

    def main_commits(self, repo_id: str, *, repo_type: str = "model") -> Set[str]:
        """Return up to `MAX_COMMIT_HISTORY_PAGES` pages of commit SHAs on `repo_id`'s `main` branch."""
        try:
            _check_hub_repo(repo_id, "repo_id")
        except ValueError as exc:
            raise HubError(str(exc)) from None
        api = self._get_api()
        shas: Set[str] = set()
        if self._uses_paginated_history(api):
            try:
                if self._session_fn is not None:
                    session = self._session_fn()
                else:
                    from huggingface_hub.utils import get_session

                    session = get_session()
                try:
                    from huggingface_hub.utils import hf_raise_for_status as _raise_for_status
                except Exception:
                    _raise_for_status = None

                headers = api._build_hf_headers(token=self._token)
                url: Optional[str] = f"{api.endpoint}/api/{repo_type}s/{repo_id}/commits/main"
                for _ in range(MAX_COMMIT_HISTORY_PAGES):
                    if not url or len(shas) >= MAX_COMMIT_HISTORY_ITEMS:
                        break
                    resp = session.get(url, headers=headers)
                    if _raise_for_status is not None:
                        _raise_for_status(resp)
                    else:
                        resp.raise_for_status()
                    items = resp.json()
                    if not isinstance(items, list) or not items:
                        break
                    for item in items:
                        cid = item.get("id") if isinstance(item, dict) else None
                        if isinstance(cid, str) and _HEX40_RE.fullmatch(cid):
                            shas.add(cid)
                            if len(shas) >= MAX_COMMIT_HISTORY_ITEMS:
                                break
                    links = getattr(resp, "links", None) or {}
                    next_info = links.get("next") if isinstance(links, dict) else None
                    url = next_info.get("url") if isinstance(next_info, dict) else None
            except Exception as exc:
                raise _translate_hf_error(f"checking commit history of {repo_id}", exc) from None
            return shas

        try:
            commits = api.list_repo_commits(repo_id=repo_id, repo_type=repo_type, revision="main")
            for c in itertools.islice(commits, MAX_COMMIT_HISTORY_ITEMS):
                cid = getattr(c, "commit_id", None)
                if isinstance(cid, str) and _HEX40_RE.fullmatch(cid):
                    shas.add(cid)
        except Exception as exc:
            raise _translate_hf_error(f"checking commit history of {repo_id}", exc) from None
        return shas

    def commit_on_main(self, repo_id: str, commit_sha: str, *, repo_type: str = "model") -> bool:
        sha = _require_commit_sha(commit_sha)
        return sha in self.main_commits(repo_id, repo_type=repo_type)

    def resolve_commit(self, repo_id: str, revision: str = "main") -> str:
        api = self._get_api()
        try:
            info = api.repo_info(repo_id=repo_id, repo_type="dataset", revision=revision)
        except Exception as exc:
            raise _translate_hf_error(f"resolving {repo_id}@{revision}", exc) from None
        sha = getattr(info, "sha", None)
        if not isinstance(sha, str) or not _HEX40_RE.fullmatch(sha):
            raise HubError(f"Hub did not return a 40-character commit SHA for {repo_id}@{revision}")
        return sha

    def list_repo_files(self, repo_id: str, *, revision: str) -> List[str]:
        sha = _require_commit_sha(revision)
        api = self._get_api()
        try:
            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=sha)
        except Exception as exc:
            raise _translate_hf_error(f"listing files in {repo_id}@{sha[:12]}", exc) from None
        return sorted(str(f) for f in files)

    def download_bytes(
        self, repo_id: str, filename: str, *, revision: str, max_bytes: int
    ) -> bytes:
        sha = _require_commit_sha(revision)
        clean_path = _validate_rel_path(filename)
        api = self._get_api()
        if hasattr(api, "get_paths_info"):
            try:
                infos = api.get_paths_info(
                    repo_id=repo_id, paths=[clean_path], repo_type="dataset", revision=sha
                )
            except Exception as exc:
                raise _translate_hf_error(f"checking size of {repo_id}:{clean_path}", exc) from None
            if not infos:
                raise HubNotFoundError(f"file {clean_path!r} was not found in {repo_id}@{sha[:12]}")
            size = getattr(infos[0], "size", None)
            if isinstance(size, int) and size > max_bytes:
                raise HubSizeError(
                    f"refused {repo_id}:{clean_path}: size {size} bytes exceeds {max_bytes}-byte limit"
                )
        dl = self._get_download_fn()
        try:
            local_path = dl(
                repo_id=repo_id,
                filename=clean_path,
                repo_type="dataset",
                revision=sha,
                token=self._token,
            )
        except Exception as exc:
            raise _translate_hf_error(f"downloading {repo_id}:{clean_path}", exc) from None
        try:
            with open(local_path, "rb") as fh:
                data = fh.read(max_bytes + 1)
        except OSError as exc:
            raise HubError(f"could not read downloaded file for {repo_id}:{clean_path}: {exc}") from None
        if len(data) > max_bytes:
            raise HubSizeError(
                f"refused {repo_id}:{clean_path}: size exceeds {max_bytes}-byte limit"
            )
        return data

    def commit_files(
        self,
        repo_id: str,
        files: Dict[str, bytes],
        *,
        message: str,
        public: bool = False,
        parent_commit: Optional[str] = None,
    ) -> str:
        from huggingface_hub import CommitOperationAdd

        try:
            _check_hub_repo(repo_id, "repo_id")
        except ValueError as exc:
            raise HubError(str(exc)) from None
        if parent_commit is not None:
            parent_commit = _require_commit_sha(parent_commit)
        operations = [
            CommitOperationAdd(path_in_repo=_validate_rel_path(path), path_or_fileobj=bytes(data))
            for path, data in sorted(files.items())
        ]
        api = self._get_api()
        try:
            api.create_repo(repo_id=repo_id, repo_type="dataset", private=not public, exist_ok=True)
        except Exception as exc:
            raise _translate_hf_error(f"preparing repository {repo_id}", exc) from None

        empty_note = (
            f" (nothing was uploaded; an empty dataset repository {repo_id} may have been left on the Hub)"
            if parent_commit is None
            else ""
        )

        # Re-read real visibility and current main SHA after create_repo so a race or visibility flip
        # during user confirmation cannot silently publish privately-labelled data or clobber another first push.
        try:
            info = api.repo_info(repo_id=repo_id, repo_type="dataset", revision="main")
        except Exception as exc:
            err = _translate_hf_error(f"verifying repository {repo_id}", exc)
            raise type(err)(f"{err}{empty_note}") from None
        priv = getattr(info, "private", None)
        if priv is None:
            raise HubError(f"Hugging Face Hub did not report visibility for {repo_id}{empty_note}")
        if bool(priv) != (not public):
            actual = "PRIVATE" if bool(priv) else "PUBLIC"
            wanted = "PUBLIC" if public else "PRIVATE"
            raise HubError(
                f"repository {repo_id} is {actual} on the Hub, which does not match expected "
                f"visibility ({wanted}); aborting upload{empty_note}"
            )
        current_sha = getattr(info, "sha", None)
        if not isinstance(current_sha, str) or not _HEX40_RE.fullmatch(current_sha):
            raise HubError(f"Hub did not return a 40-character commit SHA for {repo_id}@main{empty_note}")

        if parent_commit is None:
            try:
                existing_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=current_sha)
            except Exception as exc:
                err = _translate_hf_error(f"checking files in {repo_id}@{current_sha[:12]}", exc)
                raise type(err)(f"{err}{empty_note}") from None
            meaningful = [str(f) for f in existing_files if str(f) != ".gitattributes"]
            if meaningful:
                raise HubConflictError(f"someone else pushed to {repo_id}; try again")
            effective_parent = current_sha
        else:
            effective_parent = parent_commit

        commit_kwargs: Dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": "dataset",
            "operations": operations,
            "commit_message": message,
            "parent_commit": effective_parent,
        }
        try:
            info = api.create_commit(**commit_kwargs)
        except Exception as exc:
            err = _translate_hf_error(f"committing pick to {repo_id}", exc)
            if isinstance(err, HubConflictError):
                raise err from None
            raise type(err)(f"{err}{empty_note}") from None
        oid = getattr(info, "oid", None)
        if isinstance(oid, str) and _HEX40_RE.fullmatch(oid):
            return oid
        url = str(getattr(info, "commit_url", "") or "")
        tail = url.rstrip("/").rsplit("/", 1)[-1]
        if _HEX40_RE.fullmatch(tail):
            return tail
        raise HubError(f"Hub commit to {repo_id} did not return a commit SHA{empty_note}")

    def commit_url(self, repo_id: str, commit_sha: str) -> str:
        return f"https://huggingface.co/datasets/{repo_id}/commit/{commit_sha}"
