"""Hub search, pull, and push orchestration.

Reference grammar (DECISIONS.md §2):
  - `owner/name` (no `:tag`, no `@commit`): a model ID to search for on the Hub.
  - `owner/repo:tag`, `owner/repo@<40-char-sha>`, or `owner/repo:tag@<40-char-sha>`: a specific pick.

Security invariants enforced here:
  - `search()` never trusts Hub tags alone: it parses `index.json` and each `picks/<tag>.json` as
    hostile input, verifies `entry.model.id` matches the requested model, caps repositories per
    author against SEO spam, and never ranks by self-reported `tok_s`.
  - `pull()` resolves a 40-character commit SHA before downloading any file (preventing TOCTOU
    swaps on floating `main`), computes the exact `sha256` of downloaded bytes, and refuses
    incompatible hardware or unknown third-party drafters unless opted in.
  - `push()` defaults to private repositories, refuses mixing models in one repo, preserves prior
    tags in `index.json` and `README.md`, and writes everything in one atomic commit.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from typing import Dict, List, Literal, Optional, Tuple

from rigtune.hub.client import (
    MAX_INDEX_BYTES,
    MAX_PICKS_PER_REPO,
    Hub,
    HubNotFoundError,
    build_index,
    default_pick_tag,
    model_tag,
    parse_index,
    render_card_readme,
    validate_tag,
)
from rigtune.hub.entry import (
    MAX_ENTRY_BYTES,
    SCHEMA,
    HubEntry,
    HubError,
    _check_commit,
    _check_hub_repo,
    parse,
    pins_of,
)
from rigtune.hub.fit import Fit, fit
from rigtune.models import HardwareDescriptor

logger = logging.getLogger(__name__)

MAX_REPOS_PER_AUTHOR = 3
MAX_DOWNLOADS_PER_AUTHOR = 12
MAX_SEARCH_REPOS = 30
MAX_SEARCH_DOWNLOADS = 60
MAX_SEARCH_BYTES = 4 * 1024 * 1024
MAX_SEARCH_LIST_LIMIT = 500
_FIT_RANK = {"same": 0, "close": 1, "no": 2}


@dataclass(frozen=True)
class ParsedRef:
    """Parsed Hub reference distinguishing a model lookup from a specific pick address."""

    kind: Literal["model", "pick"]
    repo: str
    tag: Optional[str] = None
    revision: Optional[str] = None


@dataclass(frozen=True)
class Found:
    """One validated pick returned by `search()`."""

    repo: str
    author: str
    commit: str
    tag: str
    entry: HubEntry
    fit: Optional[Fit]
    downloads: int = 0
    likes: int = 0
    last_modified: Optional[str] = None

    @property
    def ref(self) -> str:
        return f"{self.repo}:{self.tag}"


@dataclass(frozen=True)
class Pulled:
    """One commit-pinned, fit-checked pick returned by `pull()`."""

    entry: HubEntry
    repo: str
    author: str
    commit: str
    tag: str
    fit: Fit
    sha256: str
    raw_bytes: bytes = b""
    skipped: Tuple[Tuple[str, str], ...] = ()

    @property
    def pinned_ref(self) -> str:
        return f"{self.repo}:{self.tag}@{self.commit}"


def parse_ref(ref: str) -> ParsedRef:
    """Parse `owner/name` (model) vs `owner/repo:tag` / `owner/repo@sha` / `owner/repo:tag@sha`."""
    if not isinstance(ref, str) or not ref.strip():
        raise HubError("Hub reference cannot be empty")
    text = ref.strip()

    revision: Optional[str] = None
    if "@" in text:
        head, _, rev_raw = text.rpartition("@")
        if not rev_raw:
            raise HubError(f"invalid Hub reference {ref!r}: empty revision after '@'")
        try:
            revision = _check_commit(rev_raw, "revision")
        except ValueError as exc:
            raise HubError(f"invalid Hub reference {ref!r}: {exc}") from None
        text = head

    tag: Optional[str] = None
    if ":" in text:
        repo_part, _, tag_raw = text.partition(":")
        if ":" in tag_raw or not tag_raw:
            raise HubError(f"invalid Hub reference {ref!r}: expected 'owner/repo:tag'")
        tag = validate_tag(tag_raw)
        repo_raw = repo_part
    else:
        repo_raw = text

    try:
        repo = _check_hub_repo(repo_raw, "repository")
    except ValueError as exc:
        raise HubError(f"invalid Hub reference {ref!r}: {exc}") from None

    kind: Literal["model", "pick"] = "pick" if (tag is not None or revision is not None) else "model"
    return ParsedRef(kind=kind, repo=repo, tag=tag, revision=revision)


def _rank_key(item: Found) -> Tuple[int, int, int, int, int, str, str, str]:
    """Deterministic search ranking: fit -> accuracy -> sanity -> downloads -> recency.

    Self-reported `tok_s` is intentionally excluded so inflated numbers cannot game ranking.
    """
    fit_order = _FIT_RANK[item.fit.level] if item.fit is not None else 0
    acc = item.entry.accuracy
    acc_order = 0 if (acc is not None and acc.admitted is True) else (2 if (acc is not None and acc.admitted is False) else 1)
    bad_signal = 1 if (item.entry.metrics.suspect or bool(item.entry.metrics.looping_answers)) else 0
    # created_at is validated as ASCII YYYY-MM-DDTHH:MM:SSZ; clamp defensively if constructed otherwise.
    inv_time = "".join(chr(max(0, 0x7F - ord(ch))) for ch in item.entry.created_at if ord(ch) < 0x80)
    return (
        fit_order,
        acc_order,
        bad_signal,
        -item.downloads,
        -item.likes,
        inv_time,
        item.repo.lower(),
        item.tag,
    )


def search(
    model: str,
    hw: Optional[HardwareDescriptor],
    hub: Hub,
    limit: int = 20,
    *,
    versions: Optional[Dict[str, str]] = None,
    allow_third_party_draft: bool = False,
) -> List[Found]:
    """Search the Hub for validated picks matching `model`, ranked for `hw` if provided."""
    try:
        clean_model = _check_hub_repo(model.strip(), "model")
    except ValueError as exc:
        raise HubError(str(exc)) from None
    if limit < 1:
        return []

    tags = ["rigtune", f"rigtune-v{SCHEMA}", model_tag(clean_model)]
    list_limit = min(MAX_SEARCH_LIST_LIMIT, max(limit * 10, 200))
    repos = hub.search_repos(tags, limit=list_limit)

    author_counts: Dict[str, int] = {}
    author_downloads: Dict[str, int] = {}
    repos_tried = 0
    total_downloads = 0
    total_bytes = 0
    results: List[Found] = []
    ver_map = versions or {}

    def _download_bounded(repo_id: str, filename: str, commit: str, max_bytes: int, author_key: str) -> Optional[bytes]:
        nonlocal total_downloads, total_bytes
        if total_downloads >= MAX_SEARCH_DOWNLOADS or total_bytes >= MAX_SEARCH_BYTES:
            return None
        if author_downloads.get(author_key, 0) >= MAX_DOWNLOADS_PER_AUTHOR:
            return None
        remaining = MAX_SEARCH_BYTES - total_bytes
        if remaining <= 0:
            return None
        total_downloads += 1
        author_downloads[author_key] = author_downloads.get(author_key, 0) + 1
        data = hub.download_bytes(repo_id, filename, revision=commit, max_bytes=min(max_bytes, remaining))
        total_bytes += len(data)
        return data

    for repo in repos:
        if repos_tried >= MAX_SEARCH_REPOS or total_downloads >= MAX_SEARCH_DOWNLOADS or total_bytes >= MAX_SEARCH_BYTES:
            break
        author_key = repo.author.lower()
        if author_counts.get(author_key, 0) >= MAX_REPOS_PER_AUTHOR:
            continue
        if author_downloads.get(author_key, 0) >= MAX_DOWNLOADS_PER_AUTHOR:
            continue
        # Count every repository tried against the author cap so invalid/spoofed repos cannot bypass it.
        author_counts[author_key] = author_counts.get(author_key, 0) + 1
        repos_tried += 1
        try:
            commit = repo.sha if repo.sha else hub.resolve_commit(repo.repo_id, "main")
            idx_bytes = _download_bounded(repo.repo_id, "index.json", commit, MAX_INDEX_BYTES, author_key)
            if idx_bytes is None:
                continue
            idx = parse_index(idx_bytes)
        except Exception as exc:
            logger.debug("skipping hub repo %s: %s", repo.repo_id, exc)
            continue
        if idx["model"].lower() != clean_model.lower():
            logger.debug("skipping tag-spoofed repo %s (index model %s != %s)", repo.repo_id, idx["model"], clean_model)
            continue

        for tag in sorted(idx["picks"]):
            if total_downloads >= MAX_SEARCH_DOWNLOADS or total_bytes >= MAX_SEARCH_BYTES:
                break
            if author_downloads.get(author_key, 0) >= MAX_DOWNLOADS_PER_AUTHOR:
                break
            try:
                raw = _download_bounded(repo.repo_id, f"picks/{tag}.json", commit, MAX_ENTRY_BYTES, author_key)
                if raw is None:
                    break
                entry = parse(raw)
            except Exception as exc:
                logger.debug("skipping invalid pick %s:%s: %s", repo.repo_id, tag, exc)
                continue
            if entry.model.id.lower() != clean_model.lower():
                logger.debug("skipping spoofed pick %s:%s (%s != %s)", repo.repo_id, tag, entry.model.id, clean_model)
                continue
            entry_fit = (
                fit(entry, hw, ver_map, allow_third_party_draft=allow_third_party_draft)
                if hw is not None
                else None
            )
            results.append(
                Found(
                    repo=repo.repo_id,
                    author=repo.author,
                    commit=commit,
                    tag=tag,
                    entry=entry,
                    fit=entry_fit,
                    downloads=repo.downloads,
                    likes=repo.likes,
                    last_modified=repo.last_modified,
                )
            )

    results.sort(key=_rank_key)
    return results[:limit]


def _verify_entry_pins(entry: HubEntry, hub: Hub, ref_label: str) -> None:
    """Require every pinned model and draft commit SHA to be in its repository's main branch history."""
    from rigtune import speculative

    pins_of(entry)  # enforces no conflicting commits for the same repo
    checks: List[Tuple[str, str]] = [(entry.model.id, entry.model.revision)]
    if entry.settings.spec_decode and entry.settings.spec_revision:
        _, second, _ = speculative.parse(entry.settings.spec_decode)
        if second:
            checks.append((second, entry.settings.spec_revision))
    seen: set[Tuple[str, str]] = set()
    for repo, sha in checks:
        pair = (repo.lower(), sha)
        if pair in seen:
            continue
        seen.add(pair)
        if not hub.commit_on_main(repo, sha, repo_type="model"):
            raise HubError(
                f"refused pick {ref_label}: commit {sha} for {repo} is not in its main branch history"
            )


def _verify_dataset_commit(repo_id: str, commit: str, hub: Hub) -> None:
    """Require the pick repository's own commit SHA to be in its main branch history."""
    if not hub.commit_on_main(repo_id, commit, repo_type="dataset"):
        raise HubError(
            f"refused pick from {repo_id}@{commit}: commit {commit} is not in {repo_id}'s main branch history"
        )


def _pull_exact_tag(
    repo_id: str,
    tag: str,
    commit: str,
    hw: HardwareDescriptor,
    hub: Hub,
    *,
    versions: Dict[str, str],
    allow_third_party_draft: bool,
) -> Pulled:
    _verify_dataset_commit(repo_id, commit, hub)
    raw = hub.download_bytes(repo_id, f"picks/{tag}.json", revision=commit, max_bytes=MAX_ENTRY_BYTES)
    entry = parse(raw)
    digest = hashlib.sha256(raw).hexdigest()
    entry_fit = fit(entry, hw, versions, allow_third_party_draft=allow_third_party_draft)
    if entry_fit.level == "no":
        reasons = "; ".join(entry_fit.reasons) or "incompatible hardware or engine"
        raise HubError(f"refused pick {repo_id}:{tag}@{commit[:12]}: {reasons}")
    _verify_entry_pins(entry, hub, f"{repo_id}:{tag}@{commit[:12]}")
    return Pulled(
        entry=entry,
        repo=repo_id,
        author=repo_id.split("/", 1)[0],
        commit=commit,
        tag=tag,
        fit=entry_fit,
        sha256=digest,
        raw_bytes=raw,
    )


def pull(
    ref: str,
    hw: HardwareDescriptor,
    hub: Hub,
    *,
    versions: Optional[Dict[str, str]] = None,
    allow_third_party_draft: bool = False,
) -> Pulled:
    """Resolve, download (commit-pinned), validate, and fit-check a Hub pick."""
    parsed = parse_ref(ref)
    ver_map = versions or {}

    if parsed.kind == "model":
        matches = search(
            parsed.repo,
            hw,
            hub,
            limit=20,
            versions=ver_map,
            allow_third_party_draft=allow_third_party_draft,
        )
        if not matches:
            raise HubError(f"no Hub picks found for {parsed.repo}")
        usable = [m for m in matches if m.fit is not None and m.fit.level in ("same", "close")]
        if not usable:
            best = matches[0]
            reasons = "; ".join(best.fit.reasons) if best.fit else "no compatible pick"
            raise HubError(
                f"found {len(matches)} pick(s) for {parsed.repo}, but none fits this machine "
                f"(closest {best.ref}: {reasons})"
            )
        skipped: List[Tuple[str, str]] = []
        for chosen in usable:
            ref_label = f"{chosen.repo}:{chosen.tag}@{chosen.commit}"
            try:
                pulled = _pull_exact_tag(
                    chosen.repo,
                    chosen.tag,
                    chosen.commit,
                    hw,
                    hub,
                    versions=ver_map,
                    allow_third_party_draft=allow_third_party_draft,
                )
            except HubError as exc:
                logger.info("passing over hub pick %s: %s", ref_label, exc)
                skipped.append((ref_label, str(exc)))
                continue
            return replace(pulled, skipped=tuple(skipped))
        summary = "; ".join(f"{r}: {why}" for r, why in skipped)
        raise HubError(
            f"found {len(usable)} compatible pick(s) for {parsed.repo}, but all were passed over ({summary})"
        )

    # Specific pick reference: resolve commit SHA FIRST so every download is immutable (anti-TOCTOU).
    commit = hub.resolve_commit(parsed.repo, parsed.revision or "main")
    _verify_dataset_commit(parsed.repo, commit, hub)
    if parsed.tag is not None:
        return _pull_exact_tag(
            parsed.repo,
            parsed.tag,
            commit,
            hw,
            hub,
            versions=ver_map,
            allow_third_party_draft=allow_third_party_draft,
        )

    # Commit-only reference (`owner/repo@<sha>`): read index.json at that commit and pick best fit.
    idx_bytes = hub.download_bytes(parsed.repo, "index.json", revision=commit, max_bytes=MAX_INDEX_BYTES)
    idx = parse_index(idx_bytes)
    if not idx["picks"]:
        raise HubError(f"repository {parsed.repo}@{commit[:12]} contains no picks")
    author = parsed.repo.split("/", 1)[0]
    candidates: List[Found] = []
    raw_by_tag: Dict[str, bytes] = {}
    for tag in sorted(idx["picks"]):
        try:
            raw = hub.download_bytes(parsed.repo, f"picks/{tag}.json", revision=commit, max_bytes=MAX_ENTRY_BYTES)
            entry = parse(raw)
        except HubError as exc:
            logger.debug("skipping invalid pick %s:%s@%s: %s", parsed.repo, tag, commit[:12], exc)
            continue
        raw_by_tag[tag] = raw
        entry_fit = fit(entry, hw, ver_map, allow_third_party_draft=allow_third_party_draft)
        candidates.append(Found(repo=parsed.repo, author=author, commit=commit, tag=tag, entry=entry, fit=entry_fit))
    if not candidates:
        raise HubError(f"repository {parsed.repo}@{commit[:12]} has no valid picks")
    candidates.sort(key=_rank_key)
    usable = [c for c in candidates if c.fit is not None and c.fit.level in ("same", "close")]
    if not usable:
        best = candidates[0]
        reasons = "; ".join(best.fit.reasons) if best.fit else "incompatible"
        raise HubError(f"no pick in {parsed.repo}@{commit[:12]} fits this machine ({best.tag}: {reasons})")
    skipped_at: List[Tuple[str, str]] = []
    for chosen in usable:
        assert chosen.fit is not None
        ref_label = f"{parsed.repo}:{chosen.tag}@{commit}"
        try:
            _verify_entry_pins(chosen.entry, hub, ref_label)
        except HubError as exc:
            logger.info("passing over hub pick %s: %s", ref_label, exc)
            skipped_at.append((ref_label, str(exc)))
            continue
        return Pulled(
            entry=chosen.entry,
            repo=parsed.repo,
            author=author,
            commit=commit,
            tag=chosen.tag,
            fit=chosen.fit,
            sha256=hashlib.sha256(raw_by_tag[chosen.tag]).hexdigest(),
            raw_bytes=raw_by_tag[chosen.tag],
            skipped=tuple(skipped_at),
        )
    summary = "; ".join(f"{r}: {why}" for r, why in skipped_at)
    raise HubError(
        f"all {len(usable)} compatible pick(s) in {parsed.repo}@{commit} were passed over ({summary})"
    )


def check_push_visibility(repo_id: str, public: bool, hub: Hub) -> Optional[bool]:
    """Verify target repository visibility before preview/upload; return existing `private` or None.

    `HfApi.create_repo(exist_ok=True)` never changes an existing repository's visibility, so pushing
    with a mismatched `public` flag would lie about what becomes public or private.
    """
    existing_private = hub.repo_private(repo_id)
    if existing_private is False and not public:
        raise HubError(
            f"repository {repo_id} already exists and is PUBLIC, but push defaults to private; "
            "pass --public to confirm publishing to this public repository"
        )
    if existing_private is True and public:
        raise HubError(
            f"repository {repo_id} already exists and is PRIVATE; "
            "change its visibility on the Hugging Face Hub first, or omit --public to push privately"
        )
    return existing_private


@dataclass(frozen=True)
class PreparedPush:
    """Exact files and metadata assembled before previewing and committing a Hub push."""

    repo_id: str
    tag: str
    public: bool
    existing_private: Optional[bool]
    parent_commit: Optional[str]
    files: Dict[str, bytes]
    message: str


def prepare_push(entry: HubEntry, ref: str, hub: Hub, public: bool = False) -> PreparedPush:
    """Build and verify the exact bytes for `picks/<tag>.json`, `index.json`, and `README.md`.

    Checks visibility, refuses unrelated repositories without `index.json`, aborts if any existing
    pick cannot be read, and enforces `MAX_PICKS_PER_REPO` before anything is uploaded.
    """
    parsed = parse_ref(ref)
    if parsed.revision is not None:
        raise HubError(f"cannot push to a pinned commit ({ref!r}); omit '@<sha>'")
    repo_id = parsed.repo
    tag = validate_tag(parsed.tag or default_pick_tag(entry))
    existing_private = check_push_visibility(repo_id, public, hub)

    # Defense in depth: verify canonical JSON round-trips cleanly through the strict parser.
    entry_bytes = entry.to_json()
    parse(entry_bytes)

    existing_picks: Dict[str, HubEntry] = {}
    try:
        prev_sha = hub.resolve_commit(repo_id, "main")
    except HubNotFoundError:
        prev_sha = None

    if prev_sha is not None:
        try:
            idx_bytes = hub.download_bytes(repo_id, "index.json", revision=prev_sha, max_bytes=MAX_INDEX_BYTES)
        except HubNotFoundError:
            idx_bytes = None
        if idx_bytes is None:
            existing_files = [f for f in hub.list_repo_files(repo_id, revision=prev_sha) if f != ".gitattributes"]
            if existing_files:
                sample = ", ".join(existing_files[:3])
                raise HubError(
                    f"repository {repo_id} already contains files ({sample}) without a rigtune index.json; "
                    "refusing to overwrite an unrelated dataset repository"
                )
        else:
            idx = parse_index(idx_bytes)
            if idx["model"].lower() != entry.model.id.lower():
                raise HubError(
                    f"repository {repo_id} holds picks for model {idx['model']!r}, not {entry.model.id!r}: "
                    "use one dataset repository per model"
                )
            for old_tag in sorted(idx["picks"]):
                if old_tag == tag:
                    continue
                old_raw = hub.download_bytes(
                    repo_id, f"picks/{old_tag}.json", revision=prev_sha, max_bytes=MAX_ENTRY_BYTES
                )
                existing_picks[old_tag] = parse(old_raw)

    picks = {**existing_picks, tag: entry}
    if len(picks) > MAX_PICKS_PER_REPO:
        raise HubError(
            f"repository {repo_id} cannot exceed {MAX_PICKS_PER_REPO} picks "
            f"(currently has {len(existing_picks)}); start a new repository or overwrite an existing tag"
        )

    files = {
        f"picks/{tag}.json": entry_bytes,
        "index.json": build_index(entry.model.id, picks),
        "README.md": render_card_readme(repo_id, entry.model.id, picks),
    }
    return PreparedPush(
        repo_id=repo_id,
        tag=tag,
        public=public,
        existing_private=existing_private,
        parent_commit=prev_sha,
        files=files,
        message=f"Add rigtune pick {tag} for {entry.model.id}",
    )


def commit_push(prepared: PreparedPush, hub: Hub) -> str:
    """Upload the exact files in `prepared` in one atomic commit pinned to `parent_commit`."""
    commit_sha = hub.commit_files(
        prepared.repo_id,
        prepared.files,
        message=prepared.message,
        public=prepared.public,
        parent_commit=prepared.parent_commit,
    )
    return hub.commit_url(prepared.repo_id, commit_sha)


def push(entry: HubEntry, ref: str, hub: Hub, public: bool = False) -> str:
    """Publish `entry` to `ref` (`owner/repo` or `owner/repo:tag`) in one atomic commit.

    Repositories are created private by default (`public=False`). Returns the Hub commit URL.
    """
    return commit_push(prepare_push(entry, ref, hub, public=public), hub)
