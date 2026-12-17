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
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

from rigtune.hub.client import (
    MAX_COMMIT_HISTORY_ITEMS,
    MAX_INDEX_BYTES,
    MAX_PICKS_PER_REPO,
    Hub,
    HubNotFoundError,
    HubRepo,
    HubSizeError,
    build_index,
    default_pick_tag,
    gpu_tag,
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
    HubSchemaVersionError,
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
MAX_BAD_PICKS_PER_AUTHOR = 2
MAX_SEARCH_REPOS = 60
MAX_SEARCH_DOWNLOADS = 120
MAX_SEARCH_BYTES = 4 * 1024 * 1024
MAX_SEARCH_INDEX_BYTES = 128 * 1024
MAX_INDEX_BYTES_PER_AUTHOR = 256 * 1024
MAX_PICK_BYTES_PER_AUTHOR = 256 * 1024
MAX_REASONS_SHOWN = 5  # of the picks passed over, in an error
MAX_PIN_FAILURES_PER_AUTHOR = 3
MAX_SEARCH_LIST_LIMIT = 1000
_FIT_RANK = {"same": 0, "close": 1, "no": 2}


class _HubPickRefusedError(HubError):
    """A pick itself failed validation, fit, or commit-pin verification (not a transient network error)."""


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


class SearchResults(List[Found]):
    """A `list[Found]` carrying search truncation metadata when safety caps cut a search short."""

    def __init__(
        self,
        items: List[Found],
        *,
        truncated: bool = False,
        truncation_reasons: Tuple[str, ...] = (),
        repos_listed: int = 0,
        repos_scanned: int = 0,
        downloads_used: int = 0,
        bytes_downloaded: int = 0,
        download_errors: int = 0,
    ) -> None:
        super().__init__(items)
        self.truncated = truncated
        self.truncation_reasons = truncation_reasons
        self.repos_listed = repos_listed
        self.repos_scanned = repos_scanned
        self.downloads_used = downloads_used
        self.bytes_downloaded = bytes_downloaded
        self.download_errors = download_errors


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


def _hw_match_key(entry: HubEntry, hw: Optional[HardwareDescriptor]) -> Tuple[int, int]:
    """How closely `entry.hardware` matches local `hw`: exact GPU+VRAM (0) -> close VRAM (1) -> other (2)."""
    if hw is None:
        return (0, 0)
    if not hw.gpus:
        return (0 if entry.hardware.gpu_count == 0 else 2, 0)
    used = hw.gpus[: max(1, min(len(hw.gpus), entry.settings.tp))]
    local_vram = round(min(g.vram_total_bytes for g in used) / 2**30)
    vram_diff = abs(entry.hardware.vram_gib - local_vram) if entry.hardware.vram_gib > 0 else 10_000
    same_name = all(g.name.strip().lower() == entry.hardware.gpu_name.strip().lower() for g in used)
    if same_name and vram_diff <= 1:
        return (0, vram_diff)
    if vram_diff <= 2:
        return (1, vram_diff)
    return (2, vram_diff)


def _rank_key(
    item: Found, hw: Optional[HardwareDescriptor] = None
) -> Tuple[int, Tuple[int, int], int, int, int, int, str, str, str]:
    """Deterministic search ranking: fit -> GPU/VRAM match -> accuracy -> sanity -> downloads -> recency.

    Self-reported `tok_s` is intentionally excluded so inflated numbers cannot game ranking.
    """
    fit_order = _FIT_RANK[item.fit.level] if item.fit is not None else 0
    hw_match = _hw_match_key(item.entry, hw)
    acc = item.entry.accuracy
    acc_order = 0 if (acc is not None and acc.admitted is True) else (2 if (acc is not None and acc.admitted is False) else 1)
    bad_signal = 1 if (item.entry.metrics.suspect or bool(item.entry.metrics.looping_answers)) else 0
    # created_at is validated as ASCII YYYY-MM-DDTHH:MM:SSZ; clamp defensively if constructed otherwise.
    inv_time = "".join(chr(max(0, 0x7F - ord(ch))) for ch in item.entry.created_at if ord(ch) < 0x80)
    return (
        fit_order,
        hw_match,
        acc_order,
        bad_signal,
        -item.downloads,
        -item.likes,
        inv_time,
        item.repo.lower(),
        item.tag,
    )


def _engine_installed(engine: str, hw: Optional[HardwareDescriptor], ver_map: Dict[str, str]) -> bool:
    if hw is None:
        return True
    if engine in ver_map:
        return bool(ver_map[engine])
    return hw.backend_available(engine)


def _local_engine_version(
    engine: str, hw: Optional[HardwareDescriptor], ver_map: Dict[str, str]
) -> Optional[str]:
    if engine in ver_map:
        return ver_map[engine] or None
    if hw is not None:
        return hw.backend_version(engine)
    return None


def _index_pick_score(
    meta: Dict[str, object],
    hw: Optional[HardwareDescriptor],
    ver_map: Dict[str, str],
    tag: str,
) -> Tuple[int, int, int, int, int, str]:
    """Score one `index.json` pick entry before downloading its full JSON (lower is better)."""
    engine = str(meta.get("engine") or "")
    engine_bad = 0 if _engine_installed(engine, hw, ver_map) else 1
    local_ver = _local_engine_version(engine, hw, ver_map)
    meta_ver = meta.get("engine_version")
    ver_miss = 0 if (local_ver and isinstance(meta_ver, str) and meta_ver == local_ver) else 1

    gpu_tier = 0
    vram_diff = 0
    if hw is not None:
        raw_tp = meta.get("tp", 1)
        tp = raw_tp if isinstance(raw_tp, int) and not isinstance(raw_tp, bool) else 1
        raw_gc = meta.get("gpu_count", 1)
        gpu_count = raw_gc if isinstance(raw_gc, int) and not isinstance(raw_gc, bool) else 1
        raw_vram = meta.get("vram_gib", 0)
        vram_gib = raw_vram if isinstance(raw_vram, int) and not isinstance(raw_vram, bool) else 0
        gpu_name = str(meta.get("gpu_name") or "").strip().lower()

        if hw.gpus:
            local_name = hw.gpus[0].name.strip().lower()
            local_vram = round(min(g.vram_total_bytes for g in hw.gpus) / 2**30)
            vram_diff = abs(vram_gib - local_vram) if vram_gib > 0 else 10_000
            if gpu_count == 0 or engine.endswith("-cpu") or tp > len(hw.gpus):
                gpu_tier = 3
            elif gpu_name == local_name and vram_diff <= 2:
                gpu_tier = 0
            elif vram_diff <= 4:
                gpu_tier = 1
            else:
                gpu_tier = 2
        else:
            gpu_tier = 0 if (gpu_count == 0 and engine.endswith("-cpu")) else 3

    acc = meta.get("accuracy_admitted")
    acc_tier = 0 if acc is True else (2 if acc is False else 1)
    return (engine_bad, gpu_tier, vram_diff, ver_miss, acc_tier, tag)


def _repo_tag_priority(repo: HubRepo, hw: Optional[HardwareDescriptor], ver_map: Dict[str, str]) -> Tuple[int, int, int, str]:
    """Order candidate repos before reading `index.json`: GPU tag match -> installed engine tag -> downloads."""
    repo_tags = set(repo.tags)
    gpu_miss = 0
    eng_miss = 0
    if hw is not None:
        if hw.gpus:
            want_gpu = gpu_tag(hw.gpus[0].name)
            gpu_miss = 0 if want_gpu in repo_tags else 1
        installed_tags = {
            f"rigtune-engine-{name}"
            for name in ("vllm", "sglang", "llamacpp-cuda", "llamacpp-cpu", "vllm-cpu")
            if _engine_installed(name, hw, ver_map)
        }
        if installed_tags:
            eng_miss = 0 if (repo_tags & installed_tags) else 1
    return (gpu_miss, eng_miss, -repo.downloads, repo.repo_id)


def search(
    model: str,
    hw: Optional[HardwareDescriptor],
    hub: Hub,
    limit: int = 20,
    *,
    versions: Optional[Dict[str, str]] = None,
    allow_third_party_draft: bool = False,
) -> SearchResults:
    """Search the Hub for validated picks matching `model`, ranked for `hw` if provided.

    Uses two-phase fair scheduling:
      1. Interleaves repositories round-robin across publishers (prioritizing local GPU/engine tags)
         and reads `index.json` first, scoring every tag by its index metadata.
      2. Downloads full `picks/<tag>.json` files round-robin across publishers in best-match order,
         bounded by per-author and global download/byte caps, and reports when a search was cut short.
    """
    try:
        clean_model = _check_hub_repo(model.strip(), "model")
    except ValueError as exc:
        raise HubError(str(exc)) from None
    if limit < 1:
        return SearchResults([])

    ver_map = versions or {}
    tags = ["rigtune", f"rigtune-v{SCHEMA}", model_tag(clean_model)]
    list_limit = min(MAX_SEARCH_LIST_LIMIT, max(limit * 20, 500))

    raw_repos: List[HubRepo] = []
    seen_repo_ids: set[str] = set()
    if hw is not None and hw.gpus:
        for repo in hub.search_repos([*tags, gpu_tag(hw.gpus[0].name)], limit=min(list_limit, 200)):
            key = repo.repo_id.lower()
            if key not in seen_repo_ids:
                seen_repo_ids.add(key)
                raw_repos.append(repo)
    general_repos = hub.search_repos(tags, limit=list_limit)
    for repo in general_repos:
        key = repo.repo_id.lower()
        if key not in seen_repo_ids:
            seen_repo_ids.add(key)
            raw_repos.append(repo)

    truncation_reasons: List[str] = []

    def _note_cut(reason: str) -> None:
        if reason not in truncation_reasons:
            truncation_reasons.append(reason)

    if len(general_repos) >= list_limit:
        _note_cut(f"repository listing cap ({list_limit}) reached")

    # Group repos by author (capped at MAX_REPOS_PER_AUTHOR) and interleave publishers in round-robin order.
    by_author: Dict[str, List[HubRepo]] = {}
    for repo in raw_repos:
        author_key = repo.author.lower()
        by_author.setdefault(author_key, []).append(repo)
    for author_key in by_author:
        by_author[author_key].sort(key=lambda r: _repo_tag_priority(r, hw, ver_map))
        if len(by_author[author_key]) > MAX_REPOS_PER_AUTHOR:
            _note_cut(f"per-publisher repository cap ({MAX_REPOS_PER_AUTHOR}) reached")
            by_author[author_key] = by_author[author_key][:MAX_REPOS_PER_AUTHOR]

    ordered_authors = sorted(
        by_author.keys(),
        key=lambda a: _repo_tag_priority(by_author[a][0], hw, ver_map),
    )
    repo_queue: List[HubRepo] = []
    for round_idx in range(MAX_REPOS_PER_AUTHOR):
        for author_key in ordered_authors:
            if round_idx < len(by_author[author_key]):
                repo_queue.append(by_author[author_key][round_idx])

    author_downloads: Dict[str, int] = {}
    author_index_bytes: Dict[str, int] = {}
    author_pick_bytes: Dict[str, int] = {}
    author_bad_picks: Dict[str, int] = {}
    repos_scanned = 0
    total_downloads = 0
    download_errors = 0
    index_bytes_used = 0
    pick_bytes_used = 0
    index_byte_budget = max(1, MAX_SEARCH_BYTES // 2)
    pick_byte_budget = max(1, MAX_SEARCH_BYTES - index_byte_budget)

    def _download_bounded(
        repo_id: str,
        filename: str,
        commit: str,
        max_bytes: int,
        author_key: str,
        *,
        phase: Literal["index", "pick"],
    ) -> Optional[bytes]:
        nonlocal total_downloads, index_bytes_used, pick_bytes_used
        if total_downloads >= MAX_SEARCH_DOWNLOADS:
            _note_cut(f"download cap ({MAX_SEARCH_DOWNLOADS} files) reached")
            return None
        if author_downloads.get(author_key, 0) >= MAX_DOWNLOADS_PER_AUTHOR:
            _note_cut(f"per-publisher download cap ({MAX_DOWNLOADS_PER_AUTHOR}) reached")
            return None
        if phase == "index":
            phase_budget = index_byte_budget
            remaining_phase = index_byte_budget - index_bytes_used
            remaining_author = MAX_INDEX_BYTES_PER_AUTHOR - author_index_bytes.get(author_key, 0)
        else:
            phase_budget = pick_byte_budget
            remaining_phase = pick_byte_budget - pick_bytes_used
            remaining_author = MAX_PICK_BYTES_PER_AUTHOR - author_pick_bytes.get(author_key, 0)
        if remaining_phase <= 0:
            _note_cut(f"{phase} byte cap ({phase_budget} bytes) reached")
            return None
        if remaining_author <= 0:
            _note_cut(f"per-publisher {phase} byte cap reached")
            return None
        total_downloads += 1
        author_downloads[author_key] = author_downloads.get(author_key, 0) + 1
        cap = min(max_bytes, remaining_phase, remaining_author)
        try:
            data = hub.download_bytes(repo_id, filename, revision=commit, max_bytes=cap)
        except HubSizeError:
            if cap < max_bytes:
                if remaining_phase <= remaining_author:
                    _note_cut(f"{phase} byte cap ({phase_budget} bytes) reached")
                else:
                    _note_cut(f"per-publisher {phase} byte cap reached")
                return None
            raise
        if phase == "index":
            index_bytes_used += len(data)
            author_index_bytes[author_key] = author_index_bytes.get(author_key, 0) + len(data)
        else:
            pick_bytes_used += len(data)
            author_pick_bytes[author_key] = author_pick_bytes.get(author_key, 0) + len(data)
        return data

    # Phase 1: scan index.json across publishers in round-robin order with dedicated download & byte budgets.
    index_budget = min(MAX_SEARCH_REPOS, max(1, MAX_SEARCH_DOWNLOADS // 2))
    Candidate = Tuple[Tuple[int, int, int, int, int, str], HubRepo, str, str]
    pick_queues: Dict[str, List[Candidate]] = {}

    for idx_pos, repo in enumerate(repo_queue):
        if repos_scanned >= index_budget:
            _note_cut(f"repository scan cap ({index_budget} repos) reached ({len(repo_queue) - idx_pos} remaining)")
            break
        if total_downloads >= MAX_SEARCH_DOWNLOADS:
            _note_cut(f"download cap ({MAX_SEARCH_DOWNLOADS} files) reached")
            break
        if index_bytes_used >= index_byte_budget:
            _note_cut(f"index byte cap ({index_byte_budget} bytes) reached")
            break
        author_key = repo.author.lower()
        if author_downloads.get(author_key, 0) >= MAX_DOWNLOADS_PER_AUTHOR:
            _note_cut(f"per-publisher download cap ({MAX_DOWNLOADS_PER_AUTHOR}) reached")
            continue
        if author_index_bytes.get(author_key, 0) >= MAX_INDEX_BYTES_PER_AUTHOR:
            _note_cut("per-publisher index byte cap reached")
            continue
        repos_scanned += 1
        try:
            commit = repo.sha if repo.sha else hub.resolve_commit(repo.repo_id, "main")
            idx_bytes = _download_bounded(
                repo.repo_id, "index.json", commit, MAX_SEARCH_INDEX_BYTES, author_key, phase="index"
            )
            if idx_bytes is None:
                continue
        except HubNotFoundError as exc:
            logger.debug("skipping hub repo %s without index.json: %s", repo.repo_id, exc)
            continue
        except HubSizeError as exc:
            logger.debug("skipping oversized hub index %s: %s", repo.repo_id, exc)
            continue
        except Exception as exc:
            download_errors += 1
            logger.debug("download error reading index for %s: %s", repo.repo_id, exc)
            continue
        try:
            idx = parse_index(idx_bytes)
        except Exception as exc:
            logger.debug("skipping invalid hub index %s: %s", repo.repo_id, exc)
            continue
        if idx["model"].lower() != clean_model.lower():
            logger.debug("skipping tag-spoofed repo %s (index model %s != %s)", repo.repo_id, idx["model"], clean_model)
            continue

        for tag, meta in idx["picks"].items():
            score = _index_pick_score(meta, hw, ver_map, tag)
            pick_queues.setdefault(author_key, []).append((score, repo, commit, tag))

    # Phase 2: download full pick JSONs round-robin across publishers with a separate pick byte budget.
    for author_key in pick_queues:
        pick_queues[author_key].sort(key=lambda item: (item[0], -item[1].downloads, item[1].repo_id))

    active_authors = sorted(
        pick_queues.keys(),
        key=lambda a: (pick_queues[a][0][0], -pick_queues[a][0][1].downloads, a),
    )
    results: List[Found] = []

    while active_authors:
        if total_downloads >= MAX_SEARCH_DOWNLOADS:
            _note_cut(f"download cap ({MAX_SEARCH_DOWNLOADS} files) reached")
            break
        if pick_bytes_used >= pick_byte_budget:
            _note_cut(f"pick byte cap ({pick_byte_budget} bytes) reached")
            break

        next_authors: List[str] = []
        for author_key in active_authors:
            if total_downloads >= MAX_SEARCH_DOWNLOADS:
                _note_cut(f"download cap ({MAX_SEARCH_DOWNLOADS} files) reached")
                break
            if pick_bytes_used >= pick_byte_budget:
                _note_cut(f"pick byte cap ({pick_byte_budget} bytes) reached")
                break
            if author_bad_picks.get(author_key, 0) >= MAX_BAD_PICKS_PER_AUTHOR:
                continue
            queue = pick_queues[author_key]
            if not queue:
                continue
            if author_downloads.get(author_key, 0) >= MAX_DOWNLOADS_PER_AUTHOR:
                _note_cut(f"per-publisher download cap ({MAX_DOWNLOADS_PER_AUTHOR}) reached")
                continue
            if author_pick_bytes.get(author_key, 0) >= MAX_PICK_BYTES_PER_AUTHOR:
                _note_cut("per-publisher pick byte cap reached")
                continue
            _score, repo, commit, tag = queue.pop(0)
            try:
                raw = _download_bounded(
                    repo.repo_id, f"picks/{tag}.json", commit, MAX_ENTRY_BYTES, author_key, phase="pick"
                )
                if raw is None:
                    continue
            except (HubNotFoundError, HubSizeError) as exc:
                logger.debug("skipping missing or oversized pick %s:%s: %s", repo.repo_id, tag, exc)
                author_bad_picks[author_key] = author_bad_picks.get(author_key, 0) + 1
                if queue and author_bad_picks[author_key] < MAX_BAD_PICKS_PER_AUTHOR:
                    next_authors.append(author_key)
                continue
            except Exception as exc:
                # Transient network/Hub errors do NOT mark an honest publisher as serving invalid picks.
                download_errors += 1
                logger.debug("download error reading pick %s:%s: %s", repo.repo_id, tag, exc)
                if queue:
                    if author_downloads.get(author_key, 0) < MAX_DOWNLOADS_PER_AUTHOR:
                        next_authors.append(author_key)
                    else:
                        _note_cut(f"per-publisher download cap ({MAX_DOWNLOADS_PER_AUTHOR}) reached")
                continue
            try:
                entry = parse(raw)
            except Exception as exc:
                logger.debug("skipping invalid pick %s:%s: %s", repo.repo_id, tag, exc)
                author_bad_picks[author_key] = author_bad_picks.get(author_key, 0) + 1
                if queue and author_bad_picks[author_key] < MAX_BAD_PICKS_PER_AUTHOR:
                    next_authors.append(author_key)
                continue
            if entry.model.id.lower() != clean_model.lower():
                logger.debug("skipping spoofed pick %s:%s (%s != %s)", repo.repo_id, tag, entry.model.id, clean_model)
                author_bad_picks[author_key] = author_bad_picks.get(author_key, 0) + 1
                if queue and author_bad_picks[author_key] < MAX_BAD_PICKS_PER_AUTHOR:
                    next_authors.append(author_key)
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
            if queue:
                if author_downloads.get(author_key, 0) >= MAX_DOWNLOADS_PER_AUTHOR:
                    _note_cut(f"per-publisher download cap ({MAX_DOWNLOADS_PER_AUTHOR}) reached")
                elif author_pick_bytes.get(author_key, 0) >= MAX_PICK_BYTES_PER_AUTHOR:
                    _note_cut("per-publisher pick byte cap reached")
                else:
                    next_authors.append(author_key)
        active_authors = next_authors

    results.sort(key=lambda item: _rank_key(item, hw))
    if len(results) > limit:
        _note_cut(f"result limit ({limit} picks) reached ({len(results)} found)")
    return SearchResults(
        results[:limit],
        truncated=bool(truncation_reasons),
        truncation_reasons=tuple(truncation_reasons),
        repos_listed=len(raw_repos),
        repos_scanned=repos_scanned,
        downloads_used=total_downloads,
        bytes_downloaded=index_bytes_used + pick_bytes_used,
        download_errors=download_errors,
    )


class _Histories(Dict[Tuple[str, str], Set[str]]):
    """Each repository's main history, read once a pull, and the lookups that failed: every publisher pins the same
    model, so one the Hub won't answer for would otherwise be asked for again by each of their picks."""

    TRIES = 3

    def __init__(self) -> None:
        super().__init__()
        self.failed: Dict[Tuple[str, str], List[HubError]] = {}

    def read(self, hub: Hub, repo_type: str, repo_id: str) -> Set[str]:
        key = (repo_type, repo_id.lower())
        if key not in self:
            errors = self.failed.setdefault(key, [])
            if len(errors) >= self.TRIES:
                raise errors[-1]
            try:
                self[key] = set(hub.main_commits(repo_id, repo_type=repo_type))
            except HubError as exc:
                errors.append(exc)
                raise
        return self[key]


def _commit_on_main_cached(
    hub: Hub,
    repo_id: str,
    commit_sha: str,
    *,
    repo_type: str,
    commit_cache: Optional[Dict[Tuple[str, str, str], bool]] = None,
    history_cache: Optional[_Histories] = None,
) -> bool:
    key = (repo_type, repo_id.lower(), commit_sha)
    if commit_cache is not None and key in commit_cache:
        return commit_cache[key]
    if (
        history_cache is not None
        and hasattr(hub, "main_commits")
        and "commit_on_main" not in getattr(hub, "__dict__", {})
    ):
        ok = commit_sha in history_cache.read(hub, repo_type, repo_id)
    else:
        ok = hub.commit_on_main(repo_id, commit_sha, repo_type=repo_type)
    if commit_cache is not None:
        commit_cache[key] = ok
    return ok


def _verify_entry_pins(
    entry: HubEntry,
    hub: Hub,
    ref_label: str,
    *,
    commit_cache: Optional[Dict[Tuple[str, str, str], bool]] = None,
    history_cache: Optional[_Histories] = None,
) -> None:
    """Require every pinned model and draft commit SHA to be in its repository's main branch history."""
    from rigtune import speculative

    try:
        pins_of(entry)  # enforces no conflicting commits for the same repo
    except HubError as exc:
        raise _HubPickRefusedError(str(exc)) from None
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
        if not _commit_on_main_cached(
            hub, repo, sha, repo_type="model", commit_cache=commit_cache, history_cache=history_cache
        ):
            raise _HubPickRefusedError(
                f"refused pick {ref_label}: commit {sha} for {repo} is not in its main branch history "
                f"(the newest {MAX_COMMIT_HISTORY_ITEMS} commits)"
            )


def _verify_dataset_commit(
    repo_id: str,
    commit: str,
    hub: Hub,
    *,
    commit_cache: Optional[Dict[Tuple[str, str, str], bool]] = None,
    history_cache: Optional[_Histories] = None,
) -> None:
    """Require the pick repository's own commit SHA to be in its main branch history."""
    if not _commit_on_main_cached(
        hub, repo_id, commit, repo_type="dataset", commit_cache=commit_cache, history_cache=history_cache
    ):
        raise _HubPickRefusedError(
            f"refused pick from {repo_id}@{commit}: commit {commit} is not in {repo_id}'s main branch history "
            f"(the newest {MAX_COMMIT_HISTORY_ITEMS} commits)"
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
    commit_cache: Optional[Dict[Tuple[str, str, str], bool]] = None,
    history_cache: Optional[_Histories] = None,
    verify_dataset_commit: bool = True,
) -> Pulled:
    if verify_dataset_commit:
        _verify_dataset_commit(
            repo_id, commit, hub, commit_cache=commit_cache, history_cache=history_cache
        )
    try:
        raw = hub.download_bytes(repo_id, f"picks/{tag}.json", revision=commit, max_bytes=MAX_ENTRY_BYTES)
    except (HubNotFoundError, HubSizeError) as exc:
        raise _HubPickRefusedError(str(exc)) from None
    try:
        entry = parse(raw)
    except HubError as exc:
        raise _HubPickRefusedError(str(exc)) from None
    digest = hashlib.sha256(raw).hexdigest()
    entry_fit = fit(entry, hw, versions, allow_third_party_draft=allow_third_party_draft)
    if entry_fit.level == "no":
        reasons = "; ".join(entry_fit.reasons) or "incompatible hardware or engine"
        raise _HubPickRefusedError(f"refused pick {repo_id}:{tag}@{commit[:12]}: {reasons}")
    _verify_entry_pins(
        entry,
        hub,
        f"{repo_id}:{tag}@{commit[:12]}",
        commit_cache=commit_cache,
        history_cache=history_cache,
    )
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
        # Do not cap pull's candidate pool at search's 20-row display limit: pull may try every
        # pick collected by search so hostile accounts cannot fill the first 20 slots and hide good picks.
        matches = search(
            parsed.repo,
            hw,
            hub,
            limit=MAX_SEARCH_DOWNLOADS,
            versions=ver_map,
            allow_third_party_draft=allow_third_party_draft,
        )
        if not matches:
            dl_errs = getattr(matches, "download_errors", 0)
            if dl_errs > 0:
                raise HubError(
                    f"could not reach the Hugging Face Hub while searching for {parsed.repo} "
                    f"({dl_errs} download error(s))"
                )
            cut_note = (
                f" (search was cut short: {'; '.join(matches.truncation_reasons)})"
                if getattr(matches, "truncated", False)
                else ""
            )
            raise HubError(f"no Hub picks found for {parsed.repo}{cut_note}")
        usable = [m for m in matches if m.fit is not None and m.fit.level in ("same", "close")]
        if not usable:
            best = matches[0]
            reasons = "; ".join(best.fit.reasons) if best.fit else "no compatible pick"
            dl_errs = getattr(matches, "download_errors", 0)
            cut_note = (
                f"; search was cut short ({'; '.join(matches.truncation_reasons)})"
                if getattr(matches, "truncated", False)
                else ""
            )
            dl_note = f"; {dl_errs} download error(s) during search" if dl_errs > 0 else ""
            raise HubError(
                f"found {len(matches)} pick(s) for {parsed.repo}, but none fits this machine "
                f"(closest {best.ref}: {reasons}){cut_note}{dl_note}"
            )
        skipped: List[Tuple[str, str]] = []
        author_failures: Dict[str, int] = {}
        commit_cache: Dict[Tuple[str, str, str], bool] = {}
        history_cache = _Histories()
        for chosen in usable:
            author_key = chosen.author.lower()
            if author_failures.get(author_key, 0) >= MAX_PIN_FAILURES_PER_AUTHOR:
                continue
            ref_label = f"{chosen.repo}:{chosen.tag}@{chosen.commit}"
            try:
                # `chosen.commit` came directly from search()'s `main` resolution, so skip dataset history check.
                pulled = _pull_exact_tag(
                    chosen.repo,
                    chosen.tag,
                    chosen.commit,
                    hw,
                    hub,
                    versions=ver_map,
                    allow_third_party_draft=allow_third_party_draft,
                    commit_cache=commit_cache,
                    history_cache=history_cache,
                    verify_dataset_commit=False,
                )
            except _HubPickRefusedError as exc:
                fails = author_failures.get(author_key, 0) + 1
                author_failures[author_key] = fails
                logger.info(
                    "passing over hub pick %s (%d/%d failures for %s): %s",
                    ref_label,
                    fails,
                    MAX_PIN_FAILURES_PER_AUTHOR,
                    chosen.author,
                    exc,
                )
                skipped.append((ref_label, str(exc)))
                continue
            except HubError as exc:
                # Transient network/Hub errors do not penalize the publisher's other picks.
                logger.info("passing over hub pick %s after Hub error: %s", ref_label, exc)
                skipped.append((ref_label, str(exc)))
                continue
            return replace(pulled, skipped=tuple(skipped))
        summary = "; ".join(f"{r}: {why}" for r, why in skipped[:MAX_REASONS_SHOWN])
        if len(skipped) > MAX_REASONS_SHOWN:
            summary += f"; and {len(skipped) - MAX_REASONS_SHOWN} more"
        dl_errs = getattr(matches, "download_errors", 0)
        cut_note = (
            f"; search was cut short ({'; '.join(matches.truncation_reasons)})"
            if getattr(matches, "truncated", False)
            else ""
        )
        dl_note = f"; {dl_errs} download error(s) during search" if dl_errs > 0 else ""
        raise HubError(
            f"found {len(usable)} compatible pick(s) for {parsed.repo}, but all were passed over "
            f"({summary}){cut_note}{dl_note}"
        )

    # Specific pick reference: resolve commit SHA FIRST so every download is immutable (anti-TOCTOU).
    commit = hub.resolve_commit(parsed.repo, parsed.revision or "main")
    ref_commit_cache: Dict[Tuple[str, str, str], bool] = {}
    ref_history_cache = _Histories()
    # Only verify dataset history when the caller supplied an explicit revision (could be an unmerged PR commit);
    # when resolved directly from "main" above, the commit is already known to be on main.
    if parsed.revision is not None:
        _verify_dataset_commit(
            parsed.repo,
            commit,
            hub,
            commit_cache=ref_commit_cache,
            history_cache=ref_history_cache,
        )
    if parsed.tag is not None:
        return _pull_exact_tag(
            parsed.repo,
            parsed.tag,
            commit,
            hw,
            hub,
            versions=ver_map,
            allow_third_party_draft=allow_third_party_draft,
            commit_cache=ref_commit_cache,
            history_cache=ref_history_cache,
            verify_dataset_commit=False,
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
    candidates.sort(key=lambda item: _rank_key(item, hw))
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
            _verify_entry_pins(
                chosen.entry,
                hub,
                ref_label,
                commit_cache=ref_commit_cache,
                history_cache=ref_history_cache,
            )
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
    dropped_tags: Tuple[str, ...] = ()
    dropped_reasons: Tuple[Tuple[str, str], ...] = ()
    overwrites_existing_tag: bool = False


def prepare_push(
    entry: HubEntry,
    ref: str,
    hub: Hub,
    public: bool = False,
    *,
    drop_unreadable: Sequence[str] = (),
) -> PreparedPush:
    """Build and verify the exact bytes for `picks/<tag>.json`, `index.json`, and `README.md`.

    Checks visibility, refuses unrelated repositories without `index.json`, aborts if any existing
    pick cannot be read (unless explicitly listed in `drop_unreadable`), and enforces
    `MAX_PICKS_PER_REPO` before anything is uploaded.
    """
    parsed = parse_ref(ref)
    if parsed.revision is not None:
        raise HubError(f"cannot push to a pinned commit ({ref!r}); omit '@<sha>'")
    repo_id = parsed.repo
    tag = validate_tag(parsed.tag or default_pick_tag(entry))
    drop_set: set[str] = set()
    for raw_drop in drop_unreadable:
        clean_drop = validate_tag(raw_drop)
        if clean_drop == tag:
            raise HubError(
                f"tag {clean_drop!r} is being overwritten by this push; omit it from --drop-unreadable"
            )
        drop_set.add(clean_drop)

    existing_private = check_push_visibility(repo_id, public, hub)

    # Defense in depth: verify canonical JSON round-trips cleanly through the strict parser.
    entry_bytes = entry.to_json()
    parse(entry_bytes)

    existing_picks: Dict[str, HubEntry] = {}
    dropped_tags: List[str] = []
    dropped_reasons: List[Tuple[str, str]] = []
    overwrites_existing_tag = False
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
            if drop_set:
                unknown = ", ".join(repr(t) for t in sorted(drop_set))
                raise HubError(f"cannot drop unknown tag(s) {unknown}: {repo_id} has no index.json")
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
            overwrites_existing_tag = tag in idx["picks"]
            unknown_drops = sorted(t for t in drop_set if t not in idx["picks"])
            if unknown_drops:
                raise HubError(
                    f"cannot drop unknown tag(s) {', '.join(repr(t) for t in unknown_drops)}: "
                    f"not listed in {repo_id} index.json"
                )
            unreadable: List[Tuple[str, str]] = []
            network_errors: List[Tuple[str, str]] = []
            newer_schema: List[Tuple[str, str]] = []
            for old_tag in sorted(idx["picks"]):
                if old_tag == tag:
                    continue
                try:
                    old_raw = hub.download_bytes(
                        repo_id, f"picks/{old_tag}.json", revision=prev_sha, max_bytes=MAX_ENTRY_BYTES
                    )
                except HubNotFoundError:
                    reason = "missing on Hub"
                    if old_tag in drop_set:
                        dropped_tags.append(old_tag)
                        dropped_reasons.append((old_tag, reason))
                    else:
                        unreadable.append((old_tag, reason))
                    continue
                except HubSizeError as exc:
                    reason = f"invalid ({exc})"
                    if old_tag in drop_set:
                        dropped_tags.append(old_tag)
                        dropped_reasons.append((old_tag, reason))
                    else:
                        unreadable.append((old_tag, reason))
                    continue
                except HubError as exc:
                    # Transient network/Hub errors must NEVER be droppable via --drop-unreadable.
                    network_errors.append((old_tag, str(exc)))
                    continue
                try:
                    parsed_old = parse(old_raw)
                except HubSchemaVersionError as exc:
                    # Newer-schema picks written by a newer rigtune must NEVER be droppable.
                    newer_schema.append((old_tag, str(exc)))
                    continue
                except HubError as exc:
                    reason = f"invalid ({exc})"
                    if old_tag in drop_set:
                        dropped_tags.append(old_tag)
                        dropped_reasons.append((old_tag, reason))
                    else:
                        unreadable.append((old_tag, reason))
                    continue
                if old_tag in drop_set:
                    raise HubError(
                        f"refusing to drop readable pick {old_tag!r} in {repo_id}: "
                        "only missing or invalid picks can be removed with --drop-unreadable"
                    )
                existing_picks[old_tag] = parsed_old

            if network_errors:
                details = "; ".join(f"{t!r} (picks/{t}.json: {why})" for t, why in network_errors)
                raise HubError(
                    f"cannot update {repo_id}: could not download {len(network_errors)} existing pick(s) "
                    f"({details}); try again when the Hugging Face Hub is reachable"
                )
            if newer_schema:
                details = "; ".join(f"{t!r} (picks/{t}.json: {why})" for t, why in newer_schema)
                raise HubError(
                    f"cannot update {repo_id}: {len(newer_schema)} existing pick(s) use a newer schema "
                    f"({details}); update rigtune before pushing to this repository"
                )
            if unreadable:
                details = "; ".join(f"{t!r} (picks/{t}.json: {why})" for t, why in unreadable)
                drop_flags = " ".join(f"--drop-unreadable {t}" for t, _ in unreadable)
                if len(unreadable) == 1:
                    only_tag = unreadable[0][0]
                    hint = (
                        f"overwrite {repo_id}:{only_tag} to repair it, "
                        f"pass `{drop_flags}` to drop it from index.json, or push to a new repository"
                    )
                else:
                    hint = (
                        f"pass `{drop_flags}` to drop them from index.json, "
                        "or push to a new repository"
                    )
                raise HubError(
                    f"cannot update {repo_id}: {len(unreadable)} existing pick(s) are missing or invalid "
                    f"({details}); {hint}"
                )
    elif drop_set:
        unknown = ", ".join(repr(t) for t in sorted(drop_set))
        raise HubError(f"cannot drop unknown tag(s) {unknown}: repository {repo_id} does not exist yet")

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
        dropped_tags=tuple(dropped_tags),
        dropped_reasons=tuple(dropped_reasons),
        overwrites_existing_tag=overwrites_existing_tag,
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


def push(
    entry: HubEntry,
    ref: str,
    hub: Hub,
    public: bool = False,
    *,
    drop_unreadable: Sequence[str] = (),
) -> str:
    """Publish `entry` to `ref` (`owner/repo` or `owner/repo:tag`) in one atomic commit.

    Repositories are created private by default (`public=False`). Returns the Hub commit URL.
    """
    return commit_push(prepare_push(entry, ref, hub, public=public, drop_unreadable=drop_unreadable), hub)
