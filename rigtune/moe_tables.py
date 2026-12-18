"""vLLM's fused-MoE kernel tables: which one a launch lacked, a shipped table to try in its place, and where rigtune
keeps the tables it stages for a launch.

vLLM picks the Triton fused-MoE kernel's tile sizes from a JSON table named after the expert count, the expert
width, the card and the weight type (vllm 0.33.0 model_executor/layers/fused_moe/fused_moe.py get_config_file_name
:1095-1107, get_moe_configs :1111-1168). It reads VLLM_TUNED_CONFIG_FOLDER first, then its own configs/ folder, and
with neither it logs "Using default MoE config. Performance might be sub-optimal!" and uses get_default_config. A
table maps batch sizes (M, the tokens in one MoE forward) to tile settings; vLLM takes the row nearest each M.

On an RTX PRO 6000 Blackwell Server Edition, Gemma 4 26B FP8 found no table on all 22 starts of the 17 Dec 2026 session
(E=128,N=704,...,dtype=fp8_w8a8), while vLLM ships that shape for the Workstation Edition of the same chip. A table
from a sibling card is one candidate, launched and measured like any other kernel setting, and credited only when the
engine's log says it loaded it (memlog._MOE_HIT). Nothing here writes to vLLM's own folder.

A table set is stored once under its content digest (`Config.kernels` holds `moecfg=<digest>`) and staged for a
launch as a private folder holding only its files, which vLLM is pointed at with VLLM_TUNED_CONFIG_FOLDER. Every
other reader of that variable in vLLM 0.33 (mamba_ssm.py:84, the LoRA op configs) falls back to its own files when the
folder lacks theirs; the LoRA path is taken only with LoRA, which rigtune never enables.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from rigtune import paths

FORMAT = 1
DIGEST_LEN = 16
ENV = "VLLM_TUNED_CONFIG_FOLDER"

# The file name vLLM builds: "E={E},N={N},device_name={name}[,dtype={dtype}][,block_shape=[n,k]].json".
_NAME = re.compile(r"^E=(\d+),N=(\d+),device_name=([A-Za-z0-9_.\-]+)(?:,dtype=([a-z0-9_]+))?"
                   r"(?:,block_shape=\[(\d+),(\d+)\])?\.json$")

# Cards that are one chip under two names, whose tables are tried for each other. An explicit list, never a fuzzy
# match: a table tuned on another chip, or another power limit, is a different measurement. vLLM's names are the
# NVML names with spaces as underscores (utils/platform_utils.py get_device_name_as_file_name).
#   RTX PRO 6000 Blackwell Server Edition / Workstation Edition: both GB202 with 96 GB of GDDR7 and 600 W
SIBLINGS: Dict[str, str] = {
    "NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition": "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition",
    "NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition": "NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition",
}

# What a row may hold, for an NVIDIA card: the Triton kernel's tile settings, each a whole number in a range seen in
# vLLM's shipped tables (338 files, v0.33.0), powers of two where every shipped value is one. Anything else is refused.
_POW2 = {"BLOCK_SIZE_M": (8, 256), "BLOCK_SIZE_N": (16, 256), "BLOCK_SIZE_K": (32, 256), "GROUP_SIZE_M": (1, 128),
         "num_warps": (1, 16)}
_RANGE = {"num_stages": (1, 8), "SPLIT_K": (1, 1), "num_ctas": (1, 1)}
REQUIRED = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages")
MAX_ROWS = 64
MAX_M = 1 << 20


@dataclass(frozen=True)
class TableName:
    experts: int
    width: int
    device: str
    dtype: Optional[str]
    block_shape: Optional[Tuple[int, int]]


def parse_name(name: str) -> Optional[TableName]:
    """The parts of a table's file name, or None when it is not one vLLM builds."""
    m = _NAME.fullmatch(name)  # `$` alone would let a trailing newline through
    if not m:
        return None
    block = (int(m.group(5)), int(m.group(6))) if m.group(5) else None
    return TableName(int(m.group(1)), int(m.group(2)), m.group(3), m.group(4), block)


def sibling_name(name: str) -> Optional[str]:
    """The same table's file name for the card SIBLINGS pairs with this one, or None."""
    parsed = parse_name(name)
    if parsed is None or parsed.device not in SIBLINGS:
        return None
    return name.replace(f"device_name={parsed.device}", f"device_name={SIBLINGS[parsed.device]}", 1)


def validate_table(table: Any) -> Dict[str, Dict[str, int]]:
    """`table` as vLLM reads it, checked: batch sizes as whole-number strings, each row only known tile settings in
    their ranges; a top-level "triton_version" string is dropped, as vLLM drops it. Raises ValueError naming the
    first thing wrong."""
    if not isinstance(table, dict):
        raise ValueError("an MoE table is a JSON object of batch sizes")
    rows = {k: v for k, v in table.items() if k != "triton_version"}
    if "triton_version" in table and not isinstance(table["triton_version"], str):
        raise ValueError("an MoE table's triton_version is a string")
    if not rows or len(rows) > MAX_ROWS:
        raise ValueError(f"an MoE table has 1 to {MAX_ROWS} batch sizes, not {len(rows)}")
    out: Dict[str, Dict[str, int]] = {}
    for key in sorted(rows, key=lambda k: int(k) if str(k).isdigit() else -1):
        if not isinstance(key, str) or not key.isdigit() or not 1 <= int(key) <= MAX_M or key != str(int(key)):
            raise ValueError(f"an MoE table's batch size is a whole number from 1 to {MAX_M}, not {key!r}")
        row = rows[key]
        if not isinstance(row, dict):
            raise ValueError(f"MoE table row {key} is not an object")
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            raise ValueError(f"MoE table row {key} lacks {', '.join(missing)}")
        clean: Dict[str, int] = {}
        for name, value in row.items():
            if name not in _POW2 and name not in _RANGE:
                raise ValueError(f"MoE table row {key} has an unknown setting {name!r}")
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"MoE table row {key}: {name} is a whole number, not {value!r}")
            low, high = _POW2.get(name) or _RANGE[name]
            if not low <= value <= high or (name in _POW2 and value & (value - 1)):
                raise ValueError(f"MoE table row {key}: {name}={value} is outside what vLLM's tables use")
            clean[name] = value
        out[key] = clean
    return out


def canonical_files(files: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, int]]]:
    """A set of tables, each name and table checked; raises ValueError."""
    if not files:
        raise ValueError("an MoE table set holds at least one table")
    out = {}
    for name in sorted(files):
        if parse_name(name) is None:
            raise ValueError(f"{name!r} is not an MoE table name vLLM builds")
        out[name] = validate_table(files[name])
    return out


def digest(files: Dict[str, Any]) -> str:
    """The content digest of a table set: its checked tables as sorted, compact JSON."""
    text = json.dumps(canonical_files(files), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:DIGEST_LEN]


def store_dir() -> Path:
    """rigtune's MoE table store, absolute: vLLM reads the staged folder from its own working directory."""
    return (paths.home() / "moe-tables").resolve()


def _write(path: Path, text: str) -> None:
    """`text` into `path` through a temporary file of its own in the same folder, replaced in one step."""
    import tempfile

    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name[:40]}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _record_path(dig: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{%d}" % DIGEST_LEN, dig or ""):
        raise ValueError(f"an MoE table digest is {DIGEST_LEN} hex digits, not {dig!r}")
    return store_dir() / f"{dig}.json"


def save(files: Dict[str, Any], sources: Dict[str, str]) -> str:
    """Store a table set and return its digest. `sources` says where each table came from ("shipped:<file>" for a
    sibling card's shipped table, "tuned" for one tuned here)."""
    tables = canonical_files(files)
    dig = digest(tables)
    record = {"format": FORMAT, "files": tables, "sources": {n: sources.get(n, "unknown") for n in tables}}
    path = _record_path(dig)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, json.dumps(record, sort_keys=True, indent=1))
    return dig


def load(dig: str) -> Optional[Dict[str, Any]]:
    """The stored record of a table set, checked against its digest, or None when this machine does not have it.
    Raises ValueError for a record whose content no longer matches its name."""
    path = _record_path(dig)
    if dig in _PENDING:
        return _PENDING[dig]
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError(f"MoE table set {dig} is in a format this rigtune does not read")
    if digest(record.get("files") or {}) != dig:
        raise ValueError(f"MoE table set {dig} does not match its digest; it was changed after it was stored")
    return record


_PENDING: Dict[str, Dict[str, Any]] = {}  # sets being checked, read as stored without being written (pending)


@contextlib.contextmanager
def pending(files: Dict[str, Any], sources: Dict[str, str]) -> Iterator[str]:
    """Set (`files`, `sources`) as `load` reads it while the block runs, without writing it: a pull checks a pick that
    stages it before deciding to keep it. Yields its digest."""
    tables = canonical_files(files)
    dig = digest(tables)
    _PENDING[dig] = {"format": FORMAT, "files": tables, "sources": {n: sources.get(n, "unknown") for n in tables}}
    try:
        yield dig
    finally:
        _PENDING.pop(dig, None)


def stage(dig: str) -> Path:
    """A private folder holding exactly the tables of set `dig`, for VLLM_TUNED_CONFIG_FOLDER. Raises ValueError
    when this machine does not have the set."""
    record = load(dig)
    if record is None:
        raise ValueError(f"MoE table set {dig} is not stored on this machine ({store_dir()})")
    folder = store_dir() / "staged" / dig
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in record["files"].items():
        target = folder / name
        text = json.dumps(table, sort_keys=True, indent=1)
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            _write(target, text)
    for extra in folder.iterdir():  # only this set's table files: another table file would be read by vLLM too
        if (extra.name not in record["files"] and extra.name.endswith(".json")
                and (extra.is_file() or extra.is_symlink())):
            extra.unlink(missing_ok=True)  # a temporary file (another run's write in flight) is never a table
    return folder


def staged_dir(dig: str) -> Path:
    """Where set `dig` is staged for a launch (stage writes it there); computing it writes nothing."""
    _record_path(dig)
    return store_dir() / "staged" / dig


def shown_env(kernel_settings: Optional[str]) -> Optional[Tuple[str, str]]:
    """(VLLM_TUNED_CONFIG_FOLDER, its staged folder) for settings that stage an MoE table set, to show beside a
    launch command: the command alone would run vLLM's default MoE kernel config. None for any other settings."""
    from rigtune import kernels

    dig = kernels.parse(kernel_settings).get("moecfg") if kernel_settings else None
    return (ENV, str(staged_dir(dig))) if dig is not None else None


def shown_note(kernel_settings: Optional[str]) -> Optional[str]:
    """What to say beside a shown launch whose settings stage an MoE table set, or None."""
    shown = shown_env(kernel_settings)
    if shown is None:
        return None
    return (f"its MoE kernel table lives in rigtune's store ({store_dir()}) and is staged at launch: run the pick with "
            "`rigtune serve`, or carry it to another machine with `rigtune bundle export`; the launch line alone runs "
            "vLLM's default MoE kernel config")


def loaded(dig: str, files: List[str], loaded_paths: Optional[List[str]]) -> bool:
    """Whether the engine's log says it loaded every table of set `dig` from its staged folder."""
    if not files or not loaded_paths:
        return False
    folder = (store_dir() / "staged" / dig).as_posix().rstrip("/")
    seen = {Path(p).as_posix() for p in loaded_paths}
    return all(f"{folder}/{name}" in seen for name in files)


def sibling_tables(missing: List[str]) -> Tuple[Dict[str, Any], Dict[str, str], List[str]]:
    """For the table paths an engine fell back from (StartupCost.moe_default): (the sibling card's shipped tables
    under the missing names, where each came from, why any missing name has none). Only a path in vLLM's own
    configs/ folder is read, never one in a tuned folder; nothing is fetched."""
    files: Dict[str, Any] = {}
    sources: Dict[str, str] = {}
    why: List[str] = []
    for raw in dict.fromkeys(missing):
        path = Path(raw)
        if path.parent.name != "configs" or parse_name(path.name) is None:
            continue
        other = sibling_name(path.name)
        if other is None:
            why.append(f"{path.name}: no sibling card is listed for this card")
            continue
        shipped = path.parent / other
        if not shipped.is_file():
            why.append(f"{path.name}: vLLM ships no table for the sibling card either")
            continue
        try:
            files[path.name] = validate_table(json.loads(shipped.read_text(encoding="utf-8")))
        except (ValueError, OSError) as exc:
            why.append(f"{path.name}: the sibling card's table was not usable ({exc})")
            continue
        sources[path.name] = f"shipped:{other}"
    return files, sources, why


# ---------------------------------------------------------------------------- carrying a set to another machine

MAX_FILES = 16  # tables one set may hold in a transport record


def table_sha256(table: Any) -> str:
    """The sha256 of one checked table in its one spelling."""
    text = json.dumps(validate_table(table), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def vllm_device_name(gpu_name: str) -> str:
    """The card's name as vLLM puts it in a table's file name (utils/platform_utils.py
    get_device_name_as_file_name, and fused_moe.py's H200 family rule, v0.33.0)."""
    name = re.sub(r"[\s/]+", "_", gpu_name)
    return "NVIDIA_H200" if "H200" in name.split("_") else name


def shipped_dir() -> Optional[Path]:
    """vLLM's own fused-MoE configs/ folder in the install a launch runs, or None when it cannot be found."""
    from rigtune.backends.vllm import _vllm_package

    pkg = _vllm_package()
    folder = pkg / "model_executor" / "layers" / "fused_moe" / "configs" if pkg else None
    return folder if folder is not None and folder.is_dir() else None


def transport_record(dig: str) -> Dict[str, Any]:
    """Set `dig` as data another machine can check and rebuild: a sibling card's shipped table by its file name and
    sha256 (rebuilt from that machine's own vLLM), a tuned table as its checked rows. Nothing else: no path, no file,
    no command. Raises ValueError when this machine does not have the set."""
    record = load(dig)
    if record is None:
        raise ValueError(f"MoE table set {dig} is not stored on this machine ({store_dir()})")
    files: Dict[str, Any] = {}
    for name, table in record["files"].items():
        source = str(record.get("sources", {}).get(name, ""))
        if source.startswith("shipped:"):
            files[name] = {"shipped": source.split(":", 1)[1], "sha256": table_sha256(table)}
        else:
            files[name] = {"tuned": table}
    return {"format": FORMAT, "set": dig, "files": files}


def from_transport(record: Any, device: Optional[str]) -> str:
    """Check a transport record (check_transport), rebuild its set on this machine and store it; returns its
    digest. Raises ValueError naming the first thing refused; nothing is stored then."""
    files, sources = check_transport(record, device)
    return save(files, sources)


def check_record(record: Any) -> Dict[str, Any]:
    """A transport record's structure, checked without this machine's vLLM: exactly format, set and files; 1 to
    MAX_FILES tables named as vLLM names them; each either checked tuned rows or the listed sibling card's table by
    name and a sha256. A set of tuned tables only must also match its digest (a shipped table's rows are known only
    where it is rebuilt). Returns the record's `files`. Raises ValueError naming the first thing refused."""
    if not isinstance(record, dict) or set(record) != {"format", "set", "files"}:
        raise ValueError("an MoE table record holds format, set and files, and nothing else")
    if type(record["format"]) is not int or record["format"] != FORMAT:  # True == 1, and is not a format
        raise ValueError(f"MoE table record format {record['format']!r} is not one this rigtune reads")
    dig, entries = record["set"], record["files"]
    _record_path(dig if isinstance(dig, str) else "")
    if not isinstance(entries, dict) or not 1 <= len(entries) <= MAX_FILES:
        raise ValueError(f"an MoE table record holds 1 to {MAX_FILES} tables")
    tuned: Dict[str, Any] = {}
    for name, entry in entries.items():
        if (parse_name(name) if isinstance(name, str) else None) is None:
            raise ValueError(f"{name!r} is not an MoE table name vLLM builds")
        if not isinstance(entry, dict):
            raise ValueError(f"MoE table {name}: not an object")
        if set(entry) == {"tuned"}:
            tuned[name] = validate_table(entry["tuned"])
        elif set(entry) == {"shipped", "sha256"}:
            sibling = sibling_name(name)
            if sibling is None or not isinstance(entry["shipped"], str) or entry["shipped"] != sibling:
                raise ValueError(f"MoE table {name}: {entry['shipped']!r} is not its listed sibling card's table")
            if not isinstance(entry["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                raise ValueError(f"MoE table {name}: sha256 is 64 lowercase hex digits")
        else:
            raise ValueError(f"MoE table {name}: an entry is either tuned rows or a shipped table and its sha256")
    if len(tuned) == len(entries) and digest(tuned) != dig:
        raise ValueError(f"the MoE tables in the record do not match set {dig}")
    return entries


def check_transport(record: Any, device: Optional[str]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """A transport record checked strictly (check_record) and its set rebuilt here, without storing it: (tables,
    sources). `device` is this card's vLLM name: every table must be for it. Raises ValueError naming the first thing
    refused."""
    entries = check_record(record)
    dig = record["set"]
    files: Dict[str, Any] = {}
    sources: Dict[str, str] = {}
    for name, entry in entries.items():
        parsed = parse_name(name)
        assert parsed is not None
        if device is not None and parsed.device != device:
            raise ValueError(f"MoE table {name} is for {parsed.device}, and this card is {device}")
        if "tuned" in entry:
            files[name], sources[name] = validate_table(entry["tuned"]), "tuned"
            continue
        other = entry["shipped"]
        folder = shipped_dir()
        if folder is None or not (folder / other).is_file():
            raise ValueError(f"MoE table {name}: this machine's vLLM ships no {other}")
        table = validate_table(json.loads((folder / other).read_text(encoding="utf-8")))
        if table_sha256(table) != entry["sha256"]:
            raise ValueError(f"MoE table {name}: this machine's vLLM ships a {other} that differs from the one "
                             "measured")
        files[name], sources[name] = table, f"shipped:{other}"
    if digest(files) != dig:
        raise ValueError(f"the MoE tables in the record do not match set {dig}")
    return files, sources
