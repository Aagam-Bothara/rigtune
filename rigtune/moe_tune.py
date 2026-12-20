"""--tune-kernels: tune vLLM's fused-MoE kernel table for one model's exact MoE shape on this card, within a deadline.

A table maps batch sizes M (the tokens in one MoE forward) to Triton tile settings, and vLLM takes the row nearest
each M (fused_moe.py try_get_optimal_moe_config, v0.33.0 :1421-1449). The tuner works over a fixed grid of M, the
batch sizes vLLM's own MoE benchmark tunes by default, never the number of users a workload runs: one MoE forward of
64 users is not 64 tokens (prefill chunks, speculative tokens and CUDA-graph padding all change it). Each row starts
as a control (the sibling card's shipped row when there is one, else vLLM's default config for that M) and is
replaced only by a candidate that gave the same output as the control and was faster by more than MIN_GAIN in
repeated timings. Rows the deadline leaves untried keep their control, so every M vLLM may ask for is covered.

The measuring is a worker in the engine's own Python (rigtune.moe_tune_worker); everything here takes it as a
function, so it is tested without a GPU. The result is a table set in rigtune.moe_tables, tried as its own
candidate beside vLLM's fallback and the sibling card's table, and credited only by a measured end-to-end win.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from rigtune import moe_tables

# The batch sizes vLLM's MoE benchmark tunes when none are given (benchmarks/kernels/benchmark_moe.py, v0.33.0).
GRID: Tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 1536, 2048, 3072, 4096)
MAX_CONFIGS = 32  # candidates timed per row
MIN_GAIN = 0.03  # a candidate must be this much faster than the row's control to replace it
TUNE_SECONDS = 600  # the most the tuner may take, inside the calibration's own budget

Row = Dict[str, int]
# (M, the row's control, its candidates) -> each candidate's median seconds, or None where its output differed from
# the control's or it failed; and the control's own median seconds (None when the control itself failed).
MeasureRow = Callable[[int, Row, List[Row]], Tuple[Optional[float], List[Optional[float]]]]


def candidate_rows(m: int, block_shape: Optional[Tuple[int, int]] = None) -> List[Row]:
    """The reviewed tile settings tried at batch size `m`, at most MAX_CONFIGS, in a fixed order. Small batches get
    small M tiles; block-quantized weights take only N and K tiles that divide their quantization block, as vLLM's
    kernel indexes block scales per tile (fused_moe.py get_default_config's note on block-wise quant)."""
    tiles_m = (16,) if m <= 16 else (16, 32) if m <= 64 else (32, 64, 128)
    out: List[Row] = []
    for bm in tiles_m:
        for bn in (64, 128):
            for bk in (128, 256):
                if block_shape is not None and (block_shape[0] % bn or block_shape[1] % bk):
                    continue
                for group in (1, 16, 64):
                    for warps in (4, 8):
                        for stages in (3, 4):
                            out.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
                                        "GROUP_SIZE_M": group, "num_warps": warps, "num_stages": stages})
    # A fixed, spread-out subset when there are more than MAX_CONFIGS: every k-th, so each tile size stays in it.
    if len(out) > MAX_CONFIGS:
        step = len(out) / MAX_CONFIGS
        out = [out[int(i * step)] for i in range(MAX_CONFIGS)]
    return out


def nearest_row(table: Dict[str, Row], m: int) -> Optional[Row]:
    """The row vLLM would use for `m` from `table`: the nearest batch size, the smaller on a tie (min over the keys
    as vLLM lists them, which are ascending in every shipped table)."""
    if not table:
        return None
    keys = sorted(int(k) for k in table)
    return table[str(min(keys, key=lambda k: abs(k - m)))]


@dataclass
class TuneResult:
    table: Dict[str, Row] = field(default_factory=dict)
    tuned: List[int] = field(default_factory=list)  # rows a candidate replaced
    kept: List[int] = field(default_factory=list)  # rows tried whose control stayed
    untried: List[int] = field(default_factory=list)  # rows the deadline left with their control
    failed: List[int] = field(default_factory=list)  # rows whose control itself failed: left out of the table
    seconds: float = 0.0
    note: str = ""


def tune(measure: MeasureRow, control: Callable[[int], Optional[Row]], deadline: float,
         grid: Sequence[int] = GRID, block_shape: Optional[Tuple[int, int]] = None,
         clock: Callable[[], float] = time.monotonic,
         interrupted: Tuple[type, ...] = ()) -> TuneResult:
    """A full table over `grid`: each row the fastest verified candidate, or its control. `deadline` is on `clock`:
    a row is started only when the slowest row so far would still end before it, and every row not reached keeps its
    control. `measure` raising one of `interrupted` (the worker stopped at the deadline) ends the tuning there: the
    rows already tuned are kept, the rest keep their control. A row with no control is left out, and the table is
    empty when any row is: a table that cannot cover the grid is not offered."""
    start = clock()
    res = TuneResult()
    slowest = 0.0
    stopped = False
    for m in grid:
        base = control(m)
        if base is None:
            res.failed.append(m)
            continue
        if stopped or clock() + slowest >= deadline:
            res.untried.append(m)
            res.table[str(m)] = base
            continue
        candidates = [c for c in candidate_rows(m, block_shape) if c != base]
        began = clock()
        try:
            base_s, times = measure(m, base, candidates)
        except interrupted:
            stopped = True
            res.untried.append(m)
            res.table[str(m)] = base
            continue
        slowest = max(slowest, clock() - began)
        if base_s is None:
            res.failed.append(m)
            continue
        best: Optional[Tuple[float, Row]] = None
        for cand, t in zip(candidates, times):
            if t is not None and t < base_s * (1 - MIN_GAIN) and (best is None or t < best[0]):
                best = (t, cand)
        if best is None:
            res.kept.append(m)
            res.table[str(m)] = base
        else:
            res.tuned.append(m)
            res.table[str(m)] = best[1]
    res.seconds = round(clock() - start, 3)
    if res.failed:
        res.table = {}
        res.note = f"no table: the control failed at batch sizes {', '.join(map(str, res.failed))}"
    elif not res.tuned:
        res.table = {}
        res.note = "no table: no candidate beat the control by more than " f"{MIN_GAIN:.0%} at any batch size"
    else:
        res.note = (f"tuned {len(res.tuned)} of {len(grid)} batch sizes in {res.seconds:.0f} s"
                    + (f"; {len(res.untried)} left at their control, the worker stopped at the deadline" if stopped
                       else f"; {len(res.untried)} left at their control by the deadline" if res.untried else ""))
    return res


def identity(model_id: str, revision: Optional[str], engine_version: Optional[str], file_name: str, hidden: int,
             topk: int, activation: str, software: Dict[str, str]) -> str:
    """What a tuned table is valid for: the model and its revision, the engine release, the table's own name (shape,
    card and weight type), the dimensions the name leaves out, and the worker's torch, Triton and CUDA versions."""
    text = json.dumps({"model": model_id, "revision": revision, "engine": engine_version, "file": file_name,
                       "hidden": hidden, "topk": topk, "activation": activation,
                       "software": dict(sorted(software.items()))}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _index_path():
    return moe_tables.store_dir() / "tuned-index.json"


def cached(key: str) -> Optional[str]:
    """The digest of a table set tuned earlier for `key`, when it is still stored and still matches its digest."""
    try:
        index = json.loads(_index_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    dig = index.get(key) if isinstance(index, dict) else None
    if not isinstance(dig, str):
        return None
    try:
        return dig if moe_tables.load(dig) is not None else None
    except ValueError:
        return None


def remember(key: str, dig: str) -> None:
    path = _index_path()
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
        index = index if isinstance(index, dict) else {}
    except (OSError, ValueError):
        index = {}
    index[key] = dig
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, sort_keys=True, indent=1), encoding="utf-8", newline="")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------- the worker, from the parent's side

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_tune_worker.py")


class WorkerError(RuntimeError):
    """The worker refused, failed, or did not answer by the deadline; it has been stopped."""


class WorkerDeadline(WorkerError):
    """The tuning deadline passed while the worker was measuring; it has been stopped. Only this ends a tuning run
    early with the rows already tuned kept: any other WorkerError is a failure, and the run is discarded."""


class WorkerClient:
    """rigtune.moe_tune_worker in `python`, answering one request at a time, stopped on any error and at the
    deadline (time.monotonic): nothing it starts outlives a request it did not answer in time."""

    def __init__(self, python: str, spec: Dict[str, object], deadline: float, script: str = WORKER):
        import queue
        import subprocess
        import threading

        import shutil
        import tempfile

        self.deadline = deadline
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        # Run a copy alone in a folder of its own: a script's folder comes first on its import path, and beside the
        # original sit rigtune's modules (memory.py, models.py, ...), which would shadow what vLLM imports.
        self._dir = tempfile.mkdtemp(prefix="rigtune-moe-worker-")
        copy = os.path.join(self._dir, os.path.basename(script))
        kwargs: Dict[str, object] = {"start_new_session": True} if os.name == "posix" else {}
        try:
            shutil.copyfile(script, copy)
            self._proc = subprocess.Popen([python, copy], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, text=True, encoding="utf-8", **kwargs)
        except BaseException:  # nothing started: nothing else would remove the copy
            shutil.rmtree(self._dir, ignore_errors=True)
            raise

        def pump() -> None:
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                self._lines.put(line)
            self._lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        answer = self._ask({"spec": spec})
        if "software" not in answer:
            self.close()
            raise WorkerError(str(answer.get("refused") or "the worker gave no software report"))
        self.software: Dict[str, str] = {str(k): str(v) for k, v in dict(answer["software"]).items()}

    def _ask(self, request: Dict[str, object]) -> Dict[str, object]:
        import queue

        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(request) + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError):
            self.close()
            raise WorkerError("the worker stopped") from None
        while True:
            left = self.deadline - time.monotonic()
            if left <= 0:
                self.close()
                raise WorkerDeadline("the tuning deadline passed")
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                self.close()
                raise WorkerError("the worker exited")
            try:
                answer = json.loads(line)
            except ValueError:
                continue  # a stray line a library printed: not an answer
            if isinstance(answer, dict):
                if "refused" in answer:
                    self.close()
                    raise WorkerError(str(answer["refused"]))
                return answer

    def defaults(self, grid: Sequence[int]) -> Dict[int, Row]:
        rows = dict(self._ask({"defaults": list(grid)}).get("defaults") or {})
        return {int(m): moe_tables.validate_table({"1": r})["1"] for m, r in rows.items()}

    def measure(self, m: int, control: Row, candidates: List[Row]) -> Tuple[Optional[float], List[Optional[float]]]:
        answer = self._ask({"row": m, "control": control, "candidates": candidates})
        times = list(answer.get("times") or [])  # type: ignore[call-overload]
        if answer.get("row") != m or len(times) != len(candidates):
            self.close()
            raise WorkerError(f"the worker answered row {answer.get('row')} with {len(times)} times")
        clean = [float(t) if isinstance(t, (int, float)) and t > 0 else None for t in times]
        base = answer.get("control_s")
        return (float(base) if isinstance(base, (int, float)) and base > 0 else None), clean

    def close(self) -> None:
        proc = self._proc
        if proc.poll() is None:
            try:
                if os.name == "posix":
                    import signal

                    os.killpg(proc.pid, signal.SIGKILL)  # its own session: the worker and anything it started
                else:
                    proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass
        import shutil

        shutil.rmtree(self._dir, ignore_errors=True)
