"""Tables from a multi-GPU head-to-head (benchmarks/modal_multigpu.py): per level, each contender's median over its
repeats, and each against the best stock contender at that level.

  python benchmarks/summarize_multigpu.py modal_mgpu-qwen3-8b-a100x4.json   # or a run folder's summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

STOCK = ("stock-tp", "stock-dp")


def _num(v: Optional[float], fmt: str) -> str:
    return "—" if v is None else format(v, fmt)


def _pick(p: Dict[str, Any]) -> str:
    """rigtune's chosen layout, in words."""
    if not p:
        return "no profile (calibration failed)"
    if p.get("disagg"):
        shape = "disaggregated prefill/decode"
    elif (p.get("replicas") or 1) > 1:
        shape = f"{p['replicas']} replicas" + (f" of tp={p['tp']}" if (p.get("tp") or 1) > 1 else "")
    elif (p.get("tp") or 1) > 1:
        shape = f"one engine, tp={p['tp']}"
    else:
        shape = "one GPU (no multi-GPU layout won)"
    return f"{shape}, batch {p.get('batch')}"


def tables(summary: Dict[str, Any]) -> str:
    per = summary.get("per_level_median") or {}
    levels: List[str] = [x.strip() for x in str(summary.get("levels", "")).split(",") if x.strip()]
    out = [f"## {summary.get('model')} on {summary.get('gpus')} GPUs: {summary.get('workload')} agent traffic, "
           f"{summary.get('repeats')} held-out repeats",
           "",
           f"rigtune's pick: {_pick(summary.get('rigtune_pick') or {})}",
           ""]
    for lvl in levels:
        rows = {label: per[label][lvl] for label in per if lvl in per[label]}
        if not rows:
            continue
        stock = [rows[s]["tok_s"] for s in STOCK if s in rows and rows[s].get("tok_s")]
        best = max(stock) if stock else None
        out += [f"### {lvl} users", "",
                "| contender | tok/s | vs best stock | TTFT p50 ms | TTFT p95 ms | prefix reuse (later turns) | "
                "J/token | in flight | failed |",
                "|---|---|---|---|---|---|---|---|---|"]
        for label in [*STOCK, "rigtune"]:
            if label not in rows:
                continue
            r = rows[label]
            vs = (f"{(r['tok_s'] - best) / best * 100:+.1f}%" if best and r.get("tok_s") is not None else "—")
            reuse = (f"{_num(r.get('prefix_reuse'), '.2f')} ({_num(r.get('prefix_reuse_later'), '.2f')})"
                     if r.get("prefix_reuse") is not None else "—")
            out.append(f"| {label} | {_num(r.get('tok_s'), '.0f')} | {vs} | {_num(r.get('ttft_ms'), '.0f')} | "
                       f"{_num(r.get('ttft_p95_ms'), '.0f')} | {reuse} | {_num(r.get('joules_per_token'), '.3f')} | "
                       f"{_num(r.get('mean_in_flight'), '.1f')} | {r.get('failed', 0)}/{r.get('requests', 0)} |")
        out.append("")
    codes = summary.get("codes") or {}
    bad = {k: v for k, v in codes.items() if v not in (0, None)}
    if bad:
        out.append("Steps that did not finish cleanly: " + ", ".join(f"{k} (code {v})" for k, v in bad.items()))
    return "\n".join(out).rstrip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    print(tables(json.loads(Path(args[0]).read_text(encoding="utf-8"))), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
