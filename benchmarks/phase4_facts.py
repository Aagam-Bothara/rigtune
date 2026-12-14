"""What the phase 4 plan needs to know from rigtune, printed as JSON: the workload preset's levels, which calibration
scores and its trace is sized for, and how many sessions each measurement's trace needs.

  python benchmarks/phase4_facts.py --workload long-concurrent --need finish:64 --need plain:8 --need finish:8,32,64

benchmarks/modal_phase4.py runs this in its container with the Python that has rigtune and vLLM: Modal's own Python,
which runs the harness, has neither (benchmarks/modal_multigpu.py shells out for its levels the same way). The dry run
calls facts() directly, with this repo's rigtune.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SAMPLE = 60  # sessions generated to learn the agent traces' turns from: the shape is the generator's, not the seed's
DATASETS = ("agent", "sharegpt")

Group = Tuple[Tuple[int, ...], bool]  # a measurement's levels, and whether it runs in finish mode


def need_key(levels: Sequence[int], finish: bool) -> str:
    return ("finish:" if finish else "plain:") + ",".join(str(c) for c in levels)


def parse_key(key: str) -> Group:
    mode, levels = key.split(":", 1)
    if mode not in ("finish", "plain"):
        raise ValueError(f"{key!r}: finish:LEVELS or plain:LEVELS")
    return tuple(int(x) for x in levels.split(",") if x.strip()), mode == "finish"


def _sample(dataset: str) -> str:
    """Sessions shaped as the dataset's are, to learn their turns from. ShareGPT's are taken as one turn each, the
    fewest a conversation kept has: what a trace is sized for then holds whatever turns the real ones have."""
    from rigtune.calibrate.agentgen import AgentShape, generate, to_jsonl

    if dataset == "agent":
        return to_jsonl(generate(AgentShape(), SAMPLE, 0))
    if dataset == "sharegpt":
        return "".join(json.dumps({"session": f"s{i}", "messages": [{"role": "user", "content": "q" * 400},
                                                                     {"role": "assistant", "content": "a" * 400}]})
                       + "\n" for i in range(SAMPLE))
    raise ValueError(f"unknown dataset {dataset!r}: choose from {', '.join(DATASETS)}")


def session_needs(workload: str, groups: Sequence[Group], dataset: str = "agent") -> Dict[str, int]:
    """Sessions a measurement's trace needs: what its busiest level asks for (Workload.level_requests, with finish
    mode's filler sessions when it runs with --finish-sessions), times the 2 x levels shares a file is dealt in (each
    level and its re-measure get sessions of their own, calibrate/workload.py workload_from_file)."""
    from rigtune.calibrate.workload import get_workload, workload_from_file

    out: Dict[str, int] = {}
    logging.disable(logging.WARNING)  # the sample is short of sessions on purpose: its warnings say nothing here
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            path.write_text(_sample(dataset), encoding="ascii")
            for levels, finish in groups:
                wl = workload_from_file(path, template=replace(get_workload(workload), concurrencies=tuple(levels)))
                every = replace(wl, n_prompts=SAMPLE, sample_offset=0, prompts=[]).ensure_prompts()  # their turns
                asks = replace(every, finish_sessions=finish, prompts=range(10 ** 6))  # uncapped by the sample's size
                out[need_key(levels, finish)] = 2 * len(levels) * max(asks.level_requests(c) for c in levels)
    finally:
        logging.disable(logging.NOTSET)
    return out


def facts(workload: str, needs: Sequence[Group] = (), dataset: str = "agent") -> Dict[str, Any]:
    """The preset's levels, and the sessions each group's trace needs; the preset's own levels' need too (as
    "plain:<levels>"), which a ShareGPT calibration trace is sized by."""
    from rigtune.calibrate.workload import get_workload

    levels = tuple(get_workload(workload).concurrencies)
    groups = list(dict.fromkeys([*needs, (levels, False)]))
    return {"levels": list(levels), "needs": session_needs(workload, groups, dataset)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workload", required=True)
    ap.add_argument("--dataset", default="agent", choices=DATASETS, help="whose sessions the traces hold")
    ap.add_argument("--need", action="append", default=[], type=parse_key,
                    help="finish:LEVELS or plain:LEVELS: a measurement whose trace size to give (repeatable)")
    a = ap.parse_args(argv)
    print(json.dumps(facts(a.workload, a.need, a.dataset)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
