"""What the phase 4 plan needs to know from rigtune, printed as JSON: the workload preset's levels, which calibration
scores and its trace is sized for.

  python benchmarks/phase4_facts.py --workload long-concurrent

benchmarks/modal_phase4.py runs this in its container with the Python that has rigtune and vLLM: Modal's own Python,
which runs the harness, has neither (benchmarks/modal_multigpu.py shells out for its levels the same way). The dry run
calls facts() directly, with this repo's rigtune.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional


def facts(workload: str) -> Dict[str, Any]:
    from rigtune.calibrate.workload import get_workload

    return {"levels": list(get_workload(workload).concurrencies)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workload", required=True)
    a = ap.parse_args(argv)
    print(json.dumps(facts(a.workload)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
