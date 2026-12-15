"""Measure one OpenAI-compatible server with rigtune's load generator, as `compare --endpoint` measures a row, and
the power of the GPUs it runs on.

The multi-GPU harness (benchmarks/modal_multigpu.py) starts each contender alone on the same GPUs (stock vLLM
tensor-parallel, stock vLLM data-parallel, `rigtune serve`) and measures it with this, so every one meets the same
requests, levels, client processes and telemetry.

  python benchmarks/measure_endpoint.py --label stock-dp4 --url http://127.0.0.1:9100 --model Qwen/Qwen3-8B \
      --workload long-concurrent --workload-file agent-s1.jsonl --workload-file agent-s2.jsonl \
      --levels 8,32,64 --gpus 0,1,2,3 --clients 8 --out stock-dp4.json

One repeat per --workload-file, each on sessions of its own: a repeat that sent the same requests again would be
served from the cache the one before it left. With one file, --repeats sends it that many times.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import List, Optional


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--label", required=True, help="the contender's name in the results")
    p.add_argument("--url", required=True, help="the server's base URL, without /v1")
    p.add_argument("--model", required=True, help="the model name the server serves")
    p.add_argument("--tokenizer", help="Hugging Face id of its tokenizer (default: --model); `none` counts tokens "
                                       "from the stream's usage or its chunks")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="let the tokenizer's repository run its own code (Qwen4's needs it), as rigtune's "
                        "--trust-remote-code does, so prompts are counted and fitted as calibration counted them")
    p.add_argument("--workload", default="default", help="a workload preset, or the template for --workload-file")
    p.add_argument("--workload-file", type=Path, action="append", default=[],
                   help="prompts, sessions or explicit requests, as rigtune takes them; given several times, one "
                        "repeat each")
    p.add_argument("--sessions", action="store_true", help="replay the file as sessions")
    p.add_argument("--session-pool", type=int)
    p.add_argument("--max-prompt-tokens", type=int, help="as `rigtune --max-prompt-tokens`, for --workload-file")
    p.add_argument("--finish-sessions", action="store_true",
                   help="let sessions already started run to their end once a level's turn budget is spent, so agent "
                        "task completion time counts every session started (Workload.finish_sessions)")
    p.add_argument("--levels", required=True, help="concurrency levels, comma-separated")
    p.add_argument("--gpus", default="", help="NVML indices of the GPUs whose power to sample, comma-separated")
    p.add_argument("--clients", type=int, default=1,
                   help="load-generator processes: the same for every contender (two per engine keeps one Python "
                        "client from being the limit)")
    p.add_argument("--repeats", type=int, default=None, help="default: one per --workload-file, else 1")
    p.add_argument("--timeout", type=float, default=300.0, help="seconds a request may take")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    a = parse(argv)
    from rigtune.backends.base import LlmtraceHooks
    from rigtune.calibrate.measure import run_trial
    from rigtune.calibrate.workload import get_workload, workload_from_file

    levels = tuple(int(x) for x in a.levels.split(",") if x.strip())
    if not levels or min(levels) < 1:
        print("--levels needs at least one level of 1 or more", file=sys.stderr)
        return 2
    # The levels go in the template before a file is read: a session file's sessions are dealt to its levels then.
    template = replace(get_workload(a.workload), concurrencies=levels)
    files = list(a.workload_file)
    repeats = a.repeats if a.repeats is not None else max(1, len(files))
    if len(files) > 1 and repeats != len(files):
        print("--repeats must match the number of --workload-file given", file=sys.stderr)
        return 2

    def workload_for(k: int):
        if not files:
            return template
        return workload_from_file(files[(k - 1) % len(files)], template=template, session_pool=a.session_pool,
                                  sessions=a.sessions, finish_sessions=a.finish_sessions,
                                  max_prompt_tokens=a.max_prompt_tokens)

    tokenizer = None if a.tokenizer == "none" else (a.tokenizer or a.model)
    hooks = LlmtraceHooks(model_name=a.model, tokenizer_id=tokenizer,
                          gpu_ids=[int(g) for g in a.gpus.split(",") if g.strip()],
                          trust_remote_code=a.trust_remote_code)
    runs = []
    for k in range(1, repeats + 1):
        wl = workload_for(k)
        started = time.time()
        m = run_trial(a.url.rstrip("/"), hooks, wl, request_timeout=a.timeout, clients=a.clients)
        runs.append({"repeat": k, "started": started, "file": str(files[(k - 1) % len(files)]) if files else None,
                     **({"left_out": wl.left_out} if wl.left_out else {}), "metrics": m.model_dump(mode="json")})
        tasks = (f", agent tasks p50 {m.task_p50_s:.1f} s / p95 {m.task_p95_s:.1f} s ({m.tasks_done} finished, "
                 f"{m.tasks_unfinished} not)" if m.task_p50_s is not None else "")
        print(f"{a.label} repeat {k}: {m.tok_s:.0f} tok/s at its best level, {m.failed}/{m.requests} failed{tasks}",
              flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)  # written after every repeat: a lost run keeps the rest
        a.out.write_text(json.dumps({"label": a.label, "url": a.url, "model": a.model, "levels": list(levels),
                                     "clients": a.clients, "gpus": hooks.gpu_ids, "workload": a.workload,
                                     "runs": runs}, indent=1), encoding="utf-8")
    return 0 if all(r["metrics"]["failed"] == 0 and r["metrics"]["requests"] > 0 for r in runs) else 1


if __name__ == "__main__":  # the load generator's client processes are spawned, and re-import this module
    sys.exit(main())
