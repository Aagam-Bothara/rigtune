"""Grade benchmarks/modal_overflow.py's answers with rigtune's own grader, on a machine where rigtune is installed.

  python benchmarks/overflow_grade.py answers.jsonl --items 200 [--out answers.graded.json]

Each line of answers.jsonl is one GSM8K item answered through one row (gpu-only, overflow, haiku), with the route it
took and its text. Prints, per row, how many were right, cut off at the token limit, or unanswered, and for the
overflow row the same split by route (local engine or spilled to the remote), so a mixed row's accuracy can be read
against the two it mixes.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from rigtune.evalset import load_eval_set  # noqa: E402


def grade(path: pathlib.Path, n_items: int) -> dict:
    items = load_eval_set("gsm8k", limit=n_items).items
    rows: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        item = items[rec["item"]]
        right = bool(rec.get("text")) and item.grade(rec["text"])
        for key in (rec["row"], f"{rec['row']}/{rec.get('route') or 'none'}"):
            b = rows.setdefault(key, {"n": 0, "right": 0, "cut_off": 0, "unanswered": 0})
            b["n"] += 1
            b["right"] += right
            b["cut_off"] += rec.get("finish") == "length"
            b["unanswered"] += not rec.get("text")
    for b in rows.values():
        b["accuracy_pct"] = round(100.0 * b["right"] / b["n"], 1) if b["n"] else None
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=pathlib.Path)
    ap.add_argument("--items", type=int, default=200)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()
    rows = grade(args.answers, args.items)
    for key in sorted(rows):
        b = rows[key]
        print(f"{key:24} {b['right']:>4}/{b['n']:<4} {b['accuracy_pct']}%  cut off {b['cut_off']}  "
              f"unanswered {b['unanswered']}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
