"""ShareGPT conversations as a rigtune session file: real ChatGPT conversations, replayed turn by turn, each user
turn sent with the conversation before it, as a chat server meets them.

  python benchmarks/make_sharegpt_sessions.py -n 256 --seed 1 --out sharegpt-s1-n256.jsonl

ShareGPT (anon8231489123/ShareGPT_Vicuna_unfiltered, ShareGPT_V3_unfiltered_cleaned_split.json) is the dataset vLLM's
and SGLang's own serving benchmarks read; rigtune's `sharegpt` preset takes its first turns. Here whole
conversations are kept, so prefix caching meets the histories it would meet in a chat service. A conversation is
kept when it starts with a person and alternates person and assistant; its turns are cut at the first that would
take its text past MAX_CHARS (about 6,000 tokens) or past MAX_TURNS user turns, and it needs a complete exchange and a
first message of at least 20 characters, as the preset asks of its prompts. The conversations kept are put in one
fixed order (shuffled with ORDER_SEED, whatever --seed), and seed k takes the k-th block of BLOCK of them, so files
of different seeds never share a conversation: a measurement never meets one calibration saw.
The download is some 640 MB, into the Hugging Face cache (phase 4 keeps it on its volume, under HF_HOME).

Each line is {"session": "sharegpt-<id>", "messages": [{"role": "user", ...}, {"role": "assistant", ...}, ...]},
which rigtune reads as a session (calibrate/datasets.py read_sessions).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ID = "anon8231489123/ShareGPT_Vicuna_unfiltered"
FILENAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
MAX_CHARS = 24_000  # a conversation's text, at about 4 characters a token: some 6,000 tokens
MAX_TURNS = 8  # user turns kept from one conversation
MIN_FIRST_CHARS = 20  # as rigtune's sharegpt preset asks of a first turn
ORDER_SEED = 20261214  # the one order every seed's block is cut from
# Conversations a seed's block holds, the most one file may ask for: phase 4 sizes a calibration trace on
# long-concurrent at 4,608 (benchmarks/phase4_facts.py takes each conversation as one turn). The 56,006 kept of
# ShareGPT's 94,145 (14 Dec 2026: 3.2 user turns and some 5,600 characters each, on average) make 11 blocks.
BLOCK = 5000
ROLES = {"human": "user", "gpt": "assistant"}


def conversation(raw: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """A ShareGPT record's turns as chat messages, cut to complete exchanges within the caps; None if it has none."""
    turns = raw.get("conversations") or []
    out: List[Dict[str, str]] = []
    chars = 0
    for i, turn in enumerate(turns):
        role = ROLES.get(str(turn.get("from")))
        text = str(turn.get("value") or "").strip()
        if role != ("user" if i % 2 == 0 else "assistant") or not text:
            break  # not alternating person and assistant from here, or empty: keep what came before
        if role == "user" and (len(out) // 2 >= MAX_TURNS or chars + len(text) > MAX_CHARS):
            break
        if role == "assistant" and chars + len(text) > MAX_CHARS:
            out.pop()  # the user turn it answers goes too: a session's turns are exchanges
            break
        out.append({"role": role, "content": text})
        chars += len(text)
    if len(out) % 2:
        out.pop()  # a last user turn without its answer
    if not out or len(out[0]["content"]) < MIN_FIRST_CHARS:
        return None
    return out


def ordered(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every conversation kept, as session lines, in the one fixed order."""
    out = []
    for raw in records:
        messages = conversation(raw)
        if messages is not None:
            out.append({"session": f"sharegpt-{raw.get('id', len(out))}", "messages": messages})
    random.Random(ORDER_SEED).shuffle(out)
    return out


def block(sessions: List[Dict[str, Any]], seed: int, n: int) -> List[Dict[str, Any]]:
    """Seed `seed`'s n sessions: the start of its block. ValueError when a block cannot hold n or the data has
    too few conversations for it."""
    if not 1 <= n <= BLOCK:
        raise ValueError(f"-n {n}: a seed's block holds 1 to {BLOCK} conversations")
    if seed < 0 or (seed + 1) * BLOCK > len(sessions):
        raise ValueError(f"--seed {seed}: {len(sessions)} conversations hold blocks for seeds 0 to "
                         f"{len(sessions) // BLOCK - 1}")
    return sessions[seed * BLOCK:seed * BLOCK + n]


def load(source: Optional[Path]) -> List[Dict[str, Any]]:
    if source is None:
        from huggingface_hub import hf_hub_download

        source = Path(hf_hub_download(REPO_ID, FILENAME, repo_type="dataset"))
    with open(source, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-n", "--sessions", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0, help="which block of conversations: files of two seeds share none")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=None, help="a local copy of the ShareGPT JSON (default: from the "
                                                              "Hugging Face Hub, into its cache)")
    a = ap.parse_args(argv)
    try:
        chosen = block(ordered(load(a.source)), a.seed, a.sessions)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    a.out.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in chosen), encoding="utf-8")
    turns = sum(len(s["messages"]) // 2 for s in chosen)
    print(f"{a.out}: {len(chosen)} ShareGPT conversations, {turns} user turns (seed {a.seed})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
