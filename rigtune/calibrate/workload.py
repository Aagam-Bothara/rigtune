"""Synthetic workloads. Every trial in a calibration uses the same one so results are comparable.

Presets (`rigtune serve <model> --workload NAME`):

| name             | prefill | decode | concurrency   | TTFT ceiling | shaped like                     |
|------------------|---------|--------|---------------|--------------|---------------------------------|
| default          |   256   |  128   | 1 / 4 / 8     |   500 ms     | the spec's calibration workload |
| chat             |   512   |  128   | 1 / 4 / 8     |   500 ms     | assistant turns                 |
| long-context     |  8192   |  256   | 1 / 2 / 4     |  2000 ms     | document Q&A, summarisation     |
| generation       |   128   | 1024   | 1 / 4 / 8     |   500 ms     | code / story generation         |
| high-concurrency |   256   |   64   | 32 / 64 / 128 |  1000 ms     | many short requests             |
| long-concurrent  |  8192   |  256   | 8 / 32 / 64   | 20000 ms     | many users with long prompts    |
| rag              |  6144   |   64   | 1 / 4 / 8     |  1500 ms     | retrieval-augmented answers     |
| sharegpt         | ≤1024   | ≤512   | 1 / 8 / 32    |  1000 ms     | real ChatGPT user turns         |
| extract          | ≤1536   | ≤384   | 1 / 4 / 8     |  1500 ms     | quote sentences from an article |
| code-edit        |  ≤768   | ≤512   | 1 / 4 / 8     |   500 ms     | add type hints to a function    |

The last three use real text (rigtune.calibrate.datasets) and let answers stop when the model
does; their prefill and decode figures are caps. `--workload-file` builds the same kind of workload
from your own prompts (workload_from_file), shaped like a preset.

When a tokenizer is available, `fit_prompts` resizes each prompt to the target token count
so "512-token prefill" means 512 tokens for that model, not ~512.
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rigtune.calibrate.datasets import (CHARS_PER_TOKEN, DEFAULT_TURNS_CAP, EXPLICIT_WINDOW, FILE_PREFIX, Session,
                                        window)
from rigtune.calibrate.tokens import TokenCounter

logger = logging.getLogger(__name__)

_WORDS = (
    "system latency throughput memory kernel batch token decode prefill schedule cache page block "
    "tensor matrix vector attention layer head hidden context window request response server client "
    "measure sample power energy joule watt clock frequency thermal budget margin planner search stage "
    "quantize precision weight bias gradient optimizer inference runtime backend adapter profile hash "
    "network socket stream chunk parse encode dictionary index offset stride buffer queue worker thread"
).split()

_PREFIX = "Prompt {i}: "
_SUFFIX = "\n\nContinue the text:"
CTX_HEADROOM = 64  # tokens of slack for chat templates / special tokens
MIN_LEVEL_REQUESTS = 8  # fewest requests a level sends when requests_per_slot caps it
# A longer prompt in a --workload-file is cut to this many tokens, keeping its start, and a session stopped before one,
# unless --max-prompt-tokens says otherwise: one huge prompt among short ones would make every configuration reserve
# its context. What is left out is said (Workload.left_out).
MAX_FILE_PREFILL = 32768
MIN_PROMPT_LIMIT = 64  # datasets.sample keeps at least 64 characters of a prompt, so a limit near that could not hold
# Session files. A level replays a budget of turns rather than a number of sessions: TURNS_PER_SLOT per concurrency
# slot, from at least twice as many sessions' worth of turns, so the level stays closed-loop at its concurrency
# until the budget is spent instead of thinning out as its last sessions end.
TURNS_PER_SLOT = 6
TURNS_PER_POOLED_SESSION = 3  # a pool's live sessions each get about this many turns before the budget ends
POOL_CAP = 8  # explicit requests: sessions live per slot at most, whatever --session-pool asks (Workload.pool_at)
MIN_LEVEL_SESSIONS = 2
TURN_OVERHEAD = 16  # tokens a chat template adds per message, budgeted when sizing a session's longest prompt
HISTORIES = ("generated", "recorded")


def _pct(values: Sequence[int], pct: float) -> int:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(pct / 100 * (len(ordered) - 1)))))
    return int(ordered[idx])


@dataclass
class Workload:
    n_prompts: int = 16
    prefill_tokens: int = 256
    decode_tokens: int = 128
    concurrencies: Tuple[int, ...] = (1, 4, 8)
    seed: int = 0
    temperature: float = 0.0
    name: str = "default"
    ttft_ceiling_ms: float = 500.0  # default constraint for the `balanced` objective
    # Per-token decode latency ceiling, applied under every objective. Prefill latency is what
    # TTFT constrains; this constrains decode, so neither phase can be sacrificed for the other.
    tpot_ceiling_ms: Optional[float] = 100.0
    # Tokens every prompt starts with (a system prompt, a retrieved document). This is what prefix
    # caching exploits: only the first request should pay to prefill them.
    shared_prefix_tokens: int = 0
    prefix_text: str = ""  # the shared prefix itself; generated from `seed` unless given
    prefix_fixed: bool = False  # the prefix was given (e.g. a warmup reusing it) and must not change
    prompts: List[str] = field(default_factory=list)
    fitted: bool = False  # prompts were sized with a real tokenizer
    # Token count of each entry in `prompts`, once a tokenizer has counted them. Held beside the prompts
    # rather than summarised, so a copy whose prompts were replaced or sliced is caught by the length
    # check in `prompt_token_stats` instead of reporting its parent's spread.
    token_counts: List[int] = field(default_factory=list)
    # Real text instead of random words (see rigtune.calibrate.datasets). prefill_tokens is then a
    # cap, and with natural_stop answers end when the model stops rather than at decode_tokens.
    source: str = "synthetic"
    natural_stop: bool = False
    sample_offset: int = 0  # where this workload's prompts start in the source's shuffled pool
    # Requests per concurrency slot at each level (0 = every level sends all n_prompts). Real answers
    # run to hundreds of tokens, so sending all 64 ShareGPT prompts one at a time took 5 minutes of
    # an 8-minute trial on an A40; a level at concurrency c needs a few rounds of c, not all of them.
    requests_per_slot: int = 0
    # Session replay, for a --workload-file of conversations (datasets.read_sessions). n_prompts then counts the
    # sessions a level may draw on, `session_list` holds them, and `prompts` holds each one's first turn as plain
    # text for whatever needs one prompt per session (the quality probe, prompt-length counts).
    sessions: bool = False
    force_sessions: bool = False  # --sessions: every line is a session, whether or not it names one
    turns_cap: int = DEFAULT_TURNS_CAP
    # What a later turn carries as the earlier answers: "generated" | "recorded", or "explicit" for a file that gives
    # every request's messages whole.
    history: str = "generated"
    # Session files: once a level's turn budget is spent, let the sessions already started run to their end instead of
    # truncating them, with new sessions (fillers, not counted) keeping the concurrency up meanwhile. Task completion
    # time (TrialMetrics.task_p50_s) then counts every session started within the budget, not only those that
    # happened to finish before it: truncation drops the latest-started, slowest ones. A level runs longer, sending
    # more requests than its budget, and draws more sessions for the fillers (level_requests); off for calibration.
    finish_sessions: bool = False
    session_pool: int = 0  # sessions live at once per level (0: one per concurrency slot)
    turns_per_slot: int = TURNS_PER_SLOT
    level_turns: int = 0  # a fixed turn budget in place of turn_budget's: one load-generator process's share
    session_system: str = ""  # every session's system prompt in place of its own, when given
    session_list: List[Session] = field(default_factory=list)
    # Characters per token where no tokenizer counts them: an explicit file's own ratio, else CHARS_PER_TOKEN.
    chars_per_token: float = CHARS_PER_TOKEN
    # --arrival-rate: requests per second the profile's energy was scored for. Recorded, not driven: calibration
    # levels stay closed-loop. The server compares live traffic against it (drift.py).
    arrival_rate_rps: Optional[float] = None
    # What of a --workload-file is not sent as the file has it (prompts cut, sessions stopped early, turns not
    # replayed), a sentence each: a measurement on cut prompts looks like any other.
    left_out: List[str] = field(default_factory=list)
    # --max-prompt-tokens, and the file's longest prompt by a count of characters when the option may have made
    # prefill_tokens, the room planned for, larger than any prompt sent.
    max_prompt_tokens: Optional[int] = None
    # --overload: configurations whose KV cache holds only 1/overload of what the planner otherwise asks for are
    # measured too, and each level's cache use is recorded (calibrate/pressure.py). The load itself is unchanged.
    overload: Optional[float] = None
    longest_prompt: Optional[int] = None
    # A flat --workload-file every line of which starts with this system message (datasets.common_system): a shared
    # prefix the warm-up primes and whose hits each level reads, as a synthetic shared prefix's. The prompts sent are
    # the file's, as before. Never written to a profile: it is the file's own text (the ledger's fingerprint holds
    # its hash, and only when set, so every other workload's fingerprint is as before). None for any other workload.
    shared_system: Optional[str] = None
    # The context a --workload-file request needs with its own answer cap: the largest, over requests whose line or
    # request caps its answer, of that request's own prompt plus that cap, when it is more than prefill_tokens +
    # decode_tokens (min_ctx). decode_tokens stays the cap of a request without one. None otherwise, so every other
    # workload plans, and is fingerprinted, as before.
    answer_room: Optional[int] = None
    # Which line or request answer_room is for, and its cap: what a refusal names when the model cannot hold it.
    answer_room_from: Optional[str] = None
    answer_room_cap: Optional[int] = None
    # What a labelled session request sends to switch its chat template's thinking off (measure._thinking_off), as
    # answer grading does: a model that thinks by default would otherwise spend its few tokens thinking. Set by the
    # trial, for a session file with labels, only when the template has the switch.
    label_template_kwargs: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.shared_prefix_tokens and not self.prefix_text:
            self.prefix_text = self._prefix(max(4, int(self.shared_prefix_tokens * 0.8)))
        if not self.prompts and self.source == "synthetic":  # real text downloads: only when needed
            self.prompts = self._generate()
            self.token_counts = []  # a copy's regenerated prompts are not the ones that were counted

    def level_requests(self, concurrency: int) -> int:
        """How many of the prompts a level at this concurrency sends (for a session file: how many sessions it may
        draw on, see sessions_for)."""
        if self.sessions:
            turns = (sum(s.turns for s in self.session_list) / len(self.session_list) if self.session_list
                     else float(self.turns_cap))
            # One per user at least: long sessions hold the level's turns in fewer, and then fewer users ever send.
            n = max(concurrency, sessions_for(self.turn_budget(concurrency), turns, self.pool_at(concurrency)))
            if self.finish_sessions:
                longest = max((s.turns for s in self.session_list), default=self.turns_cap)
                n += filler_sessions(concurrency, self.pool_at(concurrency), longest, turns)
            return min(len(self.prompts), n)
        if not self.requests_per_slot:
            return len(self.prompts)
        return min(len(self.prompts), max(MIN_LEVEL_REQUESTS, concurrency * self.requests_per_slot))

    @property
    def reuses_prefix(self) -> bool:
        """Whether requests repeat a prefix an engine can cache: a shared one, or a session's own history."""
        return self.shared_prefix_tokens > 0 or self.sessions

    def head(self, n: int) -> "Workload":
        """A copy sending only the first n prompts, or for a session file drawing on only the first n sessions."""
        return replace(self, prompts=self.prompts[:n], n_prompts=n, session_list=self.session_list[:n])

    def cap_for(self, prompt: str) -> int:
        """The answer cap a prompt is sent with: its --workload-file line's own (datasets.Prompt), else decode_tokens."""
        return getattr(prompt, "max_tokens", None) or self.decode_tokens

    def _carried(self, name: str) -> List[Any]:
        """What the prompts carry of their lines (datasets.Prompt: "max_tokens", "labels" or "deadline_ms"), in order;
        [] when none carries it, as for every workload whose file gives none."""
        values = [getattr(p, name, None) for p in self.prompts]
        return values if any(v is not None for v in values) else []

    @property
    def prompt_caps(self) -> List[Optional[int]]:
        return self._carried("max_tokens")

    @property
    def prompt_labels(self) -> List[Optional[Tuple[str, ...]]]:
        return self._carried("labels")

    @property
    def prompt_deadlines_ms(self) -> List[Optional[float]]:
        return self._carried("deadline_ms")

    def turn_budget(self, concurrency: int) -> int:
        """Turns a level of a session file sends: it stops issuing new ones once they are spent (see turn_budget)."""
        per_session = self.turns_per_slot if self.history == "explicit" else TURNS_PER_POOLED_SESSION
        return self.level_turns or turn_budget(concurrency, self.turns_per_slot, self.pool_at(concurrency), per_session)

    def pool_at(self, concurrency: int) -> int:
        """Sessions live at a level of this concurrency: --session-pool, except that a file of explicit requests caps
        it at POOL_CAP per slot. A pool asks for a window per live session, so uncapped, a pool of 64 asked a level of
        one slot for 448 requests in a row; capped, the busiest level still gets the pool a validation asks for."""
        if self.history == "explicit" and self.session_pool:
            return min(self.session_pool, POOL_CAP * concurrency)
        return self.session_pool

    def ensure_prompts(self) -> "Workload":
        """Generate or download the prompts if they are not there yet."""
        if not self.prompts:
            self.prompts = self._generate()
            self.token_counts = []
        return self

    @property
    def _unique_tokens(self) -> int:
        return max(8, self.prefill_tokens - self.shared_prefix_tokens)

    def _prefix(self, n_words: int) -> str:
        rng = random.Random(7_919 * (self.seed + 1))
        return "Context: " + " ".join(rng.choice(_WORDS) for _ in range(n_words)) + "\n\n"

    @property
    def longest_sent(self) -> int:
        """About the longest prompt sent: what a warm-up or a prediction should assume, not the room planned for."""
        return min(self.prefill_tokens, self.longest_prompt or self.prefill_tokens)

    @property
    def min_ctx(self) -> int:
        """Smallest per-request context a config must offer to run this workload."""
        return max(self.prefill_tokens + self.decode_tokens, self.answer_room or 0) + CTX_HEADROOM

    def _words(self, i: int, n_words: int) -> List[str]:
        rng = random.Random(self.seed * 100_003 + i)
        return [rng.choice(_WORDS) for _ in range(n_words)]

    def leave_out(self, line: str) -> None:
        """Say once, and keep, something of the file that is not sent. A level's copy shares the list with the
        workload it was copied from, so the profile written from that one has it too."""
        if line not in self.left_out:
            logger.warning("%s: %s", self.name, line)
            self.left_out.append(line)

    def _say_cut_by_length(self) -> None:
        from rigtune.calibrate import datasets

        texts = datasets.pool(self.source)
        over = sum(len(body) + len(tail) > self.prefill_tokens * CHARS_PER_TOKEN for body, tail in texts)
        if over:
            self.leave_out(f"no tokenizer was at hand, so at {CHARS_PER_TOKEN} characters a token {over} of its "
                           f"{len(texts)} prompts are longer than {self.prefill_tokens} tokens and are cut there, keeping "
                           "their start")

    def stopped_sessions(self) -> None:
        """Say that replay stopped sessions before a prompt over the limit, as the tokenizer counted it: the file was
        sized by characters, and a generated answer can run longer than the recorded one."""
        self.leave_out(f"some sessions stopped before a prompt longer than {self.prefill_tokens} tokens by the model's "
                       "own tokenizer; --max-prompt-tokens N leaves room for longer ones")

    def _generate(self) -> List[str]:
        if self.sessions:
            from rigtune.calibrate import datasets

            self.session_list = datasets.sample_sessions(self.source, self.n_prompts, self.sample_offset,
                                                         self.turns_cap, self.session_system or None,
                                                         self.force_sessions)
            return [s.first_turn for s in self.session_list]
        if self.source != "synthetic":
            from rigtune.calibrate import datasets

            return datasets.sample(self.source, self.n_prompts, self.sample_offset,
                                   self.prefill_tokens * datasets.CHARS_PER_TOKEN)
        # ~1.25 tokens per short English word on Llama/Qwen tokenizers, so start at 0.8 x tokens words.
        n_words = max(8, int(self._unique_tokens * 0.8))
        return [self.prefix_text + _PREFIX.format(i=i) + " ".join(self._words(i, n_words)) + _SUFFIX
                for i in range(self.n_prompts)]

    def fit_prompts(self, counter: TokenCounter, tolerance: int = 2, max_iter: int = 8) -> "Workload":
        """Resize each prompt so the tokenizer counts within `tolerance` of prefill_tokens.

        Real-text prompts keep their own length; only those over the cap are cut, from the body so
        their instruction survives."""
        if not counter.available:
            if self.max_prompt_tokens and not self.sessions:
                self._say_cut_by_length()
            return self
        if self.sessions:
            # A session's turns are never cut: one whose next prompt would not fit is stopped during replay.
            self.ensure_prompts()
            self.fitted = True
            return self
        if self.source != "synthetic":
            from rigtune.calibrate import datasets

            self.ensure_prompts()
            fitted_real: List[str] = []
            cut = False
            if self.max_prompt_tokens:
                # The prompts were cut at CHARS_PER_TOKEN, short of the limit asked for where a token is longer
                # than that (most English). With a tokenizer at hand, only its count cuts them.
                whole = datasets.sample(self.source, self.n_prompts, self.sample_offset, sys.maxsize)
                starts = [longest_start(text, self.prefill_tokens, counter) for text in whole]
                self.prompts, fitted_real = [], [datasets.carrying(s, text) for (s, _), text in zip(starts, whole)]
                cut = any(len(s) < len(text) for s, text in zip(fitted_real, whole))
                self.longest_prompt = max([n for _, n in starts if n is not None], default=self.longest_prompt)
            for i, prompt in enumerate(self.prompts):
                n, chars = counter.count(prompt), len(prompt)
                cut = cut or (n is not None and n > self.prefill_tokens)
                for _ in range(max_iter):
                    if n is None or n <= self.prefill_tokens:
                        break
                    chars = int(chars * self.prefill_tokens / n * 0.95)
                    prompt = datasets.sample(self.source, 1, self.sample_offset + i, chars)[0]
                    n = counter.count(prompt)
                fitted_real.append(prompt)
            self.prompts = fitted_real
            self.token_counts = []
            self.fitted = True
            # Sized at CHARS_PER_TOKEN before a tokenizer was at hand; code, JSON or Chinese has fewer to a token.
            line = (f"some prompts are longer than {self.prefill_tokens} tokens by the model's own tokenizer and are cut "
                    "to that, keeping their start; --max-prompt-tokens N sizes the job for longer ones")
            if cut and self.source.startswith(datasets.FILE_PREFIX):
                self.leave_out(line)
            return self
        if self.shared_prefix_tokens and not self.prefix_fixed:
            n_words = max(4, int(self.shared_prefix_tokens * 0.8))
            text = self._prefix(n_words)
            for _ in range(max_iter):
                text = self._prefix(n_words)
                n = counter.count(text)
                if n is None:
                    return self
                if abs(n - self.shared_prefix_tokens) <= tolerance:
                    break
                delta = self.shared_prefix_tokens - n
                step = int(round(delta * n_words / max(n, 1)))
                n_words = max(4, n_words + (step if step != 0 else (1 if delta > 0 else -1)))
            self.prefix_text = text
        fitted: List[str] = []
        for i in range(self.n_prompts):
            n_words = max(4, int(self._unique_tokens * 0.8))
            prompt = ""
            for _ in range(max_iter):
                prompt = self.prefix_text + _PREFIX.format(i=i) + " ".join(self._words(i, n_words)) + _SUFFIX
                n = counter.count(prompt)
                if n is None:
                    return self
                if abs(n - self.prefill_tokens) <= tolerance:
                    break
                delta = self.prefill_tokens - n
                step = int(round(delta * n_words / max(n, 1)))
                n_words = max(4, n_words + (step if step != 0 else (1 if delta > 0 else -1)))
            fitted.append(prompt)
        self.prompts = fitted
        self.token_counts = []
        self.fitted = True
        return self

    def measured_prompt_tokens(self, counter: TokenCounter) -> Optional[int]:
        if not counter.available or not self.prompts:
            return None
        counts = [counter.count(p) or 0 for p in self.prompts]
        self.token_counts = counts
        return int(round(sum(counts) / len(counts)))

    def prompt_token_stats(self) -> Optional[Dict[str, int]]:
        """How long the calibration prompts actually were, or None if no tokenizer measured these ones.

        A mean describes no real request when the set is bimodal (short chats beside long documents),
        and it leaves live traffic's p90 with nothing to be compared against. The tail is what breaches
        a TTFT ceiling, so it is recorded too.
        """
        if not self.token_counts or len(self.token_counts) != len(self.prompts):
            return None
        counts = self.token_counts
        return {"p50": _pct(counts, 50), "p90": _pct(counts, 90), "max": max(counts),
                "mean": int(round(sum(counts) / len(counts)))}

    @property
    def _source_label(self) -> str:
        return Path(self.source[len(FILE_PREFIX):]).name if self.source.startswith(FILE_PREFIX) else self.source

    def describe(self) -> str:
        rate = f", scored at {self.arrival_rate_rps:g} requests/s" if self.arrival_rate_rps is not None else ""
        return self._describe() + rate

    def _describe(self) -> str:
        if self.sessions:
            return (f"{self.name}: {self.turns_per_slot} turns per slot from {self._source_label} sessions of up to "
                    f"{self.turns_cap} "
                    + ("requests given whole" if self.history == "explicit" else f"turns with {self.history} history")
                    + f", prompts up to {self.prefill_tokens} "
                    f"tokens, answers up to {self.decode_tokens} tokens (natural stop), "
                    f"{f'{self.session_pool} sessions live' if self.session_pool else 'one session per slot'}, "
                    f"concurrency {'/'.join(str(c) for c in self.concurrencies)}, "
                    f"TTFT ceiling {self.ttft_ceiling_ms:.0f} ms"
                    + (f", TPOT ceiling {self.tpot_ceiling_ms:.0f} ms" if self.tpot_ceiling_ms else ""))
        if self.source != "synthetic":
            return (f"{self.name}: {self.n_prompts} {self._source_label} prompts of up to {self.prefill_tokens} tokens, "
                    f"answers up to {self.decode_tokens} tokens{' (natural stop)' if self.natural_stop else ''}, "
                    f"concurrency {'/'.join(str(c) for c in self.concurrencies)}, "
                    f"TTFT ceiling {self.ttft_ceiling_ms:.0f} ms"
                    + (f", TPOT ceiling {self.tpot_ceiling_ms:.0f} ms" if self.tpot_ceiling_ms else ""))
        return (
            f"{self.name}: {self.n_prompts} prompts x {'' if self.fitted else '~'}{self.prefill_tokens} prefill"
            f"{f' ({self.shared_prefix_tokens} shared)' if self.shared_prefix_tokens else ''} x "
            f"{self.decode_tokens} decode, concurrency {'/'.join(str(c) for c in self.concurrencies)}, "
            f"TTFT ceiling {self.ttft_ceiling_ms:.0f} ms"
            + (f", TPOT ceiling {self.tpot_ceiling_ms:.0f} ms" if self.tpot_ceiling_ms else "")
        )

    def spec(self, served: Optional[object] = None) -> Dict[str, object]:
        """Serialisable description stored in profiles and benchmark results. For a session file, `served` (the
        winning trial's TrialMetrics) supplies what replay served: prompt lengths from the engine's own counts,
        turns reached, and the reuse achieved. They come from that one trial, not from every trial, so neither a
        losing configuration nor a prefix-cache-off variant colours what live traffic is compared with."""
        stats = self.prompt_token_stats()
        return {
            "name": self.name,
            "n_prompts": self.n_prompts,
            "prefill_tokens": self.prefill_tokens,
            "decode_tokens": self.decode_tokens,
            "concurrencies": list(self.concurrencies),
            "ttft_ceiling_ms": self.ttft_ceiling_ms,
            "tpot_ceiling_ms": self.tpot_ceiling_ms,
            "shared_prefix_tokens": self.shared_prefix_tokens,
            "seed": self.seed,
            "source": self.source,
            "natural_stop": self.natural_stop,
            **({"requests_per_slot": self.requests_per_slot} if self.requests_per_slot else {}),
            **({"prompt_tokens_seen": stats} if stats else {}),
            **(self._session_spec(served) if self.sessions else {}),
            **({"arrival_rate_rps": self.arrival_rate_rps} if self.arrival_rate_rps is not None else {}),
            **({"left_out": list(self.left_out)} if self.left_out else {}),
            **({"overload": self.overload} if self.overload else {}),
        }

    def _session_spec(self, served: Optional[object] = None) -> Dict[str, object]:
        out: Dict[str, object] = {"sessions": True, "turns_cap": self.turns_cap, "history": self.history,
                                  "session_pool": self.session_pool, "turns_per_slot": self.turns_per_slot}
        if self.finish_sessions:  # only when set, so every workload measured without it is described as before
            out["finish_sessions"] = True
        if served is not None:
            if getattr(served, "prompt_tokens_seen", None):  # replaces the first-turn counts
                out["prompt_tokens_seen"] = dict(served.prompt_tokens_seen)
            for key, name in (("turns_seen", "turns_seen"), ("prefix_reuse", "reuse_achieved"),
                              ("effective_pool", "effective_pool"), ("reuse_distance", "reuse_distance"),
                              ("refill_behind_edit", "refill_behind_edit"), ("chain_latency_ms", "chain_latency_ms")):
                value = getattr(served, key, None)
                if value not in (None, {}):
                    out[name] = value
        return out


_PRESETS: Dict[str, Workload] = {
    "default": Workload(name="default"),
    "chat": Workload(name="chat", prefill_tokens=512, decode_tokens=128, tpot_ceiling_ms=50.0),
    "long-context": Workload(
        name="long-context", n_prompts=8, prefill_tokens=8192, decode_tokens=256,
        concurrencies=(1, 2, 4), ttft_ceiling_ms=2000.0,
    ),
    "generation": Workload(name="generation", prefill_tokens=128, decode_tokens=1024, tpot_ceiling_ms=50.0),
    "high-concurrency": Workload(
        name="high-concurrency", n_prompts=256, prefill_tokens=256, decode_tokens=64,
        concurrencies=(32, 64, 128), ttft_ceiling_ms=1000.0, tpot_ceiling_ms=150.0,
    ),
    # Many users with long prompts at once, where the KV cache's capacity binds rather than a step's time: 64
    # requests of 8,192 tokens hold half a million tokens of context, and queued prefill sets time to first token.
    "long-concurrent": Workload(
        name="long-concurrent", n_prompts=128, prefill_tokens=8192, decode_tokens=256,
        concurrencies=(8, 32, 64), ttft_ceiling_ms=20000.0, tpot_ceiling_ms=150.0,
    ),
    "rag": Workload(name="rag", prefill_tokens=6144, decode_tokens=64, ttft_ceiling_ms=1500.0),
    # Shared-prefix shapes, where prefix caching decides time to first token.
    "chat-system": Workload(name="chat-system", prefill_tokens=2048, shared_prefix_tokens=1536, decode_tokens=128,
                            tpot_ceiling_ms=50.0),
    "rag-shared": Workload(name="rag-shared", prefill_tokens=6144, shared_prefix_tokens=5632, decode_tokens=64,
                           ttft_ceiling_ms=1500.0),
    # A classifier or scorer: one long system prompt (instructions and worked examples) on every request, a distinct
    # input each, and a label of a token or two back. Prefill and the prefix cache decide it; with one step after the
    # first token a per-token ceiling would judge nothing, so there is none. Score it by --optimise req_s: tok/s
    # counts two tokens a request here, whatever the model would answer. The 5,000 ms first-token ceiling is a
    # starting guess, not a measurement: a caller's own wait is the limit to pass (--limit "ttft_p95_ms<=N").
    "classify-shared": Workload(name="classify-shared", n_prompts=256, prefill_tokens=12544, shared_prefix_tokens=10240,
                                decode_tokens=2, concurrencies=(8, 32, 64), ttft_ceiling_ms=5000.0,
                                tpot_ceiling_ms=None, requests_per_slot=4),
    # Real text, for strategies that depend on content. Prompt and answer lengths are the data's and
    # the model's own; the figures here are caps.
    "sharegpt": Workload(name="sharegpt", source="sharegpt", natural_stop=True, n_prompts=64, prefill_tokens=1024,
                         decode_tokens=512, concurrencies=(1, 8, 32), ttft_ceiling_ms=1000.0, requests_per_slot=2),
    "extract": Workload(name="extract", source="cnn-extract", natural_stop=True, n_prompts=32, prefill_tokens=1536,
                        decode_tokens=384, ttft_ceiling_ms=1500.0, tpot_ceiling_ms=50.0, requests_per_slot=4),
    "code-edit": Workload(name="code-edit", source="humaneval-edit", natural_stop=True, n_prompts=32,
                          prefill_tokens=768, decode_tokens=512, tpot_ceiling_ms=50.0, requests_per_slot=4),
}

WORKLOAD_NAMES: Tuple[str, ...] = tuple(_PRESETS)


def get_workload(name: str = "default") -> Workload:
    """A fresh copy of a preset (prompts are regenerated, so fitting one never affects another)."""
    if name not in _PRESETS:
        raise ValueError(f"unknown workload {name!r}; choose from {', '.join(WORKLOAD_NAMES)}")
    base = _PRESETS[name]
    return replace(base, prompts=[], fitted=False)


def workload_from_file(path, template: Optional[Workload] = None, session_pool: Optional[int] = None,
                       turns_cap: Optional[int] = None, history: Optional[str] = None,
                       session_system: Optional[str] = None, sessions: bool = False,
                       finish_sessions: bool = False, max_prompt_tokens: Optional[int] = None) -> Workload:
    """Your own prompts as a workload, shaped like `template` (default `default`): its concurrency levels
    and latency ceilings are kept, and the prompts come from the file (see datasets.read_prompt_file).

    Answers stop when the model does, capped at 512 tokens or the template's decode length if longer.
    The name carries a hash of the file, so a profile calibrated on one version of it is never served for
    another. Each concurrency level gets prompts of its own: sending the same ones again would let the
    engine's prefix cache make later levels look faster, so a small file sends fewer requests instead.

    A file whose lines name a session, or any file with `sessions` set, becomes a session workload instead
    (_session_workload); the session options apply only to one, and a flat file given any of them is refused.
    `finish_sessions` (Workload.finish_sessions) deals each level the filler sessions it needs as well.
    `max_prompt_tokens` sizes the workload for prompts up to that many tokens, in place of the file's longest by a
    count of characters, at most MAX_FILE_PREFILL; the name then carries it. Whatever is still not sent as the file
    has it is logged and kept in Workload.left_out."""
    from rigtune.calibrate import datasets

    if max_prompt_tokens is not None and max_prompt_tokens < MIN_PROMPT_LIMIT:
        raise ValueError(f"--max-prompt-tokens must be at least {MIN_PROMPT_LIMIT}")
    p = Path(path).expanduser().resolve()
    found = datasets.read_sessions(p, force=sessions)
    if found:
        return _session_workload(p, found, template or get_workload("default"), session_pool, turns_cap,
                                 history, session_system, sessions, finish_sessions, max_prompt_tokens)
    given = [name for name, v in (("--session-pool", session_pool), ("--session-turns", turns_cap),
                                  ("--history", history), ("--session-system", session_system)) if v is not None]
    if given:
        raise ValueError(f"{p.name} holds no sessions (no line has a \"session\" key), so {', '.join(given)} "
                         "cannot apply to it")
    conversations, ignored = datasets.flat_notes(p)
    if conversations:
        logger.info("%s: %d conversations are flattened into one prompt each, as before; pass --sessions (or give "
                    "each line a \"session\" key) to replay them turn by turn", p.name, conversations)
    if ignored:
        logger.info("%s: %d lines have a \"session\" key beside a prompt rather than messages; it is ignored, as "
                    "before", p.name, ignored)
    items = datasets.read_prompt_items(p)
    prompts = [line.text for line in items]
    digest = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
    # 0.6 ignored a line's "max_tokens", "labels" and "deadline_ms": a file that uses any is named apart, so a profile
    # 0.6 cached for it is never served.
    new_keys = any(getattr(line, k) is not None for line in items for k in datasets.NEW_KEYS)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", p.stem)[:40] or "prompts"
    t = template or get_workload("default")
    per_slot = t.requests_per_slot or 4
    levels = len(t.concurrencies)
    want = max(max(MIN_LEVEL_REQUESTS, c * per_slot) for c in t.concurrencies)
    per_level = max(1, min(want, len(prompts) // levels))
    if per_level < want:
        logger.warning("%s has %d prompts: each of the %d concurrency levels gets %d of its own (it could use %d)%s",
                       p.name, len(prompts), levels, per_level, want,
                       f"; with fewer than {max(t.concurrencies)} a level cannot reach its concurrency"
                       if per_level < max(t.concurrencies) else "")
    if len(prompts) < levels:
        logger.warning("%s has fewer prompts than concurrency levels, so levels repeat prompts and the prefix cache "
                       "can make later levels look faster", p.name)
    longest = -(-(max(len(x) for x in prompts) // CHARS_PER_TOKEN + 1) // 256) * 256
    cap = max_prompt_tokens or min(MAX_FILE_PREFILL, longest)
    over = sum(len(x) > cap * CHARS_PER_TOKEN for x in prompts)
    left_out: List[str] = []
    if over:
        line = (f"at {CHARS_PER_TOKEN} characters a token, {over} of its {len(prompts)} prompts are longer than {cap} "
                f"tokens (the longest about {max(len(x) for x in prompts) // CHARS_PER_TOKEN})")
        if max_prompt_tokens:  # an estimate: what is really cut is known, and kept, once fit_prompts has counted
            logger.warning("%s: %s; whatever is over the limit when they are sent is cut, keeping its start", p.name, line)
        else:
            left_out.append(line + " and are cut there, keeping their start; --max-prompt-tokens N sends longer ones")
            logger.warning("%s: %s", p.name, left_out[0])
    decode = max(t.decode_tokens, 512)
    # A capped line needs its own prompt (at most the room planned for prompts) and its own cap; never the longest
    # prompt of another line plus this line's cap.
    needs = [(min(cap, len(line.text) // CHARS_PER_TOKEN + 1) + line.max_tokens, line.where, line.max_tokens)
             for line in items if line.max_tokens is not None]
    need, need_from, need_cap = max(needs, key=lambda x: x[0], default=(0, None, None))
    roomy = need > cap + max(t.decode_tokens, 512)
    return replace(t, name=f"file-{stem}-{digest}" + (f"-p{max_prompt_tokens}" if max_prompt_tokens else "")
                   + (datasets.FORMAT_SUFFIX if new_keys else ""),
                   shared_system=datasets.common_system(p) or None,
                   source=FILE_PREFIX + str(p), natural_stop=True, n_prompts=per_level, prefill_tokens=cap,
                   left_out=left_out, max_prompt_tokens=max_prompt_tokens,
                   longest_prompt=longest if max_prompt_tokens else None,
                   decode_tokens=decode, answer_room=need if roomy else None,
                   answer_room_from=need_from if roomy else None, answer_room_cap=need_cap if roomy else None,
                   shared_prefix_tokens=0, prefix_text="", prefix_fixed=False,
                   prompts=[], fitted=False, requests_per_slot=per_slot, sample_offset=0)


def turn_budget(concurrency: int, turns_per_slot: int = TURNS_PER_SLOT, pool: int = 0,
                per_session: int = TURNS_PER_POOLED_SESSION) -> int:
    """Turns a level of a session file sends: TURNS_PER_SLOT per concurrency slot, and with a pool enough for each
    live session to get TURNS_PER_POOLED_SESSION (`per_session`). A budget of slots alone (6c) left a pool above it
    with no second turn at all: at c = 8 with a pool of 64, all 48 turns went to first turns and nothing was
    reused."""
    return max(MIN_LEVEL_REQUESTS, concurrency * turns_per_slot, per_session * pool)


def filler_sessions(concurrency: int, pool: int, longest: int, mean_turns: float) -> int:
    """Finish mode's extra sessions for a level (Workload.finish_sessions): fillers hold the users while the last
    counted sessions run their course, up to a whole longest session at the pool's rotation, then refill it once."""
    return max(concurrency, pool) * (-(-longest // max(1, int(mean_turns))) + 1)


def sessions_for(budget: int, mean_turns: float, pool: int = 0) -> int:
    """Sessions a level needs: twice its turn budget's worth, so it is still admitting new sessions when the budget
    runs out, and at least twice the pool, so a pool is refilled at least once and reaches its steady spacing."""
    return max(MIN_LEVEL_SESSIONS, -(-2 * budget // max(1, int(mean_turns))), 2 * pool)


def _session_workload(p: Path, sessions: List[Session], t: Workload, session_pool: Optional[int],
                      turns_cap: Optional[int], history: Optional[str], session_system: Optional[str],
                      forced: bool, finish_sessions: bool = False,
                      max_prompt_tokens: Optional[int] = None) -> Workload:
    """A file of conversations as a workload, replayed turn by turn.

    prefill_tokens is the longest prompt a session can reach: its system prompt, every user turn, and the answers
    between them, each budgeted at the length the file recorded (capped at the answer cap; a generated answer
    that runs longer is caught during replay, which stops the session before a prompt that would not fit and
    counts it as cut). Budgeting every answer at the full cap instead put an 8-turn session past 4096 tokens and
    silently dropped every 4k context. An answer the file left empty is budgeted at the median of those it did
    record (at the cap when it recorded none). Explicit steps are sized by their own messages, counted the way
    replay estimates a prompt (measure._LiveSession.next_prompt_tokens). The name says it is a session workload
    and carries every option that changes what is sent, so no profile is ever served across them.

    A file of explicit requests (an agent's: each request's messages given whole) has no history to choose and no
    system prompt to replace, so --history and --session-system are refused for it, its history is recorded as
    "explicit", and its name says so ("-sessions-explicit"), so it can never share a name with a file read before
    explicit requests existed. Each of its requests is self-contained, so a level replays a window of each session
    rather than its start (datasets.window): one primer request, unmeasured, then --session-turns measured ones
    (EXPLICIT_WINDOW by default), from an offset spread over the session's length, so a level meets the requests an
    agent sends once its context has filled as often as the file holds them. A level's budget is a window per slot,
    and with a pool a window per live session, the pool capped at POOL_CAP per slot (Workload.pool_at)."""
    explicit = any(step.explicit for s in sessions for step in s.steps)
    if explicit:
        given = [name for name, v in (("--history", history), ("--session-system", session_system)) if v is not None]
        if given:
            raise ValueError(f"{p.name} gives each request's messages whole, so {', '.join(given)} cannot apply to it: "
                             "the file says what every request sends")
    cap = (EXPLICIT_WINDOW if explicit else DEFAULT_TURNS_CAP) if turns_cap is None else int(turns_cap)
    hist = "explicit" if explicit else history or "generated"
    pool = int(session_pool or 0)
    system = (session_system or "").lstrip("\ufeff").strip()
    if cap < 1:
        raise ValueError("--session-turns must be at least 1")
    if hist not in HISTORIES and not explicit:
        raise ValueError(f"--history must be one of {', '.join(HISTORIES)}")
    if pool < 0:
        raise ValueError("--session-pool cannot be negative")
    if pool and pool < max(t.concurrencies):
        logger.warning("--session-pool %d is below the busiest level's concurrency %d; that level keeps one session "
                       "per slot", pool, max(t.concurrencies))
    digest = hashlib.sha256(p.read_bytes() + (b"\0system\0" + system.encode() if system else b"")).hexdigest()[:8]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", p.stem)[:40] or "prompts"
    cut = turns_cap is not None if explicit else cap != DEFAULT_TURNS_CAP
    name = (f"file-{stem}-{digest}-sessions" + ("-explicit" if explicit else "") + (f"-t{cap}" if cut else "")
            + (f"-pool{pool}" if pool else "") + ("-recorded" if hist == "recorded" else "")
            + (f"-p{max_prompt_tokens}" if max_prompt_tokens else ""))
    from rigtune.calibrate import datasets

    steps = [st for s in sessions for st in s.steps]
    if any(st.labels is not None or st.deadline_ms is not None for st in steps):  # keys 0.6 ignored on a request
        name += datasets.FORMAT_SUFFIX
    decode = max(t.decode_tokens, 512)

    # An explicit file may say how many characters its text runs per token (a generated one does: about 6, so sizing
    # it at 4 declared a 6000-token window as 9472 and dropped every 8k context). The smallest ratio any session gives
    # is used; a file that gives none is sized at CHARS_PER_TOKEN, as every other file is.
    ratios = [s.chars_per_token for s in sessions] if explicit else []
    ratio = min(ratios) if ratios and all(ratios) else CHARS_PER_TOKEN

    def tokens(text: str) -> int:
        return int(len(text) / ratio) + 1

    # Any request of an explicit session can fall in a window, so all of them size the context; a level's sessions are
    # windows, here one per session at evenly spread offsets, for the mean a level's sessions hold.
    capped = sessions if explicit else [s.capped(cap) for s in sessions]
    replayed = ([window(s, cap, (i + 0.5) / len(sessions)) for i, s in enumerate(sessions)] if explicit
                else capped)
    recorded =sorted(tokens(st.answer) for s in capped for st in s.steps if st.answer)
    unrecorded = min(decode, recorded[len(recorded) // 2]) if recorded else decode

    def answer(step) -> int:
        n = tokens(step.answer) if step.answer else unrecorded
        return n if hist == "recorded" and step.answer else min(decode, n)

    def longest(s: Session) -> int:
        sys_text = system or s.system
        convo = tokens(sys_text) + TURN_OVERHEAD if sys_text else 0  # what the next append step builds on
        best = 0
        for step in s.steps:
            if step.explicit:
                prompt = sum(tokens(c) + TURN_OVERHEAD for _, c in step.messages)
            else:
                prompt = convo + tokens(step.user) + TURN_OVERHEAD
            best = max(best, prompt)
            convo = prompt + answer(step) + TURN_OVERHEAD
        return best

    mean_turns = sum(s.turns for s in replayed) / len(replayed)
    per_slot = cap + 1 if explicit else TURNS_PER_SLOT  # explicit: the primer and the measured requests
    per_session = per_slot if explicit else TURNS_PER_POOLED_SESSION
    levels = len(t.concurrencies)
    pools = [min(pool, POOL_CAP * c) if explicit else pool for c in t.concurrencies]
    budgets = [turn_budget(c, per_slot, pc, per_session) for c, pc in zip(t.concurrencies, pools)]
    longest_turns = max(s.turns for s in replayed)
    # finish mode's fillers, as level_requests counts them, so each level is dealt sessions enough for them too
    if any(sessions_for(b, mean_turns, pc) < c for c, b, pc in zip(t.concurrencies, budgets, pools)):
        name += "-full"  # before 0.7 such a level drew too few sessions for its users: its profiles are another load's
    want = max(max(c, sessions_for(b, mean_turns, pc))
               + (filler_sessions(c, pc, longest_turns, mean_turns) if finish_sessions else 0)
               for c, b, pc in zip(t.concurrencies, budgets, pools))
    # Every level, and every level's close-call re-measure, gets sessions of its own (measure._level_workload).
    per_level = max(1, min(want, len(sessions) // (2 * levels)))
    if per_level < want:
        logger.warning("%s has %d sessions: each of the %d concurrency levels, and its re-measure, gets %d of its own "
                       "(it could use %d), so the busiest levels may run out of sessions before their turn budget and "
                       "end below their concurrency", p.name, len(sessions), levels, per_level, want)
    if per_level * mean_turns < max(budgets):
        logger.warning("%s: the busiest level's %d sessions hold about %.0f turns, short of its turn budget of %d%s; "
                       "it will send fewer turns than asked", p.name, per_level, per_level * mean_turns, max(budgets),
                       f" (a pool of {pool} asks for {per_session} turns per live session)" if pool else "")
    if len(sessions) < 2 * levels:
        logger.warning("%s has fewer sessions than concurrency levels and re-measures, so levels repeat sessions and "
                       "the prefix cache can make later levels look faster", p.name)
    sizes = [longest(s) for s in capped]
    prefill = max_prompt_tokens or min(MAX_FILE_PREFILL, -(-max(sizes) // 256) * 256)
    # An explicit request with its own cap needs its own prompt (at most the room planned) plus that cap: the largest
    # over requests, never the longest prompt of one plus the cap of another.
    needs = [(min(prefill, sum(tokens(c) + TURN_OVERHEAD for _, c in st.messages)) + st.max_tokens,
              f"{p.name}, session {s.id!r}, request {k}", st.max_tokens)
             for s in sessions for k, st in enumerate(s.steps, 1) if st.explicit and st.max_tokens]
    need, need_from, need_cap = max(needs, key=lambda x: x[0], default=(0, None, None))
    left_out = []
    over = sum(n > prefill for n in sizes)
    if over:
        left_out.append(f"by the length of their text, {over} of its {len(sessions)} sessions reach prompts longer than "
                        f"{prefill} tokens (the longest about {max(sizes)}), and a session stops before one; "
                        "--max-prompt-tokens N sends longer ones")
    long = [s.turns for s in sessions if s.turns > cap]
    if long and turns_cap is None and not explicit:  # explicit files replay windows spread over each session instead
        left_out.append(f"{len(long)} of its {len(sessions)} sessions have more than {cap} turns (up to {max(long)}); only "
                        f"each one's first {cap} are replayed; --session-turns N replays more")
    for line in left_out:
        logger.warning("%s: %s", p.name, line)
    return replace(t, name=name, source=FILE_PREFIX + str(p), natural_stop=True, n_prompts=per_level,
                   prefill_tokens=prefill, decode_tokens=decode, left_out=left_out,
                   answer_room=need if need > prefill + decode else None,
                   answer_room_from=need_from if need > prefill + decode else None,
                   answer_room_cap=need_cap if need > prefill + decode else None,
                   shared_prefix_tokens=0, prefix_text="", prefix_fixed=False, prompts=[], fitted=False,
                   requests_per_slot=0, sample_offset=0, sessions=True, force_sessions=forced, turns_cap=cap,
                   history=hist, session_pool=pool, turns_per_slot=per_slot, session_system=system,
                   session_list=[], chars_per_token=ratio, finish_sessions=finish_sessions)


def workload_table() -> List[Dict[str, object]]:
    return [_PRESETS[n].spec() for n in WORKLOAD_NAMES]


_STARTS: Dict[Tuple[str, int, str], Tuple[str, Optional[int]]] = {}  # longest_start's answers


def longest_start(text: str, limit: int, counter: TokenCounter) -> Tuple[str, Optional[int]]:
    """The start of `text` that holds up to `limit` tokens (at least 98% of it when the text is longer), and its count.

    It counts growing starts instead of the whole text, whose length nothing bounds, and narrows between one that
    fits and one that doesn't: text can be denser at one end than at the other. Answers are kept, since every trial
    sizes the same prompts again. A tokenizer that fails leaves the cut at CHARS_PER_TOKEN."""
    key = (counter.name, limit, text)
    if key in _STARTS:
        return _STARTS[key]
    fits, count, over, end = 0, 0, len(text) + 1, min(len(text), limit * CHARS_PER_TOKEN)
    out: Tuple[str, Optional[int]] = (text[:end], None)
    for _ in range(24):
        n = counter.count(text[:end])
        if n is None:
            return out
        if n <= limit:
            fits, count = end, n
        else:
            over = end
        out = (text[:fits], count)
        if fits == len(text) or over - fits <= 1 or (fits and count >= 0.98 * limit):
            break
        end = (fits + over) // 2 if over <= len(text) else min(len(text), 2 * end)
    _STARTS[key] = out
    return out


def with_minimum_requests(workload: Workload, minimum: Optional[int]) -> Workload:
    """--min-requests: at least `minimum` requests at every measured concurrency, for every measurement of the
    calibration (the single-engine search and the multi-GPU layouts alike). None leaves the workload as it is.

    The per-slot cap is lifted, so every level sends all its prompts. At p95, 32 requests leave the second-slowest
    deciding; 72 are the fewest for which the order statistics give a two-sided 95% interval of the percentile."""
    if minimum is None:
        return workload
    if minimum < 1 or workload.sessions:
        raise ValueError("--min-requests must be positive and applies to flat workloads only")
    count = max(workload.n_prompts, minimum)
    if workload.source != "synthetic":
        from rigtune.calibrate.datasets import pool

        # sample() wraps a small pool. A level enlarged past it would resend prompts an engine's prefix cache has
        # already served, at another level or in a close call's repeat, and measure the cache instead.
        needed = 2 * max(1, len(workload.concurrencies)) * count
        available = len(pool(workload.source))
        if available < needed:
            raise ValueError(f"--min-requests needs a pool of {needed} prompt entries for fresh concurrency "
                             f"levels and a possible repeat; the source has {available}")
    adjusted = replace(workload, n_prompts=count, requests_per_slot=0, prompts=[], token_counts=[], fitted=False)
    adjusted.ensure_prompts()
    if len(adjusted.prompts) < minimum:
        raise ValueError(f"--min-requests needs {minimum} distinct prompts; the workload supplied "
                         f"{len(adjusted.prompts)}")
    return adjusted
