"""rigtune's overflow on a Modal GPU, measured: one A100 serving Qwen3.5-9B with rigtune's pick, the requests beyond
its measured capacity sent to Claude Haiku 5.5, against the same GPU alone and against Haiku alone.

  modal run --detach benchmarks/modal_overflow.py --name overflow-qwen9b-haiku55-a100 --spawn

Needs the Modal secret `anthropic` (ANTHROPIC_API_KEY) on the account the run uses; the key stays on Modal.

What runs, in one container on an A100-80GB with vLLM 0.33.0 and rigtune from this repo:
  1. rigtune's home from the 9 Dec answers run (runs/hc-answers-qwen35-9b-a100: the pick and its compiled kernels)
     is copied in, so `rigtune serve` starts from that cached profile when the card matches (and calibrates when it
     does not; the log says which).
  2. `rigtune serve Qwen/Qwen3.5-9B --workload chat --workload-file train.jsonl --spillover-endpoint
     https://api.anthropic.com/v1@claude-haiku-5-5 --spillover-key-env ANTHROPIC_API_KEY --spillover-price 0.10,0.50`
     plus the spilled-body edits in SPILL_ARGS (Haiku 5.5 refuses a temperature; thinking off, as on the local model).
  3. Three rows at each level of users, interleaved over --rounds rounds (the row order rotates each round):
       gpu-only  the same proxy, every request marked `X-Rigtune-Policy: local-only`: the GPU alone, queueing
       overflow  the same proxy, unmarked: past the local limit, requests go to Haiku 5.5
       haiku     Haiku 5.5 directly, through Anthropic's OpenAI-compatible endpoint, with the same body edits
     Levels: half the local limit, the limit, twice and three times it (or --levels). Each user sends --per-user
     held-out Dolly prompts as streamed chat completions (max_tokens 512, natural stop, temperature 0 where the
     model takes it, thinking off on both models). Every request's time to first token, total time, route, status
     and token usage is kept.
  4. Answers: the first --check-items GSM8K items through each row at twice the local limit, graded as rigtune
     grades them, each answer's route kept, so the overflow's accuracy splits by where each answer was served.

Everything goes to runs/<name>/ on the volume (requests.jsonl, answers.jsonl, serve.log, results.json) and comes
back in modal_<name>.json (without the request rows) when the run is not spawned.
"""

import base64
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parent.parent
SOURCE_RUN = "hc-answers-qwen35-9b-a100"  # its rigtune home holds the A100 pick for Qwen3.5-9B under --workload chat
MODEL = "Qwen/Qwen3.5-9B"
REMOTE_URL = "https://api.anthropic.com/v1"
REMOTE_MODEL = "claude-haiku-5-5"
REMOTE_PRICE = (0.10, 0.50)  # USD per 1M input / output tokens, Anthropic's list price for prompts up to 100K tokens
# How the overflow's requests are edited for Haiku 5.5 (rigtune serve options), and the same edits for the haiku row.
# Probed on 10 Dec 2026 (benchmarks/probe_anthropic_compat.py): `temperature` 0 is refused with a 400 ("deprecated for
# this model"), thinking can be turned off, and a streamed reply carries its usage. Thinking is off on both models.
SPILL_ARGS = ["--spillover-omit", "temperature", "--spillover-set", 'thinking={"type": "disabled"}']
REMOTE_OMIT = ("temperature", "chat_template_kwargs")
REMOTE_EXTRA: dict = {"thinking": {"type": "disabled"}}
LOCAL_EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}
MAX_TOKENS = 512
PORT = 8000

app = modal.App("rigtune-overflow")
INSTALL = r'''
set -e
PY=""
for p in /usr/bin/python3 /usr/bin/python3.12 /usr/local/bin/python3 /usr/local/bin/python3.12 /opt/venv/bin/python3 "$(command -v python3 2>/dev/null || true)"; do
  if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import vllm" 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || { echo "no Python here imports vllm"; exit 1; }
"$PY" -m pip install --no-cache-dir /src/rigtune \
  || "$PY" -m pip install --no-cache-dir --break-system-packages /src/rigtune \
  || uv pip install --system --python "$PY" /src/rigtune
cat > /usr/local/bin/rigtune <<EOF
#!/bin/sh
exec "$PY" -c "import sys; sys.argv[0] = 'rigtune'; from rigtune.cli import main; main()" "\$@"
EOF
chmod +x /usr/local/bin/rigtune
echo "$PY" > /etc/rigtune-python
rigtune --help > /dev/null
'''
image = (modal.Image.from_registry("vllm/vllm-openai:v0.33.0", add_python="3.12")
         .entrypoint([])
         .pip_install("httpx")  # for this function's own Python (Modal's), which drives the load
         .add_local_dir(REPO, "/src/rigtune", copy=True,
                        ignore=[".git", ".claude", "**/__pycache__", "benchmarks", "tests", "research_notes",
                                "reports", "*.egg-info", "build", "dist"])
         .run_commands(f"echo {base64.b64encode(INSTALL.encode()).decode()} | base64 -d > /tmp/install.sh "
                       "&& bash /tmp/install.sh"))
volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)


def _percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def summarize(rows, gpu_hourly_usd, wall_s):
    """One row-level's numbers from its request records."""
    ok = [r for r in rows if r["ok"]]
    ttft = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
    total = [r["total_s"] for r in ok]
    out_tok = sum(r["completion_tokens"] or 0 for r in ok)
    spilled = [r for r in ok if r["route"] == "spillover" or r["row"] == "haiku"]
    remote_usd = sum(((r["prompt_tokens"] or 0) * REMOTE_PRICE[0] + (r["completion_tokens"] or 0) * REMOTE_PRICE[1])
                     / 1e6 for r in spilled)
    uses_gpu = rows and rows[0]["row"] != "haiku"
    gpu_usd = gpu_hourly_usd * wall_s / 3600.0 if uses_gpu else 0.0
    usd = gpu_usd + remote_usd
    return {
        "requests": len(rows), "ok": len(ok), "failed": len(rows) - len(ok),
        "spilled": sum(1 for r in ok if r["route"] == "spillover"),
        "missing_usage": sum(1 for r in ok if r["usage_source"] != "server"),
        "wall_s": round(wall_s, 1), "output_tokens": out_tok,
        "output_tok_s": round(out_tok / wall_s, 1) if wall_s > 0 else None,
        "ttft_p50_s": _round(_percentile(ttft, 50)), "ttft_p95_s": _round(_percentile(ttft, 95)),
        "total_p50_s": _round(_percentile(total, 50)), "total_p95_s": _round(_percentile(total, 95)),
        "gpu_usd": round(gpu_usd, 5), "remote_usd": round(remote_usd, 5), "usd": round(usd, 5),
        "usd_per_1m_output": round(usd / out_tok * 1e6, 3) if out_tok else None,
    }


def _round(x):
    return None if x is None else round(x, 3)


class Driver:
    """The load: one request at a time per user, streamed, every request's numbers kept. Module level so it can be
    run on a laptop against fake servers before a GPU is paid for (benchmarks/overflow_smoke.py)."""

    def __init__(self, local_url: str, remote_url: str, key: str, prompts: list, per_user: int):
        self.local_url, self.remote_url, self.key = local_url, remote_url, key
        self.prompts, self.per_user = prompts, per_user

    @staticmethod
    def body_for(row: str, messages, max_tokens: int) -> dict:
        body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}, **LOCAL_EXTRA}
        if row == "haiku":  # what the overflow sends Haiku, sent to it directly
            body = {k: v for k, v in body.items() if k not in REMOTE_OMIT}
            body.update(REMOTE_EXTRA, model=REMOTE_MODEL)
        return body

    async def one(self, client, row: str, messages, max_tokens: int) -> dict:
        import json
        import time

        import httpx

        headers = {"Content-Type": "application/json"}
        if row == "gpu-only":
            headers["X-Rigtune-Policy"] = "local-only"
        if row == "haiku":
            headers["Authorization"] = f"Bearer {self.key}"
        url = self.remote_url if row == "haiku" else self.local_url
        rec = {"row": row, "status": None, "route": "remote" if row == "haiku" else None, "ok": False,
               "ttft_s": None, "total_s": None, "prompt_tokens": None, "completion_tokens": None,
               "usage_source": "none", "finish": None, "text": "", "error": None}
        t = time.perf_counter()
        try:
            async with client.stream("POST", url, headers=headers, json=self.body_for(row, messages, max_tokens),
                                     timeout=httpx.Timeout(600, connect=15)) as r:
                rec["status"] = r.status_code
                rec["route"] = r.headers.get("x-rigtune-route", rec["route"])
                if r.status_code != 200:
                    rec["error"] = (await r.aread()).decode("utf-8", "replace")[:300]
                else:
                    async for line in r.aiter_lines():
                        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                            continue
                        try:
                            event = json.loads(line[6:])
                        except ValueError:
                            continue
                        if event.get("usage"):
                            u = event["usage"]
                            rec["prompt_tokens"] = u.get("prompt_tokens")
                            rec["completion_tokens"] = u.get("completion_tokens")
                            rec["usage_source"] = "server"
                        for choice in event.get("choices") or []:
                            piece = (choice.get("delta") or {}).get("content")
                            if piece:
                                if rec["ttft_s"] is None:
                                    rec["ttft_s"] = time.perf_counter() - t
                                rec["text"] += piece
                            if choice.get("finish_reason"):
                                rec["finish"] = choice["finish_reason"]
                    rec["ok"] = bool(rec["text"])
        except httpx.HTTPError as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
        rec["total_s"] = time.perf_counter() - t
        return rec

    async def load(self, row: str, users: int, offset: int) -> tuple:
        """`users` users, each sending `per_user` prompts back to back; (records, wall seconds)."""
        import asyncio
        import time

        import httpx

        prompts = self.prompts
        queue: asyncio.Queue = asyncio.Queue()
        for i in range(users * self.per_user):
            queue.put_nowait(prompts[(offset + i) % len(prompts)])
        recs: list = []
        limits = httpx.Limits(max_connections=users + 8, max_keepalive_connections=users + 8)
        async with httpx.AsyncClient(limits=limits) as client:
            for p in prompts[:4]:  # warm the connection and the engine, uncounted
                await self.one(client, row, [{"role": "user", "content": p}], 32)

            async def user() -> None:
                while not queue.empty():
                    p = queue.get_nowait()
                    recs.append(await self.one(client, row, [{"role": "user", "content": p}], MAX_TOKENS))

            t = time.perf_counter()
            await asyncio.gather(*(user() for _ in range(users)))
            wall = time.perf_counter() - t
        return recs, wall

    async def answer_row(self, row: str, items, users: int) -> list:
        """Each labelled item ({"messages": ...}) answered once through `row`, `users` at a time, with its route and
        text. Graded afterwards by benchmarks/overflow_grade.py with rigtune's own grader: Modal's Python, which runs
        this, does not have rigtune (it is installed into the engine image's Python)."""
        import asyncio

        import httpx

        queue: asyncio.Queue = asyncio.Queue()
        for i, item in enumerate(items):
            queue.put_nowait((i, item))
        graded: list = []
        limits = httpx.Limits(max_connections=users + 8, max_keepalive_connections=users + 8)
        async with httpx.AsyncClient(limits=limits) as client:
            async def user() -> None:
                while not queue.empty():
                    i, item = queue.get_nowait()
                    r = await self.one(client, row, item["messages"], 1024)
                    graded.append({"row": row, "item": i, "route": r["route"], "status": r["status"],
                                   "finish": r["finish"], "text": r["text"], "answered": bool(r["text"]),
                                   "completion_tokens": r["completion_tokens"], "error": r["error"]})

            await asyncio.gather(*(user() for _ in range(users)))
        return sorted(graded, key=lambda g: g["item"])


@app.function(image=image, volumes={"/vol": volume}, secrets=[modal.Secret.from_name("anthropic")],
              gpu="A100-80GB", timeout=3 * 3600)
def run(name: str, heldout_jsonl: str, levels: str, rounds: int, per_user: int, items_json: str,
        gpu_hourly_usd: float, max_local: int, source_run: str = SOURCE_RUN) -> dict:
    import asyncio
    import json
    import os
    import shutil
    import signal
    import subprocess
    import threading
    import time

    import httpx

    out = pathlib.Path("/vol/runs") / name
    out.mkdir(parents=True, exist_ok=True)
    src = pathlib.Path("/vol/runs") / source_run
    home = out / "rigtune-home"
    if not home.exists():
        shutil.copytree(src / "rigtune-home", home)
    train = out / "train.jsonl"
    shutil.copyfile(src / "train.jsonl", train)
    prompts = [json.loads(line)["prompt"] if line.lstrip().startswith("{") else json.loads(line)
               for line in heldout_jsonl.splitlines() if line.strip()]
    key = os.environ["ANTHROPIC_API_KEY"]
    env = {**os.environ, "RIGTUNE_HOME": str(home), "HF_HOME": "/vol/hf", "COLUMNS": "200"}
    results: dict = {"name": name, "model": MODEL, "remote": f"{REMOTE_URL}@{REMOTE_MODEL}",
                     "remote_price_per_1m": REMOTE_PRICE, "gpu_hourly_usd": gpu_hourly_usd,
                     "spill_args": SPILL_ARGS, "max_tokens": MAX_TOKENS, "levels": {}, "answers": {}}
    log = open(out / "run.log", "a")

    def say(text: str) -> None:
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    def keep() -> None:
        (out / "results.json").write_text(json.dumps(results, indent=2))
        volume.commit()

    stop = threading.Event()

    def every_five_minutes() -> None:
        while not stop.wait(300):
            try:
                keep()
            except Exception as exc:  # a failed commit must not end the run
                say(f"commit failed: {exc}")

    threading.Thread(target=every_five_minutes, daemon=True).start()
    results["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                     "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    say(f"gpu: {results['gpu']}")

    # The source run's pick for this model under --workload chat, served as it is (`serve --profile`); on a card it
    # does not fit (`serve` refuses with exit 2), serve calibrates its own under the same workload instead.
    found = []
    for path in sorted((home / "profiles").rglob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if str(data.get("model_id", "")).lower() == MODEL.lower():  # named by its prompt file, not "chat"
            found.append((data.get("created_at") or "", path))
    common = ["--port", str(PORT), "--spillover-endpoint", f"{REMOTE_URL}@{REMOTE_MODEL}",
              "--spillover-key-env", "ANTHROPIC_API_KEY", "--spillover-price", f"{REMOTE_PRICE[0]},{REMOTE_PRICE[1]}",
              *SPILL_ARGS, *(["--spillover-max-local", str(max_local)] if max_local > 0 else [])]
    results["max_local_given"] = max_local or None
    attempts = []  # each cached profile, newest first (a card it was not made on refuses it at once)
    for _, path in sorted(found, reverse=True):
        attempts.append(["rigtune", "serve", MODEL, "--profile", str(path), *common])
    attempts.append(["rigtune", "serve", MODEL, "--workload", "chat", "--workload-file", str(train),
                     "--speculative", "all", *common])

    proc = None
    ready = None
    for n, serve in enumerate(attempts):
        say("$ " + " ".join(serve))
        fh = open(out / f"serve-{n}.log", "w")
        proc = subprocess.Popen(serve, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 60 * 60:
            if proc.poll() is not None:
                break
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/rigtune/hybrid", timeout=5).status_code == 200 and \
                        httpx.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).status_code == 200:
                    ready = round(time.time() - t0, 1)
                    break
            except httpx.HTTPError:
                pass
            time.sleep(5)
        if ready is not None:
            results["serve_command"] = serve
            break
        say(f"serve attempt {n} ended (exit {proc.poll()}); see serve-{n}.log")
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            pass
        time.sleep(15)
    results["serve_ready_s"] = ready
    if ready is None:
        say(f"serve did not come up (exit {proc.poll() if proc else None}); see serve-*.log")
        stop.set()
        keep()
        return {"name": name, "error": "serve did not come up", "results": results}
    snap = httpx.get(f"http://127.0.0.1:{PORT}/rigtune/hybrid", timeout=10).json()
    limit = int(snap.get("max_local_in_flight") or 0)
    results["local_limit"] = limit
    results["hybrid_at_start"] = snap
    say(f"serve ready in {ready} s; local limit {limit}")
    keep()
    wanted = [int(x) for x in levels.split(",")] if levels else \
        sorted({max(1, limit // 2), limit, 2 * limit, 3 * limit})
    results["level_users"] = wanted

    driver = Driver(local_url=f"http://127.0.0.1:{PORT}/v1/chat/completions",
                    remote_url=f"{REMOTE_URL}/chat/completions", key=key, prompts=prompts, per_user=per_user)

    rows_order = ["gpu-only", "overflow", "haiku"]
    req_log = open(out / "requests.jsonl", "a")
    try:
        for rnd in range(rounds):
            order = rows_order[rnd % 3:] + rows_order[:rnd % 3]
            for users in wanted:
                for row in order:
                    before = httpx.get(f"http://127.0.0.1:{PORT}/rigtune/hybrid", timeout=10).json()
                    recs, wall = asyncio.run(driver.load(row, users, offset=rnd * 97 + users))
                    after = httpx.get(f"http://127.0.0.1:{PORT}/rigtune/hybrid", timeout=10).json()
                    for i, r in enumerate(recs):
                        r.update(round=rnd, users=users, i=i, text_chars=len(r.pop("text")))
                        req_log.write(json.dumps(r) + "\n")
                    req_log.flush()
                    s = summarize(recs, gpu_hourly_usd, wall)
                    s["hybrid_delta"] = {k: (after.get(k) or 0) - (before.get(k) or 0) for k in
                                         ("local_requests", "spilled_requests", "spilled_errors",
                                          "spillover_refusals", "served_locally_instead_of_spilling")
                                         if isinstance(after.get(k), (int, float))}
                    results["levels"].setdefault(str(users), {}).setdefault(row, []).append(s)
                    say(f"round {rnd + 1} users {users} {row}: {json.dumps(s)}")
                    keep()

        # Answers at twice the local limit, each answer's route and text kept; graded on the laptop afterwards.
        items = json.loads(items_json) if items_json else []
        if items:
            users = 2 * limit if limit else 32
            with open(out / "answers.jsonl", "a") as ans_log:
                for row in rows_order:
                    answered = asyncio.run(driver.answer_row(row, items, users))
                    for g in answered:
                        ans_log.write(json.dumps(g) + "\n")
                    results["answers"][row] = {"users": users, "items": len(items),
                                               "answered": sum(g["answered"] for g in answered),
                                               "spilled": sum(g["route"] == "spillover" for g in answered),
                                               "cut_off": sum(g["finish"] == "length" for g in answered)}
                    say(f"answers {row}: {json.dumps(results['answers'][row])}")
                    keep()
        results["hybrid_at_end"] = httpx.get(f"http://127.0.0.1:{PORT}/rigtune/hybrid", timeout=10).json()
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:
            pass
        stop.set()
        keep()
    return {"name": name, "results": results}


@app.local_entrypoint()
def main(name: str = "overflow-qwen9b-haiku55-a100", levels: str = "", rounds: int = 3, per_user: int = 3,
         check_items: int = 200, gpu_hourly_usd: float = 2.69, max_local: int = 32, hours: float = 2.5,
         source_run: str = SOURCE_RUN, spawn: bool = False) -> None:
    """--max-local 32: the source run measured this pick at 32 users within its limits (p95 time to first token
    432 ms against the chat workload's 500 ms); its profile records only 8, the most its calibration measured, which
    is what `--spillover-max-local measured` would use. 0 leaves rigtune's default."""
    import json
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(REPO / "benchmarks" / "make_dolly_prompts.py"), "--offset", "300",
                        "--out", f"{tmp}/dolly-heldout.jsonl"], check=True)
        heldout = pathlib.Path(tmp, "dolly-heldout.jsonl").read_text(encoding="utf-8")
    items_json = ""
    if check_items > 0:  # loaded here, where rigtune is installed, and graded here afterwards (overflow_grade.py)
        sys.path.insert(0, str(REPO))
        from rigtune.evalset import load_eval_set

        items_json = json.dumps([{"messages": it.messages} for it in load_eval_set("gsm8k", limit=check_items).items])
    fn = run.with_options(timeout=int(hours * 3600))
    args = (name, heldout, levels, rounds, per_user, items_json, gpu_hourly_usd, max_local, source_run)
    if spawn:  # with `modal run --detach`: a dropped local connection cannot cancel the run
        call = fn.spawn(*args)
        print(f"spawned {call.object_id}; results go to runs/{name}/ on the volume (results.json)")
        return
    res = fn.remote(*args)
    out_file = REPO / f"modal_{name}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out_file}")
