"""Is a coding-agent router worth building? Measure the opportunity before building one.

  modal run --detach benchmarks/modal_router_opportunity.py --name router-opportunity-polyglot-py --spawn

The Python half of Aider's polyglot benchmark (34 Exercism exercises, unit-tested; Aider-AI/polyglot-benchmark at
POLYGLOT_COMMIT), solved the way Aider's benchmark solves them: the instructions and the stub file, the model replies
with the whole file, the tests run, and on a failure the model sees the test output and gets one more try. Four
setups, every one with the same two tries:

  sonnet      Claude Sonnet 5.5 both tries (default effort)
  haiku       Claude Haiku 5.5 both tries (default effort)
  sonnet-low  Claude Sonnet 5.5 both tries at effort low
  cascade     Haiku 5.5 first; Sonnet 5.5 only for the second try, when Haiku's code failed the tests (the
              escalation a router in front of an agent could make, since the failing test output is in the request)

Each setup runs every task REPEATS times, interleaved in a shuffled order so no setup gets a quieter API hour. Each
call's usage is priced at Anthropic's list prices (PRICES); no prompt caching is asked for. The models' code runs only
in this Modal container, never on the machine that launched it. A cost cap stops new tasks from starting once the
spend reaches it. Every call is kept in runs/<name>/jobs.jsonl on the volume and the totals in summary.json.

Needs the Modal secret `anthropic` (ANTHROPIC_API_KEY).
"""

import modal

POLYGLOT_COMMIT = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"
SONNET, HAIKU = "claude-sonnet-5-5", "claude-haiku-5-5"
# USD per 1M tokens: input, output, cache read, cache write (5-minute). Haiku 5.5's are for prompts up to 100K tokens.
PRICES = {SONNET: (2.00, 10.00, 0.10, 2.50), HAIKU: (0.10, 0.50, 0.01, 0.125)}
CONFIGS = {
    "sonnet": [(SONNET, None), (SONNET, None)],
    "haiku": [(HAIKU, None), (HAIKU, None)],
    "sonnet-low": [(SONNET, "low"), (SONNET, "low")],
    "cascade": [(HAIKU, None), (SONNET, None)],
}
MAX_TOKENS = 16000
SYSTEM = ("Act as an expert software developer. Always use best practices when coding. Respect and use existing "
          "conventions, libraries, etc that are already present in the code base.")

app = modal.App("rigtune-router-opportunity")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("anthropic", "pytest")
         .run_commands("git clone -q https://github.com/Aider-AI/polyglot-benchmark /bench && "
                       f"cd /bench && git checkout -q {POLYGLOT_COMMIT}"))
volume = modal.Volume.from_name("rigtune-triton-cache", create_if_missing=True)


def cost_usd(model: str, usage: dict) -> float:
    inp, out, read, write = PRICES[model]
    return ((usage.get("input_tokens") or 0) * inp + (usage.get("output_tokens") or 0) * out
            + (usage.get("cache_read_input_tokens") or 0) * read
            + (usage.get("cache_creation_input_tokens") or 0) * write) / 1e6


def extract_code(text: str):
    import re

    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else None


@app.function(image=image, volumes={"/vol": volume}, secrets=[modal.Secret.from_name("anthropic")], cpu=8,
              memory=8192, timeout=4 * 3600)
def run(name: str, configs: str, repeats: int, n_tasks: int, concurrency: int, cost_cap: float, seed: int) -> dict:
    import asyncio
    import json
    import pathlib
    import random
    import shutil
    import subprocess
    import tempfile
    import time

    import anthropic

    out = pathlib.Path("/vol/runs") / name
    out.mkdir(parents=True, exist_ok=True)
    base = pathlib.Path("/bench/python/exercises/practice")
    tasks = sorted(p.name for p in base.iterdir() if p.is_dir())[: n_tasks or None]
    wanted = [c.strip() for c in configs.split(",") if c.strip()]
    jobs = [(r, c, t) for r in range(repeats) for c in wanted for t in tasks]
    random.Random(seed).shuffle(jobs)
    client = anthropic.AsyncAnthropic(max_retries=6, timeout=900)
    spent = {"usd": 0.0}
    log = open(out / "jobs.jsonl", "a")
    sem = asyncio.Semaphore(concurrency)

    def exercise(task: str):
        d = base / task
        meta = json.loads((d / ".meta" / "config.json").read_text())
        docs = (d / ".docs" / "instructions.md").read_text()
        extra = d / ".docs" / "instructions.append.md"
        if extra.exists():
            docs += "\n\n" + extra.read_text()
        return d, meta["files"]["solution"][0], meta["files"]["test"], docs

    def run_tests(d, solution: str, code: str, tests) -> tuple:
        with tempfile.TemporaryDirectory() as tmp:
            for f in tests:
                shutil.copy(d / f, pathlib.Path(tmp) / f)
            (pathlib.Path(tmp) / solution).write_text(code)
            try:
                p = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests], cwd=tmp,
                                   capture_output=True, text=True, timeout=120)
                return p.returncode == 0, (p.stdout + p.stderr)
            except subprocess.TimeoutExpired:
                return False, "Tests timed out after 120 seconds."

    async def one(rep: int, config: str, task: str) -> None:
        async with sem:
            if spent["usd"] >= cost_cap:
                rec = {"repeat": rep, "config": config, "task": task, "skipped": "cost cap"}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                return
            d, solution, tests, docs = exercise(task)
            stub = (d / solution).read_text()
            messages = [{"role": "user", "content": (
                f"{docs}\n\n####\n\nUse the above instructions to modify the supplied files: {solution}\n"
                "Don't change the names of existing functions or classes, as they may be referenced from other code "
                "like unit tests, etc.\nOnly use standard python libraries, don't suggest installing any packages.\n\n"
                f"Reply with the complete new content of {solution} in one ```python fenced block.\n\n"
                f"{solution}\n```python\n{stub}\n```")}]
            attempts = []
            passed = False
            for i, (model, effort) in enumerate(CONFIGS[config]):
                kwargs = {"output_config": {"effort": effort}} if effort else {}
                t0 = time.time()
                try:
                    resp = await client.messages.create(model=model, max_tokens=MAX_TOKENS, system=SYSTEM,
                                                        messages=messages, **kwargs)
                except anthropic.APIError as exc:
                    attempts.append({"model": model, "effort": effort, "error": f"{type(exc).__name__}: {exc}"[:300],
                                     "seconds": round(time.time() - t0, 1)})
                    break
                usage = resp.usage.model_dump() if resp.usage else {}
                usd = cost_usd(model, usage)
                spent["usd"] += usd
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                code = extract_code(text)
                ok, output = (False, "No ```python block in the reply.") if code is None else \
                    await asyncio.to_thread(run_tests, d, solution, code, tests)
                attempts.append({"model": model, "effort": effort, "passed": ok, "stop_reason": resp.stop_reason,
                                 "usage": usage, "usd": round(usd, 6), "seconds": round(time.time() - t0, 1),
                                 "test_tail": output[-1500:]})
                if ok:
                    passed = True
                    break
                if i + 1 < len(CONFIGS[config]):
                    lines = output.splitlines()[-100:]
                    messages.append({"role": "assistant",
                                     "content": [b.model_dump(exclude_none=True) for b in resp.content]})
                    messages.append({"role": "user", "content": (
                        "\n".join(lines)[-6000:] + "\n####\n\nSee the testing errors above.\nThe tests are correct, "
                        f"don't try and change them.\nFix the code in {solution} to resolve the errors. Reply with "
                        f"the complete new content of {solution} in one ```python fenced block.")})
            rec = {"repeat": rep, "config": config, "task": task, "passed": passed,
                   "passed_first": bool(attempts and attempts[0].get("passed")),
                   "escalated": len(attempts) > 1, "usd": round(sum(a.get("usd", 0) for a in attempts), 6),
                   "seconds": round(sum(a.get("seconds", 0) for a in attempts), 1), "attempts": attempts}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"{config:10} r{rep} {task:24} {'PASS' if passed else 'fail'} ${rec['usd']:.4f} "
                  f"spent ${spent['usd']:.2f}", flush=True)

    async def main() -> None:
        stop = asyncio.Event()

        async def commit_every_minute() -> None:
            while not stop.is_set():
                await asyncio.sleep(60)
                await asyncio.to_thread(volume.commit)

        committer = asyncio.create_task(commit_every_minute())
        await asyncio.gather(*(one(*j) for j in jobs))
        stop.set()
        committer.cancel()

    asyncio.run(main())
    log.close()

    recs = [json.loads(line) for line in (out / "jobs.jsonl").read_text().splitlines() if line.strip()]
    summary: dict = {"tasks": len(tasks), "repeats": repeats, "spent_usd": round(spent["usd"], 4), "configs": {}}
    for c in wanted:
        mine = [r for r in recs if r["config"] == c and "skipped" not in r]
        per_rep = {}
        for r in mine:
            b = per_rep.setdefault(r["repeat"], {"passed": 0, "passed_first": 0, "n": 0, "usd": 0.0, "escalated": 0})
            b["n"] += 1
            b["passed"] += r["passed"]
            b["passed_first"] += r["passed_first"]
            b["usd"] = round(b["usd"] + r["usd"], 6)
            b["escalated"] += r["escalated"]
        summary["configs"][c] = {"per_repeat": per_rep, "skipped": sum(1 for r in recs if r["config"] == c
                                                                       and "skipped" in r)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


@app.local_entrypoint()
def main(name: str = "router-opportunity-polyglot-py", configs: str = "sonnet,haiku,sonnet-low,cascade",
         repeats: int = 3, tasks: int = 0, concurrency: int = 16, cost_cap: float = 25.0, seed: int = 0,
         spawn: bool = False) -> None:
    import json

    args = (name, configs, repeats, tasks, concurrency, cost_cap, seed)
    if spawn:
        call = run.spawn(*args)
        print(f"spawned {call.object_id}; results go to runs/{name}/ on the volume (jobs.jsonl, summary.json)")
        return
    print(json.dumps(run.remote(*args), indent=2))
