"""benchmarks/background_flood.py: closed-loop bulk work marked as background, for the scheduler arm of the paid run."""
import asyncio
import importlib.util
import json
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from rigtune.serve.limits import ServingLimits, ServingMiddleware
from tests.test_measure_and_proxy import _Server

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("background_flood", ROOT / "benchmarks" / "background_flood.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _engine(seen: list):
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        seen.append((req.headers.get("x-rigtune-priority"), body["messages"][0]["content"], body["max_tokens"]))

        async def gen():
            await asyncio.sleep(0.05)
            yield f"data: {json.dumps({'choices': [{'delta': {'content': 'a b '}}]})}\n\n"
            yield f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 30, 'completion_tokens': 4}})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def test_the_flood_marks_its_requests_counts_refusals_and_runs_for_its_time(tmp_path):
    seen = []
    front = ServingMiddleware(_engine(seen), ServingLimits(max_in_flight=1, queue=0))  # one at a time, no queue
    out = tmp_path / "flood.json"
    with _Server(front) as s:
        code = _script().main(["--url", s.url, "--model", "m", "--users", "2", "--prompt-words", "20",
                               "--max-tokens", "4", "--duration", "0.6", "--out", str(out)])
    r = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and r["ok"] >= 2 and r["failed"] == 0 and r["refused_429"] >= 1  # the second user is refused
    assert r["ok"] == len(seen) and r["output_tokens"] == 4 * r["ok"] and r["tok_s"] > 0
    assert r["wall_s"] >= 0.6 and r["ttft_p50_s"] is not None and r["latency_p95_s"] >= r["latency_p50_s"]
    assert {h for h, _, _ in seen} == {"background"} and {m for _, _, m in seen} == {4}
    prompts = [p for _, p, _ in seen]
    assert len(set(prompts)) == len(prompts) and all(len(p.split()) > 20 for p in prompts)  # each one new
    assert front.admission.counts["background"].admitted == r["ok"]


def test_no_header_when_asked_for_none(tmp_path):
    seen = []
    with _Server(_engine(seen)) as s:
        _script().main(["--url", s.url, "--model", "m", "--users", "1", "--prompt-words", "5", "--max-tokens", "4",
                        "--duration", "0.1", "--priority", "none", "--out", str(tmp_path / "f.json")])
    assert seen and {h for h, _, _ in seen} == {None}


def test_a_stop_file_ends_the_flood_before_its_deadline(tmp_path):
    import threading
    import time

    seen, stop = [], tmp_path / "stop"

    def stop_once_answering():  # not on a timer: making the client can take a second on Windows
        deadline = time.monotonic() + 30
        while not seen and time.monotonic() < deadline:
            time.sleep(0.01)
        stop.touch()

    with _Server(_engine(seen)) as s:
        threading.Thread(target=stop_once_answering, daemon=True).start()
        t0 = time.monotonic()
        _script().main(["--url", s.url, "--model", "m", "--users", "2", "--prompt-words", "5", "--max-tokens", "4",
                        "--duration", "60", "--stop-file", str(stop), "--out", str(tmp_path / "f.json")])
        took = time.monotonic() - t0
    r = json.loads((tmp_path / "f.json").read_text(encoding="utf-8"))
    assert took < 20 and r["stopped_by_file"] and r["ok"] >= 1 and r["wall_s"] < 20
