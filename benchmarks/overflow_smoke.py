"""Dry run of benchmarks/modal_overflow.py on a laptop, before a GPU is paid for: its load driver and summaries,
against rigtune's real proxy in front of a fake engine (2 requests at a time) and a fake remote that, like Claude
Haiku 5.5 behind Anthropic's OpenAI-compatible endpoint, refuses a temperature.

  python benchmarks/overflow_smoke.py

Checks that the GPU-only row never spills, the overflow row spills past the local limit with the temperature left
out, the direct row reaches the remote, the answer check runs, and every summary has its numbers.
"""

import asyncio
import json
import pathlib
import socket
import sys
import threading
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import modal_overflow as mo  # noqa: E402

from rigtune.evalset import load_eval_set  # noqa: E402
from rigtune.serve.hybrid import parse_spillover  # noqa: E402
from rigtune.serve.proxy import create_app  # noqa: E402


class Server:
    def __init__(self, app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        while not self.server.started:
            time.sleep(0.02)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=5)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def fake(tag: str, refuse_temperature: bool, seen: list, slots: int = 0) -> FastAPI:
    app = FastAPI()
    gate = asyncio.Semaphore(slots) if slots else None

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": tag}]}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        seen.append(body)
        if refuse_temperature and "temperature" in body:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error",
                                 "message": "temperature: only the default is supported"}}, status_code=400)

        async def gen():
            if gate:
                async with gate:  # an engine that serves `slots` at a time: the rest queue
                    await asyncio.sleep(0.15)
            else:
                await asyncio.sleep(0.15)
            for word in (f"{tag} ", "says ", "72"):
                yield f"data: {json.dumps({'choices': [{'delta': {'content': word}}]})}\n\n"
            yield f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
            if (body.get("stream_options") or {}).get("include_usage"):
                yield f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 20, 'completion_tokens': 3}})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def main() -> None:
    local_seen: list = []
    remote_seen: list = []
    with Server(fake("local", False, local_seen, slots=2)) as local, \
            Server(fake("remote", True, remote_seen)) as remote:
        target = parse_spillover(f"{remote.url}/v1@{mo.REMOTE_MODEL}", omit="temperature",
                                 price=f"{mo.REMOTE_PRICE[0]},{mo.REMOTE_PRICE[1]}")
        with Server(create_app(local.url, spillover=target, max_local_in_flight=2)) as proxy:
            driver = mo.Driver(local_url=f"{proxy.url}/v1/chat/completions",
                               remote_url=f"{remote.url}/v1/chat/completions", key="sk-test",
                               prompts=[f"prompt {i}" for i in range(50)], per_user=2)
            mo.REMOTE_OMIT = ("temperature", "chat_template_kwargs")  # as the GPU run sends the remote
            out = {}
            for users in (1, 2, 6):
                for row in ("gpu-only", "overflow", "haiku"):
                    recs, wall = asyncio.run(driver.load(row, users, offset=users))
                    s = mo.summarize(recs, 2.69, wall)
                    out[f"{row}@{users}"] = s
                    routes = {r["route"] for r in recs}
                    assert s["failed"] == 0, (row, users, recs[:2])
                    assert s["missing_usage"] == 0 and s["ttft_p95_s"] is not None, s
                    if row == "gpu-only":
                        assert routes == {"local"}, routes
                    if row == "haiku":
                        assert routes == {"remote"} and s["gpu_usd"] == 0 and s["remote_usd"] > 0, s
                    if row == "overflow" and users == 6:
                        assert "spillover" in routes and s["spilled"] > 0 and s["remote_usd"] > 0, s
            items = [{"messages": it.messages} for it in load_eval_set("gsm8k", limit=6).items]
            graded = asyncio.run(driver.answer_row("overflow", items, users=6))
            assert len(graded) == 6 and {g["route"] for g in graded} <= {"local", "spillover"}, graded
            assert all(g["answered"] and g["text"] for g in graded), graded
            answers = pathlib.Path(__file__).resolve().parent / "_overflow_smoke_answers.jsonl"
            answers.write_text("".join(json.dumps(g) + "\n" for g in graded), encoding="utf-8")
            from overflow_grade import grade
            rows = grade(answers, 6)
            answers.unlink()
            assert rows["overflow"]["n"] == 6 and rows["overflow"]["unanswered"] == 0, rows
    spilled = [b for b in remote_seen if b.get("model") == mo.REMOTE_MODEL and "chat_template_kwargs" in b]
    assert spilled and all("temperature" not in b for b in spilled), "the proxy sent a temperature to the remote"
    assert all(b.get("temperature") == 0 for b in local_seen), "the local engine lost its temperature"
    for k, v in out.items():
        print(k, json.dumps({x: v[x] for x in ("requests", "spilled", "ttft_p95_s", "total_p95_s", "usd")}))
    print(f"ok: {len(spilled)} spilled requests reached the remote without a temperature; answers routed "
          f"{sorted({g['route'] for g in graded})}")


if __name__ == "__main__":
    main()
