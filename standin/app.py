"""CPU stand-in. OpenAI-style chat with fake tokens. No model weights."""

import asyncio
import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

app = FastAPI()
MODEL = "standin-cpu"
FIRST_DELAY_S = 0.05
TOKEN_DELAY_S = 0.02
FAKE_TOKENS = ["Hello", ",", " this", " is", " the", " CPU", " stand-in", "."]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    lines = [
        "# HELP standin_up Fake CPU server is up. Not a GPU metric.",
        "# TYPE standin_up gauge",
        "standin_up 1",
        "# HELP standin_fake_tokens Pieces in the fixed fake reply.",
        "# TYPE standin_fake_tokens gauge",
        f"standin_fake_tokens {len(FAKE_TOKENS)}",
        "",
    ]
    return PlainTextResponse("\n".join(lines))


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "owned_by": "local"}],
    }


def _completion(text: str) -> dict:
    now = int(time.time())
    return {
        "id": "chatcmpl-standin",
        "object": "chat.completion",
        "created": now,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


async def _events():
    await asyncio.sleep(FIRST_DELAY_S)
    for index, token in enumerate(FAKE_TOKENS):
        if index:
            await asyncio.sleep(TOKEN_DELAY_S)
        chunk = {
            "id": "chatcmpl-standin",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": MODEL,
            "choices": [
                {"index": 0, "delta": {"content": token}, "finish_reason": None}
            ],
        }
        yield f"data: {json.dumps(chunk)}\n\n"
    done = {
        "id": "chatcmpl-standin",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(done)}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    if body.get("stream"):
        return StreamingResponse(_events(), media_type="text/event-stream")
    await asyncio.sleep(FIRST_DELAY_S)
    await asyncio.sleep(TOKEN_DELAY_S * len(FAKE_TOKENS))
    return JSONResponse(_completion("".join(FAKE_TOKENS)))
