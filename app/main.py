from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("nightwatch")


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="Night Watch", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(status_code=200, content={"status": "ok"})


def _reject_constant(val: str) -> None:
    raise ValueError(f"Invalid JSON constant: {val}")


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    try:
        raw = await request.body()
        payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except Exception:
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

    return JSONResponse(
        status_code=200,
        content={"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []},
    )
