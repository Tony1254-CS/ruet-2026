from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

load_dotenv()

from app.compiler import RuleCompiler  # noqa: E402
from app.session import SessionManager  # noqa: E402
from app.validate import ValidationError, validate_event  # noqa: E402

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("nightwatch")

def _default_storage_dir() -> Path:
    custom = os.getenv("NIGHTWATCH_DATA_DIR")
    if custom:
        return Path(custom)
    mounted = Path("/data")
    if mounted.is_dir() and os.access(mounted, os.W_OK):
        return mounted
    return Path(tempfile.gettempdir())


_STORAGE_DIR = _default_storage_dir()
_DEFAULT_CACHE = Path(os.getenv("RULE_CACHE_PATH", str(_STORAGE_DIR / "nightwatch_rule_cache_v2.json")))
_DEFAULT_SESSION_DB = Path(os.getenv("SESSION_DB_PATH", str(_STORAGE_DIR / "nightwatch_sessions.db")))
compiler = RuleCompiler(cache_path=_DEFAULT_CACHE)
session_manager = SessionManager(compile_fn=compiler.compile_ruleset, db_path=_DEFAULT_SESSION_DB)


async def _cleanup_loop() -> None:
    while True:
        await asyncio.sleep(600)
        try:
            removed = session_manager.cleanup_idle(48 * 3600)
            if removed:
                logger.info("Evicted %d idle sessions", removed)
        except Exception as exc:
            logger.warning("Cleanup loop error: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_cleanup_loop())
    try:
        yield
    finally:
        task.cancel()
        session_manager.close()
        await compiler.llm.aclose()


app = FastAPI(title="Night Watch", version="1.0.0", lifespan=lifespan)


@app.api_route("/health", methods=["GET", "HEAD"])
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

    try:
        validate_event(payload, session_manager.get_session_validation_info)
        status, body = await session_manager.handle_event(payload)
        return JSONResponse(status_code=status, content=body)
    except ValidationError as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.code})
    except asyncio.TimeoutError:
        logger.error("Timeout waiting for seq=%s in session=%s", payload.get("seq"), payload.get("session_id"))
        if payload.get("type") in ("SESSION_START", "RULES_UPDATE"):
            return JSONResponse(status_code=422, content={"error": "COMPILATION_FAILED"})
        return JSONResponse(status_code=504, content={"error": "TIMEOUT"})
    except Exception as exc:
        logger.exception("Unexpected error in /decide: %s", exc)
        return JSONResponse(status_code=500, content={"error": "INTERNAL_ERROR"})
