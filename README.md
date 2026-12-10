# Night Watch — Real-Time Banking Fraud Rule Engine

**BYTE CITY AI Hackathon · RUET CSE Fest 2K27 (Mission 01 — Online Preliminary)**

Night Watch is a real-time, stateful fraud detection and ledger enforcement HTTP API for **Byte City Bank**. It compiles spoken-English fraud rulesets into deterministic ASTs on the fly, enforces strict per-session sequence ordering under out-of-order and duplicate delivery, maintains linearizable account balances, holds, and freezes across concurrent bursts, and persists active session state across container restarts.

## Live Deployment

- **Base URL:** `https://web-production-cf5df755.up.railway.app`
- **Health Check:** [`GET /health`](https://web-production-cf5df755.up.railway.app/health) → `200 {"status": "ok"}`
- **Decision Endpoint:** `POST /decide`

---

## Architecture Overview

| Module | Responsibility |
|---|---|
| [`app/main.py`](app/main.py) | FastAPI ASGI application exposing `GET`/`HEAD /health` and `POST /decide`, strict UTF-8 JSON decoding (`MALFORMED_JSON`, rejecting `NaN`/`Infinity`), durable `/data` storage auto-detection, and 48-hour idle session cleanup. |
| [`app/validate.py`](app/validate.py) | Boundary schema, type (`bool != int`), `+06:00` Dhaka timestamp, calendar date, monotonic `ts` ordering, enum, account ownership, self-directed `INTERNAL` transfer, and `SESSION_END` validation (`400` errors never mutate state or consume a sequence slot) plus extra-field sanitization (`sanitize_event`). |
| [`app/session.py`](app/session.py) | Per-`session_id` isolation, strict `seq` ordering, out-of-order buffering with arrival-anchored `gap_timeout_ms` skipping in O(1) interval ranges (`409 STALE_SEQ`), sanitized idempotent duplicate replay (including `422`), `409 PAYLOAD_MISMATCH`, timeout-safe `422` commit handling, and incremental SQLite WAL persistence (`sessions_meta` + `session_events`). |
| [`app/engine.py`](app/engine.py) | 7-step banking decision pipeline (money-in credit, frozen account guard, funds check, rule engine sorted by `(priority, id)` code-point order, per-Dhaka-hour hold capacity, account freeze actions, balance & `INTERNAL` transfer ledger) and `ANALYST_VERDICT` hold release/capture + confirmed-fraud payee tracking. |
| [`app/features.py`](app/features.py) | All 8 built-in facts and 49 keyword-table `f.*` historical features with boundary-inclusive `[t - W, t]` windows, arbitrary-precision integer arithmetic, and Dhaka (`+06:00`) calendar/hour semantics. |
| [`app/evaluator.py`](app/evaluator.py) | Strict JSON type-aware condition AST evaluator (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `contains_any` with Unicode NFC + lowercasing, `is_missing`, `all`, `any`, `not`). |
| [`app/compiler.py`](app/compiler.py), [`app/llm.py`](app/llm.py), [`app/prompt.txt`](app/prompt.txt), [`app/fallback_parser.py`](app/fallback_parser.py) | Chunked parallel batch rule compiler (max 3 rules/call, `5.2s` budget with `0.35s` fallback reserve), deterministic §1.7 outcome & NFC literal verification, tier-safe multi-key/multi-model rate-limit bucket tracking, disk-backed rule caching, and a deterministic recursive-descent §1.7 fallback parser. |

---

## Tech Stack

- **Runtime:** Python 3.12+ (arbitrary-precision integers for `>32`-bit Taka amounts and thresholds)
- **Web Framework & Server:** FastAPI + Uvicorn (`--workers 1` for single-process asyncio sequence ordering, gap-timer coordination, and single-writer SQLite WAL integrity)
- **HTTP Client:** HTTPX (`httpx.AsyncClient`)
- **Persistence:** SQLite in WAL mode (`SESSION_DB_PATH`) + atomic JSON rule cache (`RULE_CACHE_PATH`)
- **LLM Compilation:** Groq OpenAI-compatible Chat Completions API (`openai/gpt-oss-120b` primary; `qwen/qwen3.8-27b` and `openai/gpt-oss-20b` fallbacks)
- **Testing:** pytest

---

## Setup & Run Locally

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` (never commit `.env`):

```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEYS=your_key_1,your_key_2
LLM_MODEL=openai/gpt-oss-120b
LLM_FALLBACK_MODELS=qwen/qwen3.8-27b,openai/gpt-oss-20b
LLM_VOTES=1
```

### 3. Start the Service

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

---

## Verification & Testing

```bash
# Unit, adversarial, feature, and persistence test suite
python -m pytest -q

# Replay Night 0 practice fixture against local or deployed service
python tools/replay.py https://web-production-cf5df755.up.railway.app

# Concurrency, multi-gap, isolation, and burst load verification
python tools/load.py https://web-production-cf5df755.up.railway.app

# Rule compiler corpus evaluation
python tools/eval_corpus.py openai/gpt-oss-120b --primary-only --batch 3 --pace 24
```

---

## Deployment Configuration (Railway)

- Built via [`Dockerfile`](Dockerfile) (`python:3.12-slim`) and configured via [`railway.json`](railway.json) (`--workers 1`, `numReplicas: 1`, `/health` check with `90s` timeout, `ON_FAILURE` restart policy).
- Persistent Volume mounted at `/data` for durable SQLite WAL session state (`/data/nightwatch_sessions.db`) and compiled rule cache (`/data/nightwatch_rule_cache_v2.json`).
- Serverless / App Sleeping disabled to maintain uptime across the 48-hour evaluation window.

---

## Credits & Disclosures

Per BYTE CITY Official Rulebook §3.1 and §4.1, all open-source libraries, APIs, models, and AI coding assistants used in this project are disclosed below:

- **AI Coding & Verification Assistants:** Antigravity, Codex (used for specification/code review)
- **Hosted AI API & Models:** Groq API (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`)
- **Open-Source Frameworks & Libraries:** FastAPI, Starlette, Pydantic, Uvicorn, HTTPX, python-dotenv, SQLite (Python standard library `sqlite3`), pytest
