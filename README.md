# Night Watch — BYTE CITY AI Hackathon (Mission 01)

Real-time fraud rule engine HTTP service for **Byte City Bank** (`GET /health` and `POST /decide`).

## Tech Stack
- **Language:** Python 3.12 / 3.13 (arbitrary-precision integers for >32-bit amounts/thresholds)
- **Web Framework / ASGI Server:** FastAPI + Uvicorn (single worker `--workers 1`, asyncio per-session serialization + incremental SQLite WAL session persistence via `SESSION_DB_PATH`)
- **HTTP Client:** HTTPX (`httpx.AsyncClient`)
- **Testing:** pytest
- **LLM Compiler:** Groq OpenAI-compatible Chat Completions API (`openai/gpt-oss-120b` primary, `qwen/qwen3.8-27b` and `openai/gpt-oss-20b` fallbacks), multi-key/multi-model rate-limit bucket tracking, chunked per-ruleset batch compilation, plus a last-resort deterministic §1.7 fallback parser (`app/fallback_parser.py`)

## Architecture
- `app/main.py`: FastAPI endpoints (`GET`/`HEAD /health`, `POST /decide`), raw JSON body decoding (`MALFORMED_JSON`, rejecting `NaN`/`Infinity` and >2 MiB payloads), SQLite WAL session wiring, idle session eviction.
- `app/validate.py`: Strict schema, type (`bool` != `int`), timestamp (`+06:00`), calendar date, `SESSION_START` `seq=1`, unique accounts/customers/rule IDs, self-directed `INTERNAL` transfer rejection, enum, session, and account validation (`400` errors without mutating state).
- `app/session.py`: Per-`session_id` isolation, `seq` ordering, out-of-order buffering with arrival-anchored `gap_timeout_ms` skip in O(1) interval ranges (`409 STALE_SEQ`), `SESSION_END` post-end draining guard, idempotent duplicate replay (including `422`), `409 PAYLOAD_MISMATCH`, timeout-safe cancellation, and incremental SQLite WAL persistence (`sessions_meta` + `session_events`).
- `app/engine.py`: 7-step decision pipeline (money-in, frozen account, funds check, rule evaluation sorted by `(priority, id)`, hold capacity per Dhaka hour, freeze actions, balance & internal transfer ledger, and `ANALYST_VERDICT` handling).
  - **Multi-rule combination (`combine()`):** If multiple enabled rules match before a `stop` rule, `decision` takes the strictest severity (`DECLINE > HOLD > APPROVE`) and `reason_codes` collects matched reasons in evaluation order (deduplicated, dropping `NONE` if any fraud reason matched).
- `app/features.py`: All 8 built-in facts and 49 keyword-table `f.*` historical features with boundary-inclusive `[t - W, t]` windows.
- `app/evaluator.py`: Strict JSON type-aware condition evaluator (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `contains_any` with Unicode NFC + lowercasing, `is_missing`).
- `app/compiler.py`, `app/llm.py`, `app/prompt.txt`, `app/fallback_parser.py`: Chunked parallel batch rule compiler (max 3 rules/call, `5.2s` budget with `0.35s` fallback reserve), deterministic §1.7 outcome & literal verification, tier-safe multi-key/multi-model rate-limit cooldown & retry, plus a recursive-descent §1.7 deterministic fallback parser.

## Setup & Run Locally

```bash
pip install -r requirements.txt
```

Create a `.env` file (never commit):

```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEYS=your_key_1,your_key_2
LLM_MODEL=openai/gpt-oss-120b
LLM_FALLBACK_MODELS=qwen/qwen3.8-27b,openai/gpt-oss-20b
LLM_VOTES=1
```

Start the server (single worker required for asyncio sequence ordering, gap-timer coordination, and single-writer SQLite WAL consistency):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Verification Tools

```bash
python -m pytest -q
python tools/eval_corpus.py openai/gpt-oss-120b --primary-only --batch 3 --pace 24
python tools/replay.py http://127.0.0.1:8000
python tools/load.py http://127.0.0.1:8000
```

## Railway Deployment Checklist
1. **New Project → Deploy from GitHub repo** (`Tony1254-CS/ruet-2026`). Railway uses `Dockerfile` and `railway.json` (`--workers 1`, `/health` check).
2. Set environment variables:
   - `LLM_PROVIDER=openai`
   - `LLM_BASE_URL=https://api.groq.com/openai/v1`
   - `LLM_API_KEYS=<key1>,<key2>`
   - `LLM_MODEL=openai/gpt-oss-120b`
   - `LLM_FALLBACK_MODELS=qwen/qwen3.8-27b,openai/gpt-oss-20b`
   - `LLM_VOTES=1`
   - `SESSION_DB_PATH=/data/nightwatch_sessions.db` (auto-detected if `/data` volume is mounted; explicit env var recommended)
   - `RULE_CACHE_PATH=/data/nightwatch_rule_cache.json`
3. In Railway **Settings**:
   - Attach a **Persistent Volume** mounted at **`/data`** so SQLite session state (`sessions_meta` + `session_events`) and compiled rule cache survive container restarts and container replacement.
   - Ensure **1 replica** (required for per-session asyncio ordering, gap-timeout coordination, and single-writer SQLite WAL integrity).
   - Keep **Serverless / App Sleeping OFF**.
   - Click **Generate Domain** for the public HTTPS URL.
4. Run `python tools/replay.py <RAILWAY_URL>` and `python tools/load.py <RAILWAY_URL>`.
5. Before **10:00 PM BST**, submit the form and **turn off Auto-Deploy** in Railway so no unrequested redeploys interrupt the 48-hour evaluation window.

## AI Tools & Libraries Credited
- **AI Coding & Verification Assistant:** Antigravity
- **AI Code Audit / Adversarial Review:** Codex (used strictly for code/specification review; no files modified by Codex)
- **LLM API:** Groq (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`)
- **Open-Source Libraries:** FastAPI, Uvicorn, HTTPX, python-dotenv, SQLite, pytest
