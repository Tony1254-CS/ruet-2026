# Night Watch — BYTE CITY AI Hackathon (Mission 01)

Real-time fraud rule engine HTTP service for **Byte City Bank** (`GET /health` and `POST /decide`).

## Tech Stack
- **Language:** Python 3.13
- **Web Framework / ASGI Server:** FastAPI + Uvicorn (single worker, single process, in-memory per-session state with asyncio)
- **HTTP Client:** HTTPX (`httpx.AsyncClient`)
- **Testing:** pytest
- **LLM Compiler:** Groq OpenAI-compatible Chat Completions API (`openai/gpt-oss-120b` primary, `qwen/qwen3.8-27b` and `openai/gpt-oss-20b` fallbacks, multi-key/multi-model rate-limit bucket tracking, batched per-ruleset compilation)

## Architecture
- `app/main.py`: FastAPI endpoints (`GET /health`, `POST /decide`), raw JSON body decoding (`MALFORMED_JSON`), idle session eviction.
- `app/validate.py`: Strict schema, type (`bool` != `int`), timestamp (`+06:00`), enum, session, and account validation (`400` errors without mutating state).
- `app/session.py`: Per-`session_id` isolation, `seq` ordering, out-of-order buffering with `gap_timeout_ms` skip (`409 STALE_SEQ`), idempotent duplicate replay (including `422`), and `409 PAYLOAD_MISMATCH`.
- `app/engine.py`: 7-step decision pipeline (money-in, frozen account, funds check, rule evaluation sorted by `(priority, id)`, hold capacity per Dhaka hour, freeze actions, balance & internal transfer ledger, and `ANALYST_VERDICT` handling).
- `app/features.py`: All 8 built-in facts and 49 keyword-table `f.*` historical features with boundary-inclusive `[t - W, t]` windows.
- `app/evaluator.py`: Strict JSON type-aware condition evaluator (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `contains_any` with Unicode NFC + lowercasing, `is_missing`).
- `app/compiler.py` & `app/llm.py` & `app/prompt.txt`: Natural-English rule compiler with exact keyword-table mapping, JSON normalisation, in-memory rule caching, in-flight deduplication, and multi-key/multi-model fallback within the 6.5 s budget.

## Setup & Run Locally

```bash
pip install -r requirements.txt
```

Create a `.env` file (do not commit):

```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEYS=your_key_1,your_key_2
LLM_MODEL=openai/gpt-oss-120b
LLM_FALLBACK_MODELS=qwen/qwen3.8-27b,openai/gpt-oss-20b
LLM_VOTES=1
```

Start the server (single worker required for in-memory session state):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Verification Tools

```bash
python -m pytest -q
python tools/eval_corpus.py
python tools/replay.py http://127.0.0.1:8000
python tools/load.py http://127.0.0.1:8000
```

## AI Tools & Libraries Credited
- **AI Coding Assistant:** Antigravity
- **LLM API:** Groq (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`)
- **Open-Source Libraries:** FastAPI, Uvicorn, HTTPX, python-dotenv, pytest
