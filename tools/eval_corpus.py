from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.compiler import SYSTEM_PROMPT, normalise_compiled_rule, semantic_signature  # noqa: E402
from app.llm import LLMClient  # noqa: E402


async def run_corpus(model_override: str | None = None) -> int:
    if model_override:
        os.environ["LLM_MODEL"] = model_override
    llm = LLMClient()
    corpus_path = Path(__file__).resolve().parents[1] / "tests" / "corpus.json"
    items = [x for x in json.loads(corpus_path.read_text(encoding="utf-8")) if not x["expected"].get("skip_check")]

    matched = 0
    latencies: list[int] = []
    max_prompt_tokens = 0

    for idx, item in enumerate(items):
        rule_meta = {"id": f"CORPUS-{idx+1}", "priority": 10, "enabled": True, "text": item["text"]}
        exp_sig = semantic_signature(item["expected"])
        user_msg = (
            "Compile the fraud rule delimited by <RULE> tags into JSON.\n"
            "<RULE>\n"
            f"{item['text']}\n"
            "</RULE>"
        )
        t0 = time.monotonic()
        try:
            res = await llm.complete_json(SYSTEM_PROMPT, user_msg, deadline=t0 + 6.0)
            parsed = json.loads(res.content)
            norm = normalise_compiled_rule(parsed, rule_meta)
            got_sig = semantic_signature(norm)
            ok = got_sig == exp_sig
            latencies.append(res.latency_ms)
            max_prompt_tokens = max(max_prompt_tokens, res.prompt_tokens)
            if ok:
                matched += 1
            status_str = "PASS" if ok else "FAIL"
            print(f"[{idx+1:02d}/{len(items)}] {status_str} | {item['name']} | {res.model} | {res.latency_ms}ms | prompt_tok={res.prompt_tokens}")
            if not ok:
                print(f"  EXP: {exp_sig}")
                print(f"  GOT: {got_sig}")
        except Exception as exc:
            print(f"[{idx+1:02d}/{len(items)}] ERROR | {item['name']} | {exc}")
        # Small spacing so free-tier 8k TPM isn't instantly exhausted across 38 sequential calls
        await asyncio.sleep(1.2)

    await llm.aclose()
    latencies.sort()
    p95 = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0
    print(f"\nSUMMARY ({llm.primary_model}): {matched}/{len(items)} ({100.0 * matched / len(items):.1f}%) | max_prompt_tokens={max_prompt_tokens} | p95={p95}ms")
    return 0 if matched == len(items) else 1


if __name__ == "__main__":
    mod = sys.argv[1] if len(sys.argv) > 1 else None
    raise SystemExit(asyncio.run(run_corpus(mod)))
