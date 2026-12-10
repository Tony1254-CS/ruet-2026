from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.compiler import RuleCompiler, semantic_signature  # noqa: E402
from app.llm import LLMClient  # noqa: E402

_IMPLIED_BY_PREFIX: dict[str, tuple[str, ...]] = {
    "TRANSFER": ("counterparty.", "event.counterparty.", "event.rail"),
    "CARD_TXN": ("event.card_id", "event.merchant.", "event.entry_mode"),
    "MFS_CASHOUT": ("event.agent_id",),
    "BILL_PAY": ("event.biller_category",),
}


def _implies_type(fact: str, target_type: str) -> bool:
    prefixes = _IMPLIED_BY_PREFIX.get(target_type, ())
    return any(fact == p or fact.startswith(p) for p in prefixes)


def _normalise_for_eval(cond: Any) -> Any:
    if not isinstance(cond, dict):
        return cond
    if "all" in cond:
        children = [_normalise_for_eval(c) for c in cond["all"]]
        sibling_facts = [c.get("fact", "") for c in children if isinstance(c, dict) and "fact" in c]
        filtered = []
        for c in children:
            if (
                isinstance(c, dict)
                and c.get("fact") == "event.type"
                and c.get("op") == "eq"
                and isinstance(c.get("value"), str)
                and any(_implies_type(sf, c["value"]) for sf in sibling_facts if sf != "event.type")
            ):
                continue
            filtered.append(c)
        if len(filtered) == 1:
            return filtered[0]
        return {"all": filtered}
    if "any" in cond:
        children = [_normalise_for_eval(c) for c in cond["any"]]
        if len(children) == 1:
            return children[0]
        return {"any": children}
    if "not" in cond:
        return {"not": _normalise_for_eval(cond["not"])}
    return copy.deepcopy(cond)


def eval_sig(rule: dict[str, Any]) -> str:
    norm = {
        "when": _normalise_for_eval(rule["when"]),
        "then": rule["then"],
        "stop": rule["stop"],
    }
    return semantic_signature(norm)


async def run_corpus(
    model_override: str | None,
    batch_size: int,
    pace_s: float,
    primary_only: bool,
    corpus_file: str = "tests/corpus.json",
) -> int:
    if model_override:
        os.environ["LLM_MODEL"] = model_override
    if primary_only:
        os.environ["LLM_FALLBACK_MODELS"] = ""
    llm = LLMClient()
    compiler = RuleCompiler(llm=llm)
    corpus_path = Path(corpus_file)
    if not corpus_path.is_absolute():
        corpus_path = ROOT / corpus_path
    items = [x for x in json.loads(corpus_path.read_text(encoding="utf-8")) if not x["expected"].get("skip_check")]

    matched = 0
    latencies: list[int] = []
    max_prompt_tokens = 0

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        ruleset = {
            "version": f"CORPUS-B{start // batch_size + 1}",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {"id": f"CORPUS-{start + k + 1}", "priority": 10 + k, "enabled": True, "text": item["text"]}
                for k, item in enumerate(chunk)
            ],
        }

        compiled_list: list[dict[str, Any]] | None = None
        for retry in range(5):
            compiler.cache.clear()
            compiled_list = await compiler.compile_ruleset(ruleset)
            if compiled_list is not None:
                break
            if retry < 4:
                print(f"Batch {start // batch_size + 1} hit 429/error, sleeping 15s before retry...", flush=True)
                await asyncio.sleep(15.0)

        stats = compiler.last_batch_stats
        model_used = ",".join(s[0] for s in stats) if stats else "-"
        ptok = max((s[1] for s in stats), default=0)
        lat_ms = max((s[2] for s in stats), default=0)
        if lat_ms > 0:
            latencies.append(lat_ms)
        max_prompt_tokens = max(max_prompt_tokens, ptok)

        print(
            f"--- Batch {start // batch_size + 1} ({len(chunk)} rules) | {model_used} | {lat_ms}ms | prompt_tok={ptok} ---",
            flush=True,
        )
        by_id = {r["id"]: r for r in compiled_list} if compiled_list else {}

        for k, item in enumerate(chunk):
            idx = start + k
            rid = f"CORPUS-{idx + 1}"
            exp_sig = eval_sig(item["expected"])
            got = by_id.get(rid)
            if got is None:
                print(f"[{idx+1:02d}/{len(items)}] ERROR | {item['name']} | compilation failed", flush=True)
                continue
            got_sig = eval_sig(got)
            ok = got_sig == exp_sig
            if ok:
                matched += 1
            print(f"[{idx+1:02d}/{len(items)}] {'PASS' if ok else 'FAIL'} | {item['name']}", flush=True)
            if not ok:
                print(f"  EXP: {exp_sig}", flush=True)
                print(f"  GOT: {got_sig}", flush=True)

        if start + batch_size < len(items):
            await asyncio.sleep(pace_s)

    await llm.aclose()
    latencies.sort()
    p95 = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0
    print(
        f"\nSUMMARY ({llm.primary_model}, batch={batch_size}): {matched}/{len(items)} "
        f"({100.0 * matched / len(items):.1f}%) | max_prompt_tokens={max_prompt_tokens} | p95={p95}ms",
        flush=True,
    )
    return 0 if matched == len(items) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", default=None)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--pace", type=float, default=24.0)
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--corpus", default="tests/corpus.json")
    args = p.parse_args()
    raise SystemExit(asyncio.run(run_corpus(args.model, args.batch, args.pace, args.primary_only, args.corpus)))
