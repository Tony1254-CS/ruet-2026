from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from app.features import ALL_KEYWORDS
from app.llm import LLMClient

logger = logging.getLogger("nightwatch.compiler")

_PROMPT_PATH = Path(__file__).parent / "prompt.txt"
SYSTEM_PROMPT = _PROMPT_PATH.read_text(encoding="utf-8")

VALID_OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
VALID_DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
VALID_REASONS = {
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
}


def _is_allowed_fact(fact: str) -> bool:
    if fact in ALL_KEYWORDS:
        return True
    if fact.startswith("event.") and len(fact) > 6 and ".." not in fact and "[" not in fact:
        return True
    return False


def _normalise_condition(cond: Any, depth: int = 0) -> dict[str, Any]:
    if depth > 6 or not isinstance(cond, dict):
        raise ValueError("Invalid condition node")

    if "all" in cond:
        children = cond["all"]
        if not isinstance(children, list):
            raise ValueError("all must be list")
        return {"all": [_normalise_condition(c, depth + 1) for c in children]}

    if "any" in cond:
        children = cond["any"]
        if not isinstance(children, list):
            raise ValueError("any must be list")
        return {"any": [_normalise_condition(c, depth + 1) for c in children]}

    if "not" in cond:
        return {"not": _normalise_condition(cond["not"], depth + 1)}

    fact = cond.get("fact")
    op = cond.get("op")
    if not isinstance(fact, str) or not isinstance(op, str) or op not in VALID_OPS:
        raise ValueError(f"Invalid leaf fact/op: {fact!r}, {op!r}")

    if not _is_allowed_fact(fact):
        fact = "x.undefined"

    leaf: dict[str, Any] = {"fact": fact, "op": op}
    if op == "is_missing":
        leaf["value"] = None
        return leaf

    val = cond.get("value")
    if op in ("gt", "gte", "lt", "lte"):
        if type(val) is not int:
            raise ValueError(f"Numeric op {op} requires integer value, got {val!r}")
    elif op in ("in", "not_in"):
        if not isinstance(val, list):
            raise ValueError(f"List op {op} requires list value")
    elif op == "contains_any":
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            raise ValueError("contains_any requires list of strings")

    leaf["value"] = val
    return leaf


def normalise_compiled_rule(raw: Any, rule_meta: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Compiled rule must be JSON object")

    when = _normalise_condition(raw.get("when"), 0)

    then = raw.get("then")
    if not isinstance(then, dict):
        raise ValueError("Missing then block")
    decision = then.get("decision")
    reason = then.get("reason")
    if decision not in VALID_DECISIONS or reason not in VALID_REASONS:
        raise ValueError(f"Invalid then decision/reason: {decision!r}, {reason!r}")

    freeze = bool(then.get("freeze", False)) if decision == "DECLINE" else False
    stop = raw.get("stop")
    if not isinstance(stop, bool):
        raise ValueError(f"stop must be boolean, got {stop!r}")

    return {
        "id": rule_meta["id"],
        "priority": rule_meta["priority"],
        "enabled": rule_meta["enabled"],
        "when": when,
        "then": {
            "decision": decision,
            "reason": reason,
            "freeze": freeze,
        },
        "stop": stop,
    }


def _canonical_cond(cond: dict[str, Any]) -> Any:
    if "all" in cond:
        children = [_canonical_cond(c) for c in cond["all"]]
        children.sort(key=lambda x: json.dumps(x, sort_keys=True))
        return {"all": children}
    if "any" in cond:
        children = [_canonical_cond(c) for c in cond["any"]]
        children.sort(key=lambda x: json.dumps(x, sort_keys=True))
        return {"any": children}
    if "not" in cond:
        return {"not": _canonical_cond(cond["not"])}
    return {
        "fact": cond["fact"],
        "op": cond["op"],
        "value": cond.get("value"),
    }


def semantic_signature(compiled: dict[str, Any]) -> str:
    sig_obj = {
        "when": _canonical_cond(compiled["when"]),
        "then": compiled["then"],
        "stop": compiled["stop"],
    }
    return json.dumps(sig_obj, sort_keys=True, ensure_ascii=False)


class RuleCompiler:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()
        self.cache: dict[str, dict[str, Any]] = {}
        self.inflight: dict[str, asyncio.Task[dict[str, Any]]] = {}

    async def _single_compile_attempt(
        self,
        rule_meta: dict[str, Any],
        deadline: float,
        preferred_pair_idx: int = 0,
    ) -> dict[str, Any]:
        user_msg = (
            "Compile the fraud rule delimited by <RULE> tags into JSON.\n"
            "<RULE>\n"
            f"{rule_meta['text']}\n"
            "</RULE>"
        )
        last_err: Optional[Exception] = None
        for attempt in range(2):
            if deadline - time.monotonic() <= 0.25:
                break
            res = await self.llm.complete_json(
                SYSTEM_PROMPT,
                user_msg,
                deadline=deadline,
                preferred_pair_idx=preferred_pair_idx + attempt,
            )
            try:
                parsed = json.loads(res.content)
                compiled = normalise_compiled_rule(parsed, rule_meta)
                return compiled
            except Exception as exc:
                logger.warning("Invalid compiled JSON on attempt %d from %s: %s", attempt + 1, res.model, exc)
                last_err = exc
        raise RuntimeError(f"Failed to produce valid rule JSON: {last_err}")

    async def compile_rule_text(self, rule_meta: dict[str, Any], deadline: float) -> dict[str, Any]:
        text = rule_meta["text"]
        cached = self.cache.get(text)
        if cached is not None:
            return {
                "id": rule_meta["id"],
                "priority": rule_meta["priority"],
                "enabled": rule_meta["enabled"],
                "when": cached["when"],
                "then": cached["then"],
                "stop": cached["stop"],
            }

        task = self.inflight.get(text)
        created = False
        if task is None:
            votes = max(1, int(os.getenv("LLM_VOTES", "1")))
            task = asyncio.create_task(self._compile_uncached(rule_meta, deadline, votes))
            self.inflight[text] = task
            created = True

        try:
            base = await asyncio.shield(task)
            return {
                "id": rule_meta["id"],
                "priority": rule_meta["priority"],
                "enabled": rule_meta["enabled"],
                "when": base["when"],
                "then": base["then"],
                "stop": base["stop"],
            }
        finally:
            if created:
                self.inflight.pop(text, None)

    async def _compile_uncached(
        self,
        rule_meta: dict[str, Any],
        deadline: float,
        votes: int,
    ) -> dict[str, Any]:
        if votes <= 1:
            compiled = await self._single_compile_attempt(rule_meta, deadline, preferred_pair_idx=0)
            self.cache[rule_meta["text"]] = compiled
            return compiled

        # 2-call agreement with optional 3rd tie-breaker
        r1, r2 = await asyncio.gather(
            self._single_compile_attempt(rule_meta, deadline, preferred_pair_idx=0),
            self._single_compile_attempt(rule_meta, deadline, preferred_pair_idx=1),
            return_exceptions=True,
        )
        valid: list[dict[str, Any]] = []
        for r in (r1, r2):
            if isinstance(r, dict):
                valid.append(r)

        if not valid:
            raise RuntimeError(f"Both parallel compile calls failed: {r1}, {r2}")
        if len(valid) == 1:
            self.cache[rule_meta["text"]] = valid[0]
            return valid[0]

        s1 = semantic_signature(valid[0])
        s2 = semantic_signature(valid[1])
        if s1 == s2:
            self.cache[rule_meta["text"]] = valid[0]
            return valid[0]

        # Disagreement: try 3rd call if budget permits
        if deadline - time.monotonic() > 1.2:
            try:
                r3 = await self._single_compile_attempt(rule_meta, deadline, preferred_pair_idx=2)
                valid.append(r3)
            except Exception:
                pass

        sigs = [semantic_signature(v) for v in valid]
        counts = Counter(sigs)
        best_sig, best_cnt = counts.most_common(1)[0]
        if best_cnt == 1:
            logger.warning("No majority for rule %s; using first valid compilation", rule_meta["id"])
        chosen = next(v for v, s in zip(valid, sigs) if s == best_sig)
        self.cache[rule_meta["text"]] = chosen
        return chosen

    async def compile_ruleset(self, ruleset: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
        rules = ruleset.get("rules", [])
        if not rules:
            return []

        deadline = time.monotonic() + 6.5
        try:
            compiled = await asyncio.wait_for(
                asyncio.gather(*(self.compile_rule_text(r, deadline) for r in rules)),
                timeout=6.5,
            )
            return list(compiled)
        except Exception as exc:
            logger.error("Ruleset compilation failed (version=%s): %s", ruleset.get("version"), exc)
            return None
