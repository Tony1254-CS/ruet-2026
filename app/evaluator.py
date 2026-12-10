from __future__ import annotations

import unicodedata
from typing import Any

from app.features import EVENT_FIELD_KEYWORDS

_MISSING = object()


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _json_type(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "str"
    return "other"


def _same_type_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) or isinstance(b, (int, float)):
        return (
            not isinstance(a, bool)
            and not isinstance(b, bool)
            and isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and a == b
        )
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return False


def _nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def resolve_fact(fact_name: str, event: dict[str, Any], facts: dict[str, Any]) -> Any:
    if fact_name.startswith("event."):
        if fact_name not in EVENT_FIELD_KEYWORDS:
            return _MISSING
        parts = fact_name.split(".")[1:]
        cur: Any = event
        for p in parts:
            if not isinstance(cur, dict) or p not in cur:
                return _MISSING
            cur = cur[p]
        if cur is None:
            return _MISSING
        return cur

    if fact_name in facts:
        val = facts[fact_name]
        return _MISSING if val is None else val

    return _MISSING


def eval_leaf(leaf: dict[str, Any], event: dict[str, Any], facts: dict[str, Any]) -> bool:
    fact_name = leaf["fact"]
    op = leaf["op"]
    target = leaf.get("value")

    val = resolve_fact(fact_name, event, facts)

    if op == "is_missing":
        return val is _MISSING

    if val is _MISSING:
        return False

    if op == "eq":
        if _json_type(val) != _json_type(target):
            return False
        return _same_type_equal(val, target)

    if op == "neq":
        if _json_type(val) != _json_type(target):
            return False
        return not _same_type_equal(val, target)

    if op in ("gt", "gte", "lt", "lte"):
        if not _is_number(val) or not _is_number(target):
            return False
        if op == "gt":
            return val > target
        if op == "gte":
            return val >= target
        if op == "lt":
            return val < target
        return val <= target

    if op == "in":
        if not isinstance(target, list):
            return False
        return any(_same_type_equal(val, item) for item in target)

    if op == "not_in":
        if not isinstance(target, list):
            return False
        return not any(_same_type_equal(val, item) for item in target)

    if op == "contains_any":
        if not isinstance(val, str) or not isinstance(target, list):
            return False
        norm_val = _nfc_lower(val)
        for item in target:
            if isinstance(item, str) and _nfc_lower(item) in norm_val:
                return True
        return False

    return False


def eval_condition(cond: dict[str, Any], event: dict[str, Any], facts: dict[str, Any]) -> bool:
    if "all" in cond:
        return all(eval_condition(c, event, facts) for c in cond["all"])
    if "any" in cond:
        return any(eval_condition(c, event, facts) for c in cond["any"])
    if "not" in cond:
        return not eval_condition(cond["not"], event, facts)
    return eval_leaf(cond, event, facts)


def collect_rule_facts(cond: dict[str, Any], out: set[str]) -> None:
    if "all" in cond:
        for c in cond["all"]:
            collect_rule_facts(c, out)
    elif "any" in cond:
        for c in cond["any"]:
            collect_rule_facts(c, out)
    elif "not" in cond:
        collect_rule_facts(cond["not"], out)
    elif "fact" in cond:
        out.add(cond["fact"])
