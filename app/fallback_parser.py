from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger("nightwatch.fallback")

_REASONS = [
    ("account takeover", "ACCOUNT_TAKEOVER"),
    ("mule activity", "MULE_ACTIVITY"),
    ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("card testing", "CARD_TESTING"),
    ("dormant reactivation", "DORMANT_REACTIVATION"),
    ("no fraud reason", "NONE"),
]


def _extract_outcome(text: str) -> Optional[tuple[str, str, bool, bool]]:
    low = text.lower()
    if "decline it" in low or re.search(r"\bdecline\b", low):
        decision = "DECLINE"
    elif "hold it" in low or re.search(r"\bhold\b", low):
        decision = "HOLD"
    elif "approve it" in low or re.search(r"\bapprove\b", low):
        decision = "APPROVE"
    else:
        return None

    reason = None
    for phrase, code in _REASONS:
        if phrase in low:
            reason = code
            break
    if reason is None:
        return None

    freeze = decision == "DECLINE" and "freeze the account" in low
    if "don't check any further rules" in low or "do not check any further rules" in low:
        stop = True
    elif "keep checking the rest" in low:
        stop = False
    else:
        return None
    return decision, reason, freeze, stop


def _extract_op_val(clause: str, default_bool: Optional[bool] = None) -> tuple[str, Any]:
    low = clause.lower()
    if "is missing or null" in low:
        return "is_missing", None

    m = re.search(r"contains any of these,\s*ignoring case:\s*(.+)$", clause, re.I)
    if m:
        vals = re.findall(r'"([^"]*)"', m.group(1))
        return "contains_any", vals

    m = re.search(r"is none of(?:\s+these)?:\s*(.+)$", clause, re.I) or re.search(r"is none of\s+(.+)$", clause, re.I)
    if m:
        if "empty list" in m.group(1).lower():
            return "not_in", []
        vals = re.findall(r'"([^"]*)"', m.group(1))
        if vals:
            return "not_in", vals
        nums = re.findall(r"-?\d+", m.group(1))
        return "not_in", [int(n) for n in nums]

    m = re.search(r"is one of(?:\s+these)?:\s*(.+)$", clause, re.I) or re.search(r"is one of\s+(.+)$", clause, re.I)
    if m:
        if "empty list" in m.group(1).lower():
            return "in", []
        vals = re.findall(r'"([^"]*)"', m.group(1))
        if vals:
            return "in", vals
        nums = re.findall(r"-?\d+", m.group(1))
        return "in", [int(n) for n in nums]

    # Typed mismatches
    m_num = re.search(r"the number (-?\d+)", low)
    m_str = re.search(r'the string "([^"]*)"', clause)
    if "is not equal to" in low or "something other than" in low:
        if m_num:
            return "neq", int(m_num.group(1))
        if m_str:
            return "neq", m_str.group(1)
        q = re.findall(r'"([^"]*)"', clause)
        if q:
            return "neq", q[-1]
        n = re.findall(r"-?\d+", clause)
        if n:
            return "neq", int(n[-1])

    # Numeric comparisons
    num_match = re.search(r"(-?\d+)\s*(?:taka|minutes|mins|days)?\s*(or more|or less|ago or less)?", low)
    if re.search(r"(-?\d+)\s*(?:taka|minutes|mins|days)?\s*or more", low) or re.search(r"(?:at least|or more)\s+(-?\d+)", low):
        n = re.search(r"(?:at least\s+(-?\d+)|(-?\d+)\s*(?:taka|minutes|mins|days)?\s*or more)", low)
        if n:
            return "gte", int(n.group(1) or n.group(2))
    if re.search(r"(-?\d+)\s*(?:taka|minutes|mins|days)?\s*(?:ago )?or less", low) or re.search(r"(?:no more than|at most)\s+(-?\d+)", low):
        n = re.search(r"(?:(?:no more than|at most)\s+(-?\d+)|(-?\d+)\s*(?:taka|minutes|mins|days)?\s*(?:ago )?or less)", low)
        if n:
            return "lte", int(n.group(1) or n.group(2))
    if "more than" in low:
        n = re.search(r"more than\s+(-?\d+)", low)
        if n:
            return "gt", int(n.group(1))
    if "less than" in low or "fewer than" in low:
        n = re.search(r"(?:less|fewer) than\s+(-?\d+)", low)
        if n:
            return "lt", int(n.group(1))

    if m_num:
        return "eq", int(m_num.group(1))
    if m_str:
        return "eq", m_str.group(1)
    q = re.findall(r'"([^"]*)"', clause)
    if q:
        return "eq", q[-1]
    if default_bool is not None:
        return "eq", default_bool
    if num_match:
        return "eq", int(num_match.group(1))
    return "eq", True


def _parse_leaf(clause: str) -> dict[str, Any]:
    low = clause.lower().strip()

    if "all of an empty list of conditions" in low:
        return {"all": []}
    if "any one of an empty list of conditions" in low:
        return {"any": []}

    # SIM swap
    if "sim" in low and "swap" in low:
        op, val = _extract_op_val(clause)
        return {"fact": "f.mins_since_sim_swap", "op": op, "value": val}

    # Payee never paid / is_new
    if "never paid" in low or "payee is new" in low:
        op, val = _extract_op_val(clause, default_bool=True)
        return {"fact": "counterparty.is_new", "op": op, "value": val}

    if "confirmed" in low and "fraudster" in low:
        op, val = _extract_op_val(clause, default_bool=True)
        return {"fact": "counterparty.confirmed_fraud", "op": op, "value": val}

    if "beneficiary" in low and "minutes" in low:
        op, val = _extract_op_val(clause)
        return {"fact": "counterparty.mins_since_beneficiary_add", "op": op, "value": val}

    if "first paid" in low and "days" in low:
        op, val = _extract_op_val(clause)
        return {"fact": "counterparty.first_seen_days", "op": op, "value": val}

    # Failed logins
    if "failed" in low and ("log in" in low or "login" in low):
        if "this device" in low or "the device" in low:
            op, val = _extract_op_val(clause)
            return {"fact": "f.dev_fail_30m", "op": op, "value": val}
        m_win = re.search(r"in the (\d+) minutes", low)
        if m_win:
            w = int(m_win.group(1))
            if w == 25:
                fact = "f.failed_25m"
            elif w in (20, 30, 45, 60):
                fact = f"f.failed_logins_{w}m"
            else:
                fact = "x.undefined"
            # Strip window number before extracting threshold
            cleaned = re.sub(r"in the \d+ minutes before this event", "", clause, flags=re.I)
            op, val = _extract_op_val(cleaned)
            return {"fact": fact, "op": op, "value": val}
        if "minutes" in low:
            op, val = _extract_op_val(clause)
            return {"fact": "f.mins_since_fail", "op": op, "value": val}

    # Outgoing payments
    if "outgoing payment" in low:
        cleaned = re.sub(r"in the \d+ minutes before this (?:one|event)", "", clause, flags=re.I)
        cleaned = re.sub(r"\([^)]*\)", "", cleaned)
        m_win = re.search(r"in the (\d+) minutes", low)
        w = int(m_win.group(1)) if m_win else 0
        if "total" in low or "sum" in low or "amount" in low:
            if w == 30 and "including this" in low:
                fact = "f.out_sum_30m_inc"
            elif w in (15, 30, 60, 90):
                fact = f"f.out_sum_{w}m"
            else:
                fact = "x.undefined"
        elif w == 60:
            fact = "f.out_cnt_60m"
        elif w in (10, 15, 20, 25, 30):
            fact = f"f.out_count_{w}m"
        elif "minutes" in low:
            fact = "f.mins_since_out"
        else:
            fact = "x.undefined"
        op, val = _extract_op_val(cleaned)
        return {"fact": fact, "op": op, "value": val}

    # Amount
    if "percentage of" in low and "monthly" in low:
        op, val = _extract_op_val(clause)
        return {"fact": "txn.amount_pct_of_monthly_avg", "op": op, "value": val}
    if "spendable balance" in low or "available balance" in low:
        op, val = _extract_op_val(clause)
        return {"fact": "account.balance", "op": op, "value": val}
    if "dhaka hour" in low:
        op, val = _extract_op_val(clause)
        return {"fact": "txn.hour", "op": op, "value": val}
    if "amount" in low:
        op, val = _extract_op_val(clause)
        return {"fact": "event.amount", "op": op, "value": val}

    # Enums / customer segments / rails
    if "rtgs" in low or "npsb" in low or "beftn" in low or "internal" in low or "rail" in low:
        for rail in ("RTGS", "NPSB", "BEFTN", "INTERNAL"):
            if rail.lower() in low:
                return {"fact": "event.rail", "op": "eq", "value": rail}
    if "elderly" in low:
        return {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"}
    if "aged 60 or more" in low:
        return {"fact": "event.customer.age_band", "op": "eq", "value": "60+"}
    if "memo" in low:
        op, val = _extract_op_val(clause)
        return {"fact": "event.memo", "op": op, "value": val}

    return {"fact": "x.undefined", "op": "eq", "value": True}


def _strip_outcome(text: str) -> str:
    # Remove trailing or leading outcome sentences/clauses
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    cond_parts: list[str] = []
    for p in parts:
        pl = p.lower()
        if any(w in pl for w in ("don't check any further rules", "keep checking the rest")):
            # If this sentence also contains "when" or "if", extract the condition part
            m_if = re.search(r"\bif\s+(.+?),\s*then\b", p, re.I)
            if m_if:
                cond_parts.append(m_if.group(1))
                continue
            m_when = re.search(r"\bwhen\b(?:\s+\w+\s+things\s+come\s+together:|\s+both\s+of\s+these\s+hold:)?\s*(.+)$", p, re.I)
            if m_when:
                cond_parts.append(m_when.group(1))
                continue
            # Strip trailing ", then decline/hold/approve ..."
            m_then = re.split(r",?\s*(?:then\s+)?(?:decline|hold|approve)\s+it\b", p, flags=re.I)
            if m_then and m_then[0].strip() and not any(x in m_then[0].lower() for x in ("once that matches",)):
                cond_parts.append(m_then[0])
            continue
        cond_parts.append(p)
    joined = " ".join(cond_parts).strip()
    joined = re.sub(r"^(?:if|when)\s+", "", joined, flags=re.I)
    return joined.rstrip(".,; ")


def _parse_group(text: str) -> dict[str, Any]:
    s = text.strip()
    low = s.lower()
    if low.startswith("it is not the case that "):
        inner = s[len("it is not the case that ") :].strip()
        return {"not": _parse_group(inner)}

    if "either " in low and " or " in low:
        # Check if "on top of both of those either X or Y" pattern exists
        m_top = re.search(r",?\s*and\s+on\s+top\s+of\s+both\s+of\s+those\s+either\s+(.+)$", s, re.I)
        if m_top:
            prefix = s[: m_top.start()].strip()
            or_part = m_top.group(1).strip()
            or_children = [_parse_leaf(p) for p in re.split(r"\s+or\s+", or_part, flags=re.I)]
            and_children = [_parse_leaf(p) for p in re.split(r",?\s+and\s+", prefix, flags=re.I) if p.strip()]
            return {"all": [*and_children, {"any": or_children}]}

    # Simple top-level split by ", and " or " and " (respecting "either ... or ...")
    if re.search(r"\beither\b", low) and " and " not in re.sub(r"either.+?or\s+", "", low):
        s_clean = re.sub(r"^either\s+", "", s, flags=re.I)
        parts = re.split(r",?\s+or\s+", s_clean, flags=re.I)
        if len(parts) > 1:
            return {"any": [_parse_leaf(p) for p in parts if p.strip()]}

    # Split top-level comma/and clauses while preserving "either A or B" inside one clause
    raw_clauses = re.split(r",\s*(?:and\s+)?|\s+and\s+(?!(?:keep|don't|freeze|MFS|card|bill))", s)
    # Re-stitch clauses if inside "(...)" or simple English
    children: list[dict[str, Any]] = []
    for cl in raw_clauses:
        cl_s = cl.strip()
        if not cl_s:
            continue
        if re.match(r"^either\s+", cl_s, re.I) and " or " in cl_s.lower():
            or_body = re.sub(r"^either\s+", "", cl_s, flags=re.I)
            or_parts = re.split(r"\s+or\s+", or_body, flags=re.I)
            children.append({"any": [_parse_leaf(op_p) for op_p in or_parts]})
        else:
            children.append(_parse_leaf(cl_s))

    if len(children) == 1:
        return children[0]
    return {"all": children}


def compile_rule_deterministic(rule_meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    text = rule_meta["text"]
    outcome = _extract_outcome(text)
    if outcome is None:
        return None
    decision, reason, freeze, stop = outcome
    cond_text = _strip_outcome(text)
    when = _parse_group(cond_text) if cond_text else {"all": []}
    logger.warning("Using emergency deterministic fallback parser for rule %s", rule_meta["id"])
    return {
        "id": rule_meta["id"],
        "priority": rule_meta["priority"],
        "enabled": rule_meta["enabled"],
        "when": when,
        "then": {"decision": decision, "reason": reason, "freeze": freeze},
        "stop": stop,
    }
