from __future__ import annotations

import json
from typing import Any, Optional

from app.evaluator import collect_rule_facts, eval_condition
from app.features import ALL_KEYWORDS, compute_needed_facts
from app.validate import MONEY_IN_TYPES

SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}

ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


def combine(
    matched: list[dict[str, Any]],
    default_outcome: dict[str, str],
) -> tuple[str, list[str]]:
    if not matched:
        return default_outcome["decision"], [default_outcome["reason"]]

    best_decision = "APPROVE"
    for r in matched:
        dec = r["then"]["decision"]
        if SEVERITY[dec] > SEVERITY[best_decision]:
            best_decision = dec

    seen_reasons: list[str] = []
    for r in matched:
        reason = r["then"]["reason"]
        if reason != "NONE" and reason not in seen_reasons:
            seen_reasons.append(reason)

    if not seen_reasons:
        seen_reasons = ["NONE"]

    return best_decision, seen_reasons


def _format_val(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _build_explanation(
    decision: str,
    reason_codes: list[str],
    matched_ids: list[str],
    facts: Optional[dict[str, Any]],
) -> str:
    reasons_str = ", ".join(reason_codes)
    if matched_ids:
        head = f"{decision} by {', '.join(matched_ids)} ({reasons_str})"
    else:
        head = f"{decision} ({reasons_str})"
    if facts:
        fact_parts = [f"{k}={_format_val(v)}" for k, v in facts.items()]
        return f"{head}; facts: {', '.join(fact_parts)}."
    return f"{head}."


def process_money_event(
    session: Any,
    event: dict[str, Any],
) -> dict[str, Any]:
    etype = event["type"]
    acct = event["account_id"]
    amount = event["amount"]
    seq = event["seq"]

    # Step 1: Money coming in
    if etype in MONEY_IN_TYPES:
        session.avail[acct] += amount
        bal = session.avail[acct]
        return {
            "decision": "APPROVE",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
            "balance_after": bal,
            "explanation": _build_explanation("APPROVE", ["NONE"], [], None),
        }

    # Step 2: Frozen account
    if acct in session.frozen:
        bal = session.avail[acct]
        return {
            "decision": "DECLINE",
            "reason_codes": ["ACCOUNT_FROZEN"],
            "matched_rules": [],
            "actions": [],
            "balance_after": bal,
            "explanation": _build_explanation("DECLINE", ["ACCOUNT_FROZEN"], [], None),
        }

    # Step 3: Funds check
    avail_before = session.avail[acct]
    if avail_before < amount:
        return {
            "decision": "DECLINE",
            "reason_codes": ["INSUFFICIENT_FUNDS"],
            "matched_rules": [],
            "actions": [],
            "balance_after": avail_before,
            "explanation": _build_explanation("DECLINE", ["INSUFFICIENT_FUNDS"], [], None),
        }

    # Step 4: Rule engine
    enabled_rules = sorted(
        [r for r in (session.rules or []) if r.get("enabled", True)],
        key=lambda r: (r["priority"], r["id"]),
    )

    needed_raw: set[str] = set()
    for r in enabled_rules:
        collect_rule_facts(r["when"], needed_raw)
    needed_keywords = {k for k in needed_raw if k in ALL_KEYWORDS}

    facts = compute_needed_facts(
        needed_keywords,
        event,
        avail_before,
        session.history,
        session.fraud_payees,
    )

    matched: list[dict[str, Any]] = []
    for r in enabled_rules:
        if eval_condition(r["when"], event, facts):
            matched.append(r)
            if r.get("stop"):
                break

    decision, reason_codes = combine(matched, session.default_outcome)
    matched_ids = [r["id"] for r in matched]

    # Step 5: Hold capacity
    hour_key = event["ts"][:13]  # YYYY-MM-DDTHH (Dhaka clock)
    if decision == "HOLD":
        used = session.cap_used.get(hour_key, 0)
        if used >= session.hold_capacity_per_hour:
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
        else:
            session.cap_used[hour_key] = used + 1

    # Step 6: Freeze
    actions: list[dict[str, str]] = []
    if decision == "DECLINE" and any(
        r["then"]["decision"] == "DECLINE" and r["then"].get("freeze", False)
        for r in matched
    ):
        actions = [{"type": "FREEZE", "account_id": acct}]
        session.frozen.add(acct)

    # Step 7: Apply money effect
    if decision == "APPROVE":
        session.avail[acct] -= amount
        if etype == "TRANSFER" and event["rail"] == "INTERNAL":
            session.avail[event["counterparty"]["account_id"]] += amount
    elif decision == "HOLD":
        session.avail[acct] -= amount
        internal_to = (
            event["counterparty"]["account_id"]
            if etype == "TRANSFER" and event["rail"] == "INTERNAL"
            else None
        )
        session.holds[seq] = {
            "account": acct,
            "amount": amount,
            "open": True,
            "internal_to": internal_to,
        }

    balance_after = session.avail[acct]
    return {
        "decision": decision,
        "reason_codes": reason_codes,
        "matched_rules": matched_ids,
        "actions": actions,
        "balance_after": balance_after,
        "facts": facts,
        "explanation": _build_explanation(decision, reason_codes, matched_ids, facts),
    }


def apply_analyst_verdict(session: Any, event: dict[str, Any]) -> None:
    ref_seq = event["ref_seq"]
    verdict = event["verdict"]

    hold = session.holds.get(ref_seq)
    if hold is not None and hold["open"]:
        if verdict == "FRAUD":
            session.avail[hold["account"]] += hold["amount"]
        elif verdict == "LEGIT":
            if hold["internal_to"] is not None:
                session.avail[hold["internal_to"]] += hold["amount"]
        hold["open"] = False

    if verdict == "FRAUD":
        ref_event = session.events_by_seq.get(ref_seq)
        if ref_event is not None and ref_event["type"] == "TRANSFER":
            session.fraud_payees.add(ref_event["counterparty"]["account_id"])
