from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from app.compiler import _verify_and_heal_rule
from app.evaluator import eval_condition
from app.fallback_parser import _extract_outcome, compile_rule_deterministic
from app.session import SessionManager


def test_extract_outcome_ignores_grouping_hold_and_quoted_words() -> None:
    text_both = (
        "If both of these hold: the amount is 1000 Taka or more and the customer is a salaried customer, "
        "approve it with no fraud reason, and keep checking the rest."
    )
    assert _extract_outcome(text_both) == ("APPROVE", "NONE", False, False)

    llm_compiled = {
        "id": "R-APP-HOLD",
        "priority": 10,
        "enabled": True,
        "when": {
            "all": [
                {"fact": "event.amount", "op": "gte", "value": 1000},
                {"fact": "event.customer.segment", "op": "eq", "value": "SALARIED"},
            ]
        },
        "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
        "stop": False,
    }
    healed = _verify_and_heal_rule(llm_compiled, text_both)
    assert healed["then"] == {"decision": "APPROVE", "reason": "NONE", "freeze": False}
    assert healed["stop"] is False

    text_all = (
        "Approve it with no fraud reason and keep checking the rest when all of these hold: "
        "the amount is 500 Taka or more and the customer is a salaried customer."
    )
    assert _extract_outcome(text_all) == ("APPROVE", "NONE", False, False)

    text_quoted_dec = (
        'If the memo contains any of these, ignoring case: "decline", "hold", '
        "approve it with no fraud reason, and keep checking the rest."
    )
    assert _extract_outcome(text_quoted_dec) == ("APPROVE", "NONE", False, False)

    text_quoted_reason = (
        'If the memo equals "account takeover", approve it with no fraud reason, and keep checking the rest.'
    )
    assert _extract_outcome(text_quoted_reason) == ("APPROVE", "NONE", False, False)

    text_quoted_freeze = (
        'If the memo equals "freeze the account", decline it as mule activity, and keep checking the rest.'
    )
    assert _extract_outcome(text_quoted_freeze) == ("DECLINE", "MULE_ACTIVITY", False, False)


def test_extract_outcome_night0_and_curly_apostrophe() -> None:
    r_ato_02_v1 = (
        "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have "
        "never paid before, and on top of both of those either the amount is 50000 Taka or more or the account "
        "has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) "
        "in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and "
        "don't check any further rules."
    )
    assert _extract_outcome(r_ato_02_v1) == ("DECLINE", "ACCOUNT_TAKEOVER", True, True)

    r_ato_02_v2 = (
        "Decline it as an account takeover and freeze the account when three things come together: the "
        "customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has "
        "never paid before, and either the amount is at least 50000 Taka or this account already made at least "
        "1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before "
        "this one. Once that matches, don't check any further rules."
    )
    assert _extract_outcome(r_ato_02_v2) == ("DECLINE", "ACCOUNT_TAKEOVER", True, True)

    r_ato_03 = (
        "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their "
        "SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep "
        "checking the rest."
    )
    assert _extract_outcome(r_ato_03) == ("HOLD", "ACCOUNT_TAKEOVER", False, False)

    curly_stop = (
        "If the amount is 5000 Taka or more, decline it as card testing, and don\u2019t check any further rules."
    )
    assert _extract_outcome(curly_stop) == ("DECLINE", "CARD_TESTING", False, True)


def _collect_facts(cond: dict[str, Any]) -> set[str]:
    if "all" in cond:
        out: set[str] = set()
        for c in cond["all"]:
            out |= _collect_facts(c)
        return out
    if "any" in cond:
        out = set()
        for c in cond["any"]:
            out |= _collect_facts(c)
        return out
    if "not" in cond:
        return _collect_facts(cond["not"])
    return {cond["fact"]}


def test_fallback_beneficiary_segment_and_counterparty() -> None:
    ben_rule = compile_rule_deterministic(
        {
            "id": "R-BEN",
            "priority": 10,
            "enabled": True,
            "text": (
                'If it\'s a beneficiary add where the saved payee\'s name equals "INTERNAL", '
                "hold it for the analysts as mule activity, and keep checking the rest."
            ),
        }
    )
    assert ben_rule is not None
    facts = _collect_facts(ben_rule["when"])
    assert "event.beneficiary.name" in facts
    assert "event.type" in facts
    assert "event.rail" not in facts
    assert eval_condition(
        ben_rule["when"],
        {"type": "BENEFICIARY_ADD", "beneficiary": {"name": "INTERNAL", "bank": "X", "account_id": "B-1"}},
        {},
    ) is True

    seg_rule = compile_rule_deterministic(
        {
            "id": "R-SEG",
            "priority": 20,
            "enabled": True,
            "text": (
                'If the customer\'s segment is one of "ELDERLY", "STUDENT", '
                "hold it for the analysts as social engineering scam, and keep checking the rest."
            ),
        }
    )
    assert seg_rule is not None
    assert seg_rule["when"] == {
        "fact": "event.customer.segment",
        "op": "in",
        "value": ["ELDERLY", "STUDENT"],
    }

    cp_rule = compile_rule_deterministic(
        {
            "id": "R-CP",
            "priority": 30,
            "enabled": True,
            "text": (
                'If the payee\'s name equals "Alice", '
                "hold it for the analysts as mule activity, and keep checking the rest."
            ),
        }
    )
    assert cp_rule is not None
    assert "event.counterparty.name" in _collect_facts(cp_rule["when"])


def test_evaluator_treats_unlisted_envelope_paths_as_missing() -> None:
    ev = {
        "session_id": "S-1",
        "seq": 2,
        "type": "TRANSFER",
        "ts": "2026-12-10T23:56:00+06:00",
        "received_at": "2026-12-10T23:56:00+06:00",
        "amount": 5000,
    }
    assert eval_condition({"fact": "event.ts", "op": "is_missing", "value": None}, ev, {}) is True
    assert eval_condition({"fact": "event.seq", "op": "is_missing", "value": None}, ev, {}) is True
    assert eval_condition({"fact": "event.session_id", "op": "is_missing", "value": None}, ev, {}) is True
    assert eval_condition({"fact": "event.received_at", "op": "is_missing", "value": None}, ev, {}) is True
    assert eval_condition({"fact": "event.amount", "op": "eq", "value": 5000}, ev, {}) is True


def test_rules_update_timeout_takes_turn_with_422_and_preserves_rules(tmp_path: Path) -> None:
    async def run() -> None:
        prev_rule = {
            "id": "R-PREV",
            "priority": 10,
            "enabled": True,
            "when": {"fact": "event.amount", "op": "gte", "value": 1000},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        }
        call_num = 0

        async def slow_on_update(_: dict[str, Any]) -> list[dict[str, Any]]:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                return [prev_rule]
            await asyncio.sleep(1.0)
            return []

        sm = SessionManager(compile_fn=slow_on_update, db_path=tmp_path / "ru422.db", request_timeout_s=0.3)
        try:
            start_ev = {
                "session_id": "S-RU-422",
                "seq": 1,
                "type": "SESSION_START",
                "ts": "2026-12-10T23:55:00+06:00",
                "received_at": "2026-12-10T23:55:00+06:00",
                "config": {
                    "night_start": "2026-12-10T23:00:00+06:00",
                    "night_end": "2026-12-11T05:00:00+06:00",
                    "hold_capacity_per_hour": 2,
                    "gap_timeout_ms": 400,
                    "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                    "rules": {
                        "version": "R-1",
                        "default": {"decision": "APPROVE", "reason": "NONE"},
                        "rules": [{"id": "R-PREV", "priority": 10, "enabled": True, "text": "prev"}],
                    },
                },
            }
            st1, body1 = await sm.handle_event(start_ev)
            assert st1 == 200 and body1["decision"] == "ACK"

            ru2 = {
                "session_id": "S-RU-422",
                "seq": 2,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T23:56:00+06:00",
                "received_at": "2026-12-10T23:56:00+06:00",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [{"id": "R-NEW", "priority": 10, "enabled": True, "text": "new"}],
                },
            }
            try:
                st2, body2 = await sm.handle_event(ru2)
                assert st2 == 422 and body2 == {"error": "COMPILATION_FAILED"}
            except asyncio.TimeoutError:
                pass

            sess = sm.sessions["S-RU-422"]
            assert sess.next_seq == 3
            assert sess.responses[2][0] == 422
            assert sess.responses[2][1] == {"error": "COMPILATION_FAILED"}
            assert sess.rules == [prev_rule]

            dup_st, dup_body = await sm.handle_event(ru2)
            assert dup_st == 422 and dup_body == {"error": "COMPILATION_FAILED"}
        finally:
            sm.close()

    asyncio.run(run())
