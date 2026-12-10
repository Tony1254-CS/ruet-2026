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


def test_adversarial_fixes_gap_anchor_fingerprint_fallback_and_nfc() -> None:
    import json
    from app.compiler import normalise_compiled_rule
    from app.validate import ValidationError, validate_event

    # 1. Fallback boolean false, standalone event.type, unquoted enum in, unparenthesized 4-kind, comma sec2, either chain, unlisted windows
    cases = [
        ("If whether the payee is new equals false, approve it with no fraud reason, and keep checking the rest.", {"fact": "counterparty.is_new", "op": "eq", "value": False}),
        ("If this event is an MFS cash-out, hold it for the analysts as mule activity, and keep checking the rest.", {"fact": "event.type", "op": "eq", "value": "MFS_CASHOUT"}),
        ("If this event is a transfer, hold it for the analysts as mule activity, and keep checking the rest.", {"fact": "event.type", "op": "eq", "value": "TRANSFER"}),
        ("If the transfer rail is one of RTGS, BEFTN, hold it for the analysts as mule activity, and keep checking the rest.", {"fact": "event.rail", "op": "in", "value": ["RTGS", "BEFTN"]}),
        ("If the customer's age band is one of 18-25, 26-35, hold it for the analysts with no fraud reason, and keep checking the rest.", {"fact": "event.customer.age_band", "op": "in", "value": ["18-25", "26-35"]}),
        ("If the number of earlier transfers, MFS cash-outs, card payments or bill payments from this account in the 10 minutes before this event is 2 or more, hold it for the analysts as an account takeover, and keep checking the rest.", {"fact": "f.out_count_10m", "op": "gte", "value": 2}),
        ("If how many days ago, counted on a calendar in Dhaka, the customer first paid this payee is 5 or less, hold it for the analysts as mule activity, and keep checking the rest.", {"fact": "counterparty.first_seen_days", "op": "lte", "value": 5}),
        ("If whether the analysts have confirmed this payee as a fraudster equals the number 1, decline it as mule activity, and don't check any further rules.", {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": 1}),
        ("If the customer's segment is something other than an elderly customer, approve it with no fraud reason, and keep checking the rest.", {"fact": "event.customer.segment", "op": "neq", "value": "ELDERLY"}),
        ("If the account made MFS cash-outs with 3 or more distinct agents in the 30 minutes before this event (including this event if it qualifies), hold it for the analysts as mule activity, and keep checking the rest.", {"fact": "x.undefined", "op": "gte", "value": 3}),
    ]
    for i, (txt, exp_when) in enumerate(cases):
        c = compile_rule_deterministic({"id": f"R-AF-{i}", "priority": 10, "enabled": True, "text": txt})
        assert c is not None, f"Failed parse: {txt}"
        assert json.dumps(c["when"], sort_keys=True) == json.dumps(exp_when, sort_keys=True), f"Mismatch on {txt}: {c['when']}"

    # 2. Compiler does NOT alias unlisted f.payers_15m/f.payers_30m
    n15 = normalise_compiled_rule({"when": {"fact": "f.payers_15m", "op": "gte", "value": 2}, "then": {"decision": "HOLD", "reason": "NONE", "freeze": False}, "stop": False}, {"id": "R15", "priority": 1, "enabled": True})
    assert n15["when"]["fact"] == "x.undefined"

    # 3. NFD vs NFC Bangla in _verify_and_heal_rule passes
    healed = _verify_and_heal_rule(
        {"id": "R-NFC", "priority": 10, "enabled": True, "when": {"fact": "event.memo", "op": "eq", "value": "\u09dc"}, "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False}, "stop": True},
        'If the memo equals "\u09a1\u09bc", decline it as mule activity, and don\'t check any further rules.',
    )
    assert healed["when"]["value"] == "\u09dc"

    # 4. Gap anchor + sanitized fingerprint + decreasing ts rejection
    async def run_async() -> None:
        async def ok_c(_: dict[str, Any]) -> list[dict[str, Any]]:
            return []

        sm = SessionManager(compile_fn=ok_c)
        cust = {"id": "C-1", "segment": "SALARIED", "age_band": "26-35", "account_age_days": 100, "last_active_days": 1, "avg_monthly_out": 1000, "home_geo": "Dhaka"}
        await sm.handle_event({
            "session_id": "S-GA", "seq": 1, "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00", "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00", "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 2, "gap_timeout_ms": 300,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            },
        })
        mk = lambda s, t, a, **ex: {"session_id": "S-GA", "seq": s, "type": "TRANSFER", "ts": t, "received_at": t, "customer": cust, "account_id": "A-1", "amount": a, "rail": "NPSB", "device_id": "D-1", "geo": "Dhaka", "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None}, **ex}
        t4 = asyncio.create_task(sm.handle_event(mk(4, "2026-12-10T22:03:00+06:00", 2000)))
        await asyncio.sleep(0.24)
        st2, b2 = await sm.handle_event(mk(2, "2026-12-10T22:01:00+06:00", 1000, gateway_hop=1, memo=None))
        await asyncio.sleep(0.08)
        st3, b3 = await sm.handle_event(mk(3, "2026-12-10T22:02:00+06:00", 1500))
        st4, b4 = await t4
        assert (st2, st3, st4) == (200, 200, 200)
        assert b4["balance_after"] == 45500

        # Duplicate seq=2 with different extra field & omitted memo returns exact stored response
        st2_dup, b2_dup = await sm.handle_event(mk(2, "2026-12-10T22:01:00+06:00", 1000, gateway_hop=2))
        assert st2_dup == 200 and b2_dup == b2

        # Decreasing ts rejected with 400 INVALID_FIELD
        try:
            validate_event(mk(5, "2026-12-10T22:00:30+06:00", 100), sm.get_session_validation_info)
            assert False, "Expected INVALID_FIELD on decreasing ts"
        except ValidationError as exc:
            assert exc.status == 400 and exc.code == "INVALID_FIELD"

    asyncio.run(run_async())
