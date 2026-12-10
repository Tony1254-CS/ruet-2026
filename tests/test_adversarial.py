from __future__ import annotations

import asyncio
import copy
from typing import Any, Optional

import pytest

from app.compiler import RuleCompiler
from app.session import SessionManager
from app.validate import ValidationError, validate_event


def _cust(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 1,
        "avg_monthly_out": 10000,
        "home_geo": "Dhaka",
    }


def _start(sid: str = "S-ADV", cap: int = 1, rules: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": cap,
            "gap_timeout_ms": 200,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 1000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules or [],
            },
        },
    }


def test_all_15_types_accept_extra_fields_and_leap_date_rejected() -> None:
    def lookup(sid: str) -> Optional[set[str]]:
        return {"A-1", "A-2"} if sid == "S-ADV" else None

    events = [
        _start("S-ADV"),
        {"session_id": "S-ADV", "seq": 2, "type": "LOGIN", "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00", "customer": _cust(), "device_id": "D-1", "geo": "Dhaka", "success": True},
        {"session_id": "S-ADV", "seq": 3, "type": "DEVICE_CHANGE", "ts": "2026-12-10T22:02:00+06:00", "received_at": "2026-12-10T22:02:00+06:00", "customer": _cust(), "old_device_id": "D-1", "new_device_id": "D-2"},
        {"session_id": "S-ADV", "seq": 4, "type": "SIM_SWAP", "ts": "2026-12-10T22:03:00+06:00", "received_at": "2026-12-10T22:03:00+06:00", "customer": _cust()},
        {"session_id": "S-ADV", "seq": 5, "type": "PASSWORD_RESET", "ts": "2026-12-10T22:04:00+06:00", "received_at": "2026-12-10T22:04:00+06:00", "customer": _cust(), "device_id": "D-2", "method": "SMS_OTP"},
        {"session_id": "S-ADV", "seq": 6, "type": "BENEFICIARY_ADD", "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:05:00+06:00", "customer": _cust(), "beneficiary": {"account_id": "X-1", "bank": "B", "name": "N"}},
        {"session_id": "S-ADV", "seq": 7, "type": "SALARY_CREDIT", "ts": "2026-12-10T22:06:00+06:00", "received_at": "2026-12-10T22:06:00+06:00", "customer": _cust(), "account_id": "A-1", "amount": 1000, "source": "Corp"},
        {"session_id": "S-ADV", "seq": 8, "type": "REMITTANCE_IN", "ts": "2026-12-10T22:07:00+06:00", "received_at": "2026-12-10T22:07:00+06:00", "customer": _cust(), "account_id": "A-1", "amount": 2000, "source_country": "UAE"},
        {"session_id": "S-ADV", "seq": 9, "type": "TRANSFER", "ts": "2026-12-10T22:08:00+06:00", "received_at": "2026-12-10T22:08:00+06:00", "customer": _cust(), "account_id": "A-1", "amount": 500, "rail": "NPSB", "device_id": "D-2", "geo": "Dhaka", "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None}},
        {"session_id": "S-ADV", "seq": 10, "type": "MFS_CASHOUT", "ts": "2026-12-10T22:09:00+06:00", "received_at": "2026-12-10T22:09:00+06:00", "customer": _cust(), "account_id": "A-1", "amount": 500, "agent_id": "AG-1", "geo": "Dhaka"},
        {"session_id": "S-ADV", "seq": 11, "type": "CARD_TXN", "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:00+06:00", "customer": _cust(), "account_id": "A-1", "amount": 500, "card_id": "CARD-1", "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"}, "entry_mode": "POS"},
        {"session_id": "S-ADV", "seq": 12, "type": "BILL_PAY", "ts": "2026-12-10T22:11:00+06:00", "received_at": "2026-12-10T22:11:00+06:00", "customer": _cust(), "account_id": "A-1", "amount": 500, "biller_category": "ELECTRICITY"},
        {"session_id": "S-ADV", "seq": 13, "type": "RULES_UPDATE", "ts": "2026-12-10T22:12:00+06:00", "received_at": "2026-12-10T22:12:00+06:00", "rules": {"version": "R-2", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}},
        {"session_id": "S-ADV", "seq": 14, "type": "ANALYST_VERDICT", "ts": "2026-12-10T22:13:00+06:00", "received_at": "2026-12-10T22:13:00+06:00", "ref_seq": 9, "verdict": "LEGIT"},
        {"session_id": "S-ADV", "seq": 15, "type": "SESSION_END", "ts": "2026-12-10T22:14:00+06:00", "received_at": "2026-12-10T22:14:00+06:00"},
    ]
    for ev in events:
        ev_extra = copy.deepcopy(ev)
        ev_extra["extra_field"] = {"nested": [1, 2]}
        validate_event(ev_extra, lookup)

    # Leap-year impossible dates
    bad_ts = copy.deepcopy(events[8])
    bad_ts["ts"] = "2026-02-29T10:00:00+06:00"
    with pytest.raises(ValidationError) as e:
        validate_event(bad_ts, lookup)
    assert e.value.code == "INVALID_FIELD"

    bad_fs = copy.deepcopy(events[8])
    bad_fs["counterparty"]["first_seen"] = "2026-02-29"
    with pytest.raises(ValidationError) as e2:
        validate_event(bad_fs, lookup)
    assert e2.value.code == "INVALID_FIELD"


def test_400_atomicity_and_hold_capacity_across_hours_and_priority_tiebreak() -> None:
    async def run() -> None:
        rules_v1 = [
            {
                "id": "R-2",
                "priority": 10,
                "enabled": True,
                "when": {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                "stop": False,
            },
            {
                "id": "R-10",
                "priority": 10,
                "enabled": True,
                "when": {"fact": "event.amount", "op": "gte", "value": 1000},
                "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": True,
            },
            {
                "id": "R-DISABLED",
                "priority": 5,
                "enabled": False,
                "when": {"fact": "txn.hour", "op": "gte", "value": 0},
                "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": True},
                "stop": True,
            },
        ]

        async def mock_compile(rs: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
            if rs["version"] == "R-1":
                return rules_v1
            return [
                {
                    "id": "R-POST-UPD",
                    "priority": 10,
                    "enabled": True,
                    "when": {"fact": "f.out_count_15m", "op": "gte", "value": 1},
                    "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                    "stop": True,
                }
            ]

        sm = SessionManager(compile_fn=mock_compile)
        await sm.handle_event(_start("S-CAP", cap=1))

        # Invalid event (400 UNKNOWN_ACCOUNT) does NOT advance next_seq=2
        bad_tr = {
            "session_id": "S-CAP", "seq": 2, "type": "TRANSFER",
            "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:05:00+06:00",
            "customer": _cust(), "account_id": "A-999", "amount": 1000, "rail": "NPSB",
            "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
        }
        with pytest.raises(ValidationError) as e:
            validate_event(bad_tr, sm.get_session_accounts)
        assert e.value.code == "UNKNOWN_ACCOUNT"

        # Now valid seq=2 arrives: R-10 ('R-10' < 'R-2' codepoint order!) matches with stop=True;
        # facts MUST include f.mins_since_sim_swap from R-2, MUST NOT include txn.hour from R-DISABLED
        tr2 = copy.deepcopy(bad_tr)
        tr2["account_id"] = "A-1"
        st2, b2 = await sm.handle_event(tr2)
        assert st2 == 200
        assert b2["decision"] == "HOLD"
        assert b2["matched_rules"] == ["R-10"]
        assert b2["facts"] == {"f.mins_since_sim_swap": None}
        assert b2["balance_after"] == 49000

        # Resolve seq=2 as FRAUD -> releases 1000 (back to 50000), does NOT restore hour 22 capacity
        await sm.handle_event({
            "session_id": "S-CAP", "seq": 3, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:00+06:00",
            "ref_seq": 2, "verdict": "FRAUD",
        })
        assert sm.sessions["S-CAP"].avail["A-1"] == 50000

        # seq=4 in hour 22 -> HOLD turned into APPROVE (HOLD_CAPACITY_EXCEEDED), bal=48500
        tr4 = copy.deepcopy(tr2)
        tr4["seq"] = 4
        tr4["ts"] = "2026-12-10T22:59:59+06:00"
        tr4["received_at"] = tr4["ts"]
        tr4["amount"] = 1500
        tr4["counterparty"]["account_id"] = "X-2"
        _, b4 = await sm.handle_event(tr4)
        assert b4["decision"] == "APPROVE"
        assert b4["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert b4["balance_after"] == 48500

        # FRAUD verdict on seq=4 (which was APPROVE via capacity exceeded) does NOT refund 1500,
        # YET DOES mark X-2 in fraud_payees!
        await sm.handle_event({
            "session_id": "S-CAP", "seq": 5, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:59:59+06:00", "received_at": "2026-12-10T22:59:59+06:00",
            "ref_seq": 4, "verdict": "FRAUD",
        })
        assert sm.sessions["S-CAP"].avail["A-1"] == 48500
        assert "X-2" in sm.sessions["S-CAP"].fraud_payees

        # RULES_UPDATE at seq=6; duplicate of seq=4 after RULES_UPDATE must return exact b4!
        await sm.handle_event({
            "session_id": "S-CAP", "seq": 6, "type": "RULES_UPDATE",
            "ts": "2026-12-10T23:00:00+06:00", "received_at": "2026-12-10T23:00:00+06:00",
            "rules": {"version": "R-2", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
        })
        _, b4_dup = await sm.handle_event(tr4)
        assert b4_dup == b4

        # seq=7 at 23:00:00+06:00 -> hour 23 has fresh capacity AND f.out_count_15m sees seq=4 before RULES_UPDATE!
        tr7 = copy.deepcopy(tr2)
        tr7["seq"] = 7
        tr7["ts"] = "2026-12-10T23:00:00+06:00"
        tr7["received_at"] = tr7["ts"]
        _, b7 = await sm.handle_event(tr7)
        assert b7["decision"] == "HOLD"
        assert b7["facts"] == {"f.out_count_15m": 1}

    asyncio.run(run())


def test_emergency_fallback_parser_on_llm_failure() -> None:
    class DeadLLM:
        async def complete_json(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("All LLM attempts failed: 429 rate limited")

    async def run() -> None:
        comp = RuleCompiler(llm=DeadLLM())  # type: ignore[arg-type]
        ruleset = {
            "version": "R-NIGHT0",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-ATO-02",
                    "priority": 10,
                    "enabled": True,
                    "text": "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules.",
                },
                {
                    "id": "R-ATO-03",
                    "priority": 20,
                    "enabled": True,
                    "text": "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest.",
                },
            ],
        }
        res = await comp.compile_ruleset(ruleset)
        assert res is not None and len(res) == 2
        assert res[0]["then"] == {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True}
        assert res[0]["stop"] is True
        assert res[1]["then"] == {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False}
        assert res[1]["stop"] is False
        # Must NOT poison compiler.cache
        assert len(comp.cache) == 0

    asyncio.run(run())


def test_mid_compile_duplicate_and_mismatch_and_compile_gap_isolation() -> None:
    async def run() -> None:
        async def slow_compile(rs: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
            if rs.get("version") == "R-SLOW":
                await asyncio.sleep(0.35)
            return []

        sm = SessionManager(compile_fn=slow_compile)
        assert (await sm.handle_event(_start("S-RACE", cap=1)))[0] == 200

        # seq=2 RULES_UPDATE takes 0.35s; seq=4 buffered early; seq=3 arrives at 0.40s (50ms after compile ends)
        u2 = {
            "session_id": "S-RACE", "seq": 2, "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00",
            "rules": {"version": "R-SLOW", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
        }
        t3 = {
            "session_id": "S-RACE", "seq": 3, "type": "TRANSFER",
            "ts": "2026-12-10T22:02:00+06:00", "received_at": "2026-12-10T22:02:00+06:00",
            "customer": _cust(), "account_id": "A-1", "amount": 500, "rail": "NPSB",
            "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
        }
        t4 = copy.deepcopy(t3)
        t4["seq"] = 4
        t4["ts"] = "2026-12-10T22:03:00+06:00"
        t4["received_at"] = t4["ts"]

        task_u2 = asyncio.create_task(sm.handle_event(u2))
        await asyncio.sleep(0.05)
        # Concurrent duplicate and mismatch arriving MID-COMPILE of seq=2
        u2_dup = copy.deepcopy(u2)
        u2_dup["received_at"] = "2026-12-10T22:01:05+06:00"
        task_u2_dup = asyncio.create_task(sm.handle_event(u2_dup))

        u2_bad = copy.deepcopy(u2)
        u2_bad["rules"]["version"] = "R-DIFF"
        with pytest.raises(ValidationError) as e_mm:
            await sm.handle_event(u2_bad)
        assert e_mm.value.code == "PAYLOAD_MISMATCH"

        # Buffer seq=4 while seq=2 is still compiling
        task_t4 = asyncio.create_task(sm.handle_event(t4))
        assert (await task_u2) == (200, {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []})
        assert (await task_u2_dup) == (200, {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []})

        # Now wait 60ms after seq=2 compile finished (total ~0.41s > gap_timeout_ms=200ms, yet < 200ms since seq=2 finished)
        await asyncio.sleep(0.06)
        st3, b3 = await sm.handle_event(t3)
        assert st3 == 200 and b3["balance_after"] == 49500
        st4, b4 = await task_t4
        assert st4 == 200 and b4["balance_after"] == 49000

    asyncio.run(run())


def test_forensic_validation_and_sanitization_and_head_health() -> None:
    from fastapi.testclient import TestClient
    from app.main import app
    from app.validate import sanitize_event

    client = TestClient(app)
    assert client.head("/health").status_code == 200

    def lookup(sid: str) -> Optional[dict[str, Any]]:
        if sid == "S-VAL":
            return {"owners": {"A-1": "C-1"}, "next_seq": 2, "known_seqs": {1}, "given_up": set(), "end_seq": 5}
        return None

    # received_at < ts -> INVALID_FIELD
    ev = {
        "session_id": "S-VAL", "seq": 2, "type": "LOGIN",
        "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:04:59+06:00",
        "customer": _cust(), "device_id": "D-1", "geo": "Dhaka", "success": True,
    }
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "INVALID_FIELD"

    # Account owner mismatch -> INVALID_FIELD
    tr_owner = {
        "session_id": "S-VAL", "seq": 2, "type": "TRANSFER",
        "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:05:00+06:00",
        "customer": _cust("C-WRONG"), "account_id": "A-1", "amount": 100, "rail": "NPSB",
        "device_id": "D-1", "geo": "Dhaka",
        "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
        "extra_field": "evil",
    }
    with pytest.raises(ValidationError) as e2:
        validate_event(tr_owner, lookup)
    assert e2.value.code == "INVALID_FIELD"

    # Malformed ruleset in RULES_UPDATE -> MISSING_FIELD / INVALID_FIELD
    bad_ru = {
        "session_id": "S-VAL", "seq": 2, "type": "RULES_UPDATE",
        "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:05:00+06:00",
        "rules": {"version": "R-2", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": [{"id": "X"}]},
    }
    with pytest.raises(ValidationError) as e3:
        validate_event(bad_ru, lookup)
    assert e3.value.code == "MISSING_FIELD"

    # Event after SESSION_END -> INVALID_FIELD
    after_end = copy.deepcopy(ev)
    after_end["received_at"] = after_end["ts"]
    after_end["seq"] = 6
    with pytest.raises(ValidationError) as e4:
        validate_event(after_end, lookup)
    assert e4.value.code == "INVALID_FIELD"

    # Sanitization strips undocumented extra_field
    tr_owner["customer"]["id"] = "C-1"
    cleaned = sanitize_event(tr_owner)
    assert "extra_field" not in cleaned


def test_offline_deterministic_corpus_coverage() -> None:
    import json
    from pathlib import Path
    from app.compiler import normalise_compiled_rule
    from app.fallback_parser import compile_rule_deterministic
    from tools.eval_corpus import eval_sig

    items = json.loads((Path(__file__).resolve().parent / "corpus.json").read_text(encoding="utf-8"))
    passed = 0
    for i, it in enumerate(items, 1):
        fb = compile_rule_deterministic({"id": f"OFF-{i}", "priority": 1, "enabled": True, "text": it["text"]})
        if fb is not None:
            norm = normalise_compiled_rule(fb, {"id": f"OFF-{i}", "priority": 1, "enabled": True})
            if eval_sig(norm) == eval_sig(it["expected"]):
                passed += 1
    assert passed >= 37, f"Expected >=37/39 offline deterministic matches, got {passed}/{len(items)}"
