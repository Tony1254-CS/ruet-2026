from __future__ import annotations

import asyncio
import copy
import json
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from app.compiler import normalise_compiled_rule, semantic_signature
from app.engine import combine
from app.evaluator import eval_condition
from app.features import FEATURE_SPECS, compute_builtin, compute_feature
from app.main import app, session_manager
from app.session import SessionManager
from app.validate import ValidationError, validate_event


def _base_customer() -> dict[str, Any]:
    return {
        "id": "C-1",
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 1,
        "avg_monthly_out": 10000,
        "home_geo": "Dhaka",
    }


def _session_start(
    sid: str = "S-TEST",
    rules: Optional[list[dict[str, Any]]] = None,
    cap: int = 2,
    gap_ms: int = 200,
    balances: Optional[dict[str, int]] = None,
) -> dict[str, Any]:
    bals = balances or {"A-1": 50000, "A-2": 10000}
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
            "gap_timeout_ms": gap_ms,
            "accounts": [
                {"account_id": aid, "customer_id": f"C-{i+1}", "balance": bal}
                for i, (aid, bal) in enumerate(bals.items())
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules or [],
            },
        },
    }


def _transfer(
    sid: str = "S-TEST",
    seq: int = 2,
    ts: str = "2026-12-10T22:05:00+06:00",
    acct: str = "A-1",
    cid: str = "C-1",
    amount: int = 1000,
    rail: str = "NPSB",
    cp_id: str = "X-99",
    first_seen: Optional[str] = None,
    geo: str = "Dhaka",
    device_id: str = "D-1",
    memo: Optional[str] = None,
) -> dict[str, Any]:
    cust = _base_customer()
    cust["id"] = cid
    ev: dict[str, Any] = {
        "session_id": sid,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": cust,
        "account_id": acct,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_id,
            "bank": "Test Bank",
            "name": "Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


# 1. Validation tests
def test_validation_errors() -> None:
    def lookup(sid: str) -> Optional[set[str]]:
        return {"A-1", "A-2"} if sid == "S-OK" else None

    # MISSING_FIELD
    ev = _transfer(sid="S-OK")
    del ev["amount"]
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "MISSING_FIELD"

    # Null required field -> MISSING_FIELD
    ev = _transfer(sid="S-OK")
    ev["device_id"] = None
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "MISSING_FIELD"

    # Non-positive amount -> INVALID_FIELD
    ev = _transfer(sid="S-OK", amount=0)
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "INVALID_FIELD"

    # Float amount -> INVALID_FIELD
    ev = _transfer(sid="S-OK")
    ev["amount"] = 1000.0
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "INVALID_FIELD"

    # Bool seq -> INVALID_FIELD
    ev = _transfer(sid="S-OK")
    ev["seq"] = True
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "INVALID_FIELD"

    # Bad timestamp -> INVALID_FIELD
    ev = _transfer(sid="S-OK", ts="2026-12-10T22:05:00Z")
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "INVALID_FIELD"

    # UNKNOWN_TYPE
    ev = _transfer(sid="S-OK")
    ev["type"] = "WIRE_FOO"
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "UNKNOWN_TYPE"

    # UNKNOWN_SESSION
    ev = _transfer(sid="S-NOPE")
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "UNKNOWN_SESSION"

    # UNKNOWN_ACCOUNT
    ev = _transfer(sid="S-OK", acct="A-999")
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "UNKNOWN_ACCOUNT"

    # INTERNAL transfer unknown counterparty
    ev = _transfer(sid="S-OK", rail="INTERNAL", cp_id="X-99")
    with pytest.raises(ValidationError) as e:
        validate_event(ev, lookup)
    assert e.value.code == "UNKNOWN_ACCOUNT"


def test_http_malformed_json() -> None:
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    r = client.post("/decide", content=b"{bad", headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json() == {"error": "MALFORMED_JSON"}

    r = client.post("/decide", content=b"[1,2]", headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json() == {"error": "MALFORMED_JSON"}

    r = client.post("/decide", content=b'{"a": NaN}', headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json() == {"error": "MALFORMED_JSON"}


# 2. Evaluator strict types & operators
def test_evaluator_strict_types_and_ops() -> None:
    ev = _transfer(memo="Gift Bonus বাংলা")
    facts = {"counterparty.is_new": True, "f.out_count_10m": 0}

    # Boolean is NOT a number
    assert eval_condition({"fact": "counterparty.is_new", "op": "eq", "value": 1}, ev, facts) is False
    assert eval_condition({"fact": "counterparty.is_new", "op": "neq", "value": 1}, ev, facts) is False
    assert eval_condition({"fact": "counterparty.is_new", "op": "gt", "value": 0}, ev, facts) is False
    assert eval_condition({"fact": "counterparty.is_new", "op": "eq", "value": True}, ev, facts) is True

    # Missing facts fail every operator except is_missing; not(missing op) -> True
    assert eval_condition({"fact": "event.card_id", "op": "neq", "value": "C-1"}, ev, facts) is False
    assert eval_condition({"fact": "event.card_id", "op": "not_in", "value": ["C-1"]}, ev, facts) is False
    assert eval_condition({"fact": "event.card_id", "op": "is_missing"}, ev, facts) is True
    assert eval_condition({"not": {"fact": "event.card_id", "op": "neq", "value": "C-1"}}, ev, facts) is True

    # Empty string is present
    ev_empty = _transfer(memo="")
    assert eval_condition({"fact": "event.memo", "op": "is_missing"}, ev_empty, facts) is False
    assert eval_condition({"fact": "event.memo", "op": "contains_any", "value": [""]}, ev_empty, facts) is True
    assert eval_condition({"fact": "event.memo", "op": "contains_any", "value": []}, ev_empty, facts) is False

    # contains_any NFC + lower
    assert eval_condition({"fact": "event.memo", "op": "contains_any", "value": ["BONUS"]}, ev, facts) is True
    assert eval_condition({"fact": "event.memo", "op": "contains_any", "value": ["বাংলা"]}, ev, facts) is True

    # in / not_in
    assert eval_condition({"fact": "event.rail", "op": "in", "value": []}, ev, facts) is False
    assert eval_condition({"fact": "event.rail", "op": "not_in", "value": []}, ev, facts) is True

    # Large >32-bit int
    big = 10_000_000_000
    ev_big = _transfer(amount=big)
    assert eval_condition({"fact": "event.amount", "op": "gte", "value": 5_000_000_000}, ev_big, facts) is True

    # Empty all/any
    assert eval_condition({"all": []}, ev, facts) is True
    assert eval_condition({"any": []}, ev, facts) is False


# 3. Features & built-ins
def test_all_features_and_builtins() -> None:
    # Build rich history
    h: list[tuple[int, dict[str, Any]]] = []

    def add(ev: dict[str, Any]) -> None:
        from app.features import parse_ts_epoch
        h.append((parse_ts_epoch(ev["ts"]), ev))

    cust = _base_customer()
    add({
        "session_id": "S", "seq": 2, "type": "SIM_SWAP",
        "ts": "2026-12-10T22:00:00+06:00", "received_at": "2026-12-10T22:00:00+06:00",
        "customer": cust,
    })
    add({
        "session_id": "S", "seq": 3, "type": "DEVICE_CHANGE",
        "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:05:00+06:00",
        "customer": cust, "old_device_id": "D-0", "new_device_id": "D-NEW",
    })
    add({
        "session_id": "S", "seq": 4, "type": "PASSWORD_RESET",
        "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:00+06:00",
        "customer": cust, "device_id": "D-NEW", "method": "CALL_CENTER",
    })
    add({
        "session_id": "S", "seq": 5, "type": "LOGIN",
        "ts": "2026-12-10T22:15:00+06:00", "received_at": "2026-12-10T22:15:00+06:00",
        "customer": cust, "device_id": "D-NEW", "geo": "Dhaka", "success": False,
    })
    add({
        "session_id": "S", "seq": 6, "type": "LOGIN",
        "ts": "2026-12-10T22:20:00+06:00", "received_at": "2026-12-10T22:20:00+06:00",
        "customer": cust, "device_id": "D-2", "geo": "Dhaka", "success": True,
    })
    add({
        "session_id": "S", "seq": 7, "type": "BENEFICIARY_ADD",
        "ts": "2026-12-10T22:25:00+06:00", "received_at": "2026-12-10T22:25:00+06:00",
        "customer": cust, "beneficiary": {"account_id": "X-99", "bank": "B", "name": "N"},
    })
    add(_transfer(sid="S", seq=8, ts="2026-12-10T22:30:00+06:00", amount=12000, cp_id="X-99", first_seen=None, device_id="D-NEW", memo="m1"))
    add({
        "session_id": "S", "seq": 9, "type": "MFS_CASHOUT",
        "ts": "2026-12-10T22:35:00+06:00", "received_at": "2026-12-10T22:35:00+06:00",
        "customer": cust, "account_id": "A-1", "amount": 5000, "agent_id": "AG-1", "geo": "Dhaka", "memo": "cash1",
    })
    add({
        "session_id": "S", "seq": 10, "type": "CARD_TXN",
        "ts": "2026-12-10T22:40:00+06:00", "received_at": "2026-12-10T22:40:00+06:00",
        "customer": cust, "account_id": "A-1", "amount": 50, "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"}, "entry_mode": "ONLINE",
    })
    add({
        "session_id": "S", "seq": 11, "type": "BILL_PAY",
        "ts": "2026-12-10T22:45:00+06:00", "received_at": "2026-12-10T22:45:00+06:00",
        "customer": cust, "account_id": "A-1", "amount": 300, "biller_category": "ELECTRICITY",
    })

    cur_tr = _transfer(sid="S", seq=12, ts="2026-12-10T22:50:00+06:00", amount=2000, cp_id="X-99", first_seen="2026-12-01", device_id="D-NEW", geo="Chattogram")
    from app.features import parse_ts_epoch
    t_now = parse_ts_epoch(cur_tr["ts"])

    assert compute_feature("f.mins_since_sim_swap", cur_tr, t_now, h) == 50
    assert compute_feature("f.mins_since_device_change", cur_tr, t_now, h) == 45
    assert compute_feature("f.mins_since_reset", cur_tr, t_now, h) == 40
    assert compute_feature("f.mins_since_fail", cur_tr, t_now, h) == 35
    assert compute_feature("f.mins_since_login", cur_tr, t_now, h) == 30
    assert compute_feature("f.mins_since_out", cur_tr, t_now, h) == 5
    assert compute_feature("f.new_device", cur_tr, t_now, h) == "D-NEW"
    assert compute_feature("f.last_reset_method", cur_tr, t_now, h) == "CALL_CENTER"
    assert compute_feature("f.last_memo", cur_tr, t_now, h) == "m1"
    assert compute_feature("f.last_out_memo", cur_tr, t_now, h) == "cash1"
    assert compute_feature("f.out_count_15m", cur_tr, t_now, h) == 3  # seq 9,10,11 (15m=22:35..22:50 inclusive)
    assert compute_feature("f.out_count_20m", cur_tr, t_now, h) == 4  # seq 8,9,10,11
    assert compute_feature("f.out_sum_30m", cur_tr, t_now, h) == 17350
    assert compute_feature("f.out_sum_30m_inc", cur_tr, t_now, h) == 19350
    assert compute_feature("f.out_new_sum_90m", cur_tr, t_now, h) == 12000
    assert compute_feature("f.tr_max_60m", cur_tr, t_now, h) == 12000
    assert compute_feature("f.bills_20m", cur_tr, t_now, h) == 1
    assert compute_feature("f.cashouts_10m", cur_tr, t_now, h) == 0
    assert compute_feature("f.cash_count_60m", cur_tr, t_now, h) == 1
    assert compute_feature("f.cash_max_45m", cur_tr, t_now, h) == 5000
    assert compute_feature("f.dev_big_60m", cur_tr, t_now, h) == 1
    assert compute_feature("f.dev_fail_30m", cur_tr, t_now, h) == 0  # seq 5 was at 22:15 (35m ago)
    assert compute_feature("f.failed_logins_45m", cur_tr, t_now, h) == 1
    assert compute_feature("f.devices_60m", cur_tr, t_now, h) == 2
    assert compute_feature("f.senders_to_cp_60m", cur_tr, t_now, h) == 1  # A-1 (earlier + current same)
    assert compute_feature("f.payers_60m", cur_tr, t_now, h) == 1
    assert compute_feature("f.cust_amt_60m", cur_tr, t_now, h) == 12000

    # Built-ins
    assert compute_builtin("account.balance", cur_tr, 32650, h, {"X-99"}) == 32650
    assert compute_builtin("txn.hour", cur_tr, 32650, h, {"X-99"}) == 22
    assert compute_builtin("txn.geo_is_home", cur_tr, 32650, h, {"X-99"}) is False
    assert compute_builtin("txn.amount_pct_of_monthly_avg", cur_tr, 32650, h, {"X-99"}) == 20
    assert compute_builtin("counterparty.is_new", cur_tr, 32650, h, {"X-99"}) is False
    assert compute_builtin("counterparty.first_seen_days", cur_tr, 32650, h, {"X-99"}) == 9
    assert compute_builtin("counterparty.confirmed_fraud", cur_tr, 32650, h, {"X-99"}) is True
    assert compute_builtin("counterparty.mins_since_beneficiary_add", cur_tr, 32650, h, {"X-99"}) == 25

    # Card features on a CARD_TXN
    cur_card = {
        "session_id": "S", "seq": 13, "type": "CARD_TXN",
        "ts": "2026-12-10T22:50:00+06:00", "received_at": "2026-12-10T22:50:00+06:00",
        "customer": cust, "account_id": "A-1", "amount": 500, "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"}, "entry_mode": "POS",
    }
    assert compute_feature("f.card_cnt_5m", cur_card, t_now, h) == 0
    assert compute_feature("f.card_count_10m", cur_card, t_now, h) == 1
    assert compute_feature("f.small_card_10m", cur_card, t_now, h) == 1
    assert compute_feature("f.card_max_30m", cur_card, t_now, h) == 50
    assert compute_feature("f.card_max_120m", cur_card, t_now, h) == 500

    # Ensure every spec in FEATURE_SPECS is runnable without error
    for fname in FEATURE_SPECS:
        compute_feature(fname, cur_tr, t_now, h)


# 4. Engine pipeline, capacity, freeze, internal transfer, verdict, OOO, duplicates, 422
def test_session_pipeline_ooo_gap_duplicates_verdicts() -> None:
    async def run() -> None:
        compiled_hold_rule = [{
            "id": "R-HOLD",
            "priority": 10,
            "enabled": True,
            "when": {"fact": "event.amount", "op": "gte", "value": 5000},
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": False,
        }, {
            "id": "R-FREEZE",
            "priority": 20,
            "enabled": True,
            "when": {"fact": "event.amount", "op": "gte", "value": 20000},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True},
            "stop": True,
        }]

        async def mock_compile(ruleset: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
            if ruleset.get("version") == "BAD":
                return None
            return compiled_hold_rule

        sm = SessionManager(compile_fn=mock_compile)

        # 1. Start session (cap=1/hr, gap=150ms)
        st, body = await sm.handle_event(_session_start("S-1", cap=1, gap_ms=150, balances={"A-1": 50000, "A-2": 1000}))
        assert (st, body["decision"]) == (200, "ACK")

        # 2. OOO: seq=3 arrives before seq=2 (INTERNAL transfer of 5000 -> HOLD, A-1: 45000, A-2 still 1000)
        t3 = _transfer("S-1", seq=3, ts="2026-12-10T22:02:00+06:00", acct="A-1", amount=5000, rail="INTERNAL", cp_id="A-2")
        t2 = _transfer("S-1", seq=2, ts="2026-12-10T22:01:00+06:00", acct="A-1", amount=1000)

        task3 = asyncio.create_task(sm.handle_event(t3))
        await asyncio.sleep(0.03)
        assert not task3.done()
        r2 = await sm.handle_event(t2)
        r3 = await task3
        assert r2[1]["decision"] == "APPROVE"
        assert r2[1]["balance_after"] == 49000
        assert r3[1]["decision"] == "HOLD"
        assert r3[1]["balance_after"] == 44000
        assert sm.sessions["S-1"].avail["A-2"] == 1000

        # 3. Duplicate seq=3 with different received_at -> exact same response
        t3_dup = copy.deepcopy(t3)
        t3_dup["received_at"] = "2026-12-10T22:02:55+06:00"
        assert await sm.handle_event(t3_dup) == r3

        # 4. Payload mismatch on seq=3 -> 409 PAYLOAD_MISMATCH
        t3_bad = copy.deepcopy(t3)
        t3_bad["amount"] = 5001
        with pytest.raises(ValidationError) as e:
            await sm.handle_event(t3_bad)
        assert e.value.code == "PAYLOAD_MISMATCH"

        # 5. Hold capacity exceeded in same hour (seq=4 amount 6000 -> HOLD turned APPROVE)
        t4 = _transfer("S-1", seq=4, ts="2026-12-10T22:10:00+06:00", acct="A-1", amount=6000)
        r4 = await sm.handle_event(t4)
        assert r4[1]["decision"] == "APPROVE"
        assert r4[1]["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert r4[1]["matched_rules"] == ["R-HOLD"]
        assert r4[1]["balance_after"] == 38000

        # 6. ANALYST_VERDICT LEGIT on seq=3 -> credits A-2!
        v5 = {
            "session_id": "S-1", "seq": 5, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:12:00+06:00", "received_at": "2026-12-10T22:12:00+06:00",
            "ref_seq": 3, "verdict": "LEGIT",
        }
        assert (await sm.handle_event(v5)) == (200, {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []})
        assert sm.sessions["S-1"].avail["A-2"] == 6000

        # 7. Gap timeout: skip seq=6, send seq=7 (BAD RULES_UPDATE -> 422), then late seq=6 -> STALE_SEQ
        u7 = {
            "session_id": "S-1", "seq": 7, "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:15:00+06:00", "received_at": "2026-12-10T22:15:00+06:00",
            "rules": {"version": "BAD", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
        }
        r7 = await sm.handle_event(u7)
        assert r7 == (422, {"error": "COMPILATION_FAILED"})
        # Duplicate of 422 returns 422
        assert await sm.handle_event(u7) == (422, {"error": "COMPILATION_FAILED"})

        # Late seq=6 -> STALE_SEQ
        t6 = _transfer("S-1", seq=6, ts="2026-12-10T22:13:00+06:00", acct="A-1", amount=100)
        with pytest.raises(ValidationError) as e:
            await sm.handle_event(t6)
        assert e.value.code == "STALE_SEQ"

        # 8. Freeze rule triggers and blocks later money-out, but allows money-in
        t8 = _transfer("S-1", seq=8, ts="2026-12-10T22:16:00+06:00", acct="A-1", amount=25000)
        r8 = await sm.handle_event(t8)
        assert r8[1]["decision"] == "DECLINE"
        assert r8[1]["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

        t9 = _transfer("S-1", seq=9, ts="2026-12-10T22:17:00+06:00", acct="A-1", amount=100)
        r9 = await sm.handle_event(t9)
        assert r9[1]["decision"] == "DECLINE"
        assert r9[1]["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert "facts" not in r9[1]

        s10 = {
            "session_id": "S-1", "seq": 10, "type": "SALARY_CREDIT",
            "ts": "2026-12-10T22:18:00+06:00", "received_at": "2026-12-10T22:18:00+06:00",
            "customer": _base_customer(), "account_id": "A-1", "amount": 5000, "source": "ACME",
        }
        r10 = await sm.handle_event(s10)
        assert r10[1]["decision"] == "APPROVE"
        assert r10[1]["balance_after"] == 43000

    asyncio.run(run())


def test_combine_and_compiler_normalise() -> None:
    m = [
        {"id": "R1", "then": {"decision": "HOLD", "reason": "NONE", "freeze": False}},
        {"id": "R2", "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": True}},
        {"id": "R3", "then": {"decision": "APPROVE", "reason": "CARD_TESTING", "freeze": False}},
    ]
    dec, reasons = combine(m, {"decision": "APPROVE", "reason": "NONE"})
    assert dec == "DECLINE"
    assert reasons == ["CARD_TESTING"]

    norm = normalise_compiled_rule(
        {
            "when": {"fact": "f.unknown_score", "op": "gt", "value": 10},
            "then": {"decision": "APPROVE", "reason": "NONE", "freeze": True},
            "stop": False,
        },
        {"id": "R-X", "priority": 1, "enabled": True},
    )
    assert norm["when"]["fact"] == "x.undefined"
    assert norm["then"]["freeze"] is False

    # Semantic signature ignores child order in all/any
    a = normalise_compiled_rule(
        {"when": {"all": [{"fact": "event.amount", "op": "gt", "value": 1}, {"fact": "txn.hour", "op": "lt", "value": 5}]}, "then": {"decision": "HOLD", "reason": "NONE", "freeze": False}, "stop": False},
        {"id": "R", "priority": 1, "enabled": True},
    )
    b = normalise_compiled_rule(
        {"when": {"all": [{"fact": "txn.hour", "op": "lt", "value": 5}, {"fact": "event.amount", "op": "gt", "value": 1}]}, "then": {"decision": "HOLD", "reason": "NONE", "freeze": False}, "stop": False},
        {"id": "R", "priority": 1, "enabled": True},
    )
    assert semantic_signature(a) == semantic_signature(b)


def test_batch_compile_and_fallback_single_retry() -> None:
    from app.compiler import RuleCompiler

    class FakeLLM:
        def __init__(self) -> None:
            self.calls: list[int] = []

        async def complete_json(self, system_prompt: str, user_prompt: str, deadline: float, preferred_pair_idx: int = 0, max_tokens: int = 1100):
            from app.llm import LLMResult
            # First call is batch of 2 rules: intentionally omit R2 so single-rule fallback runs
            n_rules = user_prompt.count("<RULE ")
            self.calls.append(n_rules)
            if n_rules == 2:
                content = json.dumps({
                    "rules": [{
                        "id": "R1",
                        "when": {"fact": "event.amount", "op": "gte", "value": 5000},
                        "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
                        "stop": False,
                    }]
                })
            else:
                content = json.dumps({
                    "rules": [{
                        "id": "R2",
                        "when": {"fact": "txn.hour", "op": "lte", "value": 4},
                        "then": {"decision": "DECLINE", "reason": "DORMANT_REACTIVATION", "freeze": True},
                        "stop": True,
                    }]
                })
            return LLMResult(content=content, model="fake", key_label="key#1", latency_ms=10, prompt_tokens=100)

    async def run() -> None:
        fake = FakeLLM()
        comp = RuleCompiler(llm=fake)  # type: ignore[arg-type]
        ruleset = {
            "version": "R-BATCH",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {"id": "R1", "priority": 10, "enabled": True, "text": "text one"},
                {"id": "R2", "priority": 20, "enabled": True, "text": "text two"},
            ],
        }
        res = await comp.compile_ruleset(ruleset)
        assert res is not None and len(res) == 2
        assert res[0]["id"] == "R1" and res[0]["when"]["fact"] == "event.amount"
        assert res[1]["id"] == "R2" and res[1]["then"]["freeze"] is True
        assert fake.calls == [2, 1]
        # Second call hits cache with zero LLM calls
        res2 = await comp.compile_ruleset(ruleset)
        assert res2 is not None and fake.calls == [2, 1]

    asyncio.run(run())


def test_self_healing_aliases_and_disabled_skip() -> None:
    from app.compiler import RuleCompiler

    # Alias slips & fuzzy reason typo healing
    healed = normalise_compiled_rule(
        {
            "when": {
                "all": [
                    {"fact": "event.amount_pct_of_monthly_avg", "op": "gte", "value": 200},
                    {"fact": "f.failed_logins_25m", "op": "gte", "value": 3},
                    {"fact": "f.cp_senders_60m", "op": "gte", "value": 4},
                    {"fact": "f.unlisted_risk_score", "op": "gt", "value": 90},
                ]
            },
            "decision": "DECLINE",
            "reason": "MILE_ACTIVITY",
            "freeze": True,
            "stop": "true",
        },
        {"id": "R-HEAL", "priority": 1, "enabled": True},
    )
    facts = [c["fact"] for c in healed["when"]["all"]]
    assert facts == [
        "txn.amount_pct_of_monthly_avg",
        "f.failed_25m",
        "f.senders_to_cp_60m",
        "x.undefined",
    ]
    assert healed["then"] == {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True}
    assert healed["stop"] is True

    # Disabled rules do not hit LLM
    class BombLLM:
        async def complete_json(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Disabled rule should not invoke LLM")

    async def run_disabled() -> None:
        comp = RuleCompiler(llm=BombLLM())  # type: ignore[arg-type]
        res = await comp.compile_ruleset({
            "version": "R-DIS",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [{"id": "R-OFF", "priority": 1, "enabled": False, "text": "anything"}],
        })
        assert res is not None and len(res) == 1 and res[0]["enabled"] is False

    asyncio.run(run_disabled())

    # SESSION_START seq != 1 rejected
    with pytest.raises(ValidationError) as e:
        validate_event({**_session_start(), "seq": 2}, lambda _: None)
    assert e.value.code == "INVALID_FIELD"
