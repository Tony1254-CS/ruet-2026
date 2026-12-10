from __future__ import annotations

import asyncio
from typing import Any, Optional

from app.features import FEATURE_SPECS, compute_feature, parse_ts_epoch
from app.session import SessionManager


def _cust(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def _ev(etype: str, seq: int, ts: str, **extra: Any) -> dict[str, Any]:
    d = {
        "session_id": "S",
        "seq": seq,
        "type": etype,
        "ts": ts,
        "received_at": ts,
        "customer": _cust(extra.pop("cid", "C-1")),
    }
    d.update(extra)
    return d


def test_boundary_inclusive_windows_and_empty_defaults() -> None:
    # Exact boundary: t_now = 22:30:00, window = 30m -> 22:00:00 IS included, 21:59:59 is NOT
    h = [
        (parse_ts_epoch("2026-12-10T21:59:59+06:00"), _ev("TRANSFER", 2, "2026-12-10T21:59:59+06:00", account_id="A-1", amount=100, rail="NPSB", device_id="D-1", geo="Dhaka", counterparty={"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None})),
        (parse_ts_epoch("2026-12-10T22:00:00+06:00"), _ev("TRANSFER", 3, "2026-12-10T22:00:00+06:00", account_id="A-1", amount=200, rail="NPSB", device_id="D-1", geo="Dhaka", counterparty={"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None})),
        (parse_ts_epoch("2026-12-10T22:30:00+06:00"), _ev("BILL_PAY", 4, "2026-12-10T22:30:00+06:00", account_id="A-1", amount=50, biller_category="GAS")),
    ]
    cur = _ev("TRANSFER", 5, "2026-12-10T22:30:00+06:00", account_id="A-1", amount=500, rail="NPSB", device_id="D-1", geo="Dhaka", counterparty={"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None})
    t_now = parse_ts_epoch(cur["ts"])

    assert compute_feature("f.out_count_30m", cur, t_now, h) == 2
    assert compute_feature("f.out_sum_30m", cur, t_now, h) == 250
    assert compute_feature("f.out_sum_30m_inc", cur, t_now, h) == 750

    # Missing key on current event -> None even for 0-default features
    login_cur = _ev("LOGIN", 6, "2026-12-10T22:30:00+06:00", device_id="D-1", geo="Dhaka", success=True)
    assert compute_feature("f.out_count_30m", login_cur, t_now, h) is None

    # Empty defaults check: 0 vs None
    empty_h: list[tuple[int, dict[str, Any]]] = []
    assert compute_feature("f.card_max_30m", _ev("CARD_TXN", 2, "2026-12-10T22:30:00+06:00", account_id="A-1", amount=10, card_id="C1", merchant={"id": "M", "category": "G", "country": "BD"}, entry_mode="POS"), t_now, empty_h) is None
    assert compute_feature("f.cash_max_45m", cur, t_now, empty_h) is None
    assert compute_feature("f.tr_max_60m", cur, t_now, empty_h) is None
    assert compute_feature("f.failed_25m", cur, t_now, empty_h) == 0


def test_remaining_features_include_current_and_distinct() -> None:
    h = [
        (parse_ts_epoch("2026-12-10T22:00:00+06:00"), _ev("MFS_CASHOUT", 2, "2026-12-10T22:00:00+06:00", account_id="A-1", amount=1000, agent_id="AG-1", geo="Dhaka")),
        (parse_ts_epoch("2026-12-10T22:10:00+06:00"), _ev("TRANSFER", 3, "2026-12-10T22:10:00+06:00", cid="C-2", account_id="A-2", amount=2000, rail="NPSB", device_id="D-SHARED", geo="Dhaka", counterparty={"account_id": "X-MULE", "bank": "B", "name": "N", "first_seen": None})),
        (parse_ts_epoch("2026-12-10T22:20:00+06:00"), _ev("LOGIN", 4, "2026-12-10T22:20:00+06:00", cid="C-3", device_id="D-SHARED", geo="Dhaka", success=False)),
    ]
    t_now = parse_ts_epoch("2026-12-10T22:25:00+06:00")

    mfs_cur = _ev("MFS_CASHOUT", 5, "2026-12-10T22:25:00+06:00", account_id="A-1", amount=500, agent_id="AG-2", geo="Dhaka")
    assert compute_feature("f.agents_90m", mfs_cur, t_now, h) == 2

    tr_cur = _ev("TRANSFER", 5, "2026-12-10T22:25:00+06:00", cid="C-1", account_id="A-1", amount=3000, rail="NPSB", device_id="D-SHARED", geo="Dhaka", counterparty={"account_id": "X-MULE", "bank": "B", "name": "N", "first_seen": None})
    assert compute_feature("f.senders_15m", tr_cur, t_now, h) == 2  # A-2 (15m ago) + A-1 (current)
    assert compute_feature("f.cp_senders_30m", tr_cur, t_now, h) == 2
    assert compute_feature("f.dev_people_60m", tr_cur, t_now, h) == 2  # C-2 and C-3 (current excluded)
    assert compute_feature("f.dev_fail_30m", tr_cur, t_now, h) == 1
    assert compute_feature("f.payers_60m", tr_cur, t_now, h) == 1
    assert compute_feature("f.senders_to_cp_60m", tr_cur, t_now, h) == 2
    assert compute_feature("f.out_cnt_60m", tr_cur, t_now, h) == 1
    assert compute_feature("f.out_count_10m", tr_cur, t_now, h) == 0
    assert compute_feature("f.out_count_25m", tr_cur, t_now, h) == 1
    assert compute_feature("f.out_sum_15m", tr_cur, t_now, h) == 0
    assert compute_feature("f.out_sum_60m", tr_cur, t_now, h) == 1000
    assert compute_feature("f.out_sum_90m", tr_cur, t_now, h) == 1000
    assert compute_feature("f.out_new_sum_90m", tr_cur, t_now, h) == 0
    assert compute_feature("f.cust_amt_60m", tr_cur, t_now, h) == 0
    assert len(FEATURE_SPECS) == 49


def test_analyst_verdict_fraud_marks_payee_even_on_approved_transfer() -> None:
    async def run() -> None:
        async def ok_compile(_: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
            return [{
                "id": "R-CF",
                "priority": 10,
                "enabled": True,
                "when": {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": True,
            }]

        sm = SessionManager(compile_fn=ok_compile)
        start = {
            "session_id": "S-CF",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 150,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            },
        }
        await sm.handle_event(start)
        t2 = _ev("TRANSFER", 2, "2026-12-10T22:01:00+06:00", account_id="A-1", amount=1000, rail="NPSB", device_id="D-1", geo="Dhaka", counterparty={"account_id": "X-BAD", "bank": "B", "name": "N", "first_seen": None})
        t2["session_id"] = "S-CF"
        _, b2 = await sm.handle_event(t2)
        assert b2["decision"] == "APPROVE"
        assert b2["facts"]["counterparty.confirmed_fraud"] is False

        v3 = {
            "session_id": "S-CF", "seq": 3, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:02:00+06:00", "received_at": "2026-12-10T22:02:00+06:00",
            "ref_seq": 2, "verdict": "FRAUD",
        }
        await sm.handle_event(v3)
        # Balance unchanged (it was APPROVE, not HOLD), yet payee X-BAD is now confirmed_fraud!
        assert sm.sessions["S-CF"].avail["A-1"] == 9000

        t4 = _ev("TRANSFER", 4, "2026-12-10T22:03:00+06:00", account_id="A-1", amount=500, rail="NPSB", device_id="D-1", geo="Dhaka", counterparty={"account_id": "X-BAD", "bank": "B", "name": "N", "first_seen": None})
        t4["session_id"] = "S-CF"
        _, b4 = await sm.handle_event(t4)
        assert b4["decision"] == "DECLINE"
        assert b4["reason_codes"] == ["MULE_ACTIVITY"]
        assert b4["facts"]["counterparty.confirmed_fraud"] is True

    asyncio.run(run())


def test_multi_gap_concurrent_drain_fast() -> None:
    import time

    async def run() -> None:
        async def ok_compile(_: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
            return []

        sm = SessionManager(compile_fn=ok_compile)
        start = {
            "session_id": "S-MG",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 300,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            },
        }
        await sm.handle_event(start)

        seqs = [3, 5, 7, 9, 11]
        events = []
        for s in seqs:
            ev = _ev(
                "TRANSFER",
                s,
                f"2026-12-10T22:{s:02d}:00+06:00",
                account_id="A-1",
                amount=100,
                rail="NPSB",
                device_id="D-1",
                geo="Dhaka",
                counterparty={"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
            )
            ev["session_id"] = "S-MG"
            events.append(ev)

        t0 = time.monotonic()
        results = await asyncio.gather(*(sm.handle_event(ev) for ev in events))
        elapsed = time.monotonic() - t0
        assert all(st == 200 and body["decision"] == "APPROVE" for st, body in results)
        assert elapsed < 0.8, f"Multi-gap cascaded too slowly: {elapsed:.2f}s"
        assert sm.sessions["S-MG"].given_up == {2, 4, 6, 8, 10}

    asyncio.run(run())


def test_real_gap_timeout_and_session_start_422() -> None:
    async def run() -> None:
        async def fail_compile(_: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
            return None

        sm = SessionManager(compile_fn=fail_compile)
        start = {
            "session_id": "S-422",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 1,
                "gap_timeout_ms": 120,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}],
                "rules": {"version": "R-1", "default": {"decision": "HOLD", "reason": "NONE"}, "rules": []},
            },
        }
        assert await sm.handle_event(start) == (422, {"error": "COMPILATION_FAILED"})
        # Duplicate gets 422
        assert await sm.handle_event(start) == (422, {"error": "COMPILATION_FAILED"})

        # Skip seq=2, send seq=3 -> waits ~120ms and falls back to default HOLD
        tr3 = _ev("TRANSFER", 3, "2026-12-10T22:02:00+06:00", account_id="A-1", amount=100, rail="NPSB", device_id="D-1", geo="Dhaka", counterparty={"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None})
        tr3["session_id"] = "S-422"
        st, body = await sm.handle_event(tr3)
        assert st == 200
        assert body["decision"] == "HOLD"
        assert body["facts"] == {}
        assert 2 in sm.sessions["S-422"].given_up

    asyncio.run(run())
