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
    assert len(FEATURE_SPECS) == 49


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
