from __future__ import annotations

import asyncio
import sys
import time
import uuid
from typing import Any

import httpx


def _start_payload(sid: str, rules: list[dict[str, Any]], balance: int = 10000, gap_ms: int = 1500) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": gap_ms,
            "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": balance}],
            "rules": {
                "version": "R-LOAD",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules,
            },
        },
    }


def _transfer_payload(sid: str, seq: int, amount: int = 1000) -> dict[str, Any]:
    sec = seq % 60
    minute = seq // 60
    ts = f"2026-12-10T22:{minute:02d}:{sec:02d}+06:00"
    return {
        "session_id": sid,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": {
            "id": "C-1",
            "segment": "SALARIED",
            "age_band": "26-35",
            "account_age_days": 500,
            "last_active_days": 1,
            "avg_monthly_out": 20000,
            "home_geo": "Dhaka",
        },
        "account_id": "A-1",
        "amount": amount,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": "X-1",
            "bank": "Bank",
            "name": "Merchant",
            "first_seen": None,
        },
    }


async def run_load(base_url: str) -> int:
    base = base_url.rstrip("/")
    latencies: list[float] = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        async def post_timed(payload: dict[str, Any]) -> tuple[int, dict[str, Any], float]:
            t0 = time.monotonic()
            resp = await client.post(f"{base}/decide", json=payload)
            dt = time.monotonic() - t0
            latencies.append(dt)
            return resp.status_code, resp.json(), dt

        # 1. Concurrency test: 30 concurrent TRANSFERs of 1000 on balance 10000 -> 10 APPROVE, 20 INSUFFICIENT_FUNDS
        sid_conc = f"LOAD-CONC-{uuid.uuid4().hex[:6]}"
        r = await client.post(f"{base}/decide", json=_start_payload(sid_conc, [], balance=10000))
        assert r.status_code == 200, f"Start failed: {r.status_code} {r.text}"

        burst = await asyncio.gather(*(post_timed(_transfer_payload(sid_conc, s, 1000)) for s in range(2, 32)))
        approved = sum(1 for st, b, _ in burst if st == 200 and b["decision"] == "APPROVE")
        declined = sum(1 for st, b, _ in burst if st == 200 and b["reason_codes"] == ["INSUFFICIENT_FUNDS"])
        print(f"[Concurrency 30] approved={approved}, insufficient_funds={declined}")
        assert approved == 10 and declined == 20, f"Expected 10/20, got {approved}/{declined}"

        # 2. Concurrent duplicates
        dup_ev = _transfer_payload(sid_conc, 32, 500)
        dups = await asyncio.gather(*(post_timed(dup_ev) for _ in range(5)))
        bodies = [b for _, b, _ in dups]
        assert all(b == bodies[0] for b in bodies), f"Duplicate mismatch: {bodies}"
        print("[Concurrent duplicates] 5 identical bodies OK")

        # 3. 5 parallel isolated nights
        iso_sids = [f"LOAD-ISO-{uuid.uuid4().hex[:6]}-{i}" for i in range(5)]
        await asyncio.gather(
            *(client.post(f"{base}/decide", json=_start_payload(sid, [], balance=(i + 1) * 1000)) for i, sid in enumerate(iso_sids))
        )
        iso_res = await asyncio.gather(
            *(post_timed(_transfer_payload(sid, 2, 1500)) for sid in iso_sids)
        )
        # i=0 (bal 1000) -> INSUFFICIENT_FUNDS; i=1..4 (bal 2000..5000) -> APPROVE
        assert iso_res[0][1]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert all(iso_res[k][1]["decision"] == "APPROVE" for k in range(1, 5))
        print("[5 Parallel Isolated Nights] OK")

        # 4. Multi-gap skip (drop seq 2 and 4, send seq 3 and 5 concurrently)
        sid_gap = f"LOAD-GAP-{uuid.uuid4().hex[:6]}"
        await client.post(f"{base}/decide", json=_start_payload(sid_gap, [], balance=5000, gap_ms=1500))
        t_gap0 = time.monotonic()
        g3, g5 = await asyncio.gather(
            post_timed(_transfer_payload(sid_gap, 3, 500)),
            post_timed(_transfer_payload(sid_gap, 5, 500)),
        )
        gap_dt = time.monotonic() - t_gap0
        assert g3[0] == 200 and g5[0] == 200 and g5[1]["balance_after"] == 4000
        assert gap_dt < 2.2, f"Multi-gap took too long: {gap_dt:.2f}s"
        print(f"[Multi-gap 3 & 5] drained in {gap_dt:.2f}s OK")

        # 5. Burst of 6 simultaneous SESSION_STARTs with 3 distinct uncached rules each
        tag = uuid.uuid4().hex[:4]
        rule_sets = [
            [
                {
                    "id": f"R-B-{i}-1",
                    "priority": 10,
                    "enabled": True,
                    "text": f"If the amount is {1000 + i * 100 + int(tag, 16) % 97} Taka or more, decline it as card testing, and don't check any further rules.",
                },
                {
                    "id": f"R-B-{i}-2",
                    "priority": 20,
                    "enabled": True,
                    "text": f"If the customer's SIM was swapped {30 + i} minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest.",
                },
                {
                    "id": f"R-B-{i}-3",
                    "priority": 30,
                    "enabled": True,
                    "text": f"If the customer failed to log in {2 + (i % 3)} or more times in the 30 minutes before this event, hold it for the analysts as an account takeover, and keep checking the rest.",
                },
            ]
            for i in range(6)
        ]

        t0 = time.monotonic()
        starts = await asyncio.gather(
            *(post_timed(_start_payload(f"BURST-{uuid.uuid4().hex[:6]}-{i}", rule_sets[i], balance=50000)) for i in range(6))
        )
        burst_dt = time.monotonic() - t0
        ok_starts = sum(1 for st, _, _ in starts if st == 200)
        print(f"[LLM Burst 6x3 rules] ok={ok_starts}/6 in {burst_dt:.2f}s")
        for idx, (st, b, dt) in enumerate(starts):
            if st != 200:
                print(f"  burst[{idx}] -> {st} {b} ({dt:.2f}s)")
        assert ok_starts == 6, f"Only {ok_starts}/6 succeeded"

    latencies.sort()
    p99 = latencies[int(0.99 * (len(latencies) - 1))]
    print(f"[Latency] count={len(latencies)} max={latencies[-1]:.3f}s p99={p99:.3f}s")
    assert latencies[-1] < 8.0, f"Exceeded 8s limit: {latencies[-1]:.3f}s"
    print("ALL LOAD & BURST CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    raise SystemExit(asyncio.run(run_load(url)))
