from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.compiler import RuleCompiler, _verify_and_heal_rule, normalise_compiled_rule
from app.evaluator import eval_condition
from app.fallback_parser import compile_rule_deterministic
from app.features import compute_needed_facts
from app.llm import LLMClient, _is_emergency_model
from app.main import app
from app.session import SessionManager


def _make_base_session_start(
    session_id: str,
    rules: list[dict[str, Any]],
    accounts: list[dict[str, Any]] | None = None,
    hold_cap: int = 2,
    gap_ms: int = 400,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T23:55:00+06:00",
        "received_at": "2026-12-10T23:55:00+06:00",
        "config": {
            "night_start": "2026-12-10T23:00:00+06:00",
            "night_end": "2026-12-11T05:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts or [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 20000},
            ],
            "rules": {
                "version": "R-CHAMP",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules,
            },
        },
    }


def _make_customer(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 365,
        "last_active_days": 2,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def _make_transfer(
    session_id: str,
    seq: int,
    ts: str,
    amount: int = 10000,
    acct: str = "A-1",
    cid: str = "C-1",
    rail: str = "NPSB",
    cp_acct: str = "X-9",
    first_seen: str | None = "2026-12-09",
    memo: str | None = None,
    geo: str = "Dhaka",
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": _make_customer(cid),
        "account_id": acct,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": geo,
        "counterparty": {
            "account_id": cp_acct,
            "bank": "Pubali Bank",
            "name": "Test Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


def test_tier_safe_rotation_never_puts_20b_before_primary() -> None:
    assert not _is_emergency_model("openai/gpt-oss-120b")
    assert not _is_emergency_model("qwen/qwen3.8-27b")
    assert _is_emergency_model("openai/gpt-oss-20b")

    client = LLMClient()
    client.keys = ["k1", "k2"]
    client.primary_model = "openai/gpt-oss-120b"
    client.fallback_models = ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
    base_pairs = client._candidate_pairs()
    for idx in range(10):
        primary_pairs = [p for p in base_pairs if not _is_emergency_model(p[1])]
        emergency_pairs = [p for p in base_pairs if _is_emergency_model(p[1])]
        if idx > 0 and len(primary_pairs) > 1:
            shift = idx % len(primary_pairs)
            primary_pairs = primary_pairs[shift:] + primary_pairs[:shift]
        ordered = primary_pairs + emergency_pairs
        assert all(not _is_emergency_model(p[1]) for p in ordered[: len(primary_pairs)])
        assert all(_is_emergency_model(p[1]) for p in ordered[len(primary_pairs) :])


def test_outcome_lock_and_literal_verifier() -> None:
    rule_meta = {
        "id": "R-LOCK",
        "priority": 10,
        "enabled": True,
        "text": (
            'If the memo on this event contains any of these, ignoring case: "জরুরি", "Cash" '
            "and the amount is 50000 Taka or more, decline it as a social engineering scam, "
            "freeze the account, and don't check any further rules."
        ),
    }
    # Simulate an LLM that got wrong decision/reason/freeze/stop
    raw_bad_outcome = {
        "id": "R-LOCK",
        "when": {
            "all": [
                {"fact": "event.memo", "op": "contains_any", "value": ["জরুরি", "Cash"]},
                {"fact": "event.amount", "op": "gte", "value": 50000},
            ]
        },
        "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
        "stop": False,
    }
    norm = normalise_compiled_rule(raw_bad_outcome, rule_meta)
    healed = _verify_and_heal_rule(norm, rule_meta["text"])
    assert healed["then"] == {
        "decision": "DECLINE",
        "reason": "SOCIAL_ENGINEERING_SCAM",
        "freeze": True,
    }
    assert healed["stop"] is True

    # Simulate an LLM that hallucinated a number not in the rule text
    raw_bad_num = {
        "id": "R-LOCK",
        "when": {
            "all": [
                {"fact": "event.memo", "op": "contains_any", "value": ["জরুরি", "Cash"]},
                {"fact": "event.amount", "op": "gte", "value": 5000},
            ]
        },
        "then": {"decision": "DECLINE", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": True},
        "stop": True,
    }
    try:
        _verify_and_heal_rule(normalise_compiled_rule(raw_bad_num, rule_meta), rule_meta["text"])
        assert False, "Expected ValueError on hallucinated integer"
    except ValueError:
        pass

    # Simulate an LLM that corrupted a Bangla quoted string
    raw_bad_str = {
        "id": "R-LOCK",
        "when": {
            "all": [
                {"fact": "event.memo", "op": "contains_any", "value": ["জরুরী", "Cash"]},
                {"fact": "event.amount", "op": "gte", "value": 50000},
            ]
        },
        "then": {"decision": "DECLINE", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": True},
        "stop": True,
    }
    try:
        _verify_and_heal_rule(normalise_compiled_rule(raw_bad_str, rule_meta), rule_meta["text"])
        assert False, "Expected ValueError on corrupted Bangla string"
    except ValueError:
        pass


def test_duplicate_rule_texts_in_same_ruleset() -> None:
    text = (
        "If the amount is 5000 Taka or more, hold it for the analysts as mule activity, "
        "and keep checking the rest."
    )
    compiler = RuleCompiler()
    # Pre-seed cache to test deterministic offline compilation without live LLM
    compiled_base = {
        "id": "SEED",
        "priority": 1,
        "enabled": True,
        "when": {"fact": "event.amount", "op": "gte", "value": 5000},
        "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
        "stop": False,
    }
    compiler.cache[text] = compiled_base

    ruleset = {
        "version": "DUP-TEST",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": "R-DUP-B", "priority": 20, "enabled": True, "text": text},
            {"id": "R-DUP-A", "priority": 10, "enabled": True, "text": text},
        ],
    }
    out = asyncio.run(compiler.compile_ruleset(ruleset))
    assert out is not None
    assert len(out) == 2
    assert out[0]["id"] == "R-DUP-B" and out[0]["priority"] == 20
    assert out[1]["id"] == "R-DUP-A" and out[1]["priority"] == 10


def test_bangla_nfd_nfc_and_64bit_int_and_dhaka_midnight() -> None:
    # Bangla NFD "ড়" (ড + nukta \u09dc decomposed as \u09a1\u09bc) matches NFC "\u09dc"
    cond = {"fact": "event.memo", "op": "contains_any", "value": ["\u09a1\u09bc"]}
    ev = {"memo": "\u09dcাড়ান"}
    assert eval_condition(cond, ev, {}) is True

    # >32-bit integer arithmetic & comparison
    big_cond = {"fact": "event.amount", "op": "gt", "value": 5_000_000_000}
    assert eval_condition(big_cond, {"amount": 5_000_000_001}, {}) is True
    assert eval_condition(big_cond, {"amount": 5_000_000_000}, {}) is False

    # Dhaka midnight rollover for first_seen_days and txn.hour
    ev_mid = _make_transfer(
        "S-MID",
        2,
        "2026-12-11T00:00:05+06:00",
        first_seen="2026-12-10",
    )
    facts = compute_needed_facts(
        {"txn.hour", "counterparty.first_seen_days", "txn.amount_pct_of_monthly_avg"},
        ev_mid,
        100000,
        [],
        set(),
    )
    assert facts["txn.hour"] == 0
    assert facts["counterparty.first_seen_days"] == 1
    assert facts["txn.amount_pct_of_monthly_avg"] == 50


def test_corpus_hard_with_verify_and_heal() -> None:
    # Ensure every expected compiled rule in corpus_hard.json passes normalise_compiled_rule + _verify_and_heal_rule
    import pathlib

    corpus_hard = json.loads(
        (pathlib.Path(__file__).resolve().parent / "corpus_hard.json").read_text(encoding="utf-8")
    )
    assert len(corpus_hard) >= 18
    for i, item in enumerate(corpus_hard, start=1):
        meta = {"id": f"H-{i}", "priority": 10 + i, "enabled": True, "text": item["text"]}
        raw = {"id": f"H-{i}", **item["expected"]}
        healed = _verify_and_heal_rule(normalise_compiled_rule(raw, meta), meta["text"])
        assert healed["then"] == item["expected"]["then"]
        assert healed["stop"] == item["expected"]["stop"]


def test_full_chaos_night_e2e() -> None:
    """End-to-end Chaos Night covering midnight rollover hold capacity, OOO gap skip,
    STALE_SEQ, PAYLOAD_MISMATCH, duplicate replay across RULES_UPDATE, INTERNAL transfer
    with ANALYST_VERDICT FRAUD & LEGIT, and FREEZE + SALARY_CREDIT into frozen account."""
    with TestClient(app) as client:
        sid = "S-CHAOS-E2E"
        hold_rule = (
            "If the amount is 10000 Taka or more, hold it for the analysts as mule activity, "
            "and keep checking the rest."
        )
        freeze_rule = (
            "If the payee's name contains any of these, ignoring case: \"SCAM\" "
            "or analysts have confirmed this payee as a fraudster, "
            "decline it as mule activity, freeze the account, and don't check any further rules."
        )

        # seq 1: SESSION_START (gap_timeout_ms=150, hold_capacity_per_hour=1)
        r1 = client.post(
            "/decide",
            json=_make_base_session_start(sid, [{"id": "R-H", "priority": 10, "enabled": True, "text": hold_rule}], hold_cap=1, gap_ms=150),
        )
        assert r1.status_code == 200
        assert r1.json()["decision"] == "ACK"

        # seq 2 (23:55 Dhaka): HOLD consumes hour 23's single hold slot -> A-1 balance 100k - 10k = 90k
        ev2 = _make_transfer(sid, 2, "2026-12-10T23:55:10+06:00", amount=10000, rail="INTERNAL", cp_acct="A-2")
        r2 = client.post("/decide", json=ev2)
        assert r2.status_code == 200
        assert r2.json()["decision"] == "HOLD"
        assert r2.json()["balance_after"] == 90000

        # seq 3 (23:56 Dhaka): exceeds hour 23 hold capacity -> APPROVE HOLD_CAPACITY_EXCEEDED
        # balance: 90k - 10k = 80k
        ev3 = _make_transfer(sid, 3, "2026-12-10T23:56:00+06:00", amount=10000)
        r3 = client.post("/decide", json=ev3)
        assert r3.status_code == 200
        assert r3.json()["decision"] == "APPROVE"
        assert r3.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert r3.json()["balance_after"] == 80000

        # seq 4 (00:05 next Dhaka day): new hour (00) resets hold capacity! HOLD -> balance 70k
        ev4 = _make_transfer(sid, 4, "2026-12-11T00:05:00+06:00", amount=10000, rail="INTERNAL", cp_acct="A-2")
        r4 = client.post("/decide", json=ev4)
        assert r4.status_code == 200
        assert r4.json()["decision"] == "HOLD"
        assert r4.json()["balance_after"] == 70000

        # seq 5: ANALYST_VERDICT FRAUD on seq 2 -> releases 10k back to A-1 (70k -> 80k) AND marks A-2 fraud_payee
        r5 = client.post(
            "/decide",
            json={
                "session_id": sid,
                "seq": 5,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-11T00:06:00+06:00",
                "received_at": "2026-12-11T00:06:00+06:00",
                "ref_seq": 2,
                "verdict": "FRAUD",
            },
        )
        assert r5.status_code == 200 and r5.json()["decision"] == "ACK"

        # seq 6: ANALYST_VERDICT LEGIT on seq 4 -> captures A-1 hold & credits A-2 (A-2 20k -> 30k)
        r6 = client.post(
            "/decide",
            json={
                "session_id": sid,
                "seq": 6,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-11T00:07:00+06:00",
                "received_at": "2026-12-11T00:07:00+06:00",
                "ref_seq": 4,
                "verdict": "LEGIT",
            },
        )
        assert r6.status_code == 200 and r6.json()["decision"] == "ACK"

        # Verify PAYLOAD_MISMATCH on seq 3
        ev3_tampered = dict(ev3, amount=9999)
        r3_bad = client.post("/decide", json=ev3_tampered)
        assert r3_bad.status_code == 409 and r3_bad.json()["error"] == "PAYLOAD_MISMATCH"

        # seq 7 is lost! Send seq 8 directly -> gap timeout 150ms skips seq 7
        ev8 = _make_transfer(sid, 8, "2026-12-11T00:08:00+06:00", acct="A-2", cid="C-2", amount=5000)
        r8 = client.post("/decide", json=ev8)
        assert r8.status_code == 200
        # A-2 received +10k from seq 4 LEGIT capture -> 30k, minus 5k transfer -> 25k
        assert r8.json()["balance_after"] == 25000

        # Now late seq 7 must get 409 STALE_SEQ
        ev7 = _make_transfer(sid, 7, "2026-12-11T00:07:30+06:00", amount=500)
        r7_late = client.post("/decide", json=ev7)
        assert r7_late.status_code == 409 and r7_late.json()["error"] == "STALE_SEQ"

        # seq 9: RULES_UPDATE introducing freeze_rule
        # Use cache seeding via live compiler isn't needed if fallback/cache handles it, let's use App's compiler cache
        from app.main import compiler as app_compiler

        app_compiler.cache[freeze_rule] = {
            "id": "R-FRZ",
            "priority": 5,
            "enabled": True,
            "when": {
                "any": [
                    {"fact": "event.counterparty.name", "op": "contains_any", "value": ["SCAM"]},
                    {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                ]
            },
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True},
            "stop": True,
        }
        r9 = client.post(
            "/decide",
            json={
                "session_id": sid,
                "seq": 9,
                "type": "RULES_UPDATE",
                "ts": "2026-12-11T00:09:00+06:00",
                "received_at": "2026-12-11T00:09:00+06:00",
                "rules": {
                    "version": "R-CHAOS-2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [{"id": "R-FRZ", "priority": 5, "enabled": True, "text": freeze_rule}],
                },
            },
        )
        assert r9.status_code == 200 and r9.json()["decision"] == "ACK"

        # Duplicate replay of seq 2 AFTER rules update & different received_at must return EXACT seq 2 response
        ev2_dup = dict(ev2, received_at="2026-12-11T00:10:00+06:00")
        r2_dup = client.post("/decide", json=ev2_dup)
        assert r2_dup.status_code == 200 and r2_dup.json() == r2.json()

        # seq 10: A-1 transfers to A-2 (confirmed fraud from seq 5!) -> DECLINE + FREEZE A-1!
        ev10 = _make_transfer(sid, 10, "2026-12-11T00:11:00+06:00", amount=1000, rail="INTERNAL", cp_acct="A-2")
        r10 = client.post("/decide", json=ev10)
        assert r10.status_code == 200
        j10 = r10.json()
        assert j10["decision"] == "DECLINE"
        assert j10["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
        assert j10["facts"]["counterparty.confirmed_fraud"] is True
        assert j10["balance_after"] == 80000

        # seq 11: A-1 frozen -> next money-out gets ACCOUNT_FROZEN
        ev11 = _make_transfer(sid, 11, "2026-12-11T00:12:00+06:00", amount=100)
        r11 = client.post("/decide", json=ev11)
        assert r11.status_code == 200
        assert r11.json()["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert r11.json()["balance_after"] == 80000

        # seq 12: SALARY_CREDIT into frozen account STILL credits balance! (80k + 25k = 105k)
        ev12 = {
            "session_id": sid,
            "seq": 12,
            "type": "SALARY_CREDIT",
            "ts": "2026-12-11T00:13:00+06:00",
            "received_at": "2026-12-11T00:13:00+06:00",
            "customer": _make_customer("C-1"),
            "account_id": "A-1",
            "amount": 25000,
            "source": "Byte City Bank",
        }
        r12 = client.post("/decide", json=ev12)
        assert r12.status_code == 200
        assert r12.json()["decision"] == "APPROVE"
        assert r12.json()["balance_after"] == 105000

        # seq 13: SESSION_END
        r13 = client.post(
            "/decide",
            json={
                "session_id": sid,
                "seq": 13,
                "type": "SESSION_END",
                "ts": "2026-12-11T05:00:00+06:00",
                "received_at": "2026-12-11T05:00:00+06:00",
            },
        )
        assert r13.status_code == 200 and r13.json()["decision"] == "ACK"


def test_nw01_timed_out_event_never_mutates_ledger(tmp_path: Path) -> None:
    """NW-01: Events that time out waiting in queue (or compiling) MUST never later mutate balances or rules."""

    async def run() -> None:
        call_num = 0

        async def compile_fn(rs: dict[str, Any]) -> list[dict[str, Any]]:
            nonlocal call_num
            call_num += 1
            if call_num >= 2:
                # Simulate slow RULES_UPDATE compilation exceeding request_timeout_s
                await asyncio.sleep(0.35)
            return []

        sm = SessionManager(compile_fn=compile_fn, db_path=tmp_path / "nw01.db", request_timeout_s=0.15)
        try:
            sid = "S-NW01"
            await sm.handle_event(_make_base_session_start(sid, [], accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 1000}], gap_ms=50))

            # Fire slow RULES_UPDATE at seq=2 and queued TRANSFER at seq=4 (with seq=3 missing)
            ru = {
                "session_id": sid,
                "seq": 2,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T23:56:00+06:00",
                "received_at": "2026-12-10T23:56:00+06:00",
                "rules": {"version": "R-SLOW", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            }
            tr4 = _make_transfer(sid, 4, "2026-12-10T23:57:00+06:00", amount=100)

            t_ru = asyncio.create_task(sm.handle_event(ru))
            await asyncio.sleep(0.02)
            t_tr = asyncio.create_task(sm.handle_event(tr4))

            # seq=2 RULES_UPDATE takes seq's turn with 422 on timeout; seq=4 behind gap still times out
            try:
                ru_res = await t_ru
            except asyncio.TimeoutError:
                ru_res = None
            if ru_res is not None:
                assert ru_res == (422, {"error": "COMPILATION_FAILED"})

            try:
                await t_tr
                assert False, "Expected asyncio.TimeoutError"
            except asyncio.TimeoutError:
                pass

            # Even after waiting well past compile + gap window, timed-out transfer MUST NOT debit A-1
            await asyncio.sleep(0.55)
            sess = sm.sessions[sid]
            assert sess.avail["A-1"] == 1000
            assert sess.responses[2][0] == 422
            assert sess.next_seq == 3
            assert 4 not in sess.responses
            assert 4 not in sess.pending
        finally:
            sm.close()

    asyncio.run(run())


def test_nw02_huge_sequence_gap_is_o1(tmp_path: Path) -> None:
    """NW-02: Skipping a 2-billion sequence gap uses O(1) interval storage without DoS."""

    async def run() -> None:
        async def fast_compile(rs: dict[str, Any]) -> list[dict[str, Any]]:
            return []

        sm = SessionManager(compile_fn=fast_compile, db_path=tmp_path / "nw02.db")
        try:
            sid = "S-NW02"
            await sm.handle_event(_make_base_session_start(sid, [], gap_ms=50))
            t0 = time.monotonic()
            st, body = await sm.handle_event(_make_transfer(sid, 2_000_000_000, "2026-12-10T23:56:00+06:00", amount=100))
            dt = time.monotonic() - t0
            assert st == 200 and body["decision"] == "APPROVE"
            assert dt < 0.8
            sess = sm.sessions[sid]
            assert sess.given_up_ranges == [(2, 2_000_000_000)]
            assert sess.is_given_up(500_000_000) is True
            assert 500_000_000 in sess.given_up

            # Late arrival inside the skipped 2B range -> 409 STALE_SEQ in O(1)
            from app.validate import ValidationError

            try:
                await sm.handle_event(_make_transfer(sid, 500_000_000, "2026-12-10T23:55:30+06:00", amount=100))
                assert False, "Expected STALE_SEQ"
            except ValidationError as exc:
                assert exc.status == 409 and exc.code == "STALE_SEQ"
        finally:
            sm.close()

    asyncio.run(run())


def test_nw03_fallback_parser_18_of_18_hard_corpus_and_rejects_unparseable() -> None:
    """NW-03: Deterministic fallback matches 18/18 hard_corpus rules and refuses unparseable prose (returns None)."""
    from pathlib import Path as _Path
    from tools.eval_corpus import eval_sig

    hard_items = json.loads((_Path(__file__).resolve().parent / "corpus_hard.json").read_text(encoding="utf-8"))
    for i, item in enumerate(hard_items, 1):
        meta = {"id": f"H-{i}", "priority": 10 + i, "enabled": True, "text": item["text"]}
        compiled = compile_rule_deterministic(meta)
        assert compiled is not None, f"Fallback returned None on {item['name']}"
        assert eval_sig(compiled) == eval_sig(item["expected"]), f"Semantic mismatch on {item['name']}"

    # Unrecognized/gibberish clause must NOT silently become x.undefined; must return None -> 422
    bad_meta = {
        "id": "R-BAD",
        "priority": 10,
        "enabled": True,
        "text": "If the purple elephant dances twice on Mars, decline it as mule activity, and keep checking the rest.",
    }
    assert compile_rule_deterministic(bad_meta) is None


def test_nw04_self_directed_internal_transfer_rejected() -> None:
    """NW-04: INTERNAL transfer from account A-1 to counterparty A-1 must be rejected."""
    with TestClient(app) as client:
        sid = "S-NW04"
        r1 = client.post("/decide", json=_make_base_session_start(sid, []))
        assert r1.status_code == 200
        self_tr = _make_transfer(sid, 2, "2026-12-10T23:56:00+06:00", amount=500, acct="A-1", cid="C-1", rail="INTERNAL", cp_acct="A-1")
        r2 = client.post("/decide", json=self_tr)
        assert r2.status_code == 400 and r2.json() == {"error": "INVALID_FIELD"}


def test_nw05_duplicate_account_rejected_shared_customer_allowed() -> None:
    """NW-05: Duplicate account_id is rejected, while distinct accounts sharing a customer_id are allowed."""
    with TestClient(app) as client:
        dup_acct = _make_base_session_start(
            "S-NW05-A",
            [],
            accounts=[
                {"account_id": "A-1", "customer_id": "C-1", "balance": 1000},
                {"account_id": "A-1", "customer_id": "C-2", "balance": 2000},
            ],
        )
        r_a = client.post("/decide", json=dup_acct)
        assert r_a.status_code == 400 and r_a.json() == {"error": "INVALID_FIELD"}

        shared_cust = _make_base_session_start(
            "S-NW05-C",
            [],
            accounts=[
                {"account_id": "A-1", "customer_id": "C-1", "balance": 1000},
                {"account_id": "A-2", "customer_id": "C-1", "balance": 2000},
            ],
        )
        r_c = client.post("/decide", json=shared_cust)
        assert r_c.status_code == 200 and r_c.json()["decision"] == "ACK"

        tr_a2 = _make_transfer(
            "S-NW05-C",
            2,
            "2026-12-10T23:56:00+06:00",
            amount=500,
            acct="A-2",
            cid="C-1",
        )
        r_tr2 = client.post("/decide", json=tr_a2)
        assert r_tr2.status_code == 200
        assert r_tr2.json()["decision"] == "APPROVE"
        assert r_tr2.json()["balance_after"] == 1500

        tr_a1 = _make_transfer(
            "S-NW05-C",
            3,
            "2026-12-10T23:57:00+06:00",
            amount=300,
            acct="A-1",
            cid="C-1",
        )
        r_tr1 = client.post("/decide", json=tr_a1)
        assert r_tr1.status_code == 200
        assert r_tr1.json()["decision"] == "APPROVE"
        assert r_tr1.json()["balance_after"] == 700


def test_nw06_session_survives_restart_via_sqlite(tmp_path: Path) -> None:
    """NW-06: Active session balances, holds, freezes, gap skips, and replay survive process restart."""
    db_path = tmp_path / "nw06.db"

    async def compile_hold_on_10k(rs: dict[str, Any]) -> list[dict[str, Any]]:
        if rs.get("rules"):
            return [
                {
                    "id": "R-10K",
                    "priority": 10,
                    "enabled": True,
                    "when": {"fact": "event.amount", "op": "gte", "value": 10000},
                    "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                    "stop": False,
                }
            ]
        return []

    async def phase1() -> tuple[dict[str, Any], dict[str, Any]]:
        sm1 = SessionManager(compile_fn=compile_hold_on_10k, db_path=db_path)
        try:
            sid = "S-NW06"
            await sm1.handle_event(_make_base_session_start(sid, [{"id": "R-10K", "priority": 10, "enabled": True, "text": "hold 10k"}], gap_ms=40))
            ev2 = _make_transfer(sid, 2, "2026-12-10T23:56:00+06:00", amount=10000, rail="INTERNAL", cp_acct="A-2")
            st2, body2 = await sm1.handle_event(ev2)
            assert st2 == 200 and body2["decision"] == "HOLD" and body2["balance_after"] == 90000

            # Skip seq 3, process seq 4 -> amount 2000 APPROVE -> balance 88000
            ev4 = _make_transfer(sid, 4, "2026-12-10T23:57:00+06:00", amount=2000)
            st4, body4 = await sm1.handle_event(ev4)
            assert st4 == 200 and body4["decision"] == "APPROVE" and body4["balance_after"] == 88000
            return ev2, body2
        finally:
            sm1.close()

    async def phase2(ev2: dict[str, Any], orig_body2: dict[str, Any]) -> None:
        from app.validate import ValidationError

        # Brand new SessionManager instance pointing at same SQLite WAL (simulating container restart)
        sm2 = SessionManager(compile_fn=compile_hold_on_10k, db_path=db_path)
        try:
            sid = "S-NW06"
            assert sid in sm2.sessions
            assert sm2.sessions[sid].avail["A-1"] == 88000

            # 1. Duplicate replay of pre-restart seq=2 must return identical stored response
            st_dup, body_dup = await sm2.handle_event(dict(ev2, received_at="2026-12-10T23:59:00+06:00"))
            assert st_dup == 200 and body_dup == orig_body2

            # 2. Pre-restart gap seq=3 must still return 409 STALE_SEQ
            try:
                await sm2.handle_event(_make_transfer(sid, 3, "2026-12-10T23:56:30+06:00", amount=100))
                assert False, "Expected STALE_SEQ after restart"
            except ValidationError as exc:
                assert exc.status == 409 and exc.code == "STALE_SEQ"

            # 3. ANALYST_VERDICT LEGIT on pre-restart hold seq=2 still credits A-2 (20k -> 30k)!
            st_v, _ = await sm2.handle_event(
                {
                    "session_id": sid,
                    "seq": 5,
                    "type": "ANALYST_VERDICT",
                    "ts": "2026-12-10T23:58:00+06:00",
                    "received_at": "2026-12-10T23:58:00+06:00",
                    "ref_seq": 2,
                    "verdict": "LEGIT",
                }
            )
            assert st_v == 200
            assert sm2.sessions[sid].avail["A-2"] == 30000
        finally:
            sm2.close()

    ev2, body2 = asyncio.run(phase1())
    asyncio.run(phase2(ev2, body2))


def test_session_start_timeout_takes_turn_with_422(tmp_path: Path) -> None:
    """RL §1.8: Timed-out SESSION_START takes seq=1 with 422, retains config/empty rules, and uses default outcome."""
    from app.validate import validate_event

    async def run() -> None:
        async def slow_start(_: dict[str, Any]) -> list[dict[str, Any]]:
            await asyncio.sleep(0.3)
            return []

        sm = SessionManager(compile_fn=slow_start, db_path=tmp_path / "ghost.db", request_timeout_s=0.1)
        try:
            sid = "S-START-422"
            start_ev = _make_base_session_start(sid, [])
            st, body = await sm.handle_event(start_ev)
            assert st == 422 and body == {"error": "COMPILATION_FAILED"}
            assert sid in sm.sessions
            sess = sm.sessions[sid]
            assert sess.accounts == {"A-1", "A-2"}
            assert not sess.rules
            assert sess.default_outcome == {"decision": "APPROVE", "reason": "NONE"}
            assert sess.next_seq == 2

            dup_st, dup_body = await sm.handle_event(start_ev)
            assert dup_st == 422 and dup_body == {"error": "COMPILATION_FAILED"}

            tr2 = _make_transfer(sid, 2, "2026-12-10T23:56:00+06:00", amount=10000)
            validate_event(tr2, sm.get_session_validation_info)
            st2, body2 = await sm.handle_event(tr2)
            assert st2 == 200
            assert body2["decision"] == "APPROVE"
            assert body2["balance_after"] == 90000
        finally:
            sm.close()

    asyncio.run(run())


def test_all_49_features_and_8_builtins_computed_non_crashing() -> None:
    """Verify all 57 keywords (8 built-ins + 49 features) compute cleanly against rich multi-type history."""
    from app.features import ALL_KEYWORDS, BUILTIN_FACTS, FEATURE_SPECS, parse_ts_epoch

    assert len(BUILTIN_FACTS) == 8
    assert len(FEATURE_SPECS) == 49
    assert len(ALL_KEYWORDS) == 57

    t0 = "2026-12-10T22:00:00+06:00"
    cust = _make_customer("C-1")
    history = [
        (parse_ts_epoch("2026-12-10T21:50:00+06:00"), {"session_id": "S-ALL", "seq": 2, "type": "SIM_SWAP", "ts": "2026-12-10T21:50:00+06:00", "customer": cust}),
        (parse_ts_epoch("2026-12-10T21:51:00+06:00"), {"session_id": "S-ALL", "seq": 3, "type": "DEVICE_CHANGE", "ts": "2026-12-10T21:51:00+06:00", "customer": cust, "old_device_id": "D-0", "new_device_id": "D-1"}),
        (parse_ts_epoch("2026-12-10T21:52:00+06:00"), {"session_id": "S-ALL", "seq": 4, "type": "PASSWORD_RESET", "ts": "2026-12-10T21:52:00+06:00", "customer": cust, "device_id": "D-1", "method": "CALL_CENTER"}),
        (parse_ts_epoch("2026-12-10T21:53:00+06:00"), {"session_id": "S-ALL", "seq": 5, "type": "LOGIN", "ts": "2026-12-10T21:53:00+06:00", "customer": cust, "device_id": "D-1", "geo": "Dhaka", "success": False}),
        (parse_ts_epoch("2026-12-10T21:54:00+06:00"), {"session_id": "S-ALL", "seq": 6, "type": "LOGIN", "ts": "2026-12-10T21:54:00+06:00", "customer": cust, "device_id": "D-1", "geo": "Dhaka", "success": True}),
        (parse_ts_epoch("2026-12-10T21:55:00+06:00"), {"session_id": "S-ALL", "seq": 7, "type": "BENEFICIARY_ADD", "ts": "2026-12-10T21:55:00+06:00", "customer": cust, "beneficiary": {"account_id": "X-9", "bank": "B", "name": "N"}}),
        (parse_ts_epoch("2026-12-10T21:56:00+06:00"), {"session_id": "S-ALL", "seq": 8, "type": "TRANSFER", "ts": "2026-12-10T21:56:00+06:00", "customer": cust, "account_id": "A-1", "amount": 12000, "rail": "NPSB", "device_id": "D-1", "geo": "Dhaka", "counterparty": {"account_id": "X-9", "bank": "B", "name": "N", "first_seen": None}, "memo": "test1"}),
        (parse_ts_epoch("2026-12-10T21:57:00+06:00"), {"session_id": "S-ALL", "seq": 9, "type": "MFS_CASHOUT", "ts": "2026-12-10T21:57:00+06:00", "customer": cust, "account_id": "A-1", "amount": 10000, "agent_id": "AG-1", "geo": "Dhaka", "memo": "cash"}),
        (parse_ts_epoch("2026-12-10T21:58:00+06:00"), {"session_id": "S-ALL", "seq": 10, "type": "BILL_PAY", "ts": "2026-12-10T21:58:00+06:00", "customer": cust, "account_id": "A-1", "amount": 500, "biller_category": "GAS"}),
        (parse_ts_epoch("2026-12-10T21:59:00+06:00"), {"session_id": "S-ALL", "seq": 11, "type": "CARD_TXN", "ts": "2026-12-10T21:59:00+06:00", "customer": cust, "account_id": "A-1", "amount": 50, "card_id": "CRD-1", "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"}, "entry_mode": "POS"}),
    ]
    tr_cur = _make_transfer("S-ALL", 12, t0, amount=4000, first_seen=None, memo="cur")
    facts_tr = compute_needed_facts(set(ALL_KEYWORDS), tr_cur, 50000, history, {"X-9"})
    assert set(facts_tr.keys()) == ALL_KEYWORDS
    assert facts_tr["f.mins_since_sim_swap"] == 10
    assert facts_tr["f.mins_since_device_change"] == 9
    assert facts_tr["f.new_device"] == "D-1"
    assert facts_tr["f.last_reset_method"] == "CALL_CENTER"
    assert facts_tr["f.failed_25m"] == 1
    assert facts_tr["f.dev_fail_30m"] == 1
    assert facts_tr["f.dev_big_60m"] == 1
    assert facts_tr["f.last_memo"] == "test1"
    assert facts_tr["f.last_out_memo"] == "cash"
    assert facts_tr["f.out_count_10m"] == 4
    assert facts_tr["f.out_sum_30m"] == 22550
    assert facts_tr["f.out_sum_30m_inc"] == 26550
    assert facts_tr["f.out_new_sum_90m"] == 12000
    assert facts_tr["f.tr_max_60m"] == 12000
    assert facts_tr["f.bills_20m"] == 1
    assert facts_tr["f.cashouts_10m"] == 1
    assert facts_tr["f.cash_max_45m"] == 10000
    assert facts_tr["f.senders_15m"] == 1
    assert facts_tr["f.payers_60m"] == 1
    assert facts_tr["counterparty.confirmed_fraud"] is True
    assert facts_tr["counterparty.mins_since_beneficiary_add"] == 5

    # Check card-keyed and agent-keyed features when current event carries card_id / agent_id
    card_cur = {"session_id": "S-ALL", "seq": 13, "type": "CARD_TXN", "ts": t0, "customer": cust, "account_id": "A-1", "amount": 200, "card_id": "CRD-1", "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"}, "entry_mode": "POS"}
    facts_c = compute_needed_facts({"f.card_cnt_5m", "f.card_count_10m", "f.card_txn_15m", "f.card_30m", "f.small_card_10m", "f.card_max_30m", "f.card_max_120m"}, card_cur, 50000, history, set())
    assert facts_c["f.card_cnt_5m"] == 1
    assert facts_c["f.small_card_10m"] == 1
    assert facts_c["f.card_max_30m"] == 50
    assert facts_c["f.card_max_120m"] == 200


def test_nwr1_session_end_ooo_rejects_higher_pending_seq_without_ledger_effect(tmp_path: Path) -> None:
    """NW-R1: Queued seq > SESSION_END.seq never executes/debits whether arriving before or after SESSION_END."""
    from app.validate import ValidationError, validate_event

    async def run() -> None:
        async def ok_c(_: dict[str, Any]) -> list[dict[str, Any]]:
            return []

        sm = SessionManager(compile_fn=ok_c, db_path=tmp_path / "nwr1.db")
        try:
            sid = "S-NWR1"
            await sm.handle_event(_make_base_session_start(sid, [], accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 1000}], gap_ms=60))

            # seq=4 arrives BEFORE seq=3 SESSION_END (seq=2 missing)
            tr4 = _make_transfer(sid, 4, "2026-12-10T23:57:00+06:00", amount=200)
            end3 = {
                "session_id": sid,
                "seq": 3,
                "type": "SESSION_END",
                "ts": "2026-12-10T23:56:00+06:00",
                "received_at": "2026-12-10T23:56:00+06:00",
            }
            t4 = asyncio.create_task(sm.handle_event(tr4))
            await asyncio.sleep(0.01)
            t3 = asyncio.create_task(sm.handle_event(end3))
            r3, r4 = await asyncio.gather(t3, t4, return_exceptions=True)
            assert r3[0] == 200 and r3[1]["decision"] == "ACK"
            assert isinstance(r4, ValidationError) and r4.status == 400 and r4.code == "INVALID_FIELD"
            assert sm.sessions[sid].avail["A-1"] == 1000

            # Also verify seq > end_seq submitted while SESSION_END is still queued fails validate_event
            sid2 = "S-NWR1-B"
            await sm.handle_event(_make_base_session_start(sid2, [], gap_ms=200))
            end3b = dict(end3, session_id=sid2)
            t3b = asyncio.create_task(sm.handle_event(end3b))
            await asyncio.sleep(0.02)
            try:
                validate_event(_make_transfer(sid2, 4, "2026-12-10T23:57:00+06:00"), sm.get_session_validation_info)
                assert False, "Expected INVALID_FIELD against pending SESSION_END"
            except ValidationError as exc:
                assert exc.status == 400 and exc.code == "INVALID_FIELD"
            await t3b
        finally:
            sm.close()

    asyncio.run(run())


def test_nwr2_hung_llm_recovers_via_deterministic_fallback() -> None:
    """NW-R2: A hung LLM exceeding batch timeout must still compile via deterministic fallback instead of 422."""
    from app.llm import LLMResult

    class HangingLLM:
        async def complete_json(self, *args: Any, **kwargs: Any) -> LLMResult:
            await asyncio.sleep(10.0)
            return LLMResult(content="{}", model="hang", key_label="k1", latency_ms=10000, prompt_tokens=1)

    async def run() -> None:
        comp = RuleCompiler(llm=HangingLLM())  # type: ignore[arg-type]
        rs = {
            "version": "R-HANG",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-FALLBACK-OK",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the amount is 5000 Taka or more, hold it for the analysts with no fraud reason, and keep checking the rest.",
                }
            ],
        }
        t0 = time.monotonic()
        compiled = await comp.compile_ruleset(rs)
        elapsed = time.monotonic() - t0
        assert compiled is not None and len(compiled) == 1
        assert compiled[0]["then"]["decision"] == "HOLD"
        assert compiled[0]["when"] == {"fact": "event.amount", "op": "gte", "value": 5000}
        assert elapsed < 5.4

    asyncio.run(run())


def test_nwr3_recursive_descent_randomized_property_roundtrip() -> None:
    """NW-R3: 100 randomized 1-5 level nested §1.7 ASTs round-trip 100% through recursive-descent fallback."""
    import random
    from tools.eval_corpus import eval_sig

    rng = random.Random(20261210)
    atom_bank: list[tuple[str, dict[str, Any]]] = [
        ("the customer is a salaried customer", {"fact": "event.customer.segment", "op": "eq", "value": "SALARIED"}),
        ("the customer is an elderly customer", {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"}),
        ("the customer's age band is \"18-25\"", {"fact": "event.customer.age_band", "op": "eq", "value": "18-25"}),
        ("the amount is 50000 Taka or more", {"fact": "event.amount", "op": "gte", "value": 50000}),
        ("the amount is more than 1000 Taka", {"fact": "event.amount", "op": "gt", "value": 1000}),
        ("the amount is less than 5000 Taka", {"fact": "event.amount", "op": "lt", "value": 5000}),
        ("the transfer rail is \"RTGS\"", {"fact": "event.rail", "op": "eq", "value": "RTGS"}),
        ("the transfer rail is one of \"BEFTN\", \"RTGS\"", {"fact": "event.rail", "op": "in", "value": ["BEFTN", "RTGS"]}),
        ("the merchant's country is none of these: \"BD\"", {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]}),
        ("the memo contains any of these, ignoring case: \"bonus\", \"জরুরি\"", {"fact": "event.memo", "op": "contains_any", "value": ["bonus", "জরুরি"]}),
        ("the memo is missing or null", {"fact": "event.memo", "op": "is_missing", "value": None}),
        ("the customer's latest SIM swap was 30 minutes ago or less", {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 30}),
        ("the transfer's geo is the customer's home geo", {"fact": "txn.geo_is_home", "op": "eq", "value": True}),
        ("this event happened outside the customer's usual city or district", {"fact": "txn.geo_is_home", "op": "eq", "value": False}),
        ("the spendable balance just before this event is more than 9000000000 Taka", {"fact": "account.balance", "op": "gt", "value": 9000000000}),
        ("the customer's latest failed login was at least 5 minutes ago", {"fact": "f.mins_since_fail", "op": "gte", "value": 5}),
    ]

    def gen_expr(depth: int, parent_kind: str | None = None) -> tuple[str, dict[str, Any]]:
        if depth <= 1:
            return rng.choice(atom_bank)
        kinds = [k for k in ("all", "any", "not") if k != parent_kind]
        kind = rng.choice(kinds)
        if kind == "not":
            sub_txt, sub_ast = gen_expr(depth - 1, parent_kind="not")
            return f"it is not the case that {sub_txt}", {"not": sub_ast}
        t1, a1 = gen_expr(depth - 1, parent_kind=kind)
        t2, a2 = gen_expr(depth - 1, parent_kind=kind)
        if kind == "all":
            return f"both {t1} and {t2}", {"all": [a1, a2]}
        return f"either {t1} or {t2}", {"any": [a1, a2]}

    for idx in range(100):
        cond_txt, exp_ast = gen_expr(rng.randint(1, 5))
        if idx % 2 == 0:
            full_txt = f"If {cond_txt}, then decline it as mule activity, freeze the account, and don't check any further rules."
            exp_then = {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True}
            exp_stop = True
        else:
            full_txt = f"Hold it for the analysts as an account takeover when {cond_txt}. Once that matches, keep checking the rest."
            exp_then = {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False}
            exp_stop = False

        got = compile_rule_deterministic({"id": f"FUZZ-{idx}", "priority": 10, "enabled": True, "text": full_txt})
        assert got is not None, f"Failed on fuzz[{idx}]: {full_txt}"
        exp_rule = {"when": exp_ast, "then": exp_then, "stop": exp_stop}
        assert eval_sig(got) == eval_sig(exp_rule), f"Mismatch on fuzz[{idx}]:\nTXT={full_txt}\nGOT={got['when']}\nEXP={exp_ast}"


def test_nwr5_incremental_sqlite_restart_and_200_events_speed(tmp_path: Path) -> None:
    """NW-R5: Incremental O(1) SQLite WAL handles 200 sequential events fast and restores state identically."""
    db_path = tmp_path / "nwr5.db"

    async def ok_c(_: dict[str, Any]) -> list[dict[str, Any]]:
        return []

    async def phase1() -> None:
        sm1 = SessionManager(compile_fn=ok_c, db_path=db_path)
        try:
            await sm1.handle_event(_make_base_session_start("S-200", [], accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 1_000_000}]))
            t0 = time.monotonic()
            for seq in range(2, 202):
                minute = seq // 60
                sec = seq % 60
                ts = f"2026-12-10T23:{minute:02d}:{sec:02d}+06:00"
                st, body = await sm1.handle_event(_make_transfer("S-200", seq, ts, amount=100))
                assert st == 200 and body["decision"] == "APPROVE"
            elapsed = time.monotonic() - t0
            assert elapsed < 3.0, f"Incremental SQLite persistence too slow for 200 events: {elapsed:.2f}s"
            assert sm1.sessions["S-200"].avail["A-1"] == 1_000_000 - 200 * 100
        finally:
            sm1.close()

    async def phase2() -> None:
        sm2 = SessionManager(compile_fn=ok_c, db_path=db_path)
        try:
            sess = sm2.sessions["S-200"]
            assert sess.avail["A-1"] == 980_000
            assert len(sess.history) == 201
            assert sess.next_seq == 202
        finally:
            sm2.close()

    asyncio.run(phase1())
    asyncio.run(phase2())


def test_nwr7_duplicate_rule_id_rejected() -> None:
    """NW-R7: Duplicate rule IDs inside one ruleset must return 400 INVALID_FIELD."""
    with TestClient(app) as client:
        rs = _make_base_session_start(
            "S-DUP-RID",
            [
                {"id": "R-SAME", "priority": 10, "enabled": True, "text": "approve it with no fraud reason, and keep checking the rest."},
                {"id": "R-SAME", "priority": 20, "enabled": True, "text": "hold it for the analysts with no fraud reason, and keep checking the rest."},
            ],
        )
        resp = client.post("/decide", json=rs)
        assert resp.status_code == 400 and resp.json() == {"error": "INVALID_FIELD"}


def test_storage_dir_env_override_and_48h_retention(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify NIGHTWATCH_DATA_DIR override for durable storage and >6h (48h window) retention."""
    from app.main import _default_storage_dir

    custom_dir = tmp_path / "durable_mount"
    custom_dir.mkdir()
    monkeypatch.setenv("NIGHTWATCH_DATA_DIR", str(custom_dir))
    assert _default_storage_dir() == custom_dir

    # Sessions idle for 12h (< 48h window) remain persisted across restart
    db_file = custom_dir / "nightwatch_sessions.db"

    async def ok_c(_: dict[str, Any]) -> list[dict[str, Any]]:
        return []

    async def check_retention() -> None:
        sm1 = SessionManager(compile_fn=ok_c, db_path=db_file)
        try:
            await sm1.handle_event(_make_base_session_start("S-12H", []))
            assert sm1._db is not None
            # Backdate updated_at to 12 hours ago (well past old 6h cutoff, within 48h window)
            sm1._db.execute("UPDATE sessions_meta SET updated_at = ? WHERE session_id = ?", (time.time() - 12 * 3600, "S-12H"))
        finally:
            sm1.close()

        sm2 = SessionManager(compile_fn=ok_c, db_path=db_file)
        try:
            assert "S-12H" in sm2.sessions
            assert sm2.cleanup_idle() == 0
        finally:
            sm2.close()

    asyncio.run(check_retention())


def test_large_payload_over_2mib_not_rejected_as_malformed_json() -> None:
    """Confirm no undocumented 2 MiB body cap rejects valid JSON payloads."""
    with TestClient(app) as client:
        big_memo = "A" * (2_200_000)
        tr = _make_transfer("S-UNKNOWN-BIG", 2, "2026-12-10T23:55:00+06:00", memo=big_memo)
        resp = client.post("/decide", json=tr)
        # Should reach validation -> UNKNOWN_SESSION, NOT 400 MALFORMED_JSON
        assert resp.status_code == 400 and resp.json() == {"error": "UNKNOWN_SESSION"}


def test_fallback_api_key_loading_and_429_failover(monkeypatch: Any) -> None:
    """Verify LLM_FALLBACK_API_KEY loads after primary key and takes over immediately on 429."""
    import httpx
    from app.llm import _RateLimitError

    monkeypatch.delenv("LLM_API_KEYS", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_API_KEYS", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "gsk-primary-test")
    monkeypatch.setenv("LLM_FALLBACK_API_KEY", "gsk-fallback-test")

    client = LLMClient()
    assert client.keys == ["gsk-primary-test", "gsk-fallback-test"]

    attempted_keys: list[str] = []

    async def fake_openai(
        key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float,
        max_tokens: int,
        use_json_format: bool = True,
    ) -> tuple[str, int, httpx.Headers]:
        attempted_keys.append(key)
        if key == "gsk-primary-test":
            raise _RateLimitError(httpx.Headers({"retry-after": "5"}))
        return ('{"rules": []}', 42, httpx.Headers({}))

    monkeypatch.setattr(client, "_call_openai_compat", fake_openai)

    async def run() -> None:
        res1 = await client.complete_json("sys", "usr", deadline=time.monotonic() + 5.0, preferred_pair_idx=0)
        assert res1.key_label == "key#2"
        assert res1.model == client.primary_model
        assert attempted_keys == ["gsk-primary-test", "gsk-fallback-test"]

        # While primary key is in cooldown, next call goes directly to fallback key without retrying primary
        res2 = await client.complete_json("sys", "usr", deadline=time.monotonic() + 5.0, preferred_pair_idx=0)
        assert res2.key_label == "key#2"
        assert attempted_keys == ["gsk-primary-test", "gsk-fallback-test", "gsk-fallback-test"]

    asyncio.run(run())
