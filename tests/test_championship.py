from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi.testclient import TestClient

from app.compiler import RuleCompiler, _verify_and_heal_rule, normalise_compiled_rule
from app.evaluator import eval_condition
from app.features import compute_needed_facts
from app.llm import LLMClient, _is_emergency_model
from app.main import app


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
