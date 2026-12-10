from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from app.engine import ACK_BODY, apply_analyst_verdict, process_money_event
from app.features import parse_ts_epoch
from app.validate import MONEY_TYPES, ValidationError, sanitize_event

logger = logging.getLogger("nightwatch.session")


def event_fingerprint(payload: dict[str, Any]) -> str:
    copied = {k: v for k, v in payload.items() if k != "received_at"}
    return json.dumps(copied, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass
class PendingEvent:
    seq: int
    fp: str
    payload: dict[str, Any]
    future: asyncio.Future[tuple[int, dict[str, Any]]]
    compile_task: Optional[asyncio.Task[Optional[list[dict[str, Any]]]]] = None
    arrived_at: float = field(default_factory=time.monotonic)


@dataclass
class Session:
    session_id: str
    hold_capacity_per_hour: int
    gap_timeout_ms: int
    accounts: set[str]
    account_owners: dict[str, str]
    avail: dict[str, int]
    default_outcome: dict[str, str]
    rules: Optional[list[dict[str, Any]]] = None
    end_seq: Optional[int] = None
    frozen: set[str] = field(default_factory=set)
    next_seq: int = 1
    responses: dict[int, tuple[int, dict[str, Any], str]] = field(default_factory=dict)
    pending: dict[int, PendingEvent] = field(default_factory=dict)
    given_up: set[int] = field(default_factory=set)
    history: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    events_by_seq: dict[int, dict[str, Any]] = field(default_factory=dict)
    holds: dict[int, dict[str, Any]] = field(default_factory=dict)
    cap_used: dict[str, int] = field(default_factory=dict)
    fraud_payees: set[str] = field(default_factory=set)
    gap_timer: Optional[asyncio.TimerHandle] = None
    draining: bool = False
    last_touch: float = field(default_factory=time.monotonic)


CompileFn = Callable[[dict[str, Any]], Awaitable[Optional[list[dict[str, Any]]]]]


class SessionManager:
    def __init__(self, compile_fn: CompileFn) -> None:
        self.sessions: dict[str, Session] = {}
        self.compile_fn = compile_fn

    def get_session_accounts(self, session_id: str) -> Optional[set[str]]:
        sess = self.sessions.get(session_id)
        return sess.accounts if sess is not None else None

    def get_session_validation_info(self, session_id: str) -> Optional[dict[str, Any]]:
        sess = self.sessions.get(session_id)
        if sess is None:
            return None
        return {
            "owners": sess.account_owners,
            "next_seq": sess.next_seq,
            "known_seqs": set(sess.responses.keys()) | set(sess.pending.keys()),
            "given_up": sess.given_up,
            "end_seq": sess.end_seq,
        }

    def _create_session(self, payload: dict[str, Any]) -> Session:
        cfg = payload["config"]
        accounts_list = cfg["accounts"]
        avail = {acc["account_id"]: acc["balance"] for acc in accounts_list}
        account_owners = {acc["account_id"]: acc["customer_id"] for acc in accounts_list}
        accounts = set(avail.keys())
        default_outcome = cfg["rules"]["default"]
        sess = Session(
            session_id=payload["session_id"],
            hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
            gap_timeout_ms=cfg["gap_timeout_ms"],
            accounts=accounts,
            account_owners=account_owners,
            avail=avail,
            default_outcome=default_outcome,
        )
        self.sessions[sess.session_id] = sess
        return sess

    def _cancel_gap_timer(self, sess: Session) -> None:
        if sess.gap_timer is not None:
            sess.gap_timer.cancel()
            sess.gap_timer = None

    def _arm_gap_timer(self, sess: Session) -> None:
        if sess.gap_timer is not None or not sess.pending:
            return
        loop = asyncio.get_running_loop()
        earliest_arrived = min(p.arrived_at for p in sess.pending.values())
        elapsed_s = time.monotonic() - earliest_arrived
        delay_s = max(0.05, (sess.gap_timeout_ms / 1000.0) - elapsed_s)
        sess.gap_timer = loop.call_later(delay_s, lambda: asyncio.create_task(self._on_gap_timeout(sess)))

    async def _on_gap_timeout(self, sess: Session) -> None:
        sess.gap_timer = None
        if sess.draining or not sess.pending:
            return
        if sess.next_seq in sess.pending:
            await self._drain(sess)
            return
        m = min(sess.pending.keys())
        for missing_seq in range(sess.next_seq, m):
            sess.given_up.add(missing_seq)
        logger.info("Session %s gap timeout: skipped %d..%d -> next_seq=%d", sess.session_id, sess.next_seq, m - 1, m)
        sess.next_seq = m
        await self._drain(sess)

    async def _process_one(self, sess: Session, item: PendingEvent) -> tuple[int, dict[str, Any]]:
        ev = item.payload
        etype = ev["type"]
        seq = ev["seq"]

        if etype in ("SESSION_START", "RULES_UPDATE"):
            assert item.compile_task is not None
            compiled = await item.compile_task
            if compiled is None:
                sess.events_by_seq[seq] = ev
                sess.history.append((parse_ts_epoch(ev["ts"]), ev))
                return 422, {"error": "COMPILATION_FAILED"}
            sess.rules = compiled
            if etype == "SESSION_START":
                sess.default_outcome = ev["config"]["rules"]["default"]
            else:
                sess.default_outcome = ev["rules"]["default"]
            sess.events_by_seq[seq] = ev
            sess.history.append((parse_ts_epoch(ev["ts"]), ev))
            return 200, dict(ACK_BODY)

        if etype == "ANALYST_VERDICT":
            apply_analyst_verdict(sess, ev)
            sess.events_by_seq[seq] = ev
            sess.history.append((parse_ts_epoch(ev["ts"]), ev))
            return 200, dict(ACK_BODY)

        if etype in MONEY_TYPES:
            body = process_money_event(sess, ev)
            sess.events_by_seq[seq] = ev
            sess.history.append((parse_ts_epoch(ev["ts"]), ev))
            return 200, body

        # Other non-money events: LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, SESSION_END
        sess.events_by_seq[seq] = ev
        sess.history.append((parse_ts_epoch(ev["ts"]), ev))
        return 200, dict(ACK_BODY)

    async def _drain(self, sess: Session) -> None:
        if sess.draining:
            return
        sess.draining = True
        try:
            while sess.next_seq in sess.pending:
                self._cancel_gap_timer(sess)
                item = sess.pending[sess.next_seq]
                t_before = time.monotonic()
                try:
                    status, body = await self._process_one(sess, item)
                except Exception as exc:
                    logger.exception("Unhandled error processing seq=%d in %s: %s", item.seq, sess.session_id, exc)
                    status, body = 500, {"error": "INTERNAL_ERROR"}
                if item.payload["type"] in ("SESSION_START", "RULES_UPDATE"):
                    compile_dt = time.monotonic() - t_before
                    if compile_dt > 0:
                        for p in sess.pending.values():
                            if p.seq != item.seq:
                                p.arrived_at += compile_dt
                if item.payload["type"] == "SESSION_END":
                    sess.end_seq = item.seq
                sess.pending.pop(item.seq, None)
                sess.responses[item.seq] = (status, body, item.fp)
                sess.next_seq += 1
                if not item.future.done():
                    item.future.set_result((status, body))
        finally:
            sess.draining = False

        if sess.pending and sess.next_seq not in sess.pending:
            self._arm_gap_timer(sess)

    async def handle_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session_id = payload["session_id"]
        seq = payload["seq"]
        etype = payload["type"]
        fp = event_fingerprint(payload)

        sess = self.sessions.get(session_id)
        if sess is None:
            # Must be SESSION_START (validation already checked UNKNOWN_SESSION)
            sess = self._create_session(payload)
        sess.last_touch = time.monotonic()

        if seq in sess.responses:
            status, body, orig_fp = sess.responses[seq]
            if orig_fp == fp:
                return status, body
            raise ValidationError(409, "PAYLOAD_MISMATCH")

        if seq in sess.pending:
            pend = sess.pending[seq]
            if pend.fp == fp:
                return await asyncio.wait_for(asyncio.shield(pend.future), timeout=7.3)
            raise ValidationError(409, "PAYLOAD_MISMATCH")

        if seq in sess.given_up or seq < sess.next_seq:
            raise ValidationError(409, "STALE_SEQ")

        clean_payload = sanitize_event(payload)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
        compile_task: Optional[asyncio.Task[Optional[list[dict[str, Any]]]]] = None
        if etype == "SESSION_START":
            compile_task = asyncio.create_task(self.compile_fn(clean_payload["config"]["rules"]))
        elif etype == "RULES_UPDATE":
            compile_task = asyncio.create_task(self.compile_fn(clean_payload["rules"]))

        sess.pending[seq] = PendingEvent(
            seq=seq,
            fp=fp,
            payload=clean_payload,
            future=fut,
            compile_task=compile_task,
        )

        asyncio.create_task(self._drain(sess))
        return await asyncio.wait_for(asyncio.shield(fut), timeout=7.3)

    def cleanup_idle(self, max_idle_seconds: float = 6 * 3600) -> int:
        now = time.monotonic()
        stale = [sid for sid, s in self.sessions.items() if now - s.last_touch > max_idle_seconds and not s.pending]
        for sid in stale:
            self._cancel_gap_timer(self.sessions[sid])
            del self.sessions[sid]
        return len(stale)
