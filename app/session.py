from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from app.engine import ACK_BODY, apply_analyst_verdict, process_money_event
from app.features import parse_ts_epoch
from app.validate import MONEY_TYPES, ValidationError, sanitize_event

logger = logging.getLogger("nightwatch.session")


def event_fingerprint(payload: dict[str, Any]) -> str:
    copied = {k: v for k, v in payload.items() if k != "received_at"}
    return json.dumps(copied, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class _GivenUpView:
    """Compact range-backed view preserving O(1) memory/time for arbitrary seq gaps."""

    def __init__(self, ranges: list[tuple[int, int]]) -> None:
        self._ranges = ranges

    def __contains__(self, seq: object) -> bool:
        if type(seq) is not int:
            return False
        return any(lo <= seq < hi for lo, hi in self._ranges)

    def __len__(self) -> int:
        return sum(hi - lo for lo, hi in self._ranges)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _GivenUpView):
            return self._ranges == other._ranges
        if isinstance(other, set):
            if len(self) > 10000:
                return False
            expanded = {x for lo, hi in self._ranges for x in range(lo, hi)}
            return expanded == other
        return False


@dataclass
class PendingEvent:
    seq: int
    fp: str
    payload: dict[str, Any]
    future: asyncio.Future[tuple[int, dict[str, Any]]]
    compile_task: Optional[asyncio.Task[Optional[list[dict[str, Any]]]]] = None
    arrived_at: float = field(default_factory=time.monotonic)
    waiters: int = 1
    started: bool = False
    aborted: bool = False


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
    given_up_ranges: list[tuple[int, int]] = field(default_factory=list)
    history: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    events_by_seq: dict[int, dict[str, Any]] = field(default_factory=dict)
    holds: dict[int, dict[str, Any]] = field(default_factory=dict)
    cap_used: dict[str, int] = field(default_factory=dict)
    fraud_payees: set[str] = field(default_factory=set)
    gap_timer: Optional[asyncio.TimerHandle] = None
    draining: bool = False
    last_touch: float = field(default_factory=time.monotonic)
    gap_anchor: float = 0.0

    @property
    def given_up(self) -> _GivenUpView:
        return _GivenUpView(self.given_up_ranges)

    def add_given_up_range(self, lo: int, hi: int) -> None:
        if lo >= hi:
            return
        if self.given_up_ranges and self.given_up_ranges[-1][1] == lo:
            prev_lo, _ = self.given_up_ranges[-1]
            self.given_up_ranges[-1] = (prev_lo, hi)
        else:
            self.given_up_ranges.append((lo, hi))

    def is_given_up(self, seq: int) -> bool:
        return any(lo <= seq < hi for lo, hi in self.given_up_ranges)


CompileFn = Callable[[dict[str, Any]], Awaitable[Optional[list[dict[str, Any]]]]]


class SessionManager:
    def __init__(
        self,
        compile_fn: CompileFn,
        db_path: Optional[Path] = None,
        request_timeout_s: float = 7.7,
    ) -> None:
        self.sessions: dict[str, Session] = {}
        self.compile_fn = compile_fn
        self.db_path = db_path
        self.request_timeout_s = request_timeout_s
        self._db: Optional[sqlite3.Connection] = None
        if self.db_path is not None:
            self._init_db()

    def _init_db(self) -> None:
        assert self.db_path is not None
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sessions_meta ("
                "session_id TEXT PRIMARY KEY, "
                "updated_at REAL NOT NULL, "
                "meta_json TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS session_events ("
                "session_id TEXT NOT NULL, "
                "seq INTEGER NOT NULL, "
                "ts_epoch INTEGER NOT NULL, "
                "status INTEGER NOT NULL, "
                "fp TEXT NOT NULL, "
                "event_json TEXT NOT NULL, "
                "response_json TEXT NOT NULL, "
                "PRIMARY KEY (session_id, seq))"
            )
            self._db = conn
            self._load_sessions()
        except Exception as exc:
            logger.warning("Failed initializing session persistence DB: %s", exc)
            self._db = None

    def close(self) -> None:
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass
            self._db = None

    @staticmethod
    def _serialize_meta(sess: Session) -> str:
        obj = {
            "session_id": sess.session_id,
            "hold_capacity_per_hour": sess.hold_capacity_per_hour,
            "gap_timeout_ms": sess.gap_timeout_ms,
            "accounts": sorted(sess.accounts),
            "account_owners": sess.account_owners,
            "avail": sess.avail,
            "default_outcome": sess.default_outcome,
            "rules": sess.rules,
            "end_seq": sess.end_seq,
            "frozen": sorted(sess.frozen),
            "next_seq": sess.next_seq,
            "given_up_ranges": [[lo, hi] for lo, hi in sess.given_up_ranges],
            "holds": {str(k): v for k, v in sess.holds.items()},
            "cap_used": sess.cap_used,
            "fraud_payees": sorted(sess.fraud_payees),
        }
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    def _load_sessions(self) -> None:
        if self._db is None:
            return
        cutoff = time.time() - 48 * 3600
        try:
            self._db.execute(
                "DELETE FROM session_events WHERE session_id IN "
                "(SELECT session_id FROM sessions_meta WHERE updated_at < ?)",
                (cutoff,),
            )
            self._db.execute("DELETE FROM sessions_meta WHERE updated_at < ?", (cutoff,))
            meta_rows = self._db.execute("SELECT meta_json FROM sessions_meta").fetchall()
            for (raw_meta,) in meta_rows:
                try:
                    d = json.loads(raw_meta)
                    sid = d["session_id"]
                    ev_rows = self._db.execute(
                        "SELECT seq, ts_epoch, status, fp, event_json, response_json "
                        "FROM session_events WHERE session_id = ? ORDER BY seq ASC",
                        (sid,),
                    ).fetchall()
                    responses: dict[int, tuple[int, dict[str, Any], str]] = {}
                    history: list[tuple[int, dict[str, Any]]] = []
                    events_by_seq: dict[int, dict[str, Any]] = {}
                    for seq, ts_ep, st, fp, ev_raw, resp_raw in ev_rows:
                        ev = json.loads(ev_raw)
                        resp = json.loads(resp_raw)
                        responses[seq] = (st, resp, fp)
                        events_by_seq[seq] = ev
                        history.append((ts_ep, ev))
                    sess = Session(
                        session_id=sid,
                        hold_capacity_per_hour=d["hold_capacity_per_hour"],
                        gap_timeout_ms=d["gap_timeout_ms"],
                        accounts=set(d["accounts"]),
                        account_owners=dict(d["account_owners"]),
                        avail=dict(d["avail"]),
                        default_outcome=dict(d["default_outcome"]),
                        rules=d["rules"],
                        end_seq=d["end_seq"],
                        frozen=set(d["frozen"]),
                        next_seq=d["next_seq"],
                        responses=responses,
                        given_up_ranges=[(r[0], r[1]) for r in d["given_up_ranges"]],
                        history=history,
                        events_by_seq=events_by_seq,
                        holds={int(k): v for k, v in d["holds"].items()},
                        cap_used=dict(d["cap_used"]),
                        fraud_payees=set(d["fraud_payees"]),
                    )
                    self.sessions[sid] = sess
                except Exception as exc:
                    logger.warning("Skipping corrupt persisted session row: %s", exc)
            if self.sessions:
                logger.info("Restored %d active sessions from SQLite WAL", len(self.sessions))
        except Exception as exc:
            logger.warning("Failed hydrating sessions from SQLite: %s", exc)

    def _save_meta(self, sess: Session) -> None:
        if self._db is None:
            return
        try:
            raw_meta = self._serialize_meta(sess)
            self._db.execute(
                "INSERT OR REPLACE INTO sessions_meta (session_id, updated_at, meta_json) VALUES (?, ?, ?)",
                (sess.session_id, time.time(), raw_meta),
            )
        except Exception as exc:
            logger.warning("Failed persisting meta for %s: %s", sess.session_id, exc)

    def _save_committed_event(
        self,
        sess: Session,
        seq: int,
        ev: dict[str, Any],
        status: int,
        body: dict[str, Any],
        fp: str,
    ) -> None:
        if self._db is None:
            return
        try:
            ts_ep = parse_ts_epoch(ev["ts"])
            ev_json = json.dumps(ev, ensure_ascii=False, separators=(",", ":"))
            resp_json = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
            meta_json = self._serialize_meta(sess)
            self._db.execute("BEGIN")
            self._db.execute(
                "INSERT OR REPLACE INTO session_events "
                "(session_id, seq, ts_epoch, status, fp, event_json, response_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sess.session_id, seq, ts_ep, status, fp, ev_json, resp_json),
            )
            self._db.execute(
                "INSERT OR REPLACE INTO sessions_meta (session_id, updated_at, meta_json) VALUES (?, ?, ?)",
                (sess.session_id, time.time(), meta_json),
            )
            self._db.execute("COMMIT")
        except Exception as exc:
            try:
                self._db.execute("ROLLBACK")
            except Exception:
                pass
            logger.warning("Failed persisting event seq=%d for %s: %s", seq, sess.session_id, exc)

    def _delete_persisted_session(self, session_id: str) -> None:
        if self._db is None:
            return
        try:
            self._db.execute("BEGIN")
            self._db.execute("DELETE FROM session_events WHERE session_id = ?", (session_id,))
            self._db.execute("DELETE FROM sessions_meta WHERE session_id = ?", (session_id,))
            self._db.execute("COMMIT")
        except Exception:
            try:
                self._db.execute("ROLLBACK")
            except Exception:
                pass

    def get_session_accounts(self, session_id: str) -> Optional[set[str]]:
        sess = self.sessions.get(session_id)
        return sess.accounts if sess is not None else None

    def get_session_validation_info(self, session_id: str) -> Optional[dict[str, Any]]:
        sess = self.sessions.get(session_id)
        if sess is None:
            return None
        queued_ends = [p.seq for p in sess.pending.values() if not p.aborted and p.payload["type"] == "SESSION_END"]
        candidates = ([sess.end_seq] if sess.end_seq is not None else []) + queued_ends
        effective_end = min(candidates) if candidates else None
        ts_by_seq = {s: parse_ts_epoch(ev["ts"]) for s, ev in sess.events_by_seq.items()}
        for s, p in sess.pending.items():
            if not p.aborted:
                ts_by_seq[s] = parse_ts_epoch(p.payload["ts"])
        return {
            "owners": sess.account_owners,
            "next_seq": sess.next_seq,
            "known_seqs": set(sess.responses.keys()) | set(sess.pending.keys()),
            "is_given_up": sess.is_given_up,
            "end_seq": effective_end,
            "ts_by_seq": ts_by_seq,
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
        self._save_meta(sess)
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
        anchor = max(earliest_arrived, sess.gap_anchor)
        elapsed_s = max(0.0, time.monotonic() - anchor)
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
        sess.add_given_up_range(sess.next_seq, m)
        logger.info("Session %s gap timeout: skipped %d..%d -> next_seq=%d", sess.session_id, sess.next_seq, m - 1, m)
        sess.next_seq = m
        self._save_meta(sess)
        await self._drain(sess)

    async def _process_one(self, sess: Session, item: PendingEvent) -> tuple[int, dict[str, Any]]:
        ev = item.payload
        etype = ev["type"]
        seq = ev["seq"]

        if etype in ("SESSION_START", "RULES_UPDATE"):
            assert item.compile_task is not None
            try:
                compiled = await item.compile_task
            except asyncio.CancelledError:
                cur = asyncio.current_task()
                if not item.compile_task.cancelled() or (cur is not None and cur.cancelling()):
                    raise
                compiled = None
            if item.aborted:
                return 504, {"error": "TIMEOUT"}
            item.started = True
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

        item.started = True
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
                if sess.end_seq is not None and sess.next_seq > sess.end_seq:
                    break
                self._cancel_gap_timer(sess)
                item = sess.pending[sess.next_seq]
                if item.aborted:
                    sess.pending.pop(item.seq, None)
                    break
                t_before = time.monotonic()
                try:
                    status, body = await self._process_one(sess, item)
                except asyncio.CancelledError:
                    sess.pending.pop(item.seq, None)
                    break
                except Exception as exc:
                    logger.exception("Unhandled error processing seq=%d in %s: %s", item.seq, sess.session_id, exc)
                    status, body = 500, {"error": "INTERNAL_ERROR"}

                if item.aborted:
                    sess.pending.pop(item.seq, None)
                    break

                now_mono = time.monotonic()
                if item.payload["type"] in ("SESSION_START", "RULES_UPDATE"):
                    compile_dt = now_mono - t_before
                    if compile_dt > 0:
                        for p in sess.pending.values():
                            if p.seq != item.seq:
                                p.arrived_at = min(now_mono, p.arrived_at + compile_dt)

                sess.pending.pop(item.seq, None)
                sess.responses[item.seq] = (status, body, item.fp)
                sess.next_seq += 1
                sess.gap_anchor = max(sess.gap_anchor, min(now_mono, item.arrived_at))

                if item.payload["type"] == "SESSION_END":
                    sess.end_seq = item.seq
                    # NW-R1 fix: fail/evict any queued pending events with seq > SESSION_END.seq
                    invalid_seqs = [s for s in sess.pending.keys() if s > sess.end_seq]
                    for bad_seq in invalid_seqs:
                        bad_item = sess.pending.pop(bad_seq)
                        bad_item.aborted = True
                        if bad_item.compile_task is not None and not bad_item.compile_task.done():
                            bad_item.compile_task.cancel()
                        if not bad_item.future.done():
                            bad_item.future.set_exception(ValidationError(400, "INVALID_FIELD"))
                            bad_item.future.exception()
                    self._save_committed_event(sess, item.seq, item.payload, status, body, item.fp)
                    if not item.future.done():
                        item.future.set_result((status, body))
                    break

                self._save_committed_event(sess, item.seq, item.payload, status, body, item.fp)
                if not item.future.done():
                    item.future.set_result((status, body))
        finally:
            sess.draining = False

        if sess.pending and sess.next_seq not in sess.pending:
            self._arm_gap_timer(sess)

    async def _await_pending_event(self, sess: Session, item: PendingEvent) -> tuple[int, dict[str, Any]]:
        try:
            return await asyncio.wait_for(asyncio.shield(item.future), timeout=self.request_timeout_s)
        except asyncio.TimeoutError:
            if (
                item.payload["type"] in ("SESSION_START", "RULES_UPDATE")
                and item.seq == sess.next_seq
                and not item.future.done()
                and not item.aborted
            ):
                if item.compile_task is not None and not item.compile_task.done():
                    item.compile_task.cancel()
                try:
                    return await asyncio.wait_for(asyncio.shield(item.future), timeout=0.5)
                except asyncio.TimeoutError:
                    item.aborted = True
                    sess.pending.pop(item.seq, None)
                    status, body = 422, {"error": "COMPILATION_FAILED"}
                    sess.events_by_seq[item.seq] = item.payload
                    sess.history.append((parse_ts_epoch(item.payload["ts"]), item.payload))
                    sess.responses[item.seq] = (status, body, item.fp)
                    sess.next_seq += 1
                    sess.gap_anchor = max(sess.gap_anchor, min(time.monotonic(), item.arrived_at))
                    self._save_committed_event(sess, item.seq, item.payload, status, body, item.fp)
                    if not item.future.done():
                        item.future.set_result((status, body))
                    sess.draining = False
                    if sess.pending:
                        asyncio.create_task(self._drain(sess))
                    return status, body
            item.waiters -= 1
            if item.waiters <= 0 and not item.future.done() and not item.started:
                item.aborted = True
                sess.pending.pop(item.seq, None)
                if item.compile_task is not None and not item.compile_task.done():
                    item.compile_task.cancel()
                if item.seq == 1:
                    self._cancel_gap_timer(sess)
                    self.sessions.pop(sess.session_id, None)
                    self._delete_persisted_session(sess.session_id)
                elif sess.pending and sess.next_seq not in sess.pending and not sess.draining:
                    self._arm_gap_timer(sess)
            raise

    async def handle_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        clean_payload = sanitize_event(payload)
        session_id = clean_payload["session_id"]
        seq = clean_payload["seq"]
        etype = clean_payload["type"]
        fp = event_fingerprint(clean_payload)

        sess = self.sessions.get(session_id)
        if sess is None:
            # Must be SESSION_START (validation already checked UNKNOWN_SESSION)
            sess = self._create_session(clean_payload)
        sess.last_touch = time.monotonic()

        if seq in sess.responses:
            status, body, orig_fp = sess.responses[seq]
            if orig_fp == fp:
                return status, body
            raise ValidationError(409, "PAYLOAD_MISMATCH")

        if seq in sess.pending:
            pend = sess.pending[seq]
            if pend.fp == fp:
                pend.waiters += 1
                return await self._await_pending_event(sess, pend)
            raise ValidationError(409, "PAYLOAD_MISMATCH")

        if sess.is_given_up(seq) or seq < sess.next_seq:
            raise ValidationError(409, "STALE_SEQ")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
        compile_task: Optional[asyncio.Task[Optional[list[dict[str, Any]]]]] = None
        if etype == "SESSION_START":
            compile_task = asyncio.create_task(self.compile_fn(clean_payload["config"]["rules"]))
            compile_task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        elif etype == "RULES_UPDATE":
            compile_task = asyncio.create_task(self.compile_fn(clean_payload["rules"]))
            compile_task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

        item = PendingEvent(
            seq=seq,
            fp=fp,
            payload=clean_payload,
            future=fut,
            compile_task=compile_task,
        )
        sess.pending[seq] = item

        asyncio.create_task(self._drain(sess))
        return await self._await_pending_event(sess, item)

    def cleanup_idle(self, max_idle_seconds: float = 48 * 3600) -> int:
        now = time.monotonic()
        stale = [sid for sid, s in self.sessions.items() if now - s.last_touch > max_idle_seconds and not s.pending]
        for sid in stale:
            self._cancel_gap_timer(self.sessions[sid])
            del self.sessions[sid]
            self._delete_persisted_session(sid)
        return len(stale)
