from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, Optional, Union

EVENT_TYPES = {
    "ANALYST_VERDICT",
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "RULES_UPDATE",
    "SALARY_CREDIT",
    "SESSION_END",
    "SESSION_START",
    "SIM_SWAP",
    "TRANSFER",
}

MONEY_IN_TYPES = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT_TYPES = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

RAILS = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
ENTRY_MODES = {"ONLINE", "POS"}
VERDICTS = {"FRAUD", "LEGIT"}
SEGMENTS = {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
AGE_BANDS = {"18-25", "26-35", "36-45", "46-59", "60+"}
RULE_DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
RULE_REASONS = {
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
}

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_CUSTOMER_FIELDS = (
    "id",
    "segment",
    "age_band",
    "account_age_days",
    "last_active_days",
    "avg_monthly_out",
    "home_geo",
)
_COUNTERPARTY_FIELDS = ("account_id", "bank", "name", "first_seen")
_BENEFICIARY_FIELDS = ("account_id", "bank", "name")
_MERCHANT_FIELDS = ("id", "category", "country")


class ValidationError(Exception):
    def __init__(self, status: int, code: str) -> None:
        self.status = status
        self.code = code
        super().__init__(code)


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_str(v: Any) -> bool:
    return type(v) is str


def _is_bool(v: Any) -> bool:
    return type(v) is bool


def _parse_ts(v: Any) -> Optional[datetime]:
    if not _is_str(v) or not _TS_RE.match(v):
        return None
    try:
        return datetime.fromisoformat(v)
    except ValueError:
        return None


def _is_valid_date(v: Any) -> bool:
    if not _is_str(v) or not _DATE_RE.match(v):
        return False
    try:
        datetime.strptime(v, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _require_key(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _require_str(obj: dict[str, Any], key: str, *, non_empty: bool = False) -> str:
    val = _require_key(obj, key)
    if not _is_str(val):
        raise ValidationError(400, "INVALID_FIELD")
    if non_empty and not val:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_int(obj: dict[str, Any], key: str, *, min_val: Optional[int] = None) -> int:
    val = _require_key(obj, key)
    if not _is_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_val is not None and val < min_val:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_bool(obj: dict[str, Any], key: str) -> bool:
    val = _require_key(obj, key)
    if not _is_bool(val):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_ts(obj: dict[str, Any], key: str) -> datetime:
    val = _require_key(obj, key)
    dt = _parse_ts(val)
    if dt is None:
        raise ValidationError(400, "INVALID_FIELD")
    return dt


def _require_enum(obj: dict[str, Any], key: str, allowed: set[str]) -> str:
    val = _require_str(obj, key)
    if val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_dict(obj: dict[str, Any], key: str) -> dict[str, Any]:
    val = _require_key(obj, key)
    if not isinstance(val, dict):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _validate_customer(payload: dict[str, Any]) -> None:
    cust = _require_dict(payload, "customer")
    _require_str(cust, "id", non_empty=True)
    _require_enum(cust, "segment", SEGMENTS)
    _require_enum(cust, "age_band", AGE_BANDS)
    _require_int(cust, "account_age_days", min_val=0)
    _require_int(cust, "last_active_days", min_val=0)
    _require_int(cust, "avg_monthly_out", min_val=0)
    _require_str(cust, "home_geo")


def _validate_counterparty(payload: dict[str, Any]) -> None:
    cp = _require_dict(payload, "counterparty")
    _require_str(cp, "account_id", non_empty=True)
    _require_str(cp, "bank")
    _require_str(cp, "name")
    if "first_seen" not in cp:
        raise ValidationError(400, "MISSING_FIELD")
    fs = cp["first_seen"]
    if fs is not None and not _is_valid_date(fs):
        raise ValidationError(400, "INVALID_FIELD")


def _validate_beneficiary(payload: dict[str, Any]) -> None:
    ben = _require_dict(payload, "beneficiary")
    _require_str(ben, "account_id", non_empty=True)
    _require_str(ben, "bank")
    _require_str(ben, "name")


def _validate_merchant(payload: dict[str, Any]) -> None:
    m = _require_dict(payload, "merchant")
    _require_str(m, "id")
    _require_str(m, "category")
    _require_str(m, "country")


def _validate_optional_memo(payload: dict[str, Any]) -> None:
    if "memo" in payload and payload["memo"] is not None:
        if not _is_str(payload["memo"]):
            raise ValidationError(400, "INVALID_FIELD")


def _validate_ruleset(rs: dict[str, Any]) -> None:
    _require_str(rs, "version")
    d = _require_dict(rs, "default")
    _require_enum(d, "decision", RULE_DECISIONS)
    _require_enum(d, "reason", RULE_REASONS)
    rules_list = _require_key(rs, "rules")
    if not isinstance(rules_list, list):
        raise ValidationError(400, "INVALID_FIELD")
    seen_ids: set[str] = set()
    for r in rules_list:
        if not isinstance(r, dict):
            raise ValidationError(400, "INVALID_FIELD")
        rid = _require_str(r, "id", non_empty=True)
        if rid in seen_ids:
            raise ValidationError(400, "INVALID_FIELD")
        seen_ids.add(rid)
        _require_int(r, "priority")
        _require_bool(r, "enabled")
        _require_str(r, "text")


def _validate_config(payload: dict[str, Any]) -> None:
    cfg = _require_dict(payload, "config")
    ns_dt = _require_ts(cfg, "night_start")
    ne_dt = _require_ts(cfg, "night_end")
    if ne_dt <= ns_dt:
        raise ValidationError(400, "INVALID_FIELD")
    _require_int(cfg, "hold_capacity_per_hour", min_val=0)
    _require_int(cfg, "gap_timeout_ms", min_val=1)
    accounts = _require_key(cfg, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    seen_accts: set[str] = set()
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError(400, "INVALID_FIELD")
        aid = _require_str(acc, "account_id", non_empty=True)
        _require_str(acc, "customer_id", non_empty=True)
        if aid in seen_accts:
            raise ValidationError(400, "INVALID_FIELD")
        seen_accts.add(aid)
        _require_int(acc, "balance", min_val=0)
    rs = _require_dict(cfg, "rules")
    _validate_ruleset(rs)


SessionLookup = Callable[[str], Optional[Union[set[str], dict[str, Any]]]]


def validate_event(
    payload: dict[str, Any],
    get_session_info: SessionLookup,
) -> None:
    # 1. Envelope
    session_id = _require_str(payload, "session_id", non_empty=True)
    seq = _require_int(payload, "seq", min_val=1)
    event_type = _require_str(payload, "type")
    ts_dt = _require_ts(payload, "ts")
    rec_dt = _require_ts(payload, "received_at")
    if rec_dt < ts_dt:
        raise ValidationError(400, "INVALID_FIELD")

    # 2. Event type
    if event_type not in EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    # 3. Session existence & seq guards
    raw_info = get_session_info(session_id)
    if isinstance(raw_info, dict):
        owners: Optional[dict[str, str]] = raw_info.get("owners")
        account_set: Optional[set[str]] = set(owners.keys()) if owners is not None else None
        end_seq: Optional[int] = raw_info.get("end_seq")
        if end_seq is not None and seq > end_seq:
            raise ValidationError(400, "INVALID_FIELD")
        known = raw_info.get("known_seqs", set())
        is_given_up_fn = raw_info.get("is_given_up")
        was_given_up = (
            bool(is_given_up_fn(seq))
            if callable(is_given_up_fn)
            else seq in raw_info.get("given_up", set())
        )
        next_seq = raw_info.get("next_seq", 1)
        if event_type == "SESSION_START" and seq != 1:
            if seq not in known and not was_given_up and seq >= next_seq:
                raise ValidationError(400, "INVALID_FIELD")
        ts_by_seq = raw_info.get("ts_by_seq")
        if ts_by_seq and seq not in known and not was_given_up and seq >= next_seq:
            cur_ep = int(ts_dt.timestamp())
            for other_seq, other_ep in ts_by_seq.items():
                if other_seq < seq and other_ep > cur_ep:
                    raise ValidationError(400, "INVALID_FIELD")
                if other_seq > seq and other_ep < cur_ep:
                    raise ValidationError(400, "INVALID_FIELD")
    else:
        owners = None
        account_set = raw_info
        if event_type == "SESSION_START" and seq != 1:
            raise ValidationError(400, "INVALID_FIELD")

    if event_type != "SESSION_START" and account_set is None:
        raise ValidationError(400, "UNKNOWN_SESSION")

    # 4. Type-specific fields
    if event_type == "SESSION_START":
        _validate_config(payload)
    elif event_type == "SESSION_END":
        pass
    elif event_type == "RULES_UPDATE":
        rs = _require_dict(payload, "rules")
        _validate_ruleset(rs)
    elif event_type == "ANALYST_VERDICT":
        _require_int(payload, "ref_seq", min_val=1)
        _require_enum(payload, "verdict", VERDICTS)
    elif event_type == "SIM_SWAP":
        _validate_customer(payload)
    elif event_type == "LOGIN":
        _validate_customer(payload)
        _require_str(payload, "device_id")
        _require_str(payload, "geo")
        _require_bool(payload, "success")
    elif event_type == "DEVICE_CHANGE":
        _validate_customer(payload)
        _require_str(payload, "old_device_id")
        _require_str(payload, "new_device_id")
    elif event_type == "PASSWORD_RESET":
        _validate_customer(payload)
        _require_str(payload, "device_id")
        _require_str(payload, "method")
    elif event_type == "BENEFICIARY_ADD":
        _validate_customer(payload)
        _validate_beneficiary(payload)
    elif event_type == "SALARY_CREDIT":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "source")
    elif event_type == "REMITTANCE_IN":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "source_country")
    elif event_type == "TRANSFER":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_enum(payload, "rail", RAILS)
        _require_str(payload, "device_id")
        _require_str(payload, "geo")
        _validate_counterparty(payload)
        _validate_optional_memo(payload)
    elif event_type == "MFS_CASHOUT":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "agent_id")
        _require_str(payload, "geo")
        _validate_optional_memo(payload)
    elif event_type == "CARD_TXN":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "card_id")
        _validate_merchant(payload)
        _require_enum(payload, "entry_mode", ENTRY_MODES)
    elif event_type == "BILL_PAY":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "biller_category")

    # 5. Account & ownership checks
    if event_type in MONEY_TYPES:
        assert account_set is not None
        acct_id = payload["account_id"]
        if acct_id not in account_set:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
        if owners is not None and owners.get(acct_id) != payload["customer"]["id"]:
            raise ValidationError(400, "INVALID_FIELD")
        if event_type == "TRANSFER" and payload["rail"] == "INTERNAL":
            cp_acct = payload["counterparty"]["account_id"]
            if cp_acct not in account_set:
                raise ValidationError(400, "UNKNOWN_ACCOUNT")
            if cp_acct == acct_id:
                raise ValidationError(400, "INVALID_FIELD")


def _clean_subdict(obj: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: obj[k] for k in keys if k in obj}


def _clean_ruleset(rs: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": rs["version"],
        "default": {"decision": rs["default"]["decision"], "reason": rs["default"]["reason"]},
        "rules": [
            {
                "id": r["id"],
                "priority": r["priority"],
                "enabled": r["enabled"],
                "text": r["text"],
            }
            for r in rs["rules"]
        ],
    }


def sanitize_event(payload: dict[str, Any]) -> dict[str, Any]:
    etype = payload["type"]
    clean: dict[str, Any] = {
        "session_id": payload["session_id"],
        "seq": payload["seq"],
        "type": etype,
        "ts": payload["ts"],
        "received_at": payload["received_at"],
    }
    if etype == "SESSION_START":
        cfg = payload["config"]
        clean["config"] = {
            "night_start": cfg["night_start"],
            "night_end": cfg["night_end"],
            "hold_capacity_per_hour": cfg["hold_capacity_per_hour"],
            "gap_timeout_ms": cfg["gap_timeout_ms"],
            "accounts": [
                {
                    "account_id": a["account_id"],
                    "customer_id": a["customer_id"],
                    "balance": a["balance"],
                }
                for a in cfg["accounts"]
            ],
            "rules": _clean_ruleset(cfg["rules"]),
        }
    elif etype == "RULES_UPDATE":
        clean["rules"] = _clean_ruleset(payload["rules"])
    elif etype == "ANALYST_VERDICT":
        clean["ref_seq"] = payload["ref_seq"]
        clean["verdict"] = payload["verdict"]
    elif etype == "SESSION_END":
        pass
    else:
        clean["customer"] = _clean_subdict(payload["customer"], _CUSTOMER_FIELDS)
        if etype == "LOGIN":
            clean["device_id"] = payload["device_id"]
            clean["geo"] = payload["geo"]
            clean["success"] = payload["success"]
        elif etype == "DEVICE_CHANGE":
            clean["old_device_id"] = payload["old_device_id"]
            clean["new_device_id"] = payload["new_device_id"]
        elif etype == "PASSWORD_RESET":
            clean["device_id"] = payload["device_id"]
            clean["method"] = payload["method"]
        elif etype == "BENEFICIARY_ADD":
            clean["beneficiary"] = _clean_subdict(payload["beneficiary"], _BENEFICIARY_FIELDS)
        elif etype == "SALARY_CREDIT":
            clean["account_id"] = payload["account_id"]
            clean["amount"] = payload["amount"]
            clean["source"] = payload["source"]
        elif etype == "REMITTANCE_IN":
            clean["account_id"] = payload["account_id"]
            clean["amount"] = payload["amount"]
            clean["source_country"] = payload["source_country"]
        elif etype == "TRANSFER":
            clean["account_id"] = payload["account_id"]
            clean["amount"] = payload["amount"]
            clean["rail"] = payload["rail"]
            clean["device_id"] = payload["device_id"]
            clean["geo"] = payload["geo"]
            clean["counterparty"] = _clean_subdict(payload["counterparty"], _COUNTERPARTY_FIELDS)
            if "memo" in payload and payload["memo"] is not None:
                clean["memo"] = payload["memo"]
        elif etype == "MFS_CASHOUT":
            clean["account_id"] = payload["account_id"]
            clean["amount"] = payload["amount"]
            clean["agent_id"] = payload["agent_id"]
            clean["geo"] = payload["geo"]
            if "memo" in payload and payload["memo"] is not None:
                clean["memo"] = payload["memo"]
        elif etype == "CARD_TXN":
            clean["account_id"] = payload["account_id"]
            clean["amount"] = payload["amount"]
            clean["card_id"] = payload["card_id"]
            clean["merchant"] = _clean_subdict(payload["merchant"], _MERCHANT_FIELDS)
            clean["entry_mode"] = payload["entry_mode"]
        elif etype == "BILL_PAY":
            clean["account_id"] = payload["account_id"]
            clean["amount"] = payload["amount"]
            clean["biller_category"] = payload["biller_category"]
    return clean
