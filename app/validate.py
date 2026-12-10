from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, Optional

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

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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


def _is_valid_ts(v: Any) -> bool:
    if not _is_str(v) or not _TS_RE.match(v):
        return False
    try:
        datetime.fromisoformat(v)
        return True
    except ValueError:
        return False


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


def _require_str(obj: dict[str, Any], key: str) -> str:
    val = _require_key(obj, key)
    if not _is_str(val):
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


def _require_ts(obj: dict[str, Any], key: str) -> str:
    val = _require_key(obj, key)
    if not _is_valid_ts(val):
        raise ValidationError(400, "INVALID_FIELD")
    return val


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
    _require_str(cust, "id")
    _require_enum(cust, "segment", SEGMENTS)
    _require_enum(cust, "age_band", AGE_BANDS)
    _require_int(cust, "account_age_days", min_val=0)
    _require_int(cust, "last_active_days", min_val=0)
    _require_int(cust, "avg_monthly_out", min_val=0)
    _require_str(cust, "home_geo")


def _validate_counterparty(payload: dict[str, Any]) -> None:
    cp = _require_dict(payload, "counterparty")
    _require_str(cp, "account_id")
    _require_str(cp, "bank")
    _require_str(cp, "name")
    if "first_seen" not in cp:
        raise ValidationError(400, "MISSING_FIELD")
    fs = cp["first_seen"]
    if fs is not None and not _is_valid_date(fs):
        raise ValidationError(400, "INVALID_FIELD")


def _validate_beneficiary(payload: dict[str, Any]) -> None:
    ben = _require_dict(payload, "beneficiary")
    _require_str(ben, "account_id")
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


def _validate_config(payload: dict[str, Any]) -> None:
    cfg = _require_dict(payload, "config")
    _require_ts(cfg, "night_start")
    _require_ts(cfg, "night_end")
    _require_int(cfg, "hold_capacity_per_hour", min_val=0)
    _require_int(cfg, "gap_timeout_ms", min_val=1)
    accounts = _require_key(cfg, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_str(acc, "account_id")
        _require_str(acc, "customer_id")
        _require_int(acc, "balance")
    _require_dict(cfg, "rules")


def validate_event(
    payload: dict[str, Any],
    get_session_accounts: Callable[[str], Optional[set[str]]],
) -> None:
    # 1. Envelope
    session_id = _require_str(payload, "session_id")
    _require_int(payload, "seq", min_val=1)
    event_type = _require_str(payload, "type")
    _require_ts(payload, "ts")
    _require_ts(payload, "received_at")

    # 2. Event type
    if event_type not in EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    if event_type == "SESSION_START" and payload["seq"] != 1:
        raise ValidationError(400, "INVALID_FIELD")

    # 3. Session existence
    session_accounts = get_session_accounts(session_id)
    if event_type != "SESSION_START" and session_accounts is None:
        raise ValidationError(400, "UNKNOWN_SESSION")

    # 4. Type-specific fields
    if event_type == "SESSION_START":
        _validate_config(payload)
    elif event_type == "SESSION_END":
        pass
    elif event_type == "RULES_UPDATE":
        _require_dict(payload, "rules")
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

    # 5. Account checks
    if event_type in MONEY_TYPES:
        assert session_accounts is not None
        if payload["account_id"] not in session_accounts:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
        if event_type == "TRANSFER" and payload["rail"] == "INTERNAL":
            if payload["counterparty"]["account_id"] not in session_accounts:
                raise ValidationError(400, "UNKNOWN_ACCOUNT")
