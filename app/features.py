from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable, Optional

from app.validate import MONEY_OUT_TYPES

# All valid built-in fact keywords
BUILTIN_FACTS = {
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}

_OUT_TYPES = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}


def _get_path(event: dict[str, Any], path: str) -> Any:
    cur: Any = event
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _key_token(val: Any) -> Optional[tuple[str, Any]]:
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        return None
    return (type(val).__name__, val)


def parse_ts_epoch(ts_str: str) -> int:
    return int(datetime.fromisoformat(ts_str).timestamp())


def parse_ts_dt(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str)


@dataclass(frozen=True)
class FeatureSpec:
    event_types: frozenset[str]
    key_path: str
    window_mins: Optional[int]  # None for "latest" / "mins_since"
    agg: str  # "count", "sum_amount", "max_amount", "distinct", "mins_since", "latest_field"
    include_current: bool
    empty_value: Any  # 0 or None
    distinct_path: Optional[str] = None
    latest_path: Optional[str] = None
    extra_filter: Optional[Callable[[dict[str, Any]], bool]] = None


def _is_failed_login(ev: dict[str, Any]) -> bool:
    return ev.get("success") is False


def _is_success_login(ev: dict[str, Any]) -> bool:
    return ev.get("success") is True


def _is_big_amount(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return type(amt) is int and amt >= 10000


def _is_small_amount(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return type(amt) is int and amt <= 100


def _is_new_counterparty_transfer(ev: dict[str, Any]) -> bool:
    cp = ev.get("counterparty")
    return isinstance(cp, dict) and cp.get("first_seen") is None


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec(
        event_types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_mins=90,
        agg="distinct",
        include_current=True,
        empty_value=0,
        distinct_path="agent_id",
    ),
    "f.bills_20m": FeatureSpec(
        event_types=frozenset({"BILL_PAY"}),
        key_path="account_id",
        window_mins=20,
        agg="count",
        include_current=False,
        empty_value=0,
    ),
    "f.card_30m": FeatureSpec(
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=30,
        agg="count",
        include_current=False,
        empty_value=0,
    ),
    "f.card_cnt_5m": FeatureSpec(
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=5,
        agg="count",
        include_current=False,
        empty_value=0,
    ),
    "f.card_count_10m": FeatureSpec(
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=10,
        agg="count",
        include_current=False,
        empty_value=0,
    ),
    "f.card_max_120m": FeatureSpec(
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=120,
        agg="max_amount",
        include_current=True,
        empty_value=None,
    ),
    "f.card_max_30m": FeatureSpec(
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=30,
        agg="max_amount",
        include_current=False,
        empty_value=None,
    ),
    "f.card_txn_15m": FeatureSpec(
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=15,
        agg="count",
        include_current=False,
        empty_value=0,
    ),
    "f.cash_count_60m": FeatureSpec(
        event_types=frozenset({"MFS_CASHOUT"}),
        key_path="customer.id",
        window_mins=60,
        agg="count",
        include_current=False,
        empty_value=0,
    ),
    "f.cash_max_45m": FeatureSpec(
        event_types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_mins=45,
        agg="max_amount",
        include_current=False,
        empty_value=None,
    ),
    "f.cashouts_10m": FeatureSpec(
        event_types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_mins=10,
        agg="count",
        include_current=False,
        empty_value=0,
    ),
    "f.cp_senders_30m": FeatureSpec(
        event_types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_mins=30,
        agg="distinct",
        include_current=True,
        empty_value=0,
        distinct_path="account_id",
    ),
    "f.cust_amt_60m": FeatureSpec(
        event_types=frozenset({"TRANSFER", "LOGIN"}),
        key_path="customer.id",
        window_mins=60,
        agg="sum_amount",
        include_current=False,
        empty_value=0,
    ),
    "f.dev_big_60m": FeatureSpec(
        event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
        key_path="device_id",
        window_mins=60,
        agg="count",
        include_current=False,
        empty_value=0,
        extra_filter=_is_big_amount,
    ),
    "f.dev_fail_30m": FeatureSpec(
        event_types=frozenset({"LOGIN"}),
        key_path="device_id",
        window_mins=30,
        agg="count",
        include_current=False,
        empty_value=0,
        extra_filter=_is_failed_login,
    ),
    "f.dev_people_60m": FeatureSpec(
        event_types=frozenset({"LOGIN", "TRANSFER"}),
        key_path="device_id",
        window_mins=60,
        agg="distinct",
        include_current=False,
        empty_value=0,
        distinct_path="customer.id",
    ),
    "f.devices_60m": FeatureSpec(
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=60,
        agg="distinct",
        include_current=False,
        empty_value=0,
        distinct_path="device_id",
    ),
    "f.failed_25m": FeatureSpec(
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=25,
        agg="count",
        include_current=False,
        empty_value=0,
        extra_filter=_is_failed_login,
    ),
    "f.last_memo": FeatureSpec(
        event_types=frozenset({"TRANSFER"}),
        key_path="account_id",
        window_mins=None,
        agg="latest_field",
        include_current=False,
        empty_value=None,
        latest_path="memo",
    ),
    "f.last_out_memo": FeatureSpec(
        event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
        key_path="account_id",
        window_mins=None,
        agg="latest_field",
        include_current=False,
        empty_value=None,
        latest_path="memo",
    ),
    "f.last_reset_method": FeatureSpec(
        event_types=frozenset({"PASSWORD_RESET"}),
        key_path="customer.id",
        window_mins=None,
        agg="latest_field",
        include_current=False,
        empty_value=None,
        latest_path="method",
    ),
    "f.mins_since_device_change": FeatureSpec(
        event_types=frozenset({"DEVICE_CHANGE"}),
        key_path="customer.id",
        window_mins=None,
        agg="mins_since",
        include_current=False,
        empty_value=None,
    ),
    "f.mins_since_fail": FeatureSpec(
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=None,
        agg="mins_since",
        include_current=False,
        empty_value=None,
        extra_filter=_is_failed_login,
    ),
    "f.mins_since_login": FeatureSpec(
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=None,
        agg="mins_since",
        include_current=False,
        empty_value=None,
        extra_filter=_is_success_login,
    ),
    "f.mins_since_out": FeatureSpec(
        event_types=frozenset(_OUT_TYPES),
        key_path="account_id",
        window_mins=None,
        agg="mins_since",
        include_current=False,
        empty_value=None,
    ),
    "f.mins_since_reset": FeatureSpec(
        event_types=frozenset({"PASSWORD_RESET"}),
        key_path="customer.id",
        window_mins=None,
        agg="mins_since",
        include_current=False,
        empty_value=None,
    ),
    "f.mins_since_sim_swap": FeatureSpec(
        event_types=frozenset({"SIM_SWAP"}),
        key_path="customer.id",
        window_mins=None,
        agg="mins_since",
        include_current=False,
        empty_value=None,
    ),
    "f.new_device": FeatureSpec(
        event_types=frozenset({"DEVICE_CHANGE"}),
        key_path="customer.id",
        window_mins=None,
        agg="latest_field",
        include_current=False,
        empty_value=None,
        latest_path="new_device_id",
    ),
    "f.out_cnt_60m": FeatureSpec(
        event_types=frozenset(_OUT_TYPES),
        key_path="account_id",
        window_mins=60,
        agg="count",
        include_current=False,
        empty_value=0,
    ),
    "f.out_new_sum_90m": FeatureSpec(
        event_types=frozenset({"TRANSFER"}),
        key_path="account_id",
        window_mins=90,
        agg="sum_amount",
        include_current=False,
        empty_value=0,
        extra_filter=_is_new_counterparty_transfer,
    ),
    "f.out_sum_30m_inc": FeatureSpec(
        event_types=frozenset(_OUT_TYPES),
        key_path="account_id",
        window_mins=30,
        agg="sum_amount",
        include_current=True,
        empty_value=0,
    ),
    "f.payers_60m": FeatureSpec(
        event_types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_mins=60,
        agg="distinct",
        include_current=False,
        empty_value=0,
        distinct_path="account_id",
    ),
    "f.senders_15m": FeatureSpec(
        event_types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_mins=15,
        agg="distinct",
        include_current=True,
        empty_value=0,
        distinct_path="account_id",
    ),
    "f.senders_to_cp_60m": FeatureSpec(
        event_types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_mins=60,
        agg="distinct",
        include_current=True,
        empty_value=0,
        distinct_path="account_id",
    ),
    "f.small_card_10m": FeatureSpec(
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=10,
        agg="count",
        include_current=False,
        empty_value=0,
        extra_filter=_is_small_amount,
    ),
    "f.tr_max_60m": FeatureSpec(
        event_types=frozenset({"TRANSFER"}),
        key_path="account_id",
        window_mins=60,
        agg="max_amount",
        include_current=False,
        empty_value=None,
    ),
}

for _n in (20, 30, 45, 60):
    FEATURE_SPECS[f"f.failed_logins_{_n}m"] = FeatureSpec(
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=_n,
        agg="count",
        include_current=False,
        empty_value=0,
        extra_filter=_is_failed_login,
    )

for _n in (10, 15, 20, 25, 30):
    FEATURE_SPECS[f"f.out_count_{_n}m"] = FeatureSpec(
        event_types=frozenset(_OUT_TYPES),
        key_path="account_id",
        window_mins=_n,
        agg="count",
        include_current=False,
        empty_value=0,
    )

for _n in (15, 30, 60, 90):
    FEATURE_SPECS[f"f.out_sum_{_n}m"] = FeatureSpec(
        event_types=frozenset(_OUT_TYPES),
        key_path="account_id",
        window_mins=_n,
        agg="sum_amount",
        include_current=False,
        empty_value=0,
    )

ALL_KEYWORDS = BUILTIN_FACTS | set(FEATURE_SPECS.keys())

EVENT_FIELD_KEYWORDS = frozenset(
    {
        "event.type",
        "event.amount",
        "event.account_id",
        "event.customer.id",
        "event.customer.segment",
        "event.customer.age_band",
        "event.customer.account_age_days",
        "event.customer.last_active_days",
        "event.customer.avg_monthly_out",
        "event.customer.home_geo",
        "event.geo",
        "event.device_id",
        "event.rail",
        "event.memo",
        "event.counterparty.account_id",
        "event.counterparty.bank",
        "event.counterparty.name",
        "event.counterparty.first_seen",
        "event.agent_id",
        "event.card_id",
        "event.merchant.id",
        "event.merchant.category",
        "event.merchant.country",
        "event.entry_mode",
        "event.biller_category",
        "event.source",
        "event.source_country",
        "event.success",
        "event.old_device_id",
        "event.new_device_id",
        "event.method",
        "event.beneficiary.account_id",
        "event.beneficiary.bank",
        "event.beneficiary.name",
        "event.ref_seq",
        "event.verdict",
    }
)


def compute_builtin(
    name: str,
    event: dict[str, Any],
    avail_before: int,
    history: list[tuple[int, dict[str, Any]]],
    fraud_payees: set[str],
) -> Any:
    etype = event["type"]
    is_money_out = etype in MONEY_OUT_TYPES

    if name == "account.balance":
        return avail_before if is_money_out else None

    if name == "txn.hour":
        if not is_money_out:
            return None
        return parse_ts_dt(event["ts"]).hour

    if name == "txn.geo_is_home":
        if etype not in ("TRANSFER", "MFS_CASHOUT"):
            return None
        geo = event.get("geo")
        if geo is None:
            return None
        return geo == event["customer"]["home_geo"]

    if name == "txn.amount_pct_of_monthly_avg":
        if not is_money_out:
            return None
        avg = event["customer"]["avg_monthly_out"]
        return (event["amount"] * 100) // max(1, avg)

    if etype != "TRANSFER":
        return None

    cp = event["counterparty"]
    if name == "counterparty.is_new":
        return cp["first_seen"] is None

    if name == "counterparty.first_seen_days":
        fs = cp["first_seen"]
        if fs is None:
            return None
        ev_date = parse_ts_dt(event["ts"]).date()
        fs_date = date.fromisoformat(fs)
        return (ev_date - fs_date).days

    if name == "counterparty.confirmed_fraud":
        return cp["account_id"] in fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        cust_id = event["customer"]["id"]
        payee_id = cp["account_id"]
        cur_epoch = parse_ts_epoch(event["ts"])
        for past_epoch, past_ev in reversed(history):
            if past_ev["type"] == "BENEFICIARY_ADD":
                if (
                    _get_path(past_ev, "customer.id") == cust_id
                    and _get_path(past_ev, "beneficiary.account_id") == payee_id
                ):
                    return (cur_epoch - past_epoch) // 60
        return None

    return None


def compute_feature(
    name: str,
    event: dict[str, Any],
    cur_epoch: int,
    history: list[tuple[int, dict[str, Any]]],
) -> Any:
    spec = FEATURE_SPECS[name]
    cur_key = _key_token(_get_path(event, spec.key_path))
    if cur_key is None:
        return None

    min_epoch = cur_epoch - spec.window_mins * 60 if spec.window_mins is not None else None

    if spec.agg in ("mins_since", "latest_field"):
        # Latest matching earlier event (history is in ascending seq/ts order)
        for past_epoch, past_ev in reversed(history):
            if past_ev["type"] not in spec.event_types:
                continue
            if _key_token(_get_path(past_ev, spec.key_path)) != cur_key:
                continue
            if spec.extra_filter is not None and not spec.extra_filter(past_ev):
                continue
            if spec.agg == "mins_since":
                return (cur_epoch - past_epoch) // 60
            # latest_field
            assert spec.latest_path is not None
            return _get_path(past_ev, spec.latest_path)
        return spec.empty_value

    # Windowed aggregations: scan backwards while within window
    candidates: list[dict[str, Any]] = []
    if spec.include_current:
        if event["type"] in spec.event_types:
            if spec.extra_filter is None or spec.extra_filter(event):
                candidates.append(event)

    for past_epoch, past_ev in reversed(history):
        if min_epoch is not None and past_epoch < min_epoch:
            continue
        if past_epoch > cur_epoch:
            continue
        if past_ev["type"] not in spec.event_types:
            continue
        if _key_token(_get_path(past_ev, spec.key_path)) != cur_key:
            continue
        if spec.extra_filter is not None and not spec.extra_filter(past_ev):
            continue
        candidates.append(past_ev)

    if spec.agg == "count":
        return len(candidates)

    if spec.agg == "sum_amount":
        total = 0
        for ev in candidates:
            amt = ev.get("amount")
            if type(amt) is int:
                total += amt
        return total

    if spec.agg == "max_amount":
        best: Optional[int] = None
        for ev in candidates:
            amt = ev.get("amount")
            if type(amt) is int:
                if best is None or amt > best:
                    best = amt
        return best if best is not None else spec.empty_value

    if spec.agg == "distinct":
        assert spec.distinct_path is not None
        seen: set[tuple[str, Any]] = set()
        for ev in candidates:
            tok = _key_token(_get_path(ev, spec.distinct_path))
            if tok is not None:
                seen.add(tok)
        return len(seen)

    return spec.empty_value


def compute_needed_facts(
    needed_names: set[str],
    event: dict[str, Any],
    avail_before: int,
    history: list[tuple[int, dict[str, Any]]],
    fraud_payees: set[str],
) -> dict[str, Any]:
    cur_epoch = parse_ts_epoch(event["ts"])
    out: dict[str, Any] = {}
    for name in sorted(needed_names):
        if name in BUILTIN_FACTS:
            out[name] = compute_builtin(name, event, avail_before, history, fraud_payees)
        elif name in FEATURE_SPECS:
            out[name] = compute_feature(name, event, cur_epoch, history)
    return out
