from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger("nightwatch.fallback")


class _UnparseableClause(Exception):
    """Raised when deterministic fallback cannot confidently map a rule clause."""

_REASONS = [
    ("account takeover", "ACCOUNT_TAKEOVER"),
    ("mule activity", "MULE_ACTIVITY"),
    ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("card testing", "CARD_TESTING"),
    ("dormant reactivation", "DORMANT_REACTIVATION"),
    ("no fraud reason", "NONE"),
]


def _extract_outcome(text: str) -> Optional[tuple[str, str, bool, bool]]:
    low = text.lower()
    if "decline it" in low or re.search(r"\bdecline\b", low):
        decision = "DECLINE"
    elif "hold it" in low or re.search(r"\bhold\b", low):
        decision = "HOLD"
    elif "approve it" in low or re.search(r"\bapprove\b", low):
        decision = "APPROVE"
    else:
        return None

    reason = None
    for phrase, code in _REASONS:
        if phrase in low:
            reason = code
            break
    if reason is None:
        return None

    freeze = decision == "DECLINE" and "freeze the account" in low
    if "don't check any further rules" in low or "do not check any further rules" in low:
        stop = True
    elif "keep checking the rest" in low:
        stop = False
    else:
        return None
    return decision, reason, freeze, stop


def _mask(text: str) -> tuple[str, list[str], list[str]]:
    quotes: list[str] = []
    parens: list[str] = []

    def _rep_q(m: re.Match[str]) -> str:
        idx = len(quotes)
        quotes.append(m.group(1))
        return f"__Q{idx}__"

    def _rep_p(m: re.Match[str]) -> str:
        idx = len(parens)
        parens.append(m.group(1))
        return f"__P{idx}__"

    s = re.sub(r'"([^"]*)"', _rep_q, text)
    s = re.sub(r"\(([^()]*)\)", _rep_p, s)
    return s, quotes, parens


def _unmask_str(s: str, quotes: list[str], parens: list[str]) -> str:
    s = re.sub(r"__P(\d+)__", lambda m: f"({parens[int(m.group(1))]})", s)
    s = re.sub(r"__Q(\d+)__", lambda m: f'"{quotes[int(m.group(1))]}"', s)
    return s


def _extract_quotes_in(s: str, quotes: list[str]) -> list[str]:
    return [quotes[int(i)] for i in re.findall(r"__Q(\d+)__", s)]


def _extract_condition_text(masked: str) -> str:
    s = masked.strip()
    # Strip trailing outcome sentence after period: ". Once that matches, ..." or ". Decline it ..."
    s = re.sub(r"\.\s*Once that matches,.*$", "", s, flags=re.I)
    s = re.sub(
        r"\.\s*(?:Decline|Hold|Approve)\s+it\b.*$",
        "",
        s,
        flags=re.I,
    )
    # Strip trailing ", then decline/hold/approve it ..." (condition-first rules)
    if not re.match(r"^(?:Decline|Hold|Approve)\s+it\b", s, re.I):
        s = re.sub(
            r",?\s*(?:then\s+)?(?:decline|hold|approve)\s+it\b.*$",
            "",
            s,
            flags=re.I,
        )
    # Strip leading outcome-first header: "Hold it ... when ...:" or "Decline it ... when three things come together:"
    s = re.sub(
        r"^(?:Decline|Hold|Approve)\s+it\b.*?\b(?:when|if)\s+"
        r"(?:(?:two|three|four|five|\d+)\s+things\s+come\s+together:|"
        r"all\s+of\s+these\s+(?:are\s+true|hold):|"
        r"both\s+of\s+these\s+hold:|"
        r"any\s+one\s+of\s+these\s+holds:)?\s*",
        "",
        s,
        flags=re.I,
    )
    # Strip leading If / When
    s = re.sub(r"^(?:If|When)\s+", "", s, flags=re.I)
    return s.strip(" .,;")


def _extract_op_val(clause: str, quotes: list[str], default_bool: Optional[bool] = None) -> tuple[str, Any]:
    low = clause.lower()
    if "is missing or null" in low:
        return "is_missing", None

    if "contains any of these" in low:
        return "contains_any", _extract_quotes_in(clause, quotes)

    m = re.search(r"is none of(?:\s+these)?(?:\s*:\s*|\s+)(.+)$", clause, re.I)
    if m:
        rhs = m.group(1)
        if "empty list" in rhs.lower():
            return "not_in", []
        qvals = _extract_quotes_in(rhs, quotes)
        if qvals:
            return "not_in", qvals
        return "not_in", [int(n) for n in re.findall(r"-?\d+", rhs)]

    m = re.search(r"is one of(?:\s+these)?(?:\s*:\s*|\s+)(.+)$", clause, re.I)
    if m:
        rhs = m.group(1)
        if "empty list" in rhs.lower():
            return "in", []
        qvals = _extract_quotes_in(rhs, quotes)
        if qvals:
            return "in", qvals
        return "in", [int(n) for n in re.findall(r"-?\d+", rhs)]

    # Typed mismatch literals
    m_num = re.search(r"the number (-?\d+)", low)
    m_str = re.search(r"the string __Q(\d+)__", clause)
    if "is not equal to" in low or "something other than" in low:
        if m_num:
            return "neq", int(m_num.group(1))
        if m_str:
            return "neq", quotes[int(m_str.group(1))]
        qvals = _extract_quotes_in(clause, quotes)
        if qvals:
            return "neq", qvals[-1]
        if "true" in low:
            return "neq", True
        if "false" in low:
            return "neq", False
        nums = re.findall(r"-?\d+", clause)
        if nums:
            return "neq", int(nums[-1])

    # Numeric comparisons (strip window mentions first so window ints don't collide)
    cleaned = re.sub(r"\bin the \d+ minutes(?:\s+before this\s+\w+)?", "", clause, flags=re.I)
    cleaned = re.sub(r"of at most \d+\s*taka", "", cleaned, flags=re.I)
    cleaned = re.sub(r"of \d+\s*taka or more", "", cleaned, flags=re.I)
    clow = cleaned.lower()

    m_gte = re.search(
        r"(?:at least\s+(-?\d+)|(-?\d+)\s*(?:taka|minutes|mins|days|times|hours)?\s*or more)",
        clow,
    )
    if m_gte:
        return "gte", int(m_gte.group(1) or m_gte.group(2))

    m_lte = re.search(
        r"(?:(?:no more than|at most)\s+(-?\d+)|(-?\d+)\s*(?:taka|minutes|mins|days|times|hours)?\s*(?:ago\s+)?or less)",
        clow,
    )
    if m_lte:
        return "lte", int(m_lte.group(1) or m_lte.group(2))

    m_gt = re.search(r"more than\s+(-?\d+)", clow)
    if m_gt:
        return "gt", int(m_gt.group(1))

    m_lt = re.search(r"(?:less|fewer) than\s+(-?\d+)", clow)
    if m_lt:
        return "lt", int(m_lt.group(1))

    if m_num:
        return "eq", int(m_num.group(1))
    if m_str:
        return "eq", quotes[int(m_str.group(1))]
    qvals = _extract_quotes_in(cleaned, quotes)
    if qvals:
        return "eq", qvals[-1]
    if default_bool is not None:
        return "eq", default_bool
    nums = re.findall(r"-?\d+", cleaned)
    if nums:
        return "eq", int(nums[-1])
    return "eq", True


def _parse_leaf(clause: str, quotes: list[str], parens: list[str]) -> dict[str, Any]:
    full = _unmask_str(clause, quotes, parens)
    low = full.lower().strip()

    if "all of an empty list of conditions" in low:
        return {"all": []}
    if "any one of an empty list of conditions" in low:
        return {"any": []}

    # Risk score or explicitly unlisted metrics
    if any(tok in low for tok in ("risk score", "trust score", "fraud score", "credit score")):
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "x.undefined", "op": op, "value": val}

    # --- Built-in & customer fields ---
    if "aged 60 or more" in low:
        return {"fact": "event.customer.age_band", "op": "eq", "value": "60+"}

    if "age band" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.customer.age_band", "op": op, "value": val}

    for seg_phrase, seg_val in (
        ("elderly customer", "ELDERLY"),
        ("student customer", "STUDENT"),
        ("salaried customer", "SALARIED"),
        ("business customer", "BUSINESS"),
        ("expat family customer", "EXPAT_FAMILY"),
        ("general customer", "GENERAL"),
    ):
        if seg_phrase in low:
            return {"fact": "event.customer.segment", "op": "eq", "value": seg_val}

    if "last active" in low and "days" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.customer.last_active_days", "op": op, "value": val}

    if "account is" in low and "days old" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.customer.account_age_days", "op": op, "value": val}

    if "at the customer's home geo" in low or "is the customer's home geo" in low:
        op, val = _extract_op_val(clause, quotes, default_bool=True)
        return {"fact": "txn.geo_is_home", "op": op, "value": val}

    if "home geo" in low and "transfer's geo" not in low and "event's geo" not in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.customer.home_geo", "op": op, "value": val}

    if "usual" in low and ("city" in low or "district" in low) and "outside" in low:
        return {"fact": "txn.geo_is_home", "op": "eq", "value": False}

    if "event's geo" in low or "event geo" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.geo", "op": op, "value": val}

    if "percentage of" in low and "monthly" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "txn.amount_pct_of_monthly_avg", "op": op, "value": val}

    if "spendable balance" in low or "available balance" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "account.balance", "op": op, "value": val}

    if "dhaka hour" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "txn.hour", "op": op, "value": val}

    # --- SIM / Device / Password reset / Memos ---
    if "sim" in low and "swap" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.mins_since_sim_swap", "op": op, "value": val}

    if "new device" in low and "latest device change" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.new_device", "op": op, "value": val}

    if "changed their device" in low or ("device change" in low and "minutes" in low):
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.mins_since_device_change", "op": op, "value": val}

    if "password reset method" in low or "reset method" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.last_reset_method", "op": op, "value": val}

    if "reset their password" in low or ("password reset" in low and "minutes" in low):
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.mins_since_reset", "op": op, "value": val}

    if "latest earlier transfer or mfs cash-out" in low and "memo" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.last_out_memo", "op": op, "value": val}

    if "latest earlier transfer" in low and "memo" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.last_memo", "op": op, "value": val}

    if "memo" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.memo", "op": op, "value": val}

    # --- Device features ---
    if "this device" in low or "the device" in low:
        if "distinct customers" in low:
            op, val = _extract_op_val(clause, quotes)
            return {"fact": "f.dev_people_60m", "op": op, "value": val}
        if "10000" in low:
            cleaned = re.sub(r"of 10000\s*taka or more", "", clause, flags=re.I)
            op, val = _extract_op_val(cleaned, quotes)
            return {"fact": "f.dev_big_60m", "op": op, "value": val}
        if "failed" in low:
            op, val = _extract_op_val(clause, quotes)
            return {"fact": "f.dev_fail_30m", "op": op, "value": val}

    if "distinct devices" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.devices_60m", "op": op, "value": val}

    # --- Login features ---
    if "successful login" in low and "minutes" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.mins_since_login", "op": op, "value": val}

    if "failed" in low and ("log in" in low or "login" in low):
        m_win = re.search(r"in the (\d+) minutes", low)
        if m_win:
            w = int(m_win.group(1))
            if w == 25:
                fact = "f.failed_25m"
            elif w in (20, 30, 45, 60):
                fact = f"f.failed_logins_{w}m"
            else:
                fact = "x.undefined"
            op, val = _extract_op_val(clause, quotes)
            return {"fact": fact, "op": op, "value": val}
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.mins_since_fail", "op": op, "value": val}

    # --- Counterparty & payee sender features ---
    if "confirmed this payee as a fraudster" in low or "confirmed_fraud" in low:
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}

    if "added this payee as a beneficiary" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "counterparty.mins_since_beneficiary_add", "op": op, "value": val}

    if ("distinct accounts" in low or "distinct sender accounts" in low) and (
        "payee" in low or "transferred to" in low or "transfers to" in low
    ):
        m_win = re.search(r"in the (\d+) minutes", low)
        w = int(m_win.group(1)) if m_win else 0
        inc = "including this" in low or "this one also counts" in low
        if w == 15:
            fact = "f.senders_15m"
        elif w == 30:
            fact = "f.cp_senders_30m"
        elif w == 60:
            fact = "f.senders_to_cp_60m" if inc else "f.payers_60m"
        else:
            fact = "x.undefined"
        op, val = _extract_op_val(clause, quotes)
        return {"fact": fact, "op": op, "value": val}

    if "payee's bank" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.counterparty.bank", "op": op, "value": val}

    if "payee's name" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.counterparty.name", "op": op, "value": val}

    if "payee is new" in low:
        op, val = _extract_op_val(clause, quotes, default_bool=True)
        return {"fact": "counterparty.is_new", "op": op, "value": val}

    if "never paid" in low:
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}

    if "payee they have paid before" in low or "existing payee" in low:
        return {"fact": "counterparty.is_new", "op": "eq", "value": False}

    if "first paid" in low and "days" in low:
        op, val = _extract_op_val(clause, quotes)
        leaf = {"fact": "counterparty.first_seen_days", "op": op, "value": val}
        if "it's a transfer" in low or "it is a transfer" in low:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "TRANSFER"}, leaf]}
        return leaf

    # --- Outgoing payments (count, sum, mins_since) MUST come before card/mfs/bill checks because "(transfers, MFS cash-outs, card payments or bill payments)" contains those words ---
    if "outgoing payment" in low:
        m_win = re.search(r"in the (\d+) minutes", low)
        w = int(m_win.group(1)) if m_win else 0
        if "total" in low or "sum" in low:
            if w == 30 and ("including this" in low or "this one also" in low):
                fact = "f.out_sum_30m_inc"
            elif w in (15, 30, 60, 90):
                fact = f"f.out_sum_{w}m"
            else:
                fact = "x.undefined"
        elif m_win:
            if w == 60:
                fact = "f.out_cnt_60m"
            elif w in (10, 15, 20, 25, 30):
                fact = f"f.out_count_{w}m"
            else:
                fact = "x.undefined"
        else:
            fact = "f.mins_since_out"
        op, val = _extract_op_val(clause, quotes)
        return {"fact": fact, "op": op, "value": val}

    # --- Customer / Transfer 60m & new-payee sum ---
    if "earlier transfers or logins" in low and "sum" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.cust_amt_60m", "op": op, "value": val}

    if "largest earlier transfer" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.tr_max_60m", "op": op, "value": val}

    if "earlier transfers to new payees" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.out_new_sum_90m", "op": op, "value": val}

    # --- Card features & fields ---
    if "small payments" in low and "100" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.small_card_10m", "op": op, "value": val}

    if "largest" in low and "card" in low:
        m_win = re.search(r"in the (\d+) minutes", low)
        w = int(m_win.group(1)) if m_win else 0
        fact = "f.card_max_120m" if w == 120 else ("f.card_max_30m" if w == 30 else "x.undefined")
        op, val = _extract_op_val(clause, quotes)
        return {"fact": fact, "op": op, "value": val}

    if ("card" in low or "earlier payments" in low) and re.search(r"in the \d+ minutes", low):
        m_win = re.search(r"in the (\d+) minutes", low)
        w = int(m_win.group(1)) if m_win else 0
        card_map = {5: "f.card_cnt_5m", 10: "f.card_count_10m", 15: "f.card_txn_15m", 30: "f.card_30m"}
        fact = card_map.get(w, "x.undefined")
        op, val = _extract_op_val(clause, quotes)
        return {"fact": fact, "op": op, "value": val}

    if "merchant" in low and "country" in low:
        op, val = _extract_op_val(clause, quotes)
        leaf = {"fact": "event.merchant.country", "op": op, "value": val}
        children: list[dict[str, Any]] = []
        if "card payment" in low:
            children.append({"fact": "event.type", "op": "eq", "value": "CARD_TXN"})
        if re.search(r"\bat\s+pos\b", low):
            children.append({"fact": "event.entry_mode", "op": "eq", "value": "POS"})
        elif re.search(r"\bonline\b", low) and "entry mode" not in low:
            children.append({"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"})
        children.append(leaf)
        return {"all": children} if len(children) > 1 else leaf

    if "merchant" in low and "category" in low:
        op, val = _extract_op_val(clause, quotes)
        leaf = {"fact": "event.merchant.category", "op": op, "value": val}
        if "card payment" in low:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "CARD_TXN"}, leaf]}
        return leaf

    if "entry mode" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.entry_mode", "op": op, "value": val}

    # --- MFS cashouts ---
    if "distinct agents" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.agents_90m", "op": op, "value": val}

    if "agent" in low:
        op, val = _extract_op_val(clause, quotes)
        leaf = {"fact": "event.agent_id", "op": op, "value": val}
        if "mfs cash-out" in low:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "MFS_CASHOUT"}, leaf]}
        return leaf

    if "mfs cash-out" in low:
        m_win = re.search(r"in the (\d+) minutes", low)
        w = int(m_win.group(1)) if m_win else 0
        if "largest" in low and w == 45:
            fact = "f.cash_max_45m"
        elif "customer" in low and w == 60:
            fact = "f.cash_count_60m"
        elif w == 10:
            fact = "f.cashouts_10m"
        else:
            fact = "x.undefined"
        op, val = _extract_op_val(clause, quotes)
        return {"fact": fact, "op": op, "value": val}

    # --- Bills ---
    if "biller category" in low:
        op, val = _extract_op_val(clause, quotes)
        leaf = {"fact": "event.biller_category", "op": op, "value": val}
        if "bill payment" in low:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "BILL_PAY"}, leaf]}
        return leaf

    if "paid" in low and "bills" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.bills_20m", "op": op, "value": val}

    # --- Rail ---
    if "rail" in low or any(r in low for r in ("rtgs", "npsb", "beftn", "internal")):
        if "is one of" in low or "is none of" in low:
            op, val = _extract_op_val(clause, quotes)
            return {"fact": "event.rail", "op": op, "value": val}
        for rail in ("RTGS", "NPSB", "BEFTN", "INTERNAL"):
            if rail.lower() in low:
                leaf = {"fact": "event.rail", "op": "eq", "value": rail}
                if "it is a transfer" in low or "it's a transfer" in low:
                    return {"all": [{"fact": "event.type", "op": "eq", "value": "TRANSFER"}, leaf]}
                return leaf
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.rail", "op": op, "value": val}

    # --- Remaining §2 event.* fields ---
    for phrase, fkw in (
        ("average monthly outgoing", "event.customer.avg_monthly_out"),
        ("old device", "event.old_device_id"),
        ("new device", "event.new_device_id"),
        ("saved payee's bank", "event.beneficiary.bank"),
        ("beneficiary's bank", "event.beneficiary.bank"),
        ("saved payee's name", "event.beneficiary.name"),
        ("beneficiary's name", "event.beneficiary.name"),
        ("saved payee", "event.beneficiary.account_id"),
        ("beneficiary account", "event.beneficiary.account_id"),
        ("payee's account", "event.counterparty.account_id"),
        ("merchant id", "event.merchant.id"),
        ("merchant's id", "event.merchant.id"),
        ("card id", "event.card_id"),
        ("agent id", "event.agent_id"),
        ("device id", "event.device_id"),
        ("on device", "event.device_id"),
        ("source country", "event.source_country"),
        ("incoming remittance from", "event.source_country"),
        ("remittance from", "event.source_country"),
        ("salary source", "event.source"),
        ("salary payer", "event.source"),
        ("who paid the salary", "event.source"),
        ("verdict", "event.verdict"),
        ("login succeeded", "event.success"),
        ("login worked", "event.success"),
        ("reset method", "event.method"),
        ("event type", "event.type"),
    ):
        if phrase in low:
            op, val = _extract_op_val(clause, quotes)
            leaf = {"fact": fkw, "op": op, "value": val}
            if "salary credit" in low:
                return {"all": [{"fact": "event.type", "op": "eq", "value": "SALARY_CREDIT"}, leaf]}
            if "incoming remittance" in low:
                return {"all": [{"fact": "event.type", "op": "eq", "value": "REMITTANCE_IN"}, leaf]}
            if "this is a transfer" in low or "it is a transfer" in low or "it's a transfer" in low:
                return {"all": [{"fact": "event.type", "op": "eq", "value": "TRANSFER"}, leaf]}
            return leaf

    # --- Generic amount ---
    if "amount" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.amount", "op": op, "value": val}

    raise _UnparseableClause(full)


def _protect_non_splitting_phrases(s: str) -> str:
    p = s
    p = re.sub(r"\bmissing or null\b", "missing_OR_null", p, flags=re.I)
    p = re.sub(r"\bcity or district\b", "city_OR_district", p, flags=re.I)
    p = re.sub(r" or more\b", "_OR_more", p, flags=re.I)
    p = re.sub(r" or less\b", "_OR_less", p, flags=re.I)
    p = re.sub(r"\btransfers? or logins?\b", "transfers_OR_logins", p, flags=re.I)
    p = re.sub(r"\btransfers? or mfs cash-outs?\b", "transfers_OR_mfs", p, flags=re.I)
    p = re.sub(r"\blogging in or transferring\b", "logging_in_OR_transferring", p, flags=re.I)
    p = re.sub(r"\blogins? or transfers?\b", "logins_OR_transfers", p, flags=re.I)
    p = re.sub(r",\s*ignoring case:", "__COMMA__ ignoring case:", p, flags=re.I)
    p = re.sub(r",\s*which is (?:never|always) true", lambda m: m.group(0).replace(",", "__COMMA__"), p, flags=re.I)
    p = re.sub(
        r"(contains any of these__COMMA__\s*ignoring case:\s*(?:__Q\d+__(?:\s*,\s*__Q\d+__)*))",
        lambda m: m.group(1).replace(",", "__COMMA__"),
        p,
        flags=re.I,
    )
    p = re.sub(
        r"(is (?:one|none) of(?:\s+these)?(?:\s*:\s*|\s+)(?:__Q\d+__|-?\d+)(?:\s*,\s*(?:__Q\d+__|-?\d+))*)",
        lambda m: m.group(1).replace(",", "__COMMA__"),
        p,
        flags=re.I,
    )
    return p


def _restore_phrases(s: str) -> str:
    return (
        s.replace("missing_OR_null", "missing or null")
        .replace("city_OR_district", "city or district")
        .replace("_OR_more", " or more")
        .replace("_OR_less", " or less")
        .replace("transfers_OR_logins", "transfers or logins")
        .replace("transfers_OR_mfs", "transfer or MFS cash-out")
        .replace("logging_in_OR_transferring", "logging in or transferring")
        .replace("logins_OR_transfers", "logins or transfers")
        .replace("__COMMA__", ",")
    )


def _split_top_or(s: str) -> list[str]:
    p = _protect_non_splitting_phrases(s)
    parts = re.split(r",?\s+or\s+", p)
    return [_restore_phrases(x).strip(" ,.") for x in parts if x.strip(" ,.")]


def _split_top_and(s: str) -> list[str]:
    p = _protect_non_splitting_phrases(s)
    # Do not split ", or " as an AND boundary!
    p = re.sub(r",\s+or\s+", "__COMMA_OR__", p)
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", p)
    return [_restore_phrases(x.replace("__COMMA_OR__", ", or ")).strip(" ,.") for x in parts if x.strip(" ,.")]


def _flatten_all(children: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in children:
        if "all" in c and len(c["all"]) > 0:
            out.extend(c["all"])
        else:
            out.append(c)
    return out


def _mask_negated_groups(s: str) -> tuple[str, list[str]]:
    """Protect nested 'it is not the case that (both ... and ... | either ... or ...)' before outer splits."""
    groups: list[str] = []
    # Match innermost 'it is not the case that (either ... or ... | both ... and ...)' cleanly
    pattern = re.compile(
        r"it is not the case that\s+(?:"
        r"either\s+[^.;]+?\s+or\s+[^.;]+?(?=(?:,\s*(?:and|or)\b|\.\s|$))|"
        r"both\s+.+?\s+and\s+[^,.;]+"
        r")",
        re.I,
    )
    out = s
    while True:
        # Reverse search so inner negated groups (like inside 'both A and not(either X or Y)') mask first
        matches = list(pattern.finditer(out))
        if not matches:
            break
        changed = False
        for m in reversed(matches):
            txt = m.group(0)
            if txt.lower().startswith("it is not the case that"):
                idx = len(groups)
                groups.append(txt)
                out = out[: m.start()] + f"__NEGGRP{idx}__" + out[m.end() :]
                changed = True
                break
        if not changed:
            break
    return out, groups


def _parse_cond(s: str, quotes: list[str], parens: list[str]) -> dict[str, Any]:
    s = s.strip(" .,;")
    low = s.lower()

    if low.startswith("it is not the case that "):
        inner = s[len("it is not the case that ") :].strip()
        return {"not": _parse_cond(inner, quotes, parens)}

    # Mask inner negated sub-groups before top-level splitting
    if "it is not the case that " in low:
        masked_s, neg_groups = _mask_negated_groups(s)
        if neg_groups:
            def _parse_with_negs(sub: str) -> dict[str, Any]:
                sub = sub.strip(" .,;")
                m_only = re.fullmatch(r"__NEGGRP(\d+)__", sub)
                if m_only:
                    return _parse_cond(neg_groups[int(m_only.group(1))], quotes, parens)
                if "__NEGGRP" not in sub:
                    return _parse_cond(sub, quotes, parens)
                # Replace placeholders inside recursive tree after splitting
                unmasked = re.sub(r"__NEGGRP(\d+)__", lambda m: neg_groups[int(m.group(1))], sub)
                return _parse_cond(unmasked, quotes, parens)

            # Check ", and any one of these holds: <RHS>" or ", and all of these hold: <RHS>"
            m_any_tail = re.search(r",\s*and\s+any\s+one\s+of\s+these\s+(?:holds|is true|are met):\s*(.+)$", masked_s, re.I)
            if m_any_tail:
                prefix = masked_s[: m_any_tail.start()].strip()
                rhs = m_any_tail.group(1).strip()
                and_children = _flatten_all([_parse_with_negs(p) for p in _split_top_and(prefix)])
                # Split rhs on ", or both " / ", or " while keeping "both ... and ..." intact
                or_branches = _split_top_or(rhs)
                or_children = [_parse_with_negs(b) for b in or_branches]
                return {"all": [*and_children, {"any": or_children}]}

            and_parts = _split_top_and(masked_s)
            if len(and_parts) > 1:
                return {"all": _flatten_all([_parse_with_negs(p) for p in and_parts])}
            or_parts = _split_top_or(masked_s)
            if len(or_parts) > 1:
                return {"any": [_parse_with_negs(p) for p in or_parts]}

    # Check ", and any one of these holds: <RHS>"
    m_any_tail = re.search(r",\s*and\s+any\s+one\s+of\s+these\s+(?:holds|is true|are met):\s*(.+)$", s, re.I)
    if m_any_tail:
        prefix = s[: m_any_tail.start()].strip()
        rhs = m_any_tail.group(1).strip()
        and_children = _flatten_all([_parse_cond(p, quotes, parens) for p in _split_top_and(prefix)])
        or_children = [_parse_cond(b, quotes, parens) for b in _split_top_or(rhs)]
        return {"all": [*and_children, {"any": or_children}]}

    # "X, and on top of both of those either Y or Z"
    m_top = re.search(r",?\s*and\s+on\s+top\s+of\s+both\s+of\s+those\s+either\s+(.+)$", s, re.I)
    if m_top:
        prefix = s[: m_top.start()].strip()
        or_part = m_top.group(1).strip()
        and_children = [_parse_cond(p, quotes, parens) for p in _split_top_and(prefix)]
        or_children = [_parse_cond(p, quotes, parens) for p in _split_top_or(or_part)]
        return {"all": [*and_children, {"any": or_children}]}

    # "both A and B" (only if "both " is at start)
    if low.startswith("both "):
        rest = s[5:].strip()
        parts = _split_top_and(rest)
        if len(parts) > 1:
            return {"all": _flatten_all([_parse_cond(p, quotes, parens) for p in parts])}

    # Top-level "either ... or ..." without outer ", and "
    if low.startswith("either ") and ", and " not in low:
        rest = s[7:].strip()
        or_parts = _split_top_or(rest)
        if len(or_parts) > 1:
            return {"any": [_parse_cond(p, quotes, parens) for p in or_parts]}

    # Top-level ", or it's ..." / ", or it is ..." branch split (avoids splitting inner "where X and Y" across branches)
    if re.search(r",\s+or\s+(?:it's|it\s+is)\b", low) and not re.search(r",\s+and\s+", low):
        or_parts = re.split(r",\s+or\s+(?=(?:it's|it\s+is)\b)", s, flags=re.I)
        if len(or_parts) > 1:
            return {"any": [_parse_cond(p, quotes, parens) for p in or_parts]}

    # Check if top-level is pure OR (has top-level ", or " / " or " and NO top-level ", and " / " and ")
    and_parts = _split_top_and(s)
    if len(and_parts) == 1:
        or_parts = _split_top_or(s)
        if len(or_parts) > 1:
            return {"any": [_parse_cond(p, quotes, parens) for p in or_parts]}

    if len(and_parts) > 1:
        children: list[dict[str, Any]] = []
        for ap in and_parts:
            ap_low = ap.lower()
            if ap_low.startswith("either "):
                children.append({"any": [_parse_cond(op_p, quotes, parens) for op_p in _split_top_or(ap[7:])]})
            else:
                c = _parse_cond(ap, quotes, parens)
                if "all" in c and len(c["all"]) > 1:
                    children.extend(c["all"])
                else:
                    children.append(c)
        return {"all": children}

    return _parse_leaf(s, quotes, parens)


def compile_rule_deterministic(rule_meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    text = rule_meta["text"]
    outcome = _extract_outcome(text)
    if outcome is None:
        return None
    decision, reason, freeze, stop = outcome
    masked, quotes, parens = _mask(text)
    cond_text = _extract_condition_text(masked)
    try:
        when = _parse_cond(cond_text, quotes, parens) if cond_text else {"all": []}
    except _UnparseableClause as exc:
        logger.warning("Deterministic fallback could not parse clause in rule %s: %s", rule_meta["id"], exc)
        return None
    logger.warning("Using emergency deterministic fallback parser for rule %s", rule_meta["id"])
    return {
        "id": rule_meta["id"],
        "priority": rule_meta["priority"],
        "enabled": rule_meta["enabled"],
        "when": when,
        "then": {"decision": decision, "reason": reason, "freeze": freeze},
        "stop": stop,
    }
