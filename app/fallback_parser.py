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


_PREFIXED_REASONS = [
    ("as an account takeover", "ACCOUNT_TAKEOVER"),
    ("as mule activity", "MULE_ACTIVITY"),
    ("as a social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("as card testing", "CARD_TESTING"),
    ("as a dormant reactivation", "DORMANT_REACTIVATION"),
    ("with no fraud reason", "NONE"),
]


def _extract_outcome(text: str) -> Optional[tuple[str, str, bool, bool]]:
    masked, _, _ = _mask(text)
    low = masked.lower().replace("\u2019", "'")
    low_d = re.sub(r"\b(?:these|those|things|following)\s+(?:all\s+)?holds?\b", " ", low)
    low_d = re.sub(r"\b(?:both\s+|all\s+|two\s+|three\s+)?conditions?\s+(?:below\s+|above\s+)?holds?\b", " ", low_d)
    low_d = re.sub(r"\bholds?\s*:", " ", low_d)

    found = set(re.findall(r"\b(approve|hold|decline)\s+it\b", low_d))
    if len(found) > 1:
        return None
    if len(found) == 1:
        decision = next(iter(found)).upper()
    else:
        inflected: set[str] = set()
        if re.search(r"\b(?:approve[sd]?|approving)\b", low_d):
            inflected.add("APPROVE")
        if re.search(r"\b(?:decline[sd]?|declining)\b", low_d):
            inflected.add("DECLINE")
        if re.search(r"\b(?:hold|holding|held)\b", low_d):
            inflected.add("HOLD")
        if len(inflected) != 1:
            return None
        decision = next(iter(inflected))

    prefixed_found = {code for phrase, code in _PREFIXED_REASONS if phrase in low}
    if len(prefixed_found) == 1:
        reason = next(iter(prefixed_found))
    elif len(prefixed_found) > 1:
        return None
    else:
        bare_found = {code for phrase, code in _REASONS if phrase in low}
        if len(bare_found) != 1:
            return None
        reason = next(iter(bare_found))

    freeze = decision == "DECLINE" and bool(re.search(r"\bfreez(?:e|es|ing)\s+the\s+account\b", low))
    stop_true = bool(re.search(r"\b(?:don't|do not)\s+check any further rules\b", low))
    stop_false = "keep checking the rest" in low
    if stop_true == stop_false:
        return None
    stop = stop_true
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


_UNQUOTED_ENUM_RE = re.compile(
    r"\b(?:RTGS|BEFTN|NPSB|INTERNAL|18-25|26-35|36-45|46-59|60\+|"
    r"STUDENT|SALARIED|BUSINESS|ELDERLY|EXPAT_FAMILY|GENERAL|"
    r"ONLINE|POS|FRAUD|LEGIT|true|false)\b",
    re.I,
)


def _extract_unquoted_list_items(rhs: str) -> list[Any]:
    out: list[Any] = []
    for tok in _UNQUOTED_ENUM_RE.findall(rhs):
        tlow = tok.lower()
        if tlow == "true":
            out.append(True)
        elif tlow == "false":
            out.append(False)
        else:
            out.append(tok.upper())
    return out


def _win_ok(low_s: str, expected_w: int) -> bool:
    m = re.search(r"in the (\d+) minutes", low_s)
    return m is None or int(m.group(1)) == expected_w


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
        evals = _extract_unquoted_list_items(rhs)
        if evals:
            return "not_in", evals
        return "not_in", [int(n) for n in re.findall(r"-?\d+", rhs)]

    m = re.search(r"is one of(?:\s+these)?(?:\s*:\s*|\s+)(.+)$", clause, re.I)
    if m:
        rhs = m.group(1)
        if "empty list" in rhs.lower():
            return "in", []
        qvals = _extract_quotes_in(rhs, quotes)
        if qvals:
            return "in", qvals
        evals = _extract_unquoted_list_items(rhs)
        if evals:
            return "in", evals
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
    if re.search(r"\b(?:equals|equal to|is)\s+false\b", clow):
        return "eq", False
    if re.search(r"\b(?:equals|equal to|is)\s+true\b", clow):
        return "eq", True
    if re.search(r"\b(?:equals|equal to|is)\s+null\b", clow):
        return "eq", None
    if default_bool is not None:
        return "eq", default_bool
    nums = re.findall(r"-?\d+", cleaned)
    if nums:
        return "eq", int(nums[-1])
    return "eq", True


def _parse_leaf(clause: str, quotes: list[str], parens: list[str]) -> dict[str, Any]:
    full = _unmask_str(clause, quotes, parens)
    low = full.lower().strip()
    clow = clause.lower().strip()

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

    if "segment" in clow:
        for seg_phrase, seg_val in (
            ("elderly customer", "ELDERLY"),
            ("student customer", "STUDENT"),
            ("salaried customer", "SALARIED"),
            ("business customer", "BUSINESS"),
            ("expat family customer", "EXPAT_FAMILY"),
            ("general customer", "GENERAL"),
        ):
            if seg_phrase in low:
                op = "neq" if ("is not equal to" in low or "something other than" in low) else "eq"
                return {"fact": "event.customer.segment", "op": op, "value": seg_val}
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.customer.segment", "op": op, "value": val}

    for seg_phrase, seg_val in (
        ("elderly customer", "ELDERLY"),
        ("student customer", "STUDENT"),
        ("salaried customer", "SALARIED"),
        ("business customer", "BUSINESS"),
        ("expat family customer", "EXPAT_FAMILY"),
        ("general customer", "GENERAL"),
    ):
        if seg_phrase in low:
            op = "neq" if ("is not equal to" in low or "something other than" in low) else "eq"
            return {"fact": "event.customer.segment", "op": op, "value": seg_val}

    if "last active" in low and "days" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.customer.last_active_days", "op": op, "value": val}

    if ("account is" in low and "days old" in low) or "account was opened" in clow:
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
        leaf = {"fact": "event.memo", "op": op, "value": val}
        if "card payment" in clow:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "CARD_TXN"}, leaf]}
        if "mfs cash-out" in clow:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "MFS_CASHOUT"}, leaf]}
        if "bill payment" in clow:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "BILL_PAY"}, leaf]}
        if "it's a transfer" in clow or "it is a transfer" in clow or "this is a transfer" in clow:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "TRANSFER"}, leaf]}
        return leaf

    # --- Device features ---
    if "this device" in low or "the device" in low:
        if "distinct customers" in low:
            op, val = _extract_op_val(clause, quotes)
            return {"fact": "f.dev_people_60m" if _win_ok(low, 60) else "x.undefined", "op": op, "value": val}
        if "10000" in low:
            cleaned = re.sub(r"of 10000\s*taka or more", "", clause, flags=re.I)
            op, val = _extract_op_val(cleaned, quotes)
            return {"fact": "f.dev_big_60m" if _win_ok(low, 60) else "x.undefined", "op": op, "value": val}
        if "failed" in low:
            op, val = _extract_op_val(clause, quotes)
            return {"fact": "f.dev_fail_30m" if _win_ok(low, 30) else "x.undefined", "op": op, "value": val}

    if "distinct devices" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.devices_60m" if _win_ok(low, 60) else "x.undefined", "op": op, "value": val}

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
        op, val = _extract_op_val(clause, quotes, default_bool=True)
        return {"fact": "counterparty.confirmed_fraud", "op": op, "value": val}

    if "added this payee as a beneficiary" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "counterparty.mins_since_beneficiary_add", "op": op, "value": val}

    if ("distinct accounts" in low or "distinct sender accounts" in low) and (
        "payee" in low or "transferred to" in low or "transfers to" in low
    ):
        m_win = re.search(r"in the (\d+) minutes", low)
        w = int(m_win.group(1)) if m_win else 0
        excl = "not counting this" in low or "current event does not count" in low
        inc = ("including this" in low or "this one also counts" in low) and not excl
        if w == 15:
            fact = "x.undefined" if excl else "f.senders_15m"
        elif w == 30:
            fact = "x.undefined" if excl else "f.cp_senders_30m"
        elif w == 60:
            fact = "f.senders_to_cp_60m" if inc else "f.payers_60m"
        else:
            fact = "x.undefined"
        op, val = _extract_op_val(clause, quotes)
        return {"fact": fact, "op": op, "value": val}

    def _wrap_beneficiary_or_transfer(leaf: dict[str, Any]) -> dict[str, Any]:
        if "beneficiary add" in clow or "saved a new payee" in clow:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "BENEFICIARY_ADD"}, leaf]}
        if "it's a transfer" in clow or "it is a transfer" in clow or "this is a transfer" in clow:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "TRANSFER"}, leaf]}
        return leaf

    # --- Beneficiary fields (MUST precede "payee's bank" / "payee's name") ---
    for ben_phrase, ben_fact in (
        ("saved payee's bank", "event.beneficiary.bank"),
        ("beneficiary's bank", "event.beneficiary.bank"),
        ("saved payee's name", "event.beneficiary.name"),
        ("beneficiary's name", "event.beneficiary.name"),
        ("saved payee", "event.beneficiary.account_id"),
        ("beneficiary account", "event.beneficiary.account_id"),
    ):
        if ben_phrase in clow:
            op, val = _extract_op_val(clause, quotes)
            return _wrap_beneficiary_or_transfer({"fact": ben_fact, "op": op, "value": val})

    if "payee's bank" in clow:
        op, val = _extract_op_val(clause, quotes)
        return _wrap_beneficiary_or_transfer({"fact": "event.counterparty.bank", "op": op, "value": val})

    if "payee's name" in clow:
        op, val = _extract_op_val(clause, quotes)
        return _wrap_beneficiary_or_transfer({"fact": "event.counterparty.name", "op": op, "value": val})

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

    if "date this customer first paid" in clow or ("first paid" in clow and "date" in clow):
        op, val = _extract_op_val(clause, quotes)
        return _wrap_beneficiary_or_transfer({"fact": "event.counterparty.first_seen", "op": op, "value": val})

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
        return {"fact": "f.cust_amt_60m" if _win_ok(low, 60) else "x.undefined", "op": op, "value": val}

    if "largest earlier transfer" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.tr_max_60m" if _win_ok(low, 60) else "x.undefined", "op": op, "value": val}

    if "earlier transfers to new payees" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.out_new_sum_90m" if _win_ok(low, 90) else "x.undefined", "op": op, "value": val}

    # --- Card features & fields ---
    if "small payments" in low and "100" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.small_card_10m" if _win_ok(low, 10) else "x.undefined", "op": op, "value": val}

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

    if "entry mode" in low or ("card payment" in low and (re.search(r"\bat\s+pos\b", low) or re.search(r"\bonline\b", low))):
        if "entry mode" in low:
            op, val = _extract_op_val(clause, quotes)
            leaf = {"fact": "event.entry_mode", "op": op, "value": val}
        elif re.search(r"\bat\s+pos\b", low):
            leaf = {"fact": "event.entry_mode", "op": "eq", "value": "POS"}
        else:
            leaf = {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"}
        if "card payment" in low:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "CARD_TXN"}, leaf]}
        return leaf

    # --- MFS cashouts ---
    if "distinct agents" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "f.agents_90m" if _win_ok(low, 90) else "x.undefined", "op": op, "value": val}

    if "agent" in low:
        op, val = _extract_op_val(clause, quotes)
        leaf = {"fact": "event.agent_id", "op": op, "value": val}
        if "mfs cash-out" in low:
            return {"all": [{"fact": "event.type", "op": "eq", "value": "MFS_CASHOUT"}, leaf]}
        return leaf

    if "mfs cash-out" in low and (re.search(r"in the \d+ minutes", low) or "largest" in low or "earlier" in low):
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
        return {"fact": "f.bills_20m" if _win_ok(low, 20) else "x.undefined", "op": op, "value": val}

    # --- Remaining §2 event.* fields ---
    for phrase, fkw in (
        ("average monthly outgoing", "event.customer.avg_monthly_out"),
        ("old device", "event.old_device_id"),
        ("new device", "event.new_device_id"),
        ("payee's account", "event.counterparty.account_id"),
        ("customer's id", "event.customer.id"),
        ("customer id", "event.customer.id"),
        ("customer's own account", "event.account_id"),
        ("account id", "event.account_id"),
        ("account_id", "event.account_id"),
        ("seq of the earlier event", "event.ref_seq"),
        ("event the verdict is about", "event.ref_seq"),
        ("referenced seq", "event.ref_seq"),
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
        if phrase in clow:
            op, val = _extract_op_val(clause, quotes)
            leaf = {"fact": fkw, "op": op, "value": val}
            if "salary credit" in clow:
                return {"all": [{"fact": "event.type", "op": "eq", "value": "SALARY_CREDIT"}, leaf]}
            if "incoming remittance" in clow:
                return {"all": [{"fact": "event.type", "op": "eq", "value": "REMITTANCE_IN"}, leaf]}
            return _wrap_beneficiary_or_transfer(leaf)

    # --- Rail (checked on masked clause after specific event.* fields) ---
    if "rail" in clow or any(re.search(rf"\b{r}\b", clow) for r in ("rtgs", "npsb", "beftn", "internal")):
        if "is one of" in clow or "is none of" in clow:
            op, val = _extract_op_val(clause, quotes)
            return {"fact": "event.rail", "op": op, "value": val}
        for rail in ("RTGS", "NPSB", "BEFTN", "INTERNAL"):
            if re.search(rf"\b{rail.lower()}\b", clow):
                leaf = {"fact": "event.rail", "op": "eq", "value": rail}
                if "it is a transfer" in clow or "it's a transfer" in clow:
                    return {"all": [{"fact": "event.type", "op": "eq", "value": "TRANSFER"}, leaf]}
                return leaf
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.rail", "op": op, "value": val}

    # --- Generic amount ---
    if "amount" in low:
        op, val = _extract_op_val(clause, quotes)
        return {"fact": "event.amount", "op": op, "value": val}

    # --- Standalone event-type checks ---
    for et_phrase, et_code in (
        ("mfs cash-out", "MFS_CASHOUT"),
        ("card payment", "CARD_TXN"),
        ("bill payment", "BILL_PAY"),
        ("salary credit", "SALARY_CREDIT"),
        ("incoming remittance", "REMITTANCE_IN"),
        ("beneficiary add", "BENEFICIARY_ADD"),
        ("password reset", "PASSWORD_RESET"),
        ("device change", "DEVICE_CHANGE"),
        ("sim swap", "SIM_SWAP"),
        ("analyst verdict", "ANALYST_VERDICT"),
        ("login", "LOGIN"),
        ("transfer", "TRANSFER"),
    ):
        if et_phrase in clow and re.search(r"\b(?:is|it's|event)\b", clow):
            op = "neq" if ("is not equal to" in clow or "something other than" in clow) else "eq"
            return {"fact": "event.type", "op": op, "value": et_code}

    raise _UnparseableClause(full)


def _protect_non_splitting_phrases(s: str) -> str:
    p = s
    p = re.sub(
        r"\btransfers?,\s*mfs cash-outs?,\s*card payments?\s+or\s+bill payments?\b",
        "outgoing_payment_4_kinds",
        p,
        flags=re.I,
    )
    p = re.sub(r",\s*counted on a calendar in dhaka\s*,", " counted on a calendar in Dhaka ", p, flags=re.I)
    p = re.sub(r",\s*rounded down\s*,", " rounded down ", p, flags=re.I)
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
        r"(is (?:one|none) of(?:\s+these)?(?:\s*:\s*|\s+)(?:__Q\d+__|[A-Za-z0-9_+-]+)(?:\s*,\s*(?:__Q\d+__|[A-Za-z0-9_+-]+))*)",
        lambda m: m.group(1).replace(",", "__COMMA__"),
        p,
        flags=re.I,
    )
    return p


def _restore_phrases(s: str) -> str:
    return (
        s.replace("outgoing_payment_4_kinds", "outgoing payments (transfers, MFS cash-outs, card payments or bill payments)")
        .replace("missing_OR_null", "missing or null")
        .replace("city_OR_district", "city or district")
        .replace("_OR_more", " or more")
        .replace("_OR_less", " or less")
        .replace("transfers_OR_logins", "transfers or logins")
        .replace("transfers_OR_mfs", "transfer or MFS cash-out")
        .replace("logging_in_OR_transferring", "logging in or transferring")
        .replace("logins_OR_transfers", "logins or transfers")
        .replace("__COMMA__", ",")
    )


_COLON_ALL_RE = re.compile(
    r"(?:all\s+of\s+these(?:\s+(?:are\s+met|are\s+true|hold))?|"
    r"both\s+of\s+these(?:\s+hold)?|"
    r"(?:two|three|four|five|\d+)\s+things(?:\s+come\s+together)?)\s*:\s*",
    re.I,
)
_COLON_ANY_RE = re.compile(
    r"(?:any\s+one\s+of\s+these(?:\s+(?:holds|is\s+true|are\s+met))?|"
    r"either\s+of\s+these(?:\s+holds)?)\s*:\s*",
    re.I,
)
_ON_TOP_RE = re.compile(r"(?:,\s*)?and\s+on\s+top\s+of\s+both\s+of\s+those\s+either\s+", re.I)
_SEP_AND_RE = re.compile(r"(?:,\s*and\b\s*|and\b\s+|,\s*)", re.I)
_SEP_OR_RE = re.compile(r"(?:,\s*or\b\s*|or\b\s+)", re.I)
_LEAF_DELIM_RE = re.compile(r"(?:,\s*(?:and|or)\b|\s+(?:and|or)\b|,)", re.I)


def _flatten_same(kind: str, nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in nodes:
        if kind in n and len(n[kind]) > 0:
            out.extend(n[kind])
        else:
            out.append(n)
    return out


class _CondParser:
    """True recursive-descent parser for §1.7 structured English boolean conditions."""

    def __init__(self, s: str, quotes: list[str], parens: list[str]) -> None:
        self.s = _protect_non_splitting_phrases(s.strip(" .,;"))
        self.quotes = quotes
        self.parens = parens
        self.pos = 0
        self.n = len(self.s)

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.s[self.pos] in " \t\n\r":
            self.pos += 1

    def _peek_match(self, regex: re.Pattern[str]) -> Optional[re.Match[str]]:
        self._skip_ws()
        return regex.match(self.s, self.pos)

    def _starts_ci(self, prefix: str) -> bool:
        self._skip_ws()
        return self.s[self.pos : self.pos + len(prefix)].lower() == prefix

    def _eat_ci(self, prefix: str) -> bool:
        self._skip_ws()
        if self.s[self.pos : self.pos + len(prefix)].lower() == prefix:
            self.pos += len(prefix)
            return True
        return False

    def parse_top(self) -> dict[str, Any]:
        node = self.parse_unit()
        self._skip_ws()
        if self.pos >= self.n:
            return node

        m_top = self._peek_match(_ON_TOP_RE)
        if m_top:
            self.pos = m_top.end()
            rhs = self.parse_or_list()
            left = _flatten_same("all", [node]) if "all" in node else [node]
            out = {"all": [*left, rhs]}
        elif self._peek_match(_SEP_OR_RE):
            out = self.parse_or_list(first=node)
        elif self._peek_match(_SEP_AND_RE):
            out = self.parse_and_list(first=node, top_level=True)
        else:
            out = node

        self._skip_ws()
        if self.pos < self.n:
            raise _UnparseableClause(f"Unconsumed condition tail: {self.s[self.pos:]}")
        return out

    def parse_unit(self) -> dict[str, Any]:
        self._skip_ws()

        # Empty-list condition phrases are leaf atoms even though they start with "all of"/"any one of"
        rem_low = self.s[self.pos :].lower()
        if rem_low.startswith("all of an empty list") or rem_low.startswith("any one of an empty list"):
            return self.parse_leaf_atom()

        if self._eat_ci("it is not the case that "):
            return {"not": self.parse_unit()}

        m_cal = self._peek_match(_COLON_ALL_RE)
        if m_cal:
            self.pos = m_cal.end()
            return self.parse_and_list(colon_group=True)

        m_cny = self._peek_match(_COLON_ANY_RE)
        if m_cny:
            self.pos = m_cny.end()
            return self.parse_or_list(colon_group=True)

        if self._eat_ci("both "):
            u1 = self.parse_unit()
            m_sep = self._peek_match(_SEP_AND_RE)
            if m_sep:
                self.pos = m_sep.end()
                u2 = self.parse_unit()
                return {"all": _flatten_same("all", [u1, u2])}
            return u1

        if self._eat_ci("either "):
            u1 = self.parse_unit()
            m_sep = self._peek_match(_SEP_OR_RE)
            if m_sep:
                self.pos = m_sep.end()
                u2 = self.parse_unit()
                return {"any": _flatten_same("any", [u1, u2])}
            return u1

        return self.parse_leaf_atom()

    def parse_and_list(
        self,
        first: Optional[dict[str, Any]] = None,
        colon_group: bool = False,
        top_level: bool = False,
    ) -> dict[str, Any]:
        items: list[dict[str, Any]] = [first if first is not None else self.parse_unit()]
        while True:
            self._skip_ws()
            if self.pos >= self.n:
                break
            m_top = self._peek_match(_ON_TOP_RE)
            if m_top:
                self.pos = m_top.end()
                items.append(self.parse_or_list())
                continue
            # If we are inside a prefixed colon group inside an outer OR (e.g. "either all of these: A and B, or C"),
            # stop before ", or " or " or " so the outer OR consumes it!
            if self._peek_match(_SEP_OR_RE):
                break
            m_and = self._peek_match(_SEP_AND_RE)
            if not m_and:
                break
            sep_txt = m_and.group(0).strip()
            # In non-colon context, a bare trailing comma might precede nothing
            self.pos = m_and.end()
            self._skip_ws()
            if self.pos >= self.n:
                break
            items.append(self.parse_unit())
        if len(items) == 1:
            return items[0]
        return {"all": _flatten_same("all", items)}

    def parse_or_list(
        self,
        first: Optional[dict[str, Any]] = None,
        colon_group: bool = False,
    ) -> dict[str, Any]:
        items: list[dict[str, Any]] = [first if first is not None else self.parse_unit()]
        while True:
            self._skip_ws()
            if self.pos >= self.n:
                break
            m_or = self._peek_match(_SEP_OR_RE)
            if not m_or:
                break
            self.pos = m_or.end()
            self._skip_ws()
            branch_start = self.pos
            branch = self.parse_unit()
            branch_low = self.s[branch_start : self.pos].lower()
            is_where_leaf = " where " in branch_low and not (
                branch_low.startswith("both ")
                or branch_low.startswith("either ")
                or branch_low.startswith("it is not the case that ")
                or bool(_COLON_ALL_RE.match(branch_low))
                or bool(_COLON_ANY_RE.match(branch_low))
            )
            while is_where_leaf and self._starts_ci("and "):
                m_and = self._peek_match(_SEP_AND_RE)
                if not m_and:
                    break
                self.pos = m_and.end()
                extra = self.parse_unit()
                branch = {"all": _flatten_same("all", [branch, extra])}
            items.append(branch)
        if len(items) == 1:
            return items[0]
        return {"any": _flatten_same("any", items)}

    def parse_leaf_atom(self) -> dict[str, Any]:
        self._skip_ws()
        start = self.pos
        m = _LEAF_DELIM_RE.search(self.s, start)
        if m:
            raw = self.s[start : m.start()]
            self.pos = m.start()
        else:
            raw = self.s[start:]
            self.pos = self.n
        restored = _restore_phrases(raw).strip(" .,;")
        if not restored:
            raise _UnparseableClause(raw)
        return _parse_leaf(restored, self.quotes, self.parens)


def _parse_cond(s: str, quotes: list[str], parens: list[str]) -> dict[str, Any]:
    return _CondParser(s, quotes, parens).parse_top()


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
