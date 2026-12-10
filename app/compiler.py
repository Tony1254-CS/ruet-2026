from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from app.fallback_parser import _extract_outcome, compile_rule_deterministic
from app.features import ALL_KEYWORDS
from app.llm import LLMClient

logger = logging.getLogger("nightwatch.compiler")

_PROMPT_PATH = Path(__file__).parent / "prompt.txt"
SYSTEM_PROMPT = _PROMPT_PATH.read_text(encoding="utf-8")

VALID_OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
VALID_DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
VALID_REASONS = {
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
}

MAX_BATCH_SIZE = 3

EXACT_FACT_ALIASES: dict[str, str] = {
    # Built-in prefix slips
    "event.amount_pct_of_monthly_avg": "txn.amount_pct_of_monthly_avg",
    "f.amount_pct_of_monthly_avg": "txn.amount_pct_of_monthly_avg",
    "event.geo_is_home": "txn.geo_is_home",
    "f.geo_is_home": "txn.geo_is_home",
    "event.hour": "txn.hour",
    "f.hour": "txn.hour",
    "event.account.balance": "account.balance",
    "f.account_balance": "account.balance",
    "event.counterparty.is_new": "counterparty.is_new",
    "f.counterparty_is_new": "counterparty.is_new",
    "event.counterparty.first_seen_days": "counterparty.first_seen_days",
    "event.counterparty.confirmed_fraud": "counterparty.confirmed_fraud",
    "event.counterparty.mins_since_beneficiary_add": "counterparty.mins_since_beneficiary_add",
    "f.mins_since_beneficiary_add": "counterparty.mins_since_beneficiary_add",
    # Irregularly named defined feature windows
    "f.card_5m": "f.card_cnt_5m",
    "f.card_count_5m": "f.card_cnt_5m",
    "f.card_txn_5m": "f.card_cnt_5m",
    "f.card_10m": "f.card_count_10m",
    "f.card_cnt_10m": "f.card_count_10m",
    "f.card_txn_10m": "f.card_count_10m",
    "f.card_15m": "f.card_txn_15m",
    "f.card_cnt_15m": "f.card_txn_15m",
    "f.card_count_15m": "f.card_txn_15m",
    "f.card_cnt_30m": "f.card_30m",
    "f.card_count_30m": "f.card_30m",
    "f.card_txn_30m": "f.card_30m",
    "f.failed_logins_25m": "f.failed_25m",
    "f.fail_25m": "f.failed_25m",
    "f.out_count_60m": "f.out_cnt_60m",
    "f.out_60m": "f.out_cnt_60m",
    "f.out_cnt_10m": "f.out_count_10m",
    "f.out_cnt_15m": "f.out_count_15m",
    "f.out_cnt_20m": "f.out_count_20m",
    "f.out_cnt_25m": "f.out_count_25m",
    "f.out_cnt_30m": "f.out_count_30m",
    "f.out_10m": "f.out_count_10m",
    "f.out_15m": "f.out_count_15m",
    "f.out_20m": "f.out_count_20m",
    "f.out_25m": "f.out_count_25m",
    "f.out_30m": "f.out_count_30m",
    "f.out_txns_10m": "f.out_count_10m",
    "f.out_txns_15m": "f.out_count_15m",
    "f.out_txns_20m": "f.out_count_20m",
    "f.out_txns_25m": "f.out_count_25m",
    "f.out_txns_30m": "f.out_count_30m",
    "f.cp_senders_15m": "f.senders_15m",
    "f.senders_to_cp_15m": "f.senders_15m",
    "f.payers_15m": "f.senders_15m",
    "f.senders_30m": "f.cp_senders_30m",
    "f.senders_to_cp_30m": "f.cp_senders_30m",
    "f.payers_30m": "f.cp_senders_30m",
    "f.cp_senders_60m": "f.senders_to_cp_60m",
    "f.senders_60m": "f.senders_to_cp_60m",
    "f.senders_to_cp_60m_inc": "f.senders_to_cp_60m",
    # Bare event field aliases (missing "event." prefix)
    "type": "event.type",
    "amount": "event.amount",
    "account_id": "event.account_id",
    "customer.id": "event.customer.id",
    "customer.segment": "event.customer.segment",
    "customer.age_band": "event.customer.age_band",
    "customer.account_age_days": "event.customer.account_age_days",
    "customer.last_active_days": "event.customer.last_active_days",
    "customer.avg_monthly_out": "event.customer.avg_monthly_out",
    "customer.home_geo": "event.customer.home_geo",
    "geo": "event.geo",
    "device_id": "event.device_id",
    "rail": "event.rail",
    "memo": "event.memo",
    "counterparty.account_id": "event.counterparty.account_id",
    "counterparty.bank": "event.counterparty.bank",
    "counterparty.name": "event.counterparty.name",
    "counterparty.first_seen": "event.counterparty.first_seen",
    "agent_id": "event.agent_id",
    "card_id": "event.card_id",
    "merchant.id": "event.merchant.id",
    "merchant.category": "event.merchant.category",
    "merchant.country": "event.merchant.country",
    "entry_mode": "event.entry_mode",
    "biller_category": "event.biller_category",
    "source": "event.source",
    "source_country": "event.source_country",
    "success": "event.success",
    "old_device_id": "event.old_device_id",
    "new_device_id": "event.new_device_id",
    "method": "event.method",
    "beneficiary.account_id": "event.beneficiary.account_id",
    "beneficiary.bank": "event.beneficiary.bank",
    "beneficiary.name": "event.beneficiary.name",
    "ref_seq": "event.ref_seq",
    "verdict": "event.verdict",
}

_NON_ENUM_STRING_FACTS = {
    "event.memo",
    "f.last_memo",
    "f.last_out_memo",
    "event.geo",
    "event.customer.home_geo",
    "event.counterparty.bank",
    "event.counterparty.name",
    "event.merchant.category",
    "event.merchant.country",
    "event.biller_category",
    "event.method",
    "f.last_reset_method",
    "event.source",
    "event.source_country",
}


def _iter_leaves(cond: dict[str, Any]):
    if "all" in cond:
        for c in cond["all"]:
            yield from _iter_leaves(c)
    elif "any" in cond:
        for c in cond["any"]:
            yield from _iter_leaves(c)
    elif "not" in cond:
        yield from _iter_leaves(cond["not"])
    else:
        yield cond


def _verify_and_heal_rule(compiled: dict[str, Any], rule_text: str) -> dict[str, Any]:
    # 1. Deterministic section 1.7 outcome lock
    outcome = _extract_outcome(rule_text)
    if outcome is not None:
        dec, reas, frz, stp = outcome
        cur_then = compiled["then"]
        if (
            cur_then["decision"] != dec
            or cur_then["reason"] != reas
            or cur_then["freeze"] != frz
            or compiled["stop"] != stp
        ):
            logger.warning(
                "Healed outcome mismatch on %s: LLM=(%s,%s,%s,%s) -> exact=(%s,%s,%s,%s)",
                compiled.get("id"),
                cur_then["decision"],
                cur_then["reason"],
                cur_then["freeze"],
                compiled["stop"],
                dec,
                reas,
                frz,
                stp,
            )
            compiled["then"] = {"decision": dec, "reason": reas, "freeze": frz}
            compiled["stop"] = stp

        # 2. Numeric & quoted string literal fidelity check (only on complete §1.7 rules)
        quoted_strs = re.findall(r'"([^"]*)"', rule_text)
        quoted_norm = [unicodedata.normalize("NFC", q).lower() for q in quoted_strs]
        for leaf in _iter_leaves(compiled["when"]):
            fact = leaf["fact"]
            op = leaf["op"]
            val = leaf.get("value")

            if op in ("gt", "gte", "lt", "lte", "eq", "neq") and type(val) is int:
                if not re.search(rf"(?<![0-9-]){re.escape(str(val))}(?![0-9])", rule_text):
                    raise ValueError(f"Hallucinated integer literal {val} not found in rule text")
            elif op in ("in", "not_in") and isinstance(val, list):
                for item in val:
                    if type(item) is int and not re.search(rf"(?<![0-9-]){re.escape(str(item))}(?![0-9])", rule_text):
                        raise ValueError(f"Hallucinated integer list item {item} not found in rule text")

            if quoted_strs:
                if op == "contains_any" and isinstance(val, list):
                    for item in val:
                        if not isinstance(item, str) or item == "":
                            continue
                        norm_item = unicodedata.normalize("NFC", item).lower()
                        if item not in rule_text and norm_item not in quoted_norm:
                            raise ValueError(f"Hallucinated contains_any string {item!r} not found in rule text")
                elif op in ("eq", "neq", "in", "not_in") and fact in _NON_ENUM_STRING_FACTS:
                    items = val if isinstance(val, list) else ([val] if isinstance(val, str) else [])
                    for item in items:
                        if isinstance(item, str) and item not in rule_text:
                            raise ValueError(f"Corrupted quoted string {item!r} for {fact} not found in rule text")

    return compiled


def _is_allowed_fact(fact: str) -> bool:
    if fact in ALL_KEYWORDS:
        return True
    if fact.startswith("event.") and len(fact) > 6 and ".." not in fact and "[" not in fact:
        return True
    return False


def _normalise_condition(cond: Any, depth: int = 0) -> dict[str, Any]:
    if depth > 12 or not isinstance(cond, dict):
        raise ValueError("Invalid condition node")

    if "all" in cond:
        children = cond["all"]
        if not isinstance(children, list):
            raise ValueError("all must be list")
        return {"all": [_normalise_condition(c, depth + 1) for c in children]}

    if "any" in cond:
        children = cond["any"]
        if not isinstance(children, list):
            raise ValueError("any must be list")
        return {"any": [_normalise_condition(c, depth + 1) for c in children]}

    if "not" in cond:
        return {"not": _normalise_condition(cond["not"], depth + 1)}

    fact = cond.get("fact")
    op = cond.get("op")
    if not isinstance(fact, str) or not isinstance(op, str) or op not in VALID_OPS:
        raise ValueError(f"Invalid leaf fact/op: {fact!r}, {op!r}")

    fact = EXACT_FACT_ALIASES.get(fact, fact)
    if not _is_allowed_fact(fact):
        if fact != "x.undefined":
            logger.info("Unlisted fact %r mapped to x.undefined", fact)
        fact = "x.undefined"

    leaf: dict[str, Any] = {"fact": fact, "op": op}
    if op == "is_missing":
        leaf["value"] = None
        return leaf

    val = cond.get("value")
    if op in ("gt", "gte", "lt", "lte"):
        if val is None or isinstance(val, (dict, list)):
            raise ValueError(f"Numeric op {op} requires scalar value, got {val!r}")
    elif op in ("in", "not_in"):
        if not isinstance(val, list):
            raise ValueError(f"List op {op} requires list value")
    elif op == "contains_any":
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            raise ValueError("contains_any requires list of strings")

    leaf["value"] = val
    return leaf


def normalise_compiled_rule(raw: Any, rule_meta: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Compiled rule must be JSON object")

    when = _normalise_condition(raw.get("when"), 0)

    then = raw.get("then")
    if not isinstance(then, dict):
        if "decision" in raw and "reason" in raw:
            then = {
                "decision": raw.get("decision"),
                "reason": raw.get("reason"),
                "freeze": raw.get("freeze", False),
            }
        else:
            raise ValueError("Missing then block")

    decision = then.get("decision")
    if isinstance(decision, str) and decision not in VALID_DECISIONS:
        matches = difflib.get_close_matches(decision.upper(), VALID_DECISIONS, n=1, cutoff=0.82)
        if matches:
            decision = matches[0]

    reason = then.get("reason")
    if isinstance(reason, str) and reason not in VALID_REASONS:
        matches = difflib.get_close_matches(reason.upper(), VALID_REASONS, n=1, cutoff=0.82)
        if matches:
            reason = matches[0]

    if decision not in VALID_DECISIONS or reason not in VALID_REASONS:
        raise ValueError(f"Invalid then decision/reason: {decision!r}, {reason!r}")

    freeze = bool(then.get("freeze", False)) if decision == "DECLINE" else False
    stop = raw.get("stop")
    if isinstance(stop, str) and stop.lower() in ("true", "false"):
        stop = stop.lower() == "true"
    if not isinstance(stop, bool):
        raise ValueError(f"stop must be boolean, got {stop!r}")

    return {
        "id": rule_meta["id"],
        "priority": rule_meta["priority"],
        "enabled": rule_meta["enabled"],
        "when": when,
        "then": {
            "decision": decision,
            "reason": reason,
            "freeze": freeze,
        },
        "stop": stop,
    }


def _canonical_cond(cond: dict[str, Any]) -> Any:
    if "all" in cond:
        children = [_canonical_cond(c) for c in cond["all"]]
        children.sort(key=lambda x: json.dumps(x, sort_keys=True))
        return {"all": children}
    if "any" in cond:
        children = [_canonical_cond(c) for c in cond["any"]]
        children.sort(key=lambda x: json.dumps(x, sort_keys=True))
        return {"any": children}
    if "not" in cond:
        return {"not": _canonical_cond(cond["not"])}
    return {
        "fact": cond["fact"],
        "op": cond["op"],
        "value": cond.get("value"),
    }


def semantic_signature(compiled: dict[str, Any]) -> str:
    sig_obj = {
        "when": _canonical_cond(compiled["when"]),
        "then": compiled["then"],
        "stop": compiled["stop"],
    }
    return json.dumps(sig_obj, sort_keys=True, ensure_ascii=False)


def _with_meta(base: dict[str, Any], rule_meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": rule_meta["id"],
        "priority": rule_meta["priority"],
        "enabled": rule_meta["enabled"],
        "when": base["when"],
        "then": base["then"],
        "stop": base["stop"],
    }


class RuleCompiler:
    def __init__(self, llm: Optional[LLMClient] = None, cache_path: Optional[Path] = None) -> None:
        self.llm = llm or LLMClient()
        self.cache: dict[str, dict[str, Any]] = {}
        self.inflight: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.last_batch_stats: list[tuple[str, int, int]] = []
        self.cache_path = cache_path
        if self.cache_path is not None:
            self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(k, str) and isinstance(v, dict):
                        self.cache[k] = v
                logger.info("Loaded %d cached rules from %s", len(self.cache), self.cache_path)
        except Exception as exc:
            logger.warning("Failed loading disk rule cache: %s", exc)

    def _save_disk_cache(self) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.cache_path)
        except Exception as exc:
            logger.warning("Failed saving disk rule cache: %s", exc)

    def _cache_store(self, text: str, compiled: dict[str, Any]) -> None:
        self.cache[text] = compiled
        self._save_disk_cache()

    async def _call_batch_llm(
        self,
        rules: list[dict[str, Any]],
        deadline: float,
        preferred_pair_idx: int = 0,
    ) -> tuple[dict[str, dict[str, Any]], int, str, int]:
        lines = ["Compile every <RULE> below into the {\"rules\":[...]} JSON object."]
        for r in rules:
            lines.append(f'<RULE id="{r["id"]}">{r["text"]}</RULE>')
        user_msg = "\n".join(lines)
        max_tokens = 1200 + 600 * len(rules)

        res = await self.llm.complete_json(
            SYSTEM_PROMPT,
            user_msg,
            deadline=deadline,
            preferred_pair_idx=preferred_pair_idx,
            max_tokens=max_tokens,
        )
        parsed = json.loads(res.content)
        raw_list = parsed.get("rules") if isinstance(parsed, dict) else None
        if not isinstance(raw_list, list):
            # Support single-rule direct object fallback if n==1
            if len(rules) == 1 and isinstance(parsed, dict) and "when" in parsed:
                raw_list = [{"id": rules[0]["id"], **parsed}]
            else:
                raise ValueError("Batch output missing 'rules' array")

        by_id: dict[str, dict[str, Any]] = {}
        meta_by_id = {r["id"]: r for r in rules}
        for idx, item in enumerate(raw_list):
            if not isinstance(item, dict):
                continue
            rid = item.get("id")
            if rid not in meta_by_id:
                if len(raw_list) == len(rules) and idx < len(rules):
                    rid = rules[idx]["id"]
                elif len(rules) == 1 and idx == 0:
                    rid = rules[0]["id"]
            if rid in meta_by_id:
                try:
                    norm_rule = normalise_compiled_rule(item, meta_by_id[rid])
                    by_id[rid] = _verify_and_heal_rule(norm_rule, meta_by_id[rid]["text"])
                except Exception as exc:
                    logger.warning("Failed normalising/verifying rule %s in batch: %s", rid, exc)
        return by_id, res.prompt_tokens, res.model, res.latency_ms

    async def _single_compile_attempt(
        self,
        rule_meta: dict[str, Any],
        deadline: float,
        preferred_pair_idx: int = 0,
    ) -> dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(2):
            if deadline - time.monotonic() <= 0.25:
                break
            try:
                by_id, _, _, _ = await self._call_batch_llm(
                    [rule_meta],
                    deadline=deadline,
                    preferred_pair_idx=preferred_pair_idx + attempt,
                )
                if rule_meta["id"] in by_id:
                    return by_id[rule_meta["id"]]
                last_err = ValueError("Rule id missing from single-rule response")
            except Exception as exc:
                logger.warning("Single compile attempt %d failed for %s: %s", attempt + 1, rule_meta["id"], exc)
                last_err = exc
        raise RuntimeError(f"Failed to compile rule {rule_meta['id']}: {last_err}")

    async def _compile_single_uncached(
        self,
        rule_meta: dict[str, Any],
        deadline: float,
        votes: int,
    ) -> dict[str, Any]:
        if votes <= 1:
            compiled = await self._single_compile_attempt(rule_meta, deadline, preferred_pair_idx=0)
            self._cache_store(rule_meta["text"], compiled)
            return compiled

        r1, r2 = await asyncio.gather(
            self._single_compile_attempt(rule_meta, deadline, preferred_pair_idx=0),
            self._single_compile_attempt(rule_meta, deadline, preferred_pair_idx=1),
            return_exceptions=True,
        )
        valid = [r for r in (r1, r2) if isinstance(r, dict)]
        if not valid:
            raise RuntimeError(f"Both parallel compile calls failed: {r1}, {r2}")
        if len(valid) == 1:
            self._cache_store(rule_meta["text"], valid[0])
            return valid[0]

        if semantic_signature(valid[0]) == semantic_signature(valid[1]):
            self._cache_store(rule_meta["text"], valid[0])
            return valid[0]

        if deadline - time.monotonic() > 1.2:
            try:
                valid.append(await self._single_compile_attempt(rule_meta, deadline, preferred_pair_idx=2))
            except Exception:
                pass

        sigs = [semantic_signature(v) for v in valid]
        best_sig, _ = Counter(sigs).most_common(1)[0]
        chosen = next(v for v, s in zip(valid, sigs) if s == best_sig)
        self._cache_store(rule_meta["text"], chosen)
        return chosen

    async def compile_rule_text(self, rule_meta: dict[str, Any], deadline: float) -> dict[str, Any]:
        text = rule_meta["text"]
        cached = self.cache.get(text)
        if cached is not None:
            return _with_meta(cached, rule_meta)

        fut = self.inflight.get(text)
        if fut is not None:
            base = await asyncio.shield(fut)
            return _with_meta(base, rule_meta)

        loop = asyncio.get_running_loop()
        new_fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self.inflight[text] = new_fut
        try:
            votes = max(1, int(os.getenv("LLM_VOTES", "1")))
            base = await self._compile_single_uncached(rule_meta, deadline, votes)
            if not new_fut.done():
                new_fut.set_result(base)
            return _with_meta(base, rule_meta)
        except Exception as exc:
            if not new_fut.done():
                new_fut.set_exception(exc)
            raise
        finally:
            if self.inflight.get(text) is new_fut:
                self.inflight.pop(text, None)

    async def compile_ruleset(self, ruleset: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
        rules = ruleset.get("rules", [])
        if not rules:
            return []

        deadline = time.monotonic() + 5.2
        results_by_idx: dict[int, dict[str, Any]] = {}
        wait_inflight: list[tuple[int, dict[str, Any], asyncio.Future[dict[str, Any]]]] = []
        to_batch: list[tuple[int, dict[str, Any]]] = []
        seen_texts_in_batch: dict[str, asyncio.Future[dict[str, Any]]] = {}
        loop = asyncio.get_running_loop()

        for idx, r in enumerate(rules):
            if r.get("enabled") is False:
                results_by_idx[idx] = {
                    "id": r["id"],
                    "priority": r["priority"],
                    "enabled": False,
                    "when": {"all": []},
                    "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
                    "stop": False,
                }
                continue
            text = r["text"]
            cached = self.cache.get(text)
            if cached is not None:
                results_by_idx[idx] = _with_meta(cached, r)
                continue
            existing_fut = self.inflight.get(text)
            if existing_fut is not None:
                wait_inflight.append((idx, r, existing_fut))
                continue
            fut: asyncio.Future[dict[str, Any]] = loop.create_future()
            self.inflight[text] = fut
            seen_texts_in_batch[text] = fut
            to_batch.append((idx, r))

        self.last_batch_stats = []
        try:
            if to_batch:
                batch_rules = [r for _, r in to_batch]
                votes = max(1, int(os.getenv("LLM_VOTES", "1")))
                batch_compiled: dict[str, dict[str, Any]] = {}

                llm_deadline = deadline - 0.35
                if len(batch_rules) > 1 or votes <= 1:
                    chunks = [
                        batch_rules[i : i + MAX_BATCH_SIZE]
                        for i in range(0, len(batch_rules), MAX_BATCH_SIZE)
                    ]
                    try:
                        chunk_results = await asyncio.wait_for(
                            asyncio.gather(
                                *(
                                    self._call_batch_llm(chunk, deadline=llm_deadline, preferred_pair_idx=chunk_idx)
                                    for chunk_idx, chunk in enumerate(chunks)
                                ),
                                return_exceptions=True,
                            ),
                            timeout=max(0.15, llm_deadline - time.monotonic()),
                        )
                        for chunk_idx, cr in enumerate(chunk_results):
                            if isinstance(cr, Exception):
                                logger.warning("Batch chunk %d failed, falling back per rule: %s", chunk_idx, cr)
                            else:
                                chunk_by_id, ptok, model_used, lat_ms = cr
                                batch_compiled.update(chunk_by_id)
                                self.last_batch_stats.append((model_used, ptok, lat_ms))
                    except asyncio.TimeoutError:
                        logger.warning("Batch LLM compilation timed out; falling back per rule")

                missing: list[tuple[int, dict[str, Any]]] = []
                for idx, r in to_batch:
                    comp = batch_compiled.get(r["id"])
                    if comp is not None:
                        self._cache_store(r["text"], comp)
                        results_by_idx[idx] = _with_meta(comp, r)
                        fut = seen_texts_in_batch[r["text"]]
                        if not fut.done():
                            fut.set_result(comp)
                    else:
                        missing.append((idx, r))

                if missing:
                    async def _compile_missing(i: int, rm: dict[str, Any]) -> None:
                        llm_exc: Optional[Exception] = None
                        base: Optional[dict[str, Any]] = None
                        if llm_deadline - time.monotonic() > 0.45:
                            try:
                                base = await self._compile_single_uncached(rm, llm_deadline, votes)
                            except Exception as exc:
                                llm_exc = exc
                        if base is None:
                            fb = compile_rule_deterministic(rm)
                            if fb is None:
                                raise llm_exc or RuntimeError(f"Compilation timed out/failed for rule {rm['id']}")
                            base = _verify_and_heal_rule(normalise_compiled_rule(fb, rm), rm["text"])
                        results_by_idx[i] = _with_meta(base, rm)
                        f = seen_texts_in_batch[rm["text"]]
                        if not f.done():
                            f.set_result(base)

                    await asyncio.wait_for(
                        asyncio.gather(*(_compile_missing(i, rm) for i, rm in missing)),
                        timeout=max(0.25, deadline - time.monotonic()),
                    )

            if wait_inflight:
                async def _await_one(i: int, rm: dict[str, Any], f: asyncio.Future[dict[str, Any]]) -> None:
                    base = await asyncio.shield(f)
                    results_by_idx[i] = _with_meta(base, rm)

                await asyncio.wait_for(
                    asyncio.gather(*(_await_one(i, rm, f) for i, rm, f in wait_inflight)),
                    timeout=max(0.2, deadline - time.monotonic()),
                )

            return [results_by_idx[i] for i in range(len(rules))]
        except Exception as exc:
            logger.error("Ruleset compilation failed (version=%s): %s", ruleset.get("version"), exc)
            for text, fut in seen_texts_in_batch.items():
                if not fut.done():
                    fut.set_exception(exc)
                    fut.exception()
            return None
        finally:
            for text, fut in seen_texts_in_batch.items():
                if self.inflight.get(text) is fut:
                    self.inflight.pop(text, None)
