from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx

logger = logging.getLogger("nightwatch.llm")

_DURATION_RE = re.compile(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?(?:(\d+)ms)?")


def _parse_reset_seconds(raw: Optional[str]) -> float:
    if not raw:
        return 5.0
    raw = raw.strip()
    try:
        return float(raw)
    except ValueError:
        pass
    m = _DURATION_RE.fullmatch(raw)
    if not m:
        return 5.0
    h, mins, s, ms = m.groups()
    total = 0.0
    if h:
        total += int(h) * 3600.0
    if mins:
        total += int(mins) * 60.0
    if s:
        total += float(s)
    if ms:
        total += int(ms) / 1000.0
    return total if total > 0 else 5.0


def _is_emergency_model(model: str) -> bool:
    return bool(re.search(r"(?<![0-9])20b\b", model.lower()))


@dataclass
class BucketState:
    remaining_tokens: Optional[int] = None
    reset_at: float = 0.0
    cooldown_until: float = 0.0


@dataclass
class LLMResult:
    content: str
    model: str
    key_label: str
    latency_ms: int
    prompt_tokens: int


class LLMClient:
    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        self.primary_model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()
        fallbacks_raw = os.getenv("LLM_FALLBACK_MODELS", "qwen/qwen3.8-27b,openai/gpt-oss-20b")
        self.fallback_models = [m.strip() for m in fallbacks_raw.split(",") if m.strip()]
        self.keys = self._load_keys()
        self.buckets: dict[tuple[int, str], BucketState] = {}
        self._client: Optional[httpx.AsyncClient] = None

    @staticmethod
    def _load_keys() -> list[str]:
        keys: list[str] = []
        for raw in (
            os.getenv("LLM_API_KEYS", ""),
            os.getenv("LLM_API_KEY", ""),
            os.getenv("LLM_FALLBACK_API_KEYS", ""),
            os.getenv("LLM_FALLBACK_API_KEY", ""),
        ):
            for part in raw.split(","):
                k = part.strip()
                if k and k not in keys:
                    keys.append(k)
        return keys

    def reload_env(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        self.primary_model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()
        fallbacks_raw = os.getenv("LLM_FALLBACK_MODELS", "qwen/qwen3.8-27b,openai/gpt-oss-20b")
        self.fallback_models = [m.strip() for m in fallbacks_raw.split(",") if m.strip()]
        self.keys = self._load_keys()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(5.5, connect=2.5))
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    def _candidate_pairs(self) -> list[tuple[int, str]]:
        models: list[str] = []
        for m in [self.primary_model, *self.fallback_models]:
            if m and m not in models:
                models.append(m)
        pairs: list[tuple[int, str]] = []
        for m in models:
            for idx in range(len(self.keys)):
                pairs.append((idx, m))
        return pairs

    def _is_bucket_available(self, pair: tuple[int, str], est_tokens: int) -> bool:
        now = time.monotonic()
        st = self.buckets.get(pair)
        if st is None:
            return True
        if now < st.cooldown_until:
            return False
        if st.remaining_tokens is not None and st.remaining_tokens < est_tokens and now < st.reset_at:
            return False
        return True

    def _earliest_ready(self, pairs: list[tuple[int, str]], est_tokens: int) -> Optional[float]:
        now = time.monotonic()
        times: list[float] = []
        for p in pairs:
            st = self.buckets.get(p)
            if st is None:
                return now
            t = st.cooldown_until
            if st.remaining_tokens is not None and st.remaining_tokens < est_tokens:
                t = max(t, st.reset_at)
            times.append(t)
        return min(times) if times else None

    def _update_headers(self, pair: tuple[int, str], headers: httpx.Headers) -> None:
        st = self.buckets.setdefault(pair, BucketState())
        now = time.monotonic()
        rem = headers.get("x-ratelimit-remaining-tokens")
        if rem is not None:
            try:
                st.remaining_tokens = int(rem)
            except ValueError:
                pass
        rst = headers.get("x-ratelimit-reset-tokens")
        if rst is not None:
            st.reset_at = now + _parse_reset_seconds(rst)

    async def _call_openai_compat(
        self,
        key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float,
        max_tokens: int,
        use_json_format: bool = True,
    ) -> tuple[str, int, httpx.Headers]:
        client = self._get_client()
        url = f"{self.base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_completion_tokens": max_tokens,
        }
        if use_json_format:
            body["response_format"] = {"type": "json_object"}
        if "gpt-oss" in model:
            body["reasoning_effort"] = "low"
        elif "qwen3" in model:
            body["reasoning_effort"] = "none"

        resp = await client.post(
            url,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=timeout_s,
        )
        if resp.status_code == 429:
            raise _RateLimitError(resp.headers)
        if resp.status_code == 400 and use_json_format:
            logger.warning("LLM 400 with json_object (%s): %s", model, resp.text[:250])
            retry_timeout = min(timeout_s, 2.5)
            return await self._call_openai_compat(
                key, model, system_prompt, user_prompt, retry_timeout, max_tokens, use_json_format=False
            )
        if resp.status_code >= 400:
            logger.warning("LLM HTTP %d (%s): %s", resp.status_code, model, resp.text[:250])
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if not use_json_format and isinstance(content, str):
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end > start:
                content = content[start : end + 1]
        prompt_tokens = int(data.get("usage", {}).get("prompt_tokens", 0))
        return content, prompt_tokens, resp.headers

    async def _call_gemini(
        self,
        key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        timeout_s: float,
        max_tokens: int,
    ) -> tuple[str, int, httpx.Headers]:
        client = self._get_client()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
        resp = await client.post(
            url,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=body,
            timeout=timeout_s,
        )
        if resp.status_code == 429:
            raise _RateLimitError(resp.headers)
        resp.raise_for_status()
        data = resp.json()
        content = data["candidates"][0]["content"]["parts"][0]["text"]
        prompt_tokens = int(data.get("usageMetadata", {}).get("promptTokenCount", 0))
        return content, prompt_tokens, resp.headers

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        deadline: float,
        preferred_pair_idx: int = 0,
        max_tokens: int = 1100,
    ) -> LLMResult:
        if not self.keys:
            raise RuntimeError("No LLM API keys configured")

        base_pairs = self._candidate_pairs()
        primary_pairs = [p for p in base_pairs if not _is_emergency_model(p[1])]
        emergency_pairs = [p for p in base_pairs if _is_emergency_model(p[1])]
        if preferred_pair_idx > 0 and len(primary_pairs) > 1:
            shift = preferred_pair_idx % len(primary_pairs)
            primary_pairs = primary_pairs[shift:] + primary_pairs[:shift]
        base_pairs = primary_pairs + emergency_pairs

        est_tokens = max(1200, (len(system_prompt) + len(user_prompt)) // 4 + min(max_tokens, 600))
        last_err: Optional[Exception] = None
        tried_soft_bypass = False

        while time.monotonic() < deadline - 0.25:
            available = [p for p in base_pairs if self._is_bucket_available(p, est_tokens)]
            if not available:
                earliest = self._earliest_ready(base_pairs, est_tokens)
                if earliest is not None and earliest > time.monotonic() + 0.05 and earliest < deadline - 1.5:
                    sleep_s = earliest - time.monotonic()
                    logger.info("All LLM buckets cooling down; sleeping %.2fs before retry", sleep_s)
                    await asyncio.sleep(sleep_s)
                    continue
                if not tried_soft_bypass:
                    tried_soft_bypass = True
                    available = [
                        p for p in base_pairs
                        if time.monotonic() >= (self.buckets.get(p).cooldown_until if self.buckets.get(p) else 0.0)
                    ]
                if not available:
                    break

            any_attempted = False
            for key_idx, model in available:
                rem_budget = deadline - time.monotonic()
                if rem_budget <= 0.25:
                    break
                any_attempted = True
                timeout_s = min(5.2, rem_budget)
                key = self.keys[key_idx]
                pair = (key_idx, model)
                t0 = time.monotonic()
                try:
                    if self.provider == "gemini":
                        content, prompt_tokens, headers = await self._call_gemini(
                            key, model, system_prompt, user_prompt, timeout_s, max_tokens
                        )
                    else:
                        use_json = timeout_s > 1.5
                        content, prompt_tokens, headers = await self._call_openai_compat(
                            key, model, system_prompt, user_prompt, timeout_s, max_tokens, use_json_format=use_json
                        )
                    self._update_headers(pair, headers)
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    return LLMResult(
                        content=content,
                        model=model,
                        key_label=f"key#{key_idx + 1}",
                        latency_ms=latency_ms,
                        prompt_tokens=prompt_tokens,
                    )
                except _RateLimitError as exc:
                    st = self.buckets.setdefault(pair, BucketState())
                    wait_s = _parse_reset_seconds(
                        exc.headers.get("retry-after") or exc.headers.get("x-ratelimit-reset-tokens")
                    )
                    st.cooldown_until = time.monotonic() + min(max(wait_s, 1.0), 30.0)
                    st.remaining_tokens = 0
                    st.reset_at = st.cooldown_until
                    logger.warning("429 on (%s, key#%d), cooling down %.1fs", model, key_idx + 1, wait_s)
                    last_err = exc
                except (
                    httpx.TimeoutException,
                    httpx.HTTPError,
                    KeyError,
                    IndexError,
                    ValueError,
                    asyncio.TimeoutError,
                ) as exc:
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
                        st = self.buckets.setdefault(pair, BucketState())
                        st.cooldown_until = time.monotonic() + 60.0
                    logger.warning("LLM call error on (%s, key#%d): %s", model, key_idx + 1, type(exc).__name__)
                    last_err = exc

            if not any_attempted:
                break

            earliest = self._earliest_ready(base_pairs, est_tokens)
            if isinstance(last_err, _RateLimitError) and earliest is not None and earliest < deadline - 1.5:
                sleep_s = max(0.05, earliest - time.monotonic())
                logger.info("Rate-limited across buckets; sleeping %.2fs before retry", sleep_s)
                await asyncio.sleep(sleep_s)
                continue
            break

        raise RuntimeError(f"All LLM attempts failed: {last_err}")


class _RateLimitError(Exception):
    def __init__(self, headers: httpx.Headers) -> None:
        self.headers = headers
        super().__init__("429 rate limited")
