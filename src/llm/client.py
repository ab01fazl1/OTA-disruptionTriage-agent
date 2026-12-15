"""OpenAI-compatible LLM client for Ollama, vLLM, Groq, OpenRouter, and offline test stubs.

Uses Python's standard library (`urllib.request`) with retry/backoff and token/cost/latency
telemetry so the exact same code runs against local open-weight models or free-tier APIs.
"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

# USD per 1M tokens (input, output). Local Ollama/vLLM models default to (0.0, 0.0).
PRICES_PER_1M: Dict[str, tuple[float, float]] = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "qwen-2.5-32b": (0.20, 0.20),
}


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    raw: Dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    model: str

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 400,
    ) -> LLMResponse: ...


def estimate_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    p_in, p_out = PRICES_PER_1M.get(model, (0.0, 0.0))
    return round((tokens_in * p_in + tokens_out * p_out) / 1_000_000, 6)


class OpenAICompatibleClient:
    """Client for any OpenAI-compatible `/v1/chat/completions` endpoint.

    Examples:
      - Ollama:     base_url="http://localhost:11434/v1", model="qwen2.5:7b", api_key="ollama"
      - vLLM:       base_url="http://localhost:8000/v1",  model="Qwen/Qwen2.5-7B-Instruct"
      - Groq:       base_url="https://api.groq.com/openai/v1", model="llama-3.3-70b-versatile"
      - OpenRouter: base_url="https://openrouter.ai/api/v1", model="qwen/qwen-2.5-7b-instruct:free"
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b",
        api_key: str = "ollama",
        timeout_s: float = 60.0,
        max_retries: int = 2,
        backoff_s: float = 0.5,
        min_interval_s: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_call_ts: Optional[float] = None

    @classmethod
    def from_env(cls, min_interval_s: Optional[float] = None) -> "OpenAICompatibleClient":
        interval = (
            min_interval_s
            if min_interval_s is not None
            else float(os.environ.get("LLM_MIN_INTERVAL_S", "0.0"))
        )
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
            model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
            api_key=os.environ.get("LLM_API_KEY", "ollama"),
            max_retries=int(os.environ.get("LLM_MAX_RETRIES", "4")),
            backoff_s=float(os.environ.get("LLM_BACKOFF_S", "2.0")),
            min_interval_s=interval,
        )

    def _pace(self) -> None:
        if self.min_interval_s <= 0.0:
            return
        now = self._clock()
        if self._last_call_ts is not None:
            wait = self.min_interval_s - (now - self._last_call_ts)
            if wait > 0:
                self._sleep(wait)
        self._last_call_ts = self._clock()

    def _retry_delay(self, exc: urllib.error.HTTPError, attempt: int) -> float:
        retry_after = exc.headers.get("Retry-After") if getattr(exc, "headers", None) else None
        if retry_after:
            try:
                parsed = float(retry_after)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass
        base = self.backoff_s * (2 ** attempt)
        # Rate limits (429) on free-tier APIs usually need a longer cooldown than 5xx blips
        if exc.code == 429:
            return max(base, self.min_interval_s * (attempt + 1))
        return base

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 400,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps({
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        t0 = time.perf_counter()
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                latency_ms = int((time.perf_counter() - t0) * 1000)
                return self._parse_response(data, latency_ms)
            except urllib.error.HTTPError as exc:
                last_err = exc
                # Retry only transient rate-limit (429) or server errors (5xx)
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    self._sleep(self._retry_delay(exc, attempt))
                    continue
                err_body = exc.read().decode("utf-8", "replace")[:300]
                raise RuntimeError(f"LLM HTTP {exc.code} from {url}: {err_body}") from exc
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    self._sleep(self.backoff_s * (2 ** attempt))
                    continue
                raise RuntimeError(f"LLM connection failed for {url}: {exc}") from exc

        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    def _parse_response(self, data: Dict[str, Any], latency_ms: int) -> LLMResponse:
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = (choices[0].get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens", 0))
        tokens_out = int(usage.get("completion_tokens", 0))
        model_used = str(data.get("model") or self.model)
        return LLMResponse(
            content=content.strip(),
            model=model_used,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=estimate_cost_usd(model_used, tokens_in, tokens_out),
            latency_ms=latency_ms,
            raw=data,
        )


class ScriptedLLM:
    """Test double that returns pre-scripted replies in order (ideal for guardrail/retry tests)."""

    def __init__(self, replies: Sequence[str], model: str = "scripted-test") -> None:
        self._replies = list(replies)
        self.model = model
        self.calls: List[List[Dict[str, str]]] = []

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 400,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        text = self._replies.pop(0) if self._replies else ""
        return LLMResponse(
            content=text,
            model=self.model,
            tokens_in=sum(len(m.get("content", "")) // 4 for m in messages),
            tokens_out=len(text) // 4,
            cost_usd=0.0,
            latency_ms=1,
        )
