"""Answer-generation providers (hosted chat APIs; no local language model).

Sootra calls a hosted chat-completions API for every answer. The default is
Groq's free tier, which speaks the OpenAI-compatible chat-completions protocol:

    SOOTRA_LLM_PROVIDER = groq | gemini | openai | auto     (default: groq)
    GROQ_API_KEY                        Groq, default openai/gpt-oss-120b
    GEMINI_API_KEY or GOOGLE_API_KEY    Gemini, default gemini-2.5-flash
    OPENAI_API_KEY                      OpenAI, default gpt-4o-mini

`auto` picks the first provider whose key is present in the order Groq -> Gemini
-> OpenAI and raises a clear error when no key is configured. `build_llm()` with
no argument reads SOOTRA_LLM_PROVIDER (default `groq`). Free tiers are rate
limited, so requests retry with backoff on HTTP 429/5xx (honouring Retry-After).

The provider and model actually used are recorded in every chat response and in
the evaluation report so answers can be audited.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

from sootra.config import (
    GEMINI_MODEL,
    GROQ_BASE_URL,
    GROQ_MODEL,
    GROQ_REASONING_EFFORT,
    LLM_MAX_NEW_TOKENS,
    OPENAI_MODEL,
)

PROVIDERS = ("groq", "gemini", "openai")
NO_KEY_MESSAGE = (
    "No LLM API key configured. Set GROQ_API_KEY to a free Groq API key "
    "(https://console.groq.com/keys), or set GEMINI_API_KEY / OPENAI_API_KEY."
)


class LLMError(RuntimeError):
    """Raised when a provider cannot be reached or returns an unusable response."""


@dataclass
class LLMInfo:
    provider: str
    model: str
    label: str


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _retry_delay(response, fallback: float) -> float:
    """Seconds to wait before retrying: Retry-After when present, else backoff."""
    raw = (response.headers.get("retry-after") or "").strip()
    try:
        value = float(raw)
    except ValueError:
        value = fallback
    return max(1.0, min(max(value, fallback), 60.0))


def _post_json(
    url: str,
    payload: dict,
    headers: dict,
    timeout: float,
    provider: str,
    max_attempts: int = 6,
    meta: dict | None = None,
) -> dict:
    """POST JSON with retries on rate limits and transient server errors."""
    import httpx

    delay = 4.0
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=timeout)
        except httpx.HTTPError as exc:
            last_error = str(exc)
            if attempt >= max_attempts:
                break
            _log(f"  [{provider}] network error ({exc}); retrying in {delay:.0f}s [{attempt}/{max_attempts}]")
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
            continue
        if response.status_code == 200:
            if meta is not None:
                meta["headers"] = {k.lower(): v for k, v in response.headers.items()}
            try:
                return response.json()
            except ValueError as exc:
                raise LLMError(f"Unexpected {provider} response: {response.text[:300]}") from exc
        if response.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts:
            wait = _retry_delay(response, delay) if response.status_code == 429 else delay
            _log(
                f"  [{provider}] HTTP {response.status_code}; retrying in {wait:.1f}s "
                f"[{attempt}/{max_attempts}] {response.text[:160]}"
            )
            time.sleep(wait)
            delay = min(delay * 2, 30.0)
            continue
        raise LLMError(f"{provider} returned HTTP {response.status_code}: {response.text[:300]}")
    raise LLMError(f"{provider} request failed after {max_attempts} attempts: {last_error or 'rate limited'}")


class BaseLLM:
    info: LLMInfo

    def generate(self, system: str, user: str, max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> str:  # pragma: no cover
        raise NotImplementedError


class GroqLLM(BaseLLM):
    """Groq chat completions (OpenAI-compatible REST API, free tier supported)."""

    def __init__(
        self,
        api_key: str,
        model_name: str = GROQ_MODEL,
        base_url: str = GROQ_BASE_URL,
        timeout: float = 90.0,
        reasoning_effort: str = "",
        max_new_tokens: int = LLM_MAX_NEW_TOKENS,
    ) -> None:
        if not api_key:
            raise LLMError(
                "Groq provider selected but GROQ_API_KEY is not set. "
                "Create a free key at https://console.groq.com/keys and set it in the environment."
            )
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort.strip().lower()
        self.max_new_tokens = max_new_tokens
        self.info = LLMInfo(provider="groq", model=model_name, label=f"Groq · {model_name}")

    def generate(self, system: str, user: str, max_new_tokens: int | None = None) -> str:
        limit = max_new_tokens or self.max_new_tokens
        payload: dict = {
            "model": self.model_name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": limit,
        }
        if self.reasoning_effort in {"low", "medium", "high"}:
            # Reasoning models (e.g. openai/gpt-oss-*) spend completion tokens on hidden
            # reasoning before the answer; give them headroom beyond the answer budget.
            payload["reasoning_effort"] = self.reasoning_effort
            payload["max_tokens"] = limit + 600
        meta: dict = {}
        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            self.timeout,
            "Groq",
            meta=meta,
        )
        if os.environ.get("SOOTRA_LOG_RATE_LIMIT"):
            headers = meta.get("headers", {})
            _log(
                f"  [Groq] rate limit: requests remaining {headers.get('x-ratelimit-remaining-requests', '?')}"
                f"/{headers.get('x-ratelimit-limit-requests', '?')}, "
                f"tokens remaining {headers.get('x-ratelimit-remaining-tokens', '?')}"
                f"/{headers.get('x-ratelimit-limit-tokens', '?')}, reset requests {headers.get('x-ratelimit-reset-requests', '?')}"
            )
        try:
            content = (data["choices"][0]["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError(f"Unexpected Groq response: {str(data)[:300]}") from exc
        if not content:
            raise LLMError(f"Groq returned an empty message: {str(data)[:300]}")
        return content


class GeminiLLM(BaseLLM):
    """Google Gemini through the REST API (no SDK dependency)."""

    def __init__(self, api_key: str, model_name: str = GEMINI_MODEL, timeout: float = 90.0) -> None:
        if not api_key:
            raise LLMError("Gemini provider selected but GEMINI_API_KEY / GOOGLE_API_KEY is not set.")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout
        self.info = LLMInfo(provider="gemini", model=model_name, label=f"Gemini · {model_name}")

    def generate(self, system: str, user: str, max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_new_tokens},
        }
        data = _post_json(url, payload, {"x-goog-api-key": self.api_key}, self.timeout, "Gemini")
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts).strip()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"Unexpected Gemini response: {str(data)[:300]}") from exc


class OpenAILLM(BaseLLM):
    """OpenAI chat completions through the REST API."""

    def __init__(self, api_key: str, model_name: str = OPENAI_MODEL, timeout: float = 90.0) -> None:
        if not api_key:
            raise LLMError("OpenAI provider selected but OPENAI_API_KEY is not set.")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout
        self.info = LLMInfo(provider="openai", model=model_name, label=f"OpenAI · {model_name}")

    def generate(self, system: str, user: str, max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_new_tokens,
        }
        data = _post_json(
            "https://api.openai.com/v1/chat/completions",
            payload,
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            self.timeout,
            "OpenAI",
        )
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError(f"Unexpected OpenAI response: {str(data)[:300]}") from exc


def groq_key(env: dict[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    return (env.get("GROQ_API_KEY") or "").strip()


def gemini_key(env: dict[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    return (env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or "").strip()


def openai_key(env: dict[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    return (env.get("OPENAI_API_KEY") or "").strip()


def resolve_provider(provider: str | None = None, env: dict[str, str] | None = None) -> str:
    """Pick the generation provider: explicit argument, then env, else Groq.

    An explicit `groq` / `gemini` / `openai` argument wins; otherwise
    SOOTRA_LLM_PROVIDER is used; otherwise Groq. `auto` (argument or env) picks
    the first provider with a key (Groq -> Gemini -> OpenAI) and raises when no
    key is configured at all.
    """
    env = os.environ if env is None else env
    explicit = (provider or "").strip().lower()
    env_choice = (env.get("SOOTRA_LLM_PROVIDER") or "").strip().lower()
    choice = explicit or env_choice or "groq"
    if choice == "auto":
        for name, key in (("groq", groq_key(env)), ("gemini", gemini_key(env)), ("openai", openai_key(env))):
            if key:
                return name
        raise LLMError(NO_KEY_MESSAGE)
    if choice not in PROVIDERS:
        raise LLMError(f"Unknown SOOTRA_LLM_PROVIDER '{choice}'. Use groq, gemini, openai or auto.")
    return choice


def build_llm(provider: str | None = None, env: dict[str, str] | None = None) -> BaseLLM:
    env = os.environ if env is None else env
    choice = resolve_provider(provider, env)
    if choice == "groq":
        model_name = (env.get("SOOTRA_GROQ_MODEL") or GROQ_MODEL).strip()
        base_url = (env.get("SOOTRA_GROQ_BASE_URL") or GROQ_BASE_URL).strip()
        # gpt-oss models are reasoning models; low effort keeps answers fast and cheap.
        default_effort = "low" if model_name.startswith("openai/gpt-oss") else ""
        effort = (env.get("SOOTRA_GROQ_REASONING_EFFORT") or "").strip().lower() or default_effort
        return GroqLLM(groq_key(env), model_name=model_name, base_url=base_url, reasoning_effort=effort)
    if choice == "gemini":
        return GeminiLLM(gemini_key(env), model_name=env.get("SOOTRA_GEMINI_MODEL", GEMINI_MODEL))
    return OpenAILLM(openai_key(env), model_name=env.get("SOOTRA_OPENAI_MODEL", OPENAI_MODEL))
