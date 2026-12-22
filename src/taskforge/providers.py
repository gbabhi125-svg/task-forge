"""Pluggable target-model providers.

TaskForge's "target model" is whatever model you're curating RLVR data
against. One offline mutator (see ``target_model.mutate_offline``) is
always available — no key needed, fully reproducible, zero API cost.
Three online providers sit behind one interface, so switching the actual
target model under test is a one-line config change, not a rewrite:

  - ``groq``             : Groq's OpenAI-compatible chat completions API
                            (fast inference, generous free tier)
  - ``gemini``            : Google's Generative Language API, called over
                            plain REST — no SDK dependency, no extra install
  - ``openai_compatible`` : any OpenAI-compatible endpoint: OpenAI itself,
                            OpenRouter, Together AI, or a local vLLM / Ollama
                            server, selected via ``target_base_url``

Every provider raises :class:`ProviderError` on failure — missing key,
missing package, exhausted retries, or an unexpected response shape —
rather than leaking a provider-specific exception upward. Callers
(``target_model.generate_attempts``) catch exactly one exception type and
fall back to the offline mutator uniformly, regardless of which online
provider was configured. This mirrors a standard "typed provider error"
layer: a flaky or rate-limited target model should never be mistaken for
a curation bug.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

SYSTEM_PROMPT = (
    "Reply with ONLY a Python function implementation, no prose, no markdown fences."
)

KNOWN_PROVIDERS = ("groq", "gemini", "openai_compatible")


class ProviderError(Exception):
    """Raised by every provider call on any failure. Always carries which
    provider failed and why, so callers can log a useful fallback reason
    without needing to know each provider's native exception types."""

    def __init__(self, provider: str, reason: str):
        self.provider = provider
        self.reason = reason
        super().__init__(f"{provider}: {reason}")


def _strip_markdown_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text


def _post_json(url: str, headers: dict, body: dict, timeout: float = 30.0) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _with_retries(fn, retries: int, base_delay: float = 1.0):
    delay = base_delay
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - deliberately broad: network, 5xx,
            # and malformed-response errors are all retried alike here; the
            # specific reason is preserved in the raised ProviderError.
            last_err = e
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
    raise last_err  # re-raised by the caller as a ProviderError


def call_groq(prompt: str, model: str, retries: int = 3) -> str:
    try:
        from groq import Groq  # type: ignore
    except ImportError as e:
        raise ProviderError("groq", "groq package not installed") from e

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ProviderError("groq", "GROQ_API_KEY not set")

    client = Groq(api_key=api_key)

    def attempt() -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=512,
        )
        return resp.choices[0].message.content or ""

    try:
        return _strip_markdown_fence(_with_retries(attempt, retries))
    except Exception as e:
        raise ProviderError("groq", f"exhausted retries: {e}") from e


def call_gemini(prompt: str, model: str, retries: int = 3) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ProviderError("gemini", "GEMINI_API_KEY not set")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )
    body = {
        "contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\n{prompt}"}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 512},
    }

    def attempt() -> str:
        result = _post_json(url, {"Content-Type": "application/json"}, body)
        return result["candidates"][0]["content"]["parts"][0]["text"]

    try:
        return _strip_markdown_fence(_with_retries(attempt, retries))
    except Exception as e:
        raise ProviderError("gemini", f"exhausted retries: {e}") from e


def call_openai_compatible(
    prompt: str, model: str, base_url: str | None = None, retries: int = 3
) -> str:
    base = (base_url or "https://api.openai.com/v1").rstrip("/")
    url = f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 512,
    }

    def attempt() -> str:
        result = _post_json(url, headers, body)
        return result["choices"][0]["message"]["content"] or ""

    try:
        return _strip_markdown_fence(_with_retries(attempt, retries))
    except Exception as e:
        raise ProviderError("openai_compatible", f"exhausted retries: {e}") from e


def call_target_model(
    provider: str,
    prompt: str,
    model: str,
    base_url: str | None = None,
    retries: int = 3,
) -> str:
    """Single dispatch point used by target_model.generate_attempts.

    Raises ProviderError for an unknown provider name too, so a typo in
    config (e.g. "grok" instead of "groq") fails the same documented way
    as a missing API key, rather than raising a bare KeyError deep in the
    pipeline.
    """
    if provider == "groq":
        return call_groq(prompt, model, retries=retries)
    if provider == "gemini":
        return call_gemini(prompt, model, retries=retries)
    if provider == "openai_compatible":
        return call_openai_compatible(prompt, model, base_url, retries=retries)
    raise ProviderError(provider, f"unknown provider (expected one of {KNOWN_PROVIDERS})")
