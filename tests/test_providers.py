import pytest

from taskforge.providers import ProviderError, call_gemini, call_groq, call_target_model


def test_groq_without_key_raises_provider_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ProviderError):
        call_groq("def f(): pass", "llama-3.1-8b-instant", retries=1)


def test_gemini_without_key_raises_provider_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError):
        call_gemini("def f(): pass", "gemini-2.0-flash", retries=1)


def test_unknown_provider_raises_provider_error():
    with pytest.raises(ProviderError):
        call_target_model("not_a_real_provider", "prompt", "model")


def test_provider_error_carries_provider_and_reason(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError) as exc_info:
        call_gemini("def f(): pass", "gemini-2.0-flash", retries=1)
    assert exc_info.value.provider == "gemini"
    assert "GEMINI_API_KEY" in exc_info.value.reason
