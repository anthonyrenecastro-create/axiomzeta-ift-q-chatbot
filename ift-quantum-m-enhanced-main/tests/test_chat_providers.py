from __future__ import annotations

import json

import pytest

from src.chat.providers import GeminiProvider, OllamaProvider, ProviderError, ProviderRouter


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def __iter__(self):
        return iter(self.body.splitlines(keepends=True))

    def read(self) -> bytes:
        return self.body


def test_ollama_adapter_streams_http_chunks(monkeypatch) -> None:
    body = b'{"message":{"content":"hello"}}\n{"message":{"content":" world"},"done":true}\n'
    monkeypatch.setattr("src.chat.providers.urlopen", lambda *_args, **_kwargs: FakeResponse(body))
    provider = OllamaProvider(base_url="http://local", model="test-model")

    assert "".join(provider.stream([{"role": "user", "content": "hi"}])) == "hello world"


def test_missing_provider_configuration_fails_explicitly(monkeypatch) -> None:
    with pytest.raises(ProviderError, match="OLLAMA_MODEL"):
        next(OllamaProvider(model="").stream([]))
    with pytest.raises(ProviderError, match="GOOGLE_API_KEY"):
        next(GeminiProvider(api_key="", model="").stream([]))


def test_gemini_model_is_configured_not_hard_coded(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "configured-model")
    provider = GeminiProvider()

    assert provider.model == "configured-model"
    assert provider.health()["available"] is True


def test_provider_router_exposes_health_without_credentials() -> None:
    router = ProviderRouter(ollama=OllamaProvider(model=""), gemini=GeminiProvider(api_key="", model=""))

    assert [item["provider"] for item in router.available()] == ["ollama", "gemini"]