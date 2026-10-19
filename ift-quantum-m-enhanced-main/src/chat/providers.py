from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator, Sequence
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ProviderError(RuntimeError):
    pass


class LanguageModelProvider(Protocol):
    name: str

    def stream(self, messages: Sequence[dict[str, str]]) -> Iterator[str]: ...

    def health(self) -> dict[str, object]: ...


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.model = model if model is not None else os.getenv("OLLAMA_MODEL", "")
        self.embedding_model = embedding_model or os.getenv("OLLAMA_EMBEDDING_MODEL", "")
        self.timeout = timeout or float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))

    def stream(self, messages: Sequence[dict[str, str]]) -> Iterator[str]:
        if not self.model:
            raise ProviderError("OLLAMA_MODEL is not configured; set it to an installed Ollama model.")
        payload = json.dumps({"model": self.model, "messages": messages, "stream": True}).encode()
        request = Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                for line in response:
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    fragment = event.get("message", {}).get("content", "")
                    if fragment:
                        yield str(fragment)
                    if event.get("error"):
                        raise ProviderError(str(event["error"]))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            raise ProviderError(f"Ollama request failed: {error}") from error

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.embedding_model:
            raise ProviderError("OLLAMA_EMBEDDING_MODEL is not configured.")
        payload = json.dumps({"model": self.embedding_model, "input": list(texts)}).encode()
        request = Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read())
            return result["embeddings"]
        except (HTTPError, URLError, TimeoutError, OSError, KeyError, json.JSONDecodeError) as error:
            raise ProviderError(f"Ollama embedding request failed: {error}") from error

    def health(self) -> dict[str, object]:
        try:
            with urlopen(f"{self.base_url}/api/tags", timeout=min(self.timeout, 5)) as response:
                models = json.loads(response.read()).get("models", [])
            names = [model.get("name", "") for model in models]
            return {
                "available": True,
                "provider": self.name,
                "model": self.model or None,
                "model_installed": self.model in names if self.model else False,
                "models": names,
            }
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            return {"available": False, "provider": self.name, "error": str(error)}


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None, retries: int = 3) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GOOGLE_API_KEY", "")
        self.model = model if model is not None else os.getenv("GEMINI_MODEL", "")
        self.retries = max(1, retries)

    def _client(self):
        if not self.api_key:
            raise ProviderError("GOOGLE_API_KEY is not configured.")
        if not self.model:
            raise ProviderError("GEMINI_MODEL is not configured.")
        try:
            from google import genai
        except ImportError as error:
            raise ProviderError("Install the optional Gemini dependency with `pip install .[gemini]`.") from error
        return genai.Client(api_key=self.api_key)

    def stream(self, messages: Sequence[dict[str, str]]) -> Iterator[str]:
        client = self._client()
        contents = [
            {"role": "model" if item["role"] == "assistant" else "user", "parts": [{"text": item["content"]}]}
            for item in messages
            if item["role"] != "system"
        ]
        system = "\n\n".join(item["content"] for item in messages if item["role"] == "system")
        emitted = False
        for attempt in range(self.retries):
            try:
                stream = client.models.generate_content_stream(
                    model=self.model,
                    contents=contents,
                    config={"system_instruction": system} if system else None,
                )
                for response in stream:
                    text = getattr(response, "text", None)
                    if text:
                        emitted = True
                        yield str(text)
                return
            except Exception as error:
                if emitted or attempt + 1 >= self.retries:
                    raise ProviderError(f"Gemini request failed: {error}") from error
                time.sleep(min(0.5 * (2**attempt), 4.0))

    def health(self) -> dict[str, object]:
        return {
            "available": bool(self.api_key and self.model),
            "provider": self.name,
            "model": self.model or None,
            "configured": bool(self.api_key and self.model),
        }


class ProviderRouter:
    def __init__(self, ollama: OllamaProvider | None = None, gemini: GeminiProvider | None = None) -> None:
        self.providers: dict[str, LanguageModelProvider] = {
            "ollama": ollama or OllamaProvider(),
            "gemini": gemini or GeminiProvider(),
        }
        self.fallback_to_ollama = os.getenv("LLM_FALLBACK_TO_OLLAMA", "false").lower() in {"1", "true", "yes"}

    def get(self, name: str) -> LanguageModelProvider:
        if name not in self.providers:
            raise ProviderError(f"Unknown language model provider: {name}")
        return self.providers[name]

    def available(self) -> list[dict[str, object]]:
        return [provider.health() for provider in self.providers.values()]