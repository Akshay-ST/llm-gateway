"""Provider contract and local fake providers used while learning the gateway."""

from dataclasses import dataclass
import os
from typing import Protocol

import httpx


@dataclass(frozen=True)
class ChatRequest:
    message: str
    team_id: str


@dataclass(frozen=True)
class ChatResponse:
    provider: str
    message: str


class ProviderError(Exception):
    """A provider failed in a way the router can consider for fallback."""


class Provider(Protocol):
    name: str

    async def complete(self, request: ChatRequest) -> ChatResponse:
        """Generate a response or raise ProviderError."""


class UnavailableFakeProvider:
    """A predictable failure used to make fallback visible in local runs."""

    name = "unavailable-fake"

    async def complete(self, request: ChatRequest) -> ChatResponse:
        raise ProviderError("simulated provider outage")


class EchoFakeProvider:
    """A local provider that returns the submitted message."""

    name = "echo-fake"

    async def complete(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(provider=self.name, message=f"Echo: {request.message}")


class OllamaProvider:
    """Adapter for Ollama's local /api/chat endpoint."""

    name = "ollama"

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen:4b")

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if not self.model:
            raise ProviderError("OLLAMA_MODEL is not configured")

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": request.message}],
                        "stream": False,
                    },
                )
                response.raise_for_status()
                payload = response.json()
                message = payload["message"]["content"]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise ProviderError(f"Ollama request failed: {exc}") from exc

        return ChatResponse(provider=f"ollama/{self.model}", message=message)
