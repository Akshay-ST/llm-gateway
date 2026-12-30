"""Ordered provider fallback logic."""

from app.providers import ChatRequest, ChatResponse, Provider, ProviderError


class AllProvidersFailed(Exception):
    """Raised when no provider in the configured chain can answer."""


class FallbackRouter:
    def __init__(self, providers: list[Provider]) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self.providers = providers

    async def complete(self, request: ChatRequest) -> ChatResponse:
        failures: list[str] = []
        for provider in self.providers:
            try:
                return await provider.complete(request)
            except ProviderError as exc:
                failures.append(f"{provider.name}: {exc}")

        raise AllProvidersFailed("; ".join(failures))
