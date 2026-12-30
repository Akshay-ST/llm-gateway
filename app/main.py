"""HTTP entry point for the learning gateway."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from redis.exceptions import RedisError

from app.providers import ChatRequest, EchoFakeProvider, OllamaProvider
from app.rate_limit import create_rate_limiter
from app.routing import AllProvidersFailed, FallbackRouter

app = FastAPI(
    title="LLM Gateway",
    description="A small gateway that will grow to include budgets and provider failover.",
    version="0.1.0",
)
router = FallbackRouter([OllamaProvider(), EchoFakeProvider()])
rate_limiter = create_rate_limiter()


class ChatInput(BaseModel):
    team_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=10_000)


class ChatOutput(BaseModel):
    provider: str
    message: str


@app.get("/health", tags=["operations"])
async def health() -> dict[str, str]:
    """Report whether the gateway process is running."""
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=ChatOutput, tags=["chat"])
async def create_chat_completion(payload: ChatInput) -> ChatOutput:
    """Run a request through the configured provider fallback chain."""
    try:
        allowed, retry_after = await rate_limiter.consume(payload.team_id)
    except RedisError as exc:
        raise HTTPException(status_code=503, detail="rate limiter is unavailable") from exc
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="team rate limit exceeded",
            headers={"Retry-After": str(max(1, retry_after))},
        )

    request = ChatRequest(message=payload.message, team_id=payload.team_id)
    try:
        response = await router.complete(request)
    except AllProvidersFailed as exc:
        raise HTTPException(status_code=503, detail="all providers failed") from exc
    return ChatOutput(provider=response.provider, message=response.message)
