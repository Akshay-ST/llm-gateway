"""Redis-backed per-team token bucket."""

import math
import os

from redis.asyncio import Redis


_TAKE_TOKEN = """
local values = redis.call('HMGET', KEYS[1], 'tokens', 'updated_at')
local capacity = tonumber(ARGV[1])
local refill_per_second = tonumber(ARGV[2])
local time = redis.call('TIME')
local now = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
local tokens = tonumber(values[1]) or capacity
local updated_at = tonumber(values[2]) or now
local elapsed = math.max(0, now - updated_at) / 1000
tokens = math.min(capacity, tokens + elapsed * refill_per_second)

local allowed = 0
local retry_after = 0
if tokens >= 1 then
  tokens = tokens - 1
  allowed = 1
else
  retry_after = math.ceil((1 - tokens) / refill_per_second)
end

redis.call('HSET', KEYS[1], 'tokens', tokens, 'updated_at', now)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
return {allowed, tokens, retry_after}
"""


class TeamRateLimiter:
    """Allow a burst, then refill one request token at a steady rate."""

    def __init__(
        self,
        redis: Redis,
        capacity: int = 10,
        refill_per_second: float = 1.0,
        state_ttl_seconds: int | None = None,
    ) -> None:
        if capacity < 1 or refill_per_second <= 0:
            raise ValueError("capacity and refill rate must be positive")
        minimum_ttl = math.ceil(capacity / refill_per_second)
        if state_ttl_seconds is not None and state_ttl_seconds < minimum_ttl:
            raise ValueError(f"state_ttl_seconds must be at least {minimum_ttl}")
        self.redis = redis
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self.state_ttl_seconds = (
            state_ttl_seconds
            if state_ttl_seconds is not None
            else math.ceil(capacity / refill_per_second * 2)
        )

    async def consume(self, team_id: str) -> tuple[bool, int]:
        allowed, _remaining, retry_after = await self.redis.eval(
            _TAKE_TOKEN,
            1,
            f"rate-limit:team:{team_id}",
            self.capacity,
            self.refill_per_second,
            self.state_ttl_seconds,
        )
        return bool(allowed), int(retry_after)


def create_rate_limiter() -> TeamRateLimiter:
    redis = Redis.from_url(
        os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    return TeamRateLimiter(
        redis,
        capacity=int(os.getenv("RATE_LIMIT_CAPACITY", "10")),
        refill_per_second=float(os.getenv("RATE_LIMIT_REFILL_PER_SECOND", "1")),
        state_ttl_seconds=(
            int(os.environ["RATE_LIMIT_STATE_TTL_SECONDS"])
            if "RATE_LIMIT_STATE_TTL_SECONDS" in os.environ
            else None
        ),
    )
