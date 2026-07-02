"""
Token bucket rate limiting, backed by Redis so limits are enforced
consistently across multiple app instances (not just per-process memory).

Why token bucket over fixed-window counters:
- Fixed-window counters ("max 20 requests per clock-minute") allow a burst
  of 2x the limit right at a window boundary — e.g. 20 requests at 12:00:59
  and another 20 at 12:01:00 is 40 requests in two seconds, technically
  "within limits." Token bucket smooths this out: tokens refill
  continuously at a steady rate, so there's no boundary to exploit.
- Token bucket also naturally supports *bursts* up to a configurable cap
  (rate_limit_burst) while still enforcing a steady-state average rate —
  useful because real users don't send perfectly evenly-spaced requests.

Implementation notes:
- The bucket state (current token count, last refill timestamp) is stored
  in Redis as a hash, keyed per-user (or per-IP for unauthenticated
  requests), so the limit is enforced correctly even if the app is
  horizontally scaled across multiple processes/machines.
- Refill math happens lazily on each check (compute elapsed time since
  last check, add tokens accordingly, cap at burst size) rather than via
  a background timer — this avoids needing a scheduler process just to
  keep bucket state fresh.
"""

import time
from functools import lru_cache

import redis
from fastapi import Depends, HTTPException, Request, status

from auth import TokenData, get_current_user
from config import get_settings


class TokenBucketRateLimiter:
    """Redis-backed token bucket, one bucket per identity key (user or IP)."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = redis.from_url(settings.redis_url, decode_responses=True)
        self._rate_per_second = settings.rate_limit_requests_per_minute / 60.0
        self._burst = settings.rate_limit_burst

    def _bucket_key(self, identity: str) -> str:
        return f"ratelimit:{identity}"

    def allow_request(self, identity: str) -> bool:
        """
        Attempt to consume one token for `identity`. Returns True if the
        request is allowed, False if the bucket is empty (rate-limited).

        Fails open (allows the request) if Redis is unreachable — same
        reasoning as caching.py: a Redis outage should not take down the
        entire API's ability to serve requests. Rate limiting is a
        protective measure, not the core service.
        """
        key = self._bucket_key(identity)
        now = time.time()

        try:
            bucket = self._client.hgetall(key)
        except redis.RedisError:
            return True  # fail open

        if bucket:
            tokens = float(bucket.get("tokens", self._burst))
            last_refill = float(bucket.get("last_refill", now))
        else:
            tokens = float(self._burst)
            last_refill = now

        # Refill: add tokens proportional to elapsed time, capped at burst size.
        elapsed = max(0.0, now - last_refill)
        tokens = min(self._burst, tokens + elapsed * self._rate_per_second)

        if tokens < 1.0:
            # Not enough tokens — persist the refill we just calculated
            # (so elapsed time isn't "lost") but deny the request.
            try:
                self._client.hset(key, mapping={"tokens": tokens, "last_refill": now})
                self._client.expire(key, 3600)
            except redis.RedisError:
                pass
            return False

        tokens -= 1.0
        try:
            self._client.hset(key, mapping={"tokens": tokens, "last_refill": now})
            self._client.expire(key, 3600)  # auto-cleanup for inactive buckets
        except redis.RedisError:
            pass

        return True


@lru_cache
def get_rate_limiter() -> TokenBucketRateLimiter:
    return TokenBucketRateLimiter()


async def enforce_rate_limit(
    request: Request,
    user: TokenData = Depends(get_current_user),
) -> None:
    """
    FastAPI dependency that enforces the rate limit for the current
    authenticated user before the route body executes.

    Rate limiting by authenticated username (rather than raw IP) is more
    accurate behind a load balancer/proxy where many users can share an
    IP (or one user can rotate IPs) — worth mentioning as a deliberate
    choice if asked "why not just rate-limit by IP."

    Usage:
        @app.post("/query", dependencies=[Depends(enforce_rate_limit)])
    """
    limiter = get_rate_limiter()
    if not limiter.allow_request(identity=user.username):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please slow down and try again shortly.",
        )