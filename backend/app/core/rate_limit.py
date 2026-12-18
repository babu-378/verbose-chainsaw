"""Redis-backed fixed-window rate limiting middleware with graceful degradation."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
import redis
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import try_decode_user_id

logger = logging.getLogger(__name__)

_EXEMPT_PATHS = {"/docs", "/openapi.json", "/redoc"}
_STRICT_AUTH_PATHS = {"/v1/auth/login", "/v1/auth/register"}


class RateLimiter:
    """Fixed-window per-IP and per-user rate limiter backed by Redis."""

    def __init__(self, client: Any | None = None) -> None:
        self._client = client
        self._fallback_lock = threading.Lock()
        self._fallback_counts: dict[str, int] = {}

    @property
    def client(self) -> Any:
        if self._client is None:
            cfg = get_settings()
            self._client = redis.Redis.from_url(
                cfg.redis_url,
                socket_connect_timeout=cfg.redis_socket_timeout,
                socket_timeout=cfg.redis_socket_timeout,
                decode_responses=True,
            )
        return self._client

    def _inprocess_fallback_check(self, key: str, limit: int, window_sec: int = 60) -> tuple[bool, int]:
        """Thread-safe in-memory fallback counter used only for strict auth endpoints when Redis is down."""
        with self._fallback_lock:
            if len(self._fallback_counts) > 4096:
                self._fallback_counts.clear()
            count = self._fallback_counts.get(key, 0) + 1
            self._fallback_counts[key] = count
        retry_after = max(1, window_sec - int(time.time() % window_sec))
        return count <= limit, retry_after

    def check(self, key: str, limit: int, window_sec: int = 60, allow_inprocess_fallback: bool = False) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        try:
            pipe = self.client.pipeline()
            pipe.incr(key)
            pipe.expire(key, window_sec, nx=True)
            pipe.ttl(key)
            count, _, ttl = pipe.execute()
            retry_after = ttl if isinstance(ttl, int) and ttl > 0 else max(1, window_sec - int(time.time() % window_sec))
            return int(count) <= limit, int(retry_after)
        except Exception as exc:
            logger.warning("Redis rate limiter unavailable (%s); %s", exc, "using in-process auth fallback" if allow_inprocess_fallback else "failing open")
            if allow_inprocess_fallback:
                return self._inprocess_fallback_check(key, limit, window_sec=window_sec)
            return True, 0


_default_limiter = RateLimiter()


def get_rate_limiter() -> RateLimiter:
    """Return the shared RateLimiter instance."""
    return _default_limiter


def resolve_client_ip(request: Request, settings: Settings) -> str:
    """Return real socket IP; honor X-Forwarded-For only when TRUSTED_PROXY is enabled."""
    if settings.trusted_proxy:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            first = xff.split(",")[0].strip()
            if first:
                return first
    return request.client.host if request.client and request.client.host else "unknown"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Apply per-IP and per-user rate limits across API routes."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if request.method == "OPTIONS" or path in _EXEMPT_PATHS or path.startswith("/docs/"):
            return await call_next(request)

        settings = get_settings()
        minute_bucket = int(time.time() // 60)
        client_ip = resolve_client_ip(request, settings)
        limiter = get_rate_limiter()

        if path in _STRICT_AUTH_PATHS:
            key = f"{settings.cache_key_prefix}:rl:ip:{client_ip}:auth_{minute_bucket}"
            limit = settings.rate_limit_auth_endpoint_per_min
            allowed, retry_after = limiter.check(key, limit, allow_inprocess_fallback=True)
        else:
            user_id = try_decode_user_id(request.headers.get("authorization"), settings=settings)
            if user_id is not None:
                key = f"{settings.cache_key_prefix}:rl:user:{user_id}:{minute_bucket}"
                limit = settings.rate_limit_auth_per_min
            else:
                key = f"{settings.cache_key_prefix}:rl:ip:{client_ip}:{minute_bucket}"
                limit = settings.rate_limit_public_per_min
            allowed, retry_after = limiter.check(key, limit, allow_inprocess_fallback=False)

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again later."},
                headers={"Retry-After": str(max(1, retry_after))},
            )

        return await call_next(request)
