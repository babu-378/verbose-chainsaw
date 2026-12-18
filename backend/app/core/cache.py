"""Redis JSON cache helper with short timeouts and graceful degradation."""
from __future__ import annotations

import json
import logging
from typing import Any

import redis

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)


def make_cache_key(endpoint: str, symbol: str | None = None, suffix: str | None = None) -> str:
    """Build versioned cache key: <prefix>:<endpoint>:<symbol>[:<suffix>]."""
    cfg = get_settings()
    parts = [cfg.cache_key_prefix, endpoint, symbol or cfg.primary_symbol]
    if suffix:
        parts.append(suffix)
    return ":".join(parts)


class RedisCache:
    """Thin Redis wrapper that never raises on cache outage."""

    def __init__(self, client: Any | None = None) -> None:
        self._client = client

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

    def get_json(self, key: str) -> dict[str, Any] | None:
        try:
            raw = self.client.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis cache GET failed for %s (%s); bypassing cache", key, exc)
            return None

    def set_json(self, key: str, value: dict[str, Any], ttl: int) -> bool:
        try:
            self.client.setex(key, ttl, json.dumps(value))
            return True
        except Exception as exc:
            logger.warning("Redis cache SET failed for %s (%s); bypassing cache", key, exc)
            return False


_default_cache = RedisCache()


def get_cache() -> RedisCache:
    """Return the shared RedisCache instance."""
    return _default_cache
