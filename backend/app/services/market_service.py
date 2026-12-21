"""Market overview service (PostgreSQL primary, live fallback, Redis cached)."""
from __future__ import annotations

from typing import Any
from sqlalchemy.orm import Session

from backend import models
from backend.app.core.cache import RedisCache, get_cache, make_cache_key
from backend.app.core.config import get_settings
from backend.app.services._common import NOTE, get_cached_or_compute, load_primary_market_series


def get_market_overview(db: Session, cache: RedisCache | None = None) -> dict[str, Any]:
    """Return BTC-USDT market price, 1d change, 90d history, and volatility regime."""
    cfg = get_settings()
    cache_client = cache or get_cache()
    key = make_cache_key("market", cfg.primary_symbol)

    def _compute() -> dict[str, Any]:
        rows, stamp, src, candle_ts, data_source, stale, actual_symbol = load_primary_market_series(db, min_rows=15)
        close = [x[4] for x in rows]
        return {
            "source": src,
            "symbol": actual_symbol,
            "data_source": data_source,
            "stale": stale,
            "disclaimer": NOTE,
            "price": close[-1],
            "change": close[-1] / close[-2] - 1,
            "history": close[-90:],
            "volatility": models.volatility(close),
            "candle_timestamp": candle_ts,
            "updated": stamp,
        }

    return get_cached_or_compute(cache_client, key, cfg.cache_ttl_market, _compute)
