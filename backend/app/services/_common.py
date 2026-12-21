"""Shared DB-loading and freshness helpers for API services."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend import data
from backend.app.core.config import get_settings
from backend.app.db.models import MarketCandle, MarketFeature

logger = logging.getLogger(__name__)

NOTE = "Research estimate, not financial advice. Unusual does not mean fraud."
FORECAST_NOTE = "Statistical baseline for educational purposes only, not financial advice."


def utc_dt(dt: datetime) -> datetime:
    """Normalize naive or tz-aware datetime to UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def infer_market_symbol(source_label: str, default_symbol: str = "BTC-USDT") -> str:
    """Infer market pair symbol from a provider URL or source identifier."""
    low = (source_label or "").lower()
    if "coinbase" in low or "btc-usd" in low and "btc-usdt" not in low:
        return "BTC-USD"
    return default_symbol


def load_primary_market_series(
    db: Session,
    min_rows: int = 15,
) -> tuple[list[list[float]], str, str, str, str, bool, str]:
    """Load primary BTC-USDT daily series from PostgreSQL with live fallback.

    Returns (rows, updated_iso, source_label, candle_timestamp_iso, data_source, stale, symbol).
    Each row is [epoch_sec, low, high, open, close, volume].
    """
    cfg = get_settings()
    now_utc = datetime.now(timezone.utc)
    stale_rows: list[list[float]] | None = None
    stale_candle_ts: str | None = None
    stale_source = "postgresql:market_candles (binance_public)"
    stale_symbol = cfg.primary_symbol

    try:
        db_candles = db.scalars(
            select(MarketCandle)
            .where(
                MarketCandle.is_primary.is_(True),
                MarketCandle.symbol == cfg.primary_symbol,
                MarketCandle.interval == "1d",
            )
            .order_by(MarketCandle.timestamp.asc())
        ).all()

        # Check latest primary feature row for lineage alignment (non-blocking)
        latest_feat_ts = db.scalars(
            select(MarketFeature.timestamp)
            .where(
                MarketFeature.is_primary.is_(True),
                MarketFeature.symbol == cfg.primary_symbol,
                MarketFeature.interval == "1d",
            )
            .order_by(MarketFeature.timestamp.desc())
            .limit(1)
        ).first()

        if len(db_candles) >= min_rows:
            rows = [
                [utc_dt(c.timestamp).timestamp(), c.low, c.high, c.open, c.close, c.volume]
                for c in db_candles
            ]
            newest_ts = utc_dt(db_candles[-1].timestamp)
            candle_ts = (newest_ts + timedelta(seconds=86399)).isoformat()
            src_name = db_candles[-1].source
            actual_symbol = db_candles[-1].symbol
            stale_source = f"postgresql:market_candles ({src_name})"
            stale_symbol = actual_symbol
            if latest_feat_ts is not None and utc_dt(latest_feat_ts) < newest_ts:
                logger.info("MarketFeature (%s) lags MarketCandle (%s)", latest_feat_ts, newest_ts)

            is_fresh = (now_utc - newest_ts) <= timedelta(days=cfg.market_stale_max_days)
            if is_fresh:
                return rows, now_utc.isoformat(), stale_source, candle_ts, "db", False, actual_symbol

            stale_rows = rows
            stale_candle_ts = candle_ts
            logger.info("Primary DB candles are stale (newest=%s); attempting live fetch", newest_ts.isoformat())
    except Exception as exc:
        logger.warning("PostgreSQL market read failed (%s); falling back to live fetch", exc)

    try:
        live_rows, stamp, src_url, candle_ts = data.fetch_market_with_fallback()
        live_symbol = infer_market_symbol(src_url, default_symbol=cfg.primary_symbol)
        return live_rows, stamp, src_url, candle_ts, "live", False, live_symbol
    except Exception as live_exc:
        if stale_rows is not None and stale_candle_ts is not None:
            logger.warning("Live market fetch failed (%s); serving stale DB candles", live_exc)
            return stale_rows, now_utc.isoformat(), stale_source, stale_candle_ts, "db", True, stale_symbol
        raise


def get_cached_or_compute(
    cache: Any,
    cache_key: str,
    ttl: int,
    compute_fn: Any,
) -> dict[str, Any]:
    """Read JSON from Redis cache, or compute and store with TTL."""
    cached = cache.get_json(cache_key)
    if cached is not None:
        return cached
    payload = compute_fn()
    cache.set_json(cache_key, payload, ttl)
    return payload
