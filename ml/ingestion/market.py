"""Market OHLCV ingestion with UTC normalization, validation, deduplication, and lineage."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Iterable

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.http_client import get_capped
from backend.app.db.models import IngestionRun, MarketCandle

logger = logging.getLogger(__name__)
USER_AGENT = "cryptointel-research-pipeline/1.0"


def validate_candle(row: list | tuple) -> dict | None:
    """Validate a Coinbase [time, low, high, open, close, volume] row."""
    if len(row) < 6:
        return None
    ts_raw, low, high, open_, close, volume = map(float, row[:6])
    if open_ <= 0 or high <= 0 or low <= 0 or close <= 0 or volume < 0:
        return None
    if high < low or high < max(open_, close) or low > min(open_, close):
        return None
    ts = datetime.fromtimestamp(int(ts_raw), tz=timezone.utc)
    return {
        "timestamp": ts,
        "low": low,
        "high": high,
        "open": open_,
        "close": close,
        "volume": volume,
    }


def fetch_coinbase_candles(
    days: int = 365,
    granularity: int = 86400,
    url: str | None = None,
    session: requests.Session | None = None,
    max_total_wall: float = 35.0,
) -> list[dict]:
    """Fetch paginated historical BTC-USD candles from Coinbase Exchange API (<=300 per call)."""
    endpoint = url or get_settings().coinbase_candles_url
    requester = session.get if session is not None else requests.get
    now_utc = datetime.now(timezone.utc)
    # Drop the unfinished current day so only closed candles are stored
    end_dt = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)

    chunk_seconds = granularity * 290
    cursor = start_dt
    raw_by_ts: dict[datetime, dict] = {}
    started = time.monotonic()

    while cursor < end_dt:
        remaining = max_total_wall - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError(f"Coinbase paginated fetch exceeded {max_total_wall}s total cap")
        chunk_end = min(cursor + timedelta(seconds=chunk_seconds), end_dt)
        resp = get_capped(
            endpoint,
            params={
                "granularity": granularity,
                "start": cursor.isoformat(),
                "end": chunk_end.isoformat(),
            },
            headers={"User-Agent": USER_AGENT},
            timeout=(3.0, 6.0),
            max_wall=min(8.0, remaining),
            requester=requester,
        )
        for row in resp.json():
            parsed = validate_candle(row)
            if parsed and parsed["timestamp"] < end_dt:
                raw_by_ts[parsed["timestamp"]] = parsed
        cursor = chunk_end

    return [raw_by_ts[k] for k in sorted(raw_by_ts)]


def fetch_binance_candles(
    days: int = 1500,
    interval: str = "1d",
    symbol: str = "BTCUSDT",
    url: str | None = None,
    session: requests.Session | None = None,
    max_total_wall: float = 35.0,
) -> list[dict]:
    """Fetch paginated historical candles from Binance public data API (1000/call max)."""
    endpoint = url or get_settings().binance_klines_url
    requester = session.get if session is not None else requests.get
    now_utc = datetime.now(timezone.utc)
    end_dt = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)

    cursor_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000) - 1
    raw_by_ts: dict[datetime, dict] = {}
    started = time.monotonic()

    while cursor_ms <= end_ms:
        remaining = max_total_wall - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError(f"Binance paginated fetch exceeded {max_total_wall}s total cap")
        resp = get_capped(
            endpoint,
            params={
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor_ms,
                "endTime": end_ms,
                "limit": 1000,
            },
            headers={"User-Agent": USER_AGENT},
            timeout=(3.0, 6.0),
            max_wall=min(8.0, remaining),
            requester=requester,
        )
        batch = resp.json()
        if not batch:
            break
        for k in batch:
            # Binance kline: [open_time_ms, open, high, low, close, volume, ...]
            parsed = validate_candle([int(k[0]) // 1000, k[3], k[2], k[1], k[4], k[5]])
            if parsed and parsed["timestamp"] < end_dt:
                raw_by_ts[parsed["timestamp"]] = parsed
        last_open_ms = int(batch[-1][0])
        if last_open_ms < cursor_ms or len(batch) < 1000:
            break
        cursor_ms = last_open_ms + 86_400_000

    return [raw_by_ts[k] for k in sorted(raw_by_ts)]


def ingest_market_candles(
    db: Session,
    days: int = 365,
    interval: str = "1d",
    symbol: str = "BTC-USDT",
    source: str = "binance_public",
    candles: Iterable[dict] | None = None,
) -> IngestionRun:
    """Persist validated, deduplicated OHLCV candles and record an IngestionRun."""
    run = IngestionRun(pipeline_name="market", source=source, status="running")
    db.add(run)
    db.flush()

    fallback_note: str | None = None
    try:
        if candles is not None:
            rows = list(candles)
        elif source == "binance_public":
            try:
                rows = fetch_binance_candles(days=days, interval=interval)
            except Exception as binance_exc:
                logger.warning("Binance fetch failed (%s), falling back to Coinbase (is_primary=False)", binance_exc)
                rows = fetch_coinbase_candles(days=days)
                symbol = "BTC-USD"
                source = "coinbase_exchange"
                run.source = source
                fallback_note = f"binance_public failed ({type(binance_exc).__name__}); used coinbase_exchange fallback"
        else:
            rows = fetch_coinbase_candles(days=days)
        run.records_fetched = len(rows)

        existing_ts = set(
            db.scalars(
                select(MarketCandle.timestamp).where(
                    MarketCandle.symbol == symbol,
                    MarketCandle.interval == interval,
                    MarketCandle.source == source,
                )
            )
        )
        # Normalize SQLite naive datetimes to UTC for comparison
        existing_utc = {
            ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
            for ts in existing_ts
        }

        inserted = 0
        skipped = 0
        for row in rows:
            ts = row["timestamp"]
            if ts in existing_utc:
                skipped += 1
                continue
            db.add(
                MarketCandle(
                    symbol=symbol,
                    interval=interval,
                    timestamp=ts,
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row["volume"],
                    source=source,
                    is_primary=(source == "binance_public" or symbol == "BTC-USDT" or candles is not None),
                )
            )
            existing_utc.add(ts)
            inserted += 1

        run.records_inserted = inserted
        run.records_skipped = skipped
        if fallback_note:
            run.status = "partial"
            run.error_message = fallback_note
        else:
            run.status = "success"
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        db.rollback()
        run.status = "failed"
        run.error_message = f"{type(exc).__name__}: {exc}"
        run.finished_at = datetime.now(timezone.utc)
        db.add(run)
        db.commit()
        logger.exception("Market ingestion failed")

    return run
