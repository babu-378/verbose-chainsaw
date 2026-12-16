"""Market OHLCV ingestion with UTC normalization, validation, deduplication, and lineage."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Iterable

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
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
) -> list[dict]:
    """Fetch paginated historical BTC-USD candles from Coinbase Exchange API (<=300 per call)."""
    endpoint = url or get_settings().coinbase_candles_url
    http = session or requests.Session()
    now_utc = datetime.now(timezone.utc)
    # Drop the unfinished current day so only closed candles are stored
    end_dt = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)

    chunk_seconds = granularity * 290
    cursor = start_dt
    raw_by_ts: dict[datetime, dict] = {}

    while cursor < end_dt:
        chunk_end = min(cursor + timedelta(seconds=chunk_seconds), end_dt)
        resp = http.get(
            endpoint,
            params={
                "granularity": granularity,
                "start": cursor.isoformat(),
                "end": chunk_end.isoformat(),
            },
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        resp.raise_for_status()
        for row in resp.json():
            parsed = validate_candle(row)
            if parsed and parsed["timestamp"] < end_dt:
                raw_by_ts[parsed["timestamp"]] = parsed
        cursor = chunk_end

    return [raw_by_ts[k] for k in sorted(raw_by_ts)]


def ingest_market_candles(
    db: Session,
    days: int = 365,
    interval: str = "1d",
    symbol: str = "BTC-USD",
    source: str = "coinbase_exchange",
    candles: Iterable[dict] | None = None,
) -> IngestionRun:
    """Persist validated, deduplicated OHLCV candles and record an IngestionRun."""
    run = IngestionRun(pipeline_name="market", source=source, status="running")
    db.add(run)
    db.flush()

    try:
        rows = list(candles) if candles is not None else fetch_coinbase_candles(days=days)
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
                )
            )
            existing_utc.add(ts)
            inserted += 1

        run.records_inserted = inserted
        run.records_skipped = skipped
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
