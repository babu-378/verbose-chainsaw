"""Historical daily Bitcoin on-chain metrics ingestion via CoinMetrics Community API (CC BY-NC 4.0)."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.http_client import get_capped
from backend.app.db.models import IngestionRun, OnchainDailyMetric

logger = logging.getLogger(__name__)
USER_AGENT = "cryptointel-research-pipeline/1.0"
DEFAULT_METRICS = "AdrActCnt,TxCnt,HashRate,BlkCnt"


def fetch_coinmetrics_daily(
    days: int = 1500,
    asset: str = "btc",
    url: str | None = None,
    max_total_wall: float = 35.0,
) -> list[dict]:
    """Fetch paginated daily on-chain metrics from CoinMetrics Community API."""
    endpoint = url or get_settings().coinmetrics_url
    end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)

    params: dict[str, str | int] = {
        "assets": asset,
        "metrics": DEFAULT_METRICS,
        "frequency": "1d",
        "start_time": start_dt.strftime("%Y-%m-%dT00:00:00Z"),
        "end_time": end_dt.strftime("%Y-%m-%dT00:00:00Z"),
        "page_size": 1000,
    }
    rows: list[dict] = []
    next_url: str | None = endpoint
    next_params: dict | None = params
    started = time.monotonic()

    while next_url:
        remaining = max_total_wall - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError(f"CoinMetrics paginated fetch exceeded {max_total_wall}s total cap")
        resp = get_capped(
            next_url,
            params=next_params,
            headers={"User-Agent": USER_AGENT},
            timeout=(3.0, 8.0),
            max_wall=min(10.0, remaining),
        )
        payload = resp.json()
        for item in payload.get("data", []):
            ts = datetime.fromisoformat(item["time"].replace("Z", "+00:00")).astimezone(timezone.utc)
            rows.append(
                {
                    "asset": asset,
                    "source": "coinmetrics_community",
                    "timestamp": ts,
                    "active_addresses": _to_float(item.get("AdrActCnt")),
                    "tx_count": _to_float(item.get("TxCnt")),
                    "hash_rate": _to_float(item.get("HashRate")),
                    "fee_total_usd": _to_float(item.get("FeeTotUSD")),
                    "block_count": _to_float(item.get("BlkCnt")),
                }
            )
        next_url = payload.get("next_page_url")
        next_params = None

    return rows


def _to_float(val) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def ingest_onchain_daily(
    db: Session,
    days: int = 1500,
    asset: str = "btc",
    records: Iterable[dict] | None = None,
) -> IngestionRun:
    """Persist deduplicated daily on-chain metrics with IngestionRun lineage."""
    run = IngestionRun(pipeline_name="onchain_daily", source="coinmetrics_community", status="running")
    db.add(run)
    db.flush()

    try:
        rows = list(records) if records is not None else fetch_coinmetrics_daily(days=days, asset=asset)
        run.records_fetched = len(rows)

        existing_utc = {
            ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
            for ts in db.scalars(
                select(OnchainDailyMetric.timestamp).where(
                    OnchainDailyMetric.asset == asset,
                    OnchainDailyMetric.source == "coinmetrics_community",
                )
            )
        }

        inserted = 0
        skipped = 0
        for row in rows:
            if row["timestamp"] in existing_utc:
                skipped += 1
                continue
            db.add(OnchainDailyMetric(**row))
            existing_utc.add(row["timestamp"])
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
        logger.exception("Historical on-chain ingestion failed")

    return run
