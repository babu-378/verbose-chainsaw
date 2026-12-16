"""Public Bitcoin on-chain & mempool snapshot ingestion (Mempool.space)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import requests
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import IngestionRun, OnchainSnapshot

logger = logging.getLogger(__name__)
USER_AGENT = "cryptointel-research-pipeline/1.0"


def fetch_mempool_snapshot() -> dict:
    """Fetch recent mempool transactions and aggregate stats from Mempool.space."""
    cfg = get_settings()
    tx_resp = requests.get(cfg.mempool_recent_url, headers={"User-Agent": USER_AGENT}, timeout=20)
    tx_resp.raise_for_status()
    txs = tx_resp.json()

    stats_resp = requests.get(cfg.mempool_stats_url, headers={"User-Agent": USER_AGENT}, timeout=20)
    stats_resp.raise_for_status()
    stats = stats_resp.json()

    fee_rates = [float(t["fee"]) / max(float(t["vsize"]), 1.0) for t in txs if "fee" in t and "vsize" in t]
    total_btc = sum(float(t.get("value", 0)) for t in txs) / 1e8

    return {
        "source": "mempool_space",
        "timestamp": datetime.now(timezone.utc),
        "mempool_tx_count": int(stats.get("count", len(txs))),
        "mempool_vsize": int(stats.get("vsize", 0)),
        "avg_fee_rate": float(np.mean(fee_rates)) if fee_rates else 0.0,
        "median_fee_rate": float(np.median(fee_rates)) if fee_rates else 0.0,
        "total_value_btc": float(total_btc),
        "sample_size": len(txs),
    }


def ingest_onchain_snapshot(db: Session, snapshot: dict | None = None) -> IngestionRun:
    """Persist an aggregate on-chain mempool snapshot with lineage tracking."""
    run = IngestionRun(pipeline_name="onchain", source="mempool_space", status="running")
    db.add(run)
    db.flush()

    try:
        data = snapshot if snapshot is not None else fetch_mempool_snapshot()
        run.records_fetched = 1
        db.add(OnchainSnapshot(**data))
        run.records_inserted = 1
        run.records_skipped = 0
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
        logger.exception("On-chain ingestion failed")

    return run
