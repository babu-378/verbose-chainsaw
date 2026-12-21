"""Public Bitcoin on-chain & mempool snapshot ingestion (Mempool.space + Blockstream fallback)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.http_client import get_capped
from backend.app.db.models import IngestionRun, OnchainSnapshot

logger = logging.getLogger(__name__)
USER_AGENT = "cryptointel-research-pipeline/1.0"


def _get_capped(url: str, timeout: tuple[float, float] = (3, 5), max_wall: float = 4.5) -> requests.Response:
    """GET in a bounded daemon thread with (connect, read) timeout and wall-clock cap."""
    return get_capped(url, headers={"User-Agent": USER_AGENT}, timeout=timeout, max_wall=max_wall)


def _fetch_from_esplora(recent_url: str, stats_url: str, source_name: str) -> tuple[dict, list[dict]]:
    tx_resp = _get_capped(recent_url, timeout=(3, 5), max_wall=4.5)
    txs = tx_resp.json()

    stats_resp = _get_capped(stats_url, timeout=(3, 5), max_wall=4.5)
    stats = stats_resp.json()

    fee_rates = [float(t["fee"]) / max(float(t["vsize"]), 1.0) for t in txs if "fee" in t and "vsize" in t]
    total_btc = sum(float(t.get("value", 0)) for t in txs) / 1e8

    snap = {
        "source": source_name,
        "timestamp": datetime.now(timezone.utc),
        "mempool_tx_count": int(stats.get("count", len(txs))),
        "mempool_vsize": int(stats.get("vsize", 0)),
        "avg_fee_rate": float(np.mean(fee_rates)) if fee_rates else 0.0,
        "median_fee_rate": float(np.median(fee_rates)) if fee_rates else 0.0,
        "total_value_btc": float(total_btc),
        "sample_size": len(txs),
    }
    return snap, txs


def fetch_mempool_snapshot_with_txs() -> tuple[dict, list[dict], str | None]:
    """Fetch snapshot and raw recent transactions from Mempool.space or Blockstream fallback."""
    cfg = get_settings()
    try:
        snap, txs = _fetch_from_esplora(cfg.mempool_recent_url, cfg.mempool_stats_url, "mempool_space")
        return snap, txs, None
    except Exception as mempool_exc:
        logger.warning("Mempool.space fetch failed (%s), falling back to Blockstream Esplora", mempool_exc)
        try:
            snap, txs = _fetch_from_esplora(cfg.blockstream_recent_url, cfg.blockstream_stats_url, "blockstream_esplora")
            return snap, txs, f"mempool_space failed ({type(mempool_exc).__name__}); used blockstream_esplora"
        except Exception as bs_exc:
            raise RuntimeError(f"mempool_space ({type(mempool_exc).__name__}); blockstream_esplora ({type(bs_exc).__name__})") from bs_exc


def fetch_mempool_snapshot() -> tuple[dict, str | None]:
    """Fetch recent mempool snapshot from Mempool.space, falling back to Blockstream Esplora."""
    snap, _, note = fetch_mempool_snapshot_with_txs()
    return snap, note


def ingest_onchain_snapshot(
    db: Session,
    snapshot: dict | None = None,
    txs_out: list[dict] | None = None,
) -> IngestionRun:
    """Persist an aggregate on-chain mempool snapshot with lineage tracking."""
    run = IngestionRun(pipeline_name="onchain", source="mempool_space", status="running")
    db.add(run)
    db.flush()

    try:
        fallback_note = None
        if snapshot is not None:
            data = snapshot
        elif fetch_mempool_snapshot.__module__ == __name__ and txs_out is not None:
            data, fetched_txs, fallback_note = fetch_mempool_snapshot_with_txs()
            txs_out.extend(fetched_txs)
        else:
            data, fallback_note = fetch_mempool_snapshot()
        run.source = data.get("source", run.source)
        run.records_fetched = 1
        db.add(OnchainSnapshot(**data))
        run.records_inserted = 1
        run.records_skipped = 0
        run.status = "partial" if fallback_note else "success"
        run.error_message = fallback_note
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        db.rollback()
        last_snap = db.scalars(select(OnchainSnapshot).order_by(OnchainSnapshot.timestamp.desc()).limit(1)).first()
        if last_snap is not None:
            run.status = "partial"
            run.error_message = f"Using stale DB snapshot from {last_snap.timestamp.isoformat()}: {exc}"
        else:
            run.status = "failed"
            run.error_message = f"{type(exc).__name__}: {exc}"
        run.finished_at = datetime.now(timezone.utc)
        db.add(run)
        db.commit()
        logger.warning("On-chain ingestion failed (%s): %s", run.status, exc)

    return run
