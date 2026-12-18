"""Public Bitcoin on-chain & mempool snapshot ingestion (Mempool.space + Blockstream fallback)."""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone

import numpy as np
import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import IngestionRun, OnchainSnapshot

logger = logging.getLogger(__name__)
USER_AGENT = "cryptointel-research-pipeline/1.0"


def _get_capped(url: str, timeout: tuple[float, float] = (3, 5), max_wall: float = 4.5) -> requests.Response:
    """GET in a daemon thread with (connect, read) timeout and wall-clock cap across DNS IPs."""
    result: dict = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            resp.raise_for_status()
            result["resp"] = resp
        except Exception as exc:
            result["err"] = exc
        finally:
            done.set()

    threading.Thread(target=_worker, daemon=True).start()
    if not done.wait(max_wall):
        raise TimeoutError(f"Request to {url} exceeded {max_wall}s wall-clock cap")
    if "err" in result:
        raise result["err"]
    return result["resp"]


def _fetch_from_esplora(recent_url: str, stats_url: str, source_name: str) -> dict:
    tx_resp = _get_capped(recent_url, timeout=(3, 5), max_wall=4.5)
    txs = tx_resp.json()

    stats_resp = _get_capped(stats_url, timeout=(3, 5), max_wall=4.5)
    stats = stats_resp.json()

    fee_rates = [float(t["fee"]) / max(float(t["vsize"]), 1.0) for t in txs if "fee" in t and "vsize" in t]
    total_btc = sum(float(t.get("value", 0)) for t in txs) / 1e8

    return {
        "source": source_name,
        "timestamp": datetime.now(timezone.utc),
        "mempool_tx_count": int(stats.get("count", len(txs))),
        "mempool_vsize": int(stats.get("vsize", 0)),
        "avg_fee_rate": float(np.mean(fee_rates)) if fee_rates else 0.0,
        "median_fee_rate": float(np.median(fee_rates)) if fee_rates else 0.0,
        "total_value_btc": float(total_btc),
        "sample_size": len(txs),
    }


def fetch_mempool_snapshot() -> tuple[dict, str | None]:
    """Fetch recent mempool snapshot from Mempool.space, falling back to Blockstream Esplora."""
    cfg = get_settings()
    try:
        return _fetch_from_esplora(cfg.mempool_recent_url, cfg.mempool_stats_url, "mempool_space"), None
    except Exception as mempool_exc:
        logger.warning("Mempool.space fetch failed (%s), falling back to Blockstream Esplora", mempool_exc)
        try:
            snap = _fetch_from_esplora(cfg.blockstream_recent_url, cfg.blockstream_stats_url, "blockstream_esplora")
            return snap, f"mempool_space failed ({type(mempool_exc).__name__}); used blockstream_esplora"
        except Exception as bs_exc:
            raise RuntimeError(f"mempool_space ({type(mempool_exc).__name__}); blockstream_esplora ({type(bs_exc).__name__})") from bs_exc


def ingest_onchain_snapshot(db: Session, snapshot: dict | None = None) -> IngestionRun:
    """Persist an aggregate on-chain mempool snapshot with lineage tracking."""
    run = IngestionRun(pipeline_name="onchain", source="mempool_space", status="running")
    db.add(run)
    db.flush()

    try:
        fallback_note = None
        if snapshot is not None:
            data = snapshot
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
