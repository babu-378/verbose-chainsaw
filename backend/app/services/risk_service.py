"""On-chain risk service (PostgreSQL 15m fresh snapshot first, 4.5s capped live fallback, Redis cached)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend import data, models
from backend.app.api.v1.common import NOTE
from backend.app.core.cache import RedisCache, get_cache, make_cache_key
from backend.app.core.config import get_settings
from backend.app.db.models import AnomalyAlert, OnchainSnapshot
from backend.app.services._common import get_cached_or_compute, utc_dt

logger = logging.getLogger(__name__)


def _snapshot_to_dict(snap: OnchainSnapshot) -> dict[str, Any]:
    return {
        "source": snap.source,
        "timestamp": utc_dt(snap.timestamp).isoformat(),
        "mempool_tx_count": snap.mempool_tx_count,
        "mempool_vsize": snap.mempool_vsize,
        "avg_fee_rate": snap.avg_fee_rate,
        "median_fee_rate": snap.median_fee_rate,
        "total_value_btc": snap.total_value_btc,
        "sample_size": snap.sample_size,
    }


def _alerts_to_list(rows: list[AnomalyAlert]) -> list[dict[str, Any]]:
    return [
        {
            "txid": r.subject_id,
            "score": r.anomaly_score,
            "reason": r.reason,
            "severity": r.severity,
        }
        for r in rows
    ]


def get_risk(db: Session, cache: RedisCache | None = None) -> dict[str, Any]:
    """Serve fresh DB snapshot (<15m) without blocking on external APIs, else live fallback."""
    cfg = get_settings()
    cache_client = cache or get_cache()
    key = make_cache_key("risk", cfg.primary_symbol)

    def _compute() -> dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        db_snap: OnchainSnapshot | None = None
        db_alerts: list[dict[str, Any]] = []

        try:
            db_snap = db.scalars(
                select(OnchainSnapshot).order_by(OnchainSnapshot.timestamp.desc()).limit(1)
            ).first()
            alert_rows = list(
                db.scalars(select(AnomalyAlert).order_by(AnomalyAlert.timestamp.desc()).limit(8)).all()
            )
            db_alerts = _alerts_to_list(alert_rows)

            if db_snap is not None:
                snap_ts = utc_dt(db_snap.timestamp)
                is_fresh = (now_utc - snap_ts) <= timedelta(minutes=cfg.risk_fresh_max_minutes)
                if is_fresh:
                    return {
                        "source": f"postgresql:onchain_snapshots ({db_snap.source})",
                        "data_source": "db",
                        "stale": False,
                        "disclaimer": NOTE,
                        "alerts": db_alerts,
                        "sample_size": db_snap.sample_size or 0,
                        "snapshot": _snapshot_to_dict(db_snap),
                        "updated": snap_ts.isoformat(),
                    }
        except Exception as exc:
            logger.warning("PostgreSQL risk read failed (%s); falling back to live fetch", exc)

        try:
            txs, stamp, src, stale, snap_dict = data.fetch_chain_with_fallback()
            if txs is not None:
                return {
                    "source": src,
                    "data_source": "live",
                    "stale": stale,
                    "disclaimer": NOTE,
                    "alerts": models.anomalies(txs),
                    "sample_size": len(txs),
                    "updated": stamp,
                }
            return {
                "source": src,
                "data_source": "db",
                "stale": True,
                "disclaimer": NOTE,
                "alerts": db_alerts,
                "sample_size": (snap_dict or {}).get("sample_size") or 0,
                "snapshot": snap_dict,
                "updated": stamp,
            }
        except Exception as live_exc:
            if db_snap is not None:
                logger.warning("Live risk fetch failed (%s); serving stale DB snapshot", live_exc)
                snap_dict = _snapshot_to_dict(db_snap)
                return {
                    "source": f"postgresql:onchain_snapshots ({db_snap.source})",
                    "data_source": "db",
                    "stale": True,
                    "disclaimer": NOTE,
                    "alerts": db_alerts,
                    "sample_size": db_snap.sample_size or 0,
                    "snapshot": snap_dict,
                    "updated": snap_dict["timestamp"],
                }
            raise

    return get_cached_or_compute(cache_client, key, cfg.cache_ttl_risk, _compute)
