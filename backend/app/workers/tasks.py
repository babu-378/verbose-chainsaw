"""Idempotent Celery background tasks for ingestion, features, forecasts, and anomaly detection."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend import data, models
from backend.app.core.cache import RedisCache, get_cache
from backend.app.core.config import get_settings
from backend.app.db.models import AnomalyAlert, IngestionRun, PredictionRecord
from backend.app.db.session import SessionLocal
from backend.app.services.forecast_service import get_forecast
from backend.app.workers.celery_app import celery_app
from ml.features.technical import materialize_market_features
from ml.ingestion.market import ingest_market_candles
from ml.ingestion.news import ingest_news_items
from ml.ingestion.onchain import ingest_onchain_snapshot

logger = logging.getLogger(__name__)


def _run_summary(run: IngestionRun, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "pipeline": run.pipeline_name,
        "source": run.source,
        "status": run.status,
        "fetched": run.records_fetched,
        "inserted": run.records_inserted,
        "skipped": run.records_skipped,
        "error": run.error_message,
    }
    if extra:
        out.update(extra)
    return out


class _WriteThroughCache(RedisCache):
    """Bypass cached reads during scheduled refresh while still warming Redis."""

    def __init__(self, inner: RedisCache) -> None:
        super().__init__(client=inner.client)

    def get_json(self, key: str) -> dict[str, Any] | None:
        return None


def execute_ingest_market(db: Session) -> dict[str, Any]:
    """Ingest primary BTC-USDT candles and materialize features if new rows arrived."""
    cfg = get_settings()
    try:
        run = ingest_market_candles(db, days=365, symbol=cfg.primary_symbol, source="binance_public")
    except Exception as exc:
        logger.warning("ingest_market failed unexpectedly: %s", exc)
        run = IngestionRun(
            pipeline_name="market",
            source="binance_public",
            status="failed",
            error_message=f"{type(exc).__name__}: {exc}",
            finished_at=datetime.now(timezone.utc),
        )
        db.add(run)
        db.commit()
        return _run_summary(run)

    extra: dict[str, Any] = {}
    if run.records_inserted > 0:
        extra["features"] = execute_materialize_features(db)
    return _run_summary(run, extra)


def execute_ingest_news(db: Session) -> dict[str, Any]:
    """Ingest news headlines (CoinDesk RSS + GDELT) with partial-failure tolerance."""
    try:
        run = ingest_news_items(db)
    except Exception as exc:
        logger.warning("ingest_news failed unexpectedly: %s", exc)
        run = IngestionRun(
            pipeline_name="news",
            source="coindesk_rss+gdelt_v2",
            status="failed",
            error_message=f"{type(exc).__name__}: {exc}",
            finished_at=datetime.now(timezone.utc),
        )
        db.add(run)
        db.commit()
    return _run_summary(run)


def execute_materialize_features(db: Session) -> dict[str, Any]:
    """Materialize causal technical indicators for the primary market series."""
    cfg = get_settings()
    try:
        run = materialize_market_features(db, symbol=cfg.primary_symbol, interval="1d")
    except Exception as exc:
        logger.warning("materialize_features failed unexpectedly: %s", exc)
        run = IngestionRun(
            pipeline_name="features",
            source="primary:1d",
            status="failed",
            error_message=f"{type(exc).__name__}: {exc}",
            finished_at=datetime.now(timezone.utc),
        )
        db.add(run)
        db.commit()
    return _run_summary(run)


def execute_refresh_forecast(db: Session, horizons: tuple[int, ...] = (1, 7)) -> dict[str, Any]:
    """Recompute Ridge forecasts and persist deduplicated prediction_records."""
    run = IngestionRun(pipeline_name="forecast_refresh", source="ridge-v1", status="running")
    db.add(run)
    db.flush()

    try:
        before_count = db.scalar(select(func.count()).select_from(PredictionRecord)) or 0
        write_cache = _WriteThroughCache(get_cache())
        for h in horizons:
            get_forecast(db, days=h, cache=write_cache)
        after_count = db.scalar(select(func.count()).select_from(PredictionRecord)) or 0
        inserted = max(0, int(after_count - before_count))
        run.records_fetched = len(horizons)
        run.records_inserted = inserted
        run.records_skipped = max(0, len(horizons) - inserted)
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
        logger.warning("refresh_forecast failed: %s", exc)

    return _run_summary(run)


def execute_anomaly_detection(db: Session, txs: list[dict] | None = None, source_label: str | None = None) -> dict[str, Any]:
    """Run IsolationForest on recent mempool transactions and store deduplicated AnomalyAlert rows."""
    run = IngestionRun(pipeline_name="anomaly_detection", source=source_label or "IsolationForest", status="running")
    db.add(run)
    db.flush()

    try:
        stale = False
        if txs is None:
            txs, _, src_url, stale, _ = data.fetch_chain_with_fallback()
            source_label = "blockstream_esplora" if "blockstream" in src_url else "mempool_space"
            run.source = source_label

        if not txs:
            run.records_fetched = 0
            run.records_inserted = 0
            run.records_skipped = 0
            run.status = "partial"
            run.error_message = "Live mempool transactions unavailable; skipped new alerts"
            run.finished_at = datetime.now(timezone.utc)
            db.commit()
            return _run_summary(run)

        alerts = models.anomalies(txs)
        tx_by_id = {t["txid"]: t for t in txs if "txid" in t}
        existing_ids = set(
            db.scalars(
                select(AnomalyAlert.subject_id).where(
                    AnomalyAlert.subject_type == "tx",
                    AnomalyAlert.model_name == "IsolationForest",
                )
            )
        )

        now_utc = datetime.now(timezone.utc)
        inserted = 0
        skipped = 0
        for item in alerts:
            txid = item["txid"]
            if txid in existing_ids:
                skipped += 1
                continue
            score = float(item["score"])
            severity = "high" if score >= 0.65 else "medium" if score >= 0.55 else "low"
            raw_tx = tx_by_id.get(txid, {})
            db.add(
                AnomalyAlert(
                    source=source_label or "mempool_space",
                    subject_type="tx",
                    subject_id=txid,
                    timestamp=now_utc,
                    model_name="IsolationForest",
                    anomaly_score=score,
                    severity=severity,
                    reason=item["reason"],
                    features_json={
                        "value": raw_tx.get("value"),
                        "fee": raw_tx.get("fee"),
                        "vsize": raw_tx.get("vsize"),
                    },
                )
            )
            existing_ids.add(txid)
            inserted += 1

        run.records_fetched = len(alerts)
        run.records_inserted = inserted
        run.records_skipped = skipped
        run.status = "partial" if stale else "success"
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        db.rollback()
        run.status = "failed"
        run.error_message = f"{type(exc).__name__}: {exc}"
        run.finished_at = datetime.now(timezone.utc)
        db.add(run)
        db.commit()
        logger.warning("run_anomaly_detection failed: %s", exc)

    return _run_summary(run)


def execute_ingest_onchain(db: Session) -> dict[str, Any]:
    """Ingest mempool snapshot (mempool.space -> Blockstream fallback) and run anomaly detection."""
    try:
        run = ingest_onchain_snapshot(db)
    except Exception as exc:
        logger.warning("ingest_onchain failed unexpectedly: %s", exc)
        run = IngestionRun(
            pipeline_name="onchain",
            source="mempool_space",
            status="failed",
            error_message=f"{type(exc).__name__}: {exc}",
            finished_at=datetime.now(timezone.utc),
        )
        db.add(run)
        db.commit()
        return _run_summary(run)

    extra: dict[str, Any] = {}
    if run.status in ("success", "partial"):
        extra["anomaly_detection"] = execute_anomaly_detection(db)
    return _run_summary(run, extra)


@celery_app.task(bind=True, name="backend.app.workers.tasks.ingest_market", max_retries=2, default_retry_delay=15)
def ingest_market(self) -> dict[str, Any]:
    with SessionLocal() as db:
        return execute_ingest_market(db)


@celery_app.task(bind=True, name="backend.app.workers.tasks.ingest_news", max_retries=2, default_retry_delay=15)
def ingest_news(self) -> dict[str, Any]:
    with SessionLocal() as db:
        return execute_ingest_news(db)


@celery_app.task(bind=True, name="backend.app.workers.tasks.ingest_onchain", max_retries=2, default_retry_delay=15)
def ingest_onchain(self) -> dict[str, Any]:
    with SessionLocal() as db:
        return execute_ingest_onchain(db)


@celery_app.task(bind=True, name="backend.app.workers.tasks.materialize_features", max_retries=2, default_retry_delay=15)
def materialize_features(self) -> dict[str, Any]:
    with SessionLocal() as db:
        return execute_materialize_features(db)


@celery_app.task(bind=True, name="backend.app.workers.tasks.refresh_forecast", max_retries=2, default_retry_delay=15)
def refresh_forecast(self) -> dict[str, Any]:
    with SessionLocal() as db:
        return execute_refresh_forecast(db)


@celery_app.task(bind=True, name="backend.app.workers.tasks.run_anomaly_detection", max_retries=2, default_retry_delay=15)
def run_anomaly_detection(self) -> dict[str, Any]:
    with SessionLocal() as db:
        return execute_anomaly_detection(db)


REFRESH_TASKS = {
    "ingest_market": ingest_market,
    "ingest_news": ingest_news,
    "ingest_onchain": ingest_onchain,
    "materialize_features": materialize_features,
    "refresh_forecast": refresh_forecast,
    "run_anomaly_detection": run_anomaly_detection,
}
