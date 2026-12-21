"""Forecasting service (PostgreSQL primary, prediction logging, live fallback, Redis cached)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from backend import models
from backend.app.core.cache import RedisCache, get_cache, make_cache_key
from backend.app.core.config import get_settings
from backend.app.db.models import PredictionRecord
from backend.app.services._common import FORECAST_NOTE, get_cached_or_compute, load_primary_market_series

logger = logging.getLogger(__name__)


def _persist_prediction(
    db: Session,
    symbol: str,
    days: int,
    candle_open_dt: datetime,
    candle_ts_iso: str,
    res: dict[str, Any],
    regime: str,
) -> None:
    """Persist forecast into prediction_records atomically via ON CONFLICT DO NOTHING."""
    target_ts = candle_open_dt + timedelta(days=days)
    values = {
        "symbol": symbol,
        "horizon_days": days,
        "target_timestamp": target_ts,
        "created_at": datetime.now(timezone.utc),
        "model_version": res["model"],
        "predicted_value": float(res["predicted"]),
        "lower_bound": float(res["low"]),
        "upper_bound": float(res["high"]),
        "regime": regime,
        "uncertainty_note": FORECAST_NOTE,
        "explanation_json": {
            "factors": res["factors"],
            "features_timestamp": candle_open_dt.isoformat(),
            "candle_timestamp": candle_ts_iso,
        },
        "eval_metadata_json": {
            "mae": res["mae"],
            "naive_mae": res["naive_mae"],
            "beats_naive": res["beats_naive"],
            "directional_accuracy": res["directional_accuracy"],
            "test_days": res["test_days"],
        },
    }
    try:
        bind = db.get_bind()
        dialect_name = bind.dialect.name if bind is not None else "postgresql"
        if dialect_name == "sqlite":
            stmt = sqlite_insert(PredictionRecord).values(**values).on_conflict_do_nothing(
                index_elements=["symbol", "model_version", "horizon_days", "target_timestamp"]
            )
        else:
            stmt = pg_insert(PredictionRecord).values(**values).on_conflict_do_nothing(
                constraint="uq_prediction_sym_model_horizon_ts"
            )
        db.execute(stmt)
        db.commit()
    except Exception as exc:
        logger.warning("Could not persist prediction record (%s)", exc)
        try:
            db.rollback()
        except Exception:
            pass


def get_forecast(db: Session, days: int = 1, cache: RedisCache | None = None) -> dict[str, Any]:
    """Compute and cache horizon forecast, persisting unique predictions in PostgreSQL."""
    cfg = get_settings()
    cache_client = cache or get_cache()
    key = make_cache_key("forecast", cfg.primary_symbol, suffix=f"{days}d")

    def _compute() -> dict[str, Any]:
        rows, stamp, src, candle_ts, data_source, stale, actual_symbol = load_primary_market_series(
            db,
            min_rows=111 + days,
        )
        close = [x[4] for x in rows]
        vol = [x[5] for x in rows]
        res = models.forecast(close, vol, days)
        regime = models.volatility(close)["regime"]
        candle_open_dt = datetime.fromtimestamp(int(rows[-1][0]), tz=timezone.utc)
        _persist_prediction(db, actual_symbol, days, candle_open_dt, candle_ts, res, regime)

        return {
            "source": src,
            "symbol": actual_symbol,
            "data_source": data_source,
            "stale": stale,
            "disclaimer": FORECAST_NOTE,
            **res,
            "candle_timestamp": candle_ts,
            "updated": stamp,
        }

    return get_cached_or_compute(cache_client, key, cfg.cache_ttl_forecast, _compute)
