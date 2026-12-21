"""Prediction services for multi-horizon Bitcoin forecasts and market prediction dashboard."""
from datetime import datetime, timezone
import logging
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from backend import models
from backend.app.core.cache import RedisCache, get_cache, make_cache_key
from backend.app.core.config import get_settings
from backend.app.services._common import FORECAST_NOTE, get_cached_or_compute, load_primary_market_series
from backend.data import fetch_fear_and_greed, fetch_hourly_market_with_fallback, fetch_live_ticker

logger = logging.getLogger(__name__)


def get_bitcoin_predictions(db: Session, horizon: str = "24h", cache: RedisCache | None = None) -> dict[str, Any]:
    """Compute multi-horizon Bitcoin price prediction (1h, 24h, 7d, 30d) with strict horizon validation."""
    cfg = get_settings()
    cache_client = cache or get_cache()
    norm_horizon = horizon.lower().strip()

    # Accept ONLY 1h, 24h, 7d, 30d (reject aliases like 1d, day, 7, 30, hourly, etc.)
    valid_horizons = {"1h", "24h", "7d", "30d"}
    if norm_horizon not in valid_horizons:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid horizon '{horizon}'. Must be one of: 1h, 24h, 7d, 30d.",
        )

    key = make_cache_key("prediction", cfg.primary_symbol, suffix=norm_horizon)

    def _compute() -> dict[str, Any]:
        is_hourly = norm_horizon == "1h"
        if is_hourly:
            h = 1
        elif norm_horizon == "7d":
            h = 7
        elif norm_horizon == "30d":
            h = 30
        else:  # 24h
            h = 1

        min_required = 50 if is_hourly else (120 if h <= 7 else 250)

        if is_hourly:
            rows, stamp, src, candle_ts = fetch_hourly_market_with_fallback(ttl=300, limit=500)
            data_source = "live_hourly"
            stale = False
            actual_symbol = cfg.primary_symbol
        else:
            rows, stamp, src, candle_ts, data_source, stale, actual_symbol = load_primary_market_series(
                db, min_rows=min_required
            )

        close = [x[4] for x in rows]
        vol = [x[5] for x in rows]

        if len(close) < min_required:
            raise HTTPException(
                status_code=422,
                detail=f"Insufficient market data for horizon {norm_horizon}: required at least {min_required} candles, got {len(close)}.",
            )

        res = models.forecast_multi(close, vol, h=h, test=min(90, len(close) // 3), is_hourly=is_hourly)

        # Get live ticker for current price context
        try:
            ticker, _, ticker_src, _ = fetch_live_ticker(ttl=30)
            current_price = ticker["btc"]["price"]
        except Exception:
            current_price = res["last_close"]

        # Calculate predicted_change_pct exactly once against current_price
        pct_change = float((res["predicted"] - current_price) / current_price)

        return {
            "source": src,
            "symbol": actual_symbol,
            "data_source": data_source,
            "stale": stale,
            "disclaimer": FORECAST_NOTE,
            "current_price": float(current_price),
            "horizon": norm_horizon,
            "predicted_change_pct": pct_change,
            **res,
            "candle_timestamp": candle_ts,
            "updated": stamp,
        }

    return get_cached_or_compute(cache_client, key, cfg.cache_ttl_forecast, _compute)


def get_market_prediction_dashboard(db: Session, cache: RedisCache | None = None) -> dict[str, Any]:
    """Compute overall crypto market prediction dashboard (rule-based indicator, Fear & Greed)."""
    cfg = get_settings()
    cache_client = cache or get_cache()
    key = make_cache_key("prediction", "market_dashboard")

    def _compute() -> dict[str, Any]:
        rows, stamp, src, candle_ts, data_source, stale, actual_symbol = load_primary_market_series(db, min_rows=90)
        close = [x[4] for x in rows]
        vol = [x[5] for x in rows]

        ticker_data, _, ticker_src, ticker_stale = fetch_live_ticker(ttl=30)
        fng_data, _, fng_stale = fetch_fear_and_greed(ttl=3600)

        eth_change = ticker_data.get("eth", {}).get("change_24h", 0.0) or 0.0
        direction_data = models.market_direction(close, vol, eth_change=eth_change)

        btc_vol_change = (vol[-1] - vol[-2]) / (vol[-2] + 1e-9) if len(vol) >= 2 else 0.0

        evidence = [
            f"BTC 7-day price return is {direction_data['ret_7d']*100:+.2f}%",
            f"Fear & Greed Index score is {fng_data.get('value', 'N/A')}/100 ({fng_data.get('label', 'Unknown')})",
            f"Market volatility regime is {direction_data['volatility_regime']} ({direction_data['volatility_annualised']*100:.1f}% annualised)",
            f"24h Bitcoin volume change: {btc_vol_change*100:+.1f}% vs previous period",
            f"Ethereum 24h price movement: {eth_change*100:+.2f}%",
        ]

        return {
            "source": src,
            "symbol": actual_symbol,
            "ticker_source": ticker_src,
            "data_source": data_source,
            "stale": stale or ticker_stale or fng_stale,
            "updated": stamp,
            "candle_timestamp": candle_ts,
            "market_direction": direction_data["direction"],
            "market_score": direction_data["score"],
            "indicator_type": "rule-based",
            "btc_trend_7d": direction_data["btc_trend_7d"],
            "eth_change_24h": eth_change,
            "volatility_regime": direction_data["volatility_regime"],
            "volatility_annualised": direction_data["volatility_annualised"],
            "volume_change_24h_pct": btc_vol_change,
            "fear_and_greed": fng_data,
            "short_term_outlook": direction_data["short_term_outlook"],
            "long_term_outlook": direction_data["long_term_outlook"],
            "evidence": evidence,
            "disclaimer": "Market predictions are rule-based indicators and algorithmic estimates, not guaranteed outcomes.",
        }

    return get_cached_or_compute(cache_client, key, cfg.cache_ttl_market_pred, _compute)
