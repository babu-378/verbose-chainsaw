"""Strictly causal (no look-ahead) technical indicator engineering."""
from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import IngestionRun, MarketCandle, MarketFeature


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal technical indicators from sorted OHLCV DataFrame.

    Every row at index t uses strictly observations <= t (no centering, no future shifts).
    """
    if df.empty:
        return pd.DataFrame()

    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)

    log_ret = np.log(close / close.shift(1))
    out["return_1d"] = log_ret
    out["return_7d"] = np.log(close / close.shift(7))
    out["vol_14d"] = log_ret.rolling(14, min_periods=14).std() * np.sqrt(365.0)
    sma_20 = close.rolling(20, min_periods=20).mean()
    std_20 = close.rolling(20, min_periods=20).std()
    out["sma_20_ratio"] = close / sma_20 - 1.0
    out["bb_upper"] = sma_20 + 2.0 * std_20
    out["bb_lower"] = sma_20 - 2.0 * std_20

    # Wilder-style RSI(14) using causal EMA
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    # MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["macd"] = ema_12 - ema_26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False, min_periods=9).mean()

    # ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    out["volume_log_change"] = np.log1p(volume) - np.log1p(volume.shift(1))
    return out


def materialize_market_features(
    db: Session,
    symbol: str = "BTC-USD",
    interval: str = "1d",
    feature_version: str = "v1",
) -> IngestionRun:
    """Read stored candles, compute causal features, and persist new feature rows."""
    run = IngestionRun(pipeline_name="features", source=f"{symbol}:{interval}", status="running")
    db.add(run)
    db.flush()

    try:
        candles = db.scalars(
            select(MarketCandle)
            .where(MarketCandle.symbol == symbol, MarketCandle.interval == interval)
            .order_by(MarketCandle.timestamp.asc())
        ).all()

        df = pd.DataFrame(
            [
                {
                    "timestamp": c.timestamp.replace(tzinfo=timezone.utc)
                    if c.timestamp.tzinfo is None
                    else c.timestamp.astimezone(timezone.utc),
                    "open": c.open,
                    "high": c.high,
                    "low": c.low,
                    "close": c.close,
                    "volume": c.volume,
                }
                for c in candles
            ]
        )
        feat_df = compute_technical_features(df)
        run.records_fetched = len(feat_df)

        existing_ts = {
            ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
            for ts in db.scalars(
                select(MarketFeature.timestamp).where(
                    MarketFeature.symbol == symbol,
                    MarketFeature.interval == interval,
                    MarketFeature.feature_version == feature_version,
                )
            )
        }

        cols = [
            "return_1d", "return_7d", "vol_14d", "sma_20_ratio",
            "rsi_14", "macd", "macd_signal", "bb_upper", "bb_lower",
            "atr_14", "volume_log_change",
        ]
        inserted = 0
        skipped = 0
        for row in feat_df.itertuples(index=False):
            ts = row.timestamp.to_pydatetime() if hasattr(row.timestamp, "to_pydatetime") else row.timestamp
            if ts in existing_ts:
                skipped += 1
                continue
            values = {c: (None if pd.isna(getattr(row, c)) else float(getattr(row, c))) for c in cols}
            db.add(
                MarketFeature(
                    symbol=symbol,
                    interval=interval,
                    timestamp=ts,
                    feature_version=feature_version,
                    **values,
                )
            )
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

    return run
