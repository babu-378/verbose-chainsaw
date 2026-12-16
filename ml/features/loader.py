"""Canonical single-source data loaders for CryptoIntel models and features.

Every feature computation and model training/evaluation loader MUST read through
these helpers so non-primary / excluded sources (e.g. Coinbase BTC-USD) are never mixed in.
"""
from __future__ import annotations

from datetime import timezone
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import MarketCandle, MarketFeature


def _utc(dt):
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def load_primary_candles(db: Session, interval: str = "1d") -> pd.DataFrame:
    """Return chronological OHLCV DataFrame from the single primary market source only."""
    rows = db.scalars(
        select(MarketCandle)
        .where(MarketCandle.is_primary.is_(True), MarketCandle.interval == interval)
        .order_by(MarketCandle.timestamp.asc())
    ).all()

    records = [
        {
            "timestamp": _utc(r.timestamp),
            "symbol": r.symbol,
            "source": r.source,
            "open": r.open,
            "high": r.high,
            "low": r.low,
            "close": r.close,
            "volume": r.volume,
        }
        for r in rows
    ]
    df = pd.DataFrame(records)
    if not df.empty:
        # Guard against duplicate dates in primary series
        assert df["timestamp"].dt.date.is_unique, "Duplicate dates found in primary market candles!"
    return df


def load_primary_features(
    db: Session,
    interval: str = "1d",
    feature_version: str = "v1",
) -> pd.DataFrame:
    """Return chronological feature DataFrame from the single primary source only."""
    rows = db.scalars(
        select(MarketFeature)
        .where(
            MarketFeature.is_primary.is_(True),
            MarketFeature.interval == interval,
            MarketFeature.feature_version == feature_version,
        )
        .order_by(MarketFeature.timestamp.asc())
    ).all()

    records = [
        {
            "timestamp": _utc(r.timestamp),
            "symbol": r.symbol,
            "return_1d": r.return_1d,
            "return_7d": r.return_7d,
            "vol_14d": r.vol_14d,
            "sma_20_ratio": r.sma_20_ratio,
            "rsi_14": r.rsi_14,
            "macd": r.macd,
            "macd_signal": r.macd_signal,
            "bb_upper": r.bb_upper,
            "bb_lower": r.bb_lower,
            "atr_14": r.atr_14,
            "volume_log_change": r.volume_log_change,
        }
        for r in rows
    ]
    df = pd.DataFrame(records)
    if not df.empty:
        assert df["timestamp"].dt.date.is_unique, "Duplicate dates found in primary market features!"
    return df


def load_primary_with_onchain(
    db: Session,
    interval: str = "1d",
    feature_version: str = "v1",
    asset: str = "btc",
) -> pd.DataFrame:
    """Load primary price features aligned strictly by UTC date with causal on-chain features."""
    from ml.features.onchain import ONCHAIN_FEATURE_COLS, load_onchain_daily_features

    price_df = load_primary_features(db, interval=interval, feature_version=feature_version)
    onchain_df = load_onchain_daily_features(db, asset=asset)
    if price_df.empty or onchain_df.empty:
        return price_df

    price_df = price_df.copy()
    onchain_df = onchain_df.copy()
    price_df["_date"] = price_df["timestamp"].dt.date
    onchain_df["_date"] = onchain_df["timestamp"].dt.date

    merged = price_df.merge(
        onchain_df[["_date"] + ONCHAIN_FEATURE_COLS],
        on="_date",
        how="inner",
    ).drop(columns=["_date"])
    merged = merged.sort_values("timestamp").reset_index(drop=True)
    assert merged["timestamp"].dt.date.is_unique, "Duplicate dates after on-chain merge!"
    return merged
