"""Strictly causal daily on-chain feature engineering (CoinMetrics Community)."""
from __future__ import annotations

from datetime import timezone
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import OnchainDailyMetric

ONCHAIN_FEATURE_COLS = [
    "oc_active_addresses",
    "oc_tx_count",
    "oc_hash_rate",
    "oc_block_count",
    "oc_active_addr_chg_1d",
    "oc_active_addr_chg_7d",
    "oc_tx_count_chg_1d",
    "oc_tx_count_chg_7d",
]


def compute_onchain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal on-chain features using strictly observations <= t."""
    if df.empty:
        return pd.DataFrame()
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    out["oc_active_addresses"] = out["active_addresses"].astype(float)
    out["oc_tx_count"] = out["tx_count"].astype(float)
    out["oc_hash_rate"] = np.log1p(out["hash_rate"].astype(float))
    out["oc_block_count"] = out["block_count"].astype(float)
    out["oc_active_addr_chg_1d"] = out["oc_active_addresses"].pct_change(1)
    out["oc_active_addr_chg_7d"] = out["oc_active_addresses"].pct_change(7)
    out["oc_tx_count_chg_1d"] = out["oc_tx_count"].pct_change(1)
    out["oc_tx_count_chg_7d"] = out["oc_tx_count"].pct_change(7)
    return out


def load_onchain_daily_features(db: Session, asset: str = "btc") -> pd.DataFrame:
    """Load CoinMetrics daily metrics and compute causal on-chain features."""
    rows = db.scalars(
        select(OnchainDailyMetric)
        .where(
            OnchainDailyMetric.asset == asset,
            OnchainDailyMetric.source == "coinmetrics_community",
        )
        .order_by(OnchainDailyMetric.timestamp.asc())
    ).all()
    raw = pd.DataFrame(
        [
            {
                "timestamp": r.timestamp.replace(tzinfo=timezone.utc)
                if r.timestamp.tzinfo is None
                else r.timestamp.astimezone(timezone.utc),
                "active_addresses": r.active_addresses,
                "tx_count": r.tx_count,
                "hash_rate": r.hash_rate,
                "block_count": r.block_count,
            }
            for r in rows
        ]
    )
    return compute_onchain_features(raw)
