"""Tests for 5-fold expanding walk-forward evaluation (chronology, no overlap, no leakage)."""
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

from ml.features.technical import compute_technical_features
from ml.forecasting.baselines import prepare_price_dataset
from ml.forecasting.walk_forward import generate_expanding_folds, run_walk_forward


def _synthetic_features(n: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    base_ts = datetime(2022, 1, 1, tzinfo=timezone.utc)
    closes = 30000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    candles = pd.DataFrame(
        [
            {
                "timestamp": base_ts + timedelta(days=i),
                "open": float(closes[i] * 0.995),
                "high": float(closes[i] * 1.015),
                "low": float(closes[i] * 0.985),
                "close": float(closes[i]),
                "volume": float(1000.0 + rng.random() * 500.0),
            }
            for i in range(n)
        ]
    )
    return compute_technical_features(candles)


def test_walk_forward_folds_disjoint_and_chronological():
    df = prepare_price_dataset(_synthetic_features(900))
    folds = generate_expanding_folds(df, n_folds=5, test_size=120)
    assert len(folds) == 5
    seen_test_dates = set()
    for i, (tr, te) in enumerate(folds):
        assert len(te) == 120
        assert tr["timestamp"].max() < te["timestamp"].min()
        if i > 0:
            assert len(tr) > len(folds[i - 1][0])  # expanding window
        te_dates = set(te["timestamp"].dt.date)
        assert seen_test_dates.isdisjoint(te_dates)
        seen_test_dates.update(te_dates)


def test_walk_forward_direction_and_volatility_metrics(tmp_path):
    feats = _synthetic_features(900)
    res = run_walk_forward(feats, n_folds=5, test_size=120, output_dir=tmp_path, version="walk_forward_v1")
    for m in ("a_majority_class", "b_persistence_today", "c_logistic_regression", "d_gradient_boosting"):
        d = res["direction_walk_forward"][m]
        assert len(d["per_fold"]) == 5
        assert d["oof_total"] == 600
        assert d["ci_95_wilson"][0] <= d["oof_accuracy"] <= d["ci_95_wilson"][1]
        assert 0.0 <= d["binomial_p_vs_50pct"] <= 1.0
    for m in ("a_mean_baseline", "b_persistence_today", "c_ridge_regression", "d_gradient_boosting"):
        v = res["volatility_walk_forward"][m]
        assert len(v["per_fold"]) == 5
        assert v["mae_mean"] > 0.0
    saved = tmp_path / f"walk_forward_v1_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    assert (saved / "metrics.json").exists()
