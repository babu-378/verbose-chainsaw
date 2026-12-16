"""Phase 3 tests: causal on-chain/EWMA/GARCH, 5d purging, ablation, adaptive fusion, SHAP."""
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

from ml.evaluation.phase3_volatility import prepare_phase3_dataset, run_phase3_evaluation
from ml.features.onchain import ONCHAIN_FEATURE_COLS, compute_onchain_features
from ml.features.technical import compute_technical_features
from ml.volatility.models import ewma_volatility_series, garch11_forecast_per_fold


def _synthetic_merged(n: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(99)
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
    price_df = compute_technical_features(candles)
    onchain_raw = pd.DataFrame(
        [
            {
                "timestamp": base_ts + timedelta(days=i),
                "active_addresses": float(700000 + rng.integers(-20000, 20000)),
                "tx_count": float(350000 + rng.integers(-15000, 15000)),
                "hash_rate": float(8e8 + rng.integers(-1e7, 1e7)),
                "block_count": float(144 + rng.integers(-5, 6)),
            }
            for i in range(n)
        ]
    )
    oc_df = compute_onchain_features(onchain_raw)
    return price_df.merge(oc_df[["timestamp"] + ONCHAIN_FEATURE_COLS], on="timestamp", how="inner")


def test_onchain_and_ewma_no_lookahead():
    merged_a = _synthetic_merged(200)
    merged_b = merged_a.copy()
    merged_b.loc[150:, "oc_active_addresses"] *= 10.0
    oc_a = compute_onchain_features(
        merged_a[["timestamp", "oc_active_addresses", "oc_tx_count", "oc_hash_rate", "oc_block_count"]].rename(
            columns={
                "oc_active_addresses": "active_addresses",
                "oc_tx_count": "tx_count",
                "oc_hash_rate": "hash_rate",
                "oc_block_count": "block_count",
            }
        )
    )
    oc_b = compute_onchain_features(
        merged_b[["timestamp", "oc_active_addresses", "oc_tx_count", "oc_hash_rate", "oc_block_count"]].rename(
            columns={
                "oc_active_addresses": "active_addresses",
                "oc_tx_count": "tx_count",
                "oc_hash_rate": "hash_rate",
                "oc_block_count": "block_count",
            }
        )
    )
    pd.testing.assert_frame_equal(oc_a.iloc[:149], oc_b.iloc[:149])

    r_a = merged_a["return_1d"].fillna(0.0).to_numpy()
    r_b = r_a.copy()
    r_b[150:] = 0.25
    ewma_a = ewma_volatility_series(r_a)
    ewma_b = ewma_volatility_series(r_b)
    assert np.allclose(ewma_a[14:150], ewma_b[14:150])


def test_garch_forecast_causal_on_test_window():
    rng = np.random.default_rng(5)
    tr = rng.normal(0.0, 0.02, 400)
    te_a = rng.normal(0.0, 0.02, 50)
    te_b = te_a.copy()
    te_b[25:] = 0.15  # extreme future shock
    p_a = garch11_forecast_per_fold(tr, te_a, horizon=5)
    p_b = garch11_forecast_per_fold(tr, te_b, horizon=5)
    assert np.allclose(p_a[:25], p_b[:25])


def test_phase3_end_to_end_and_target_alignment(tmp_path):
    merged = _synthetic_merged(900)
    ds = prepare_phase3_dataset(merged)
    assert ds["timestamp"].is_monotonic_increasing

    res = run_phase3_evaluation(merged, n_folds=5, test_size=120, output_dir=tmp_path, version="phase3_vol_v1")
    assert set(res["vol_5d_baselines"].keys()) == {"mean", "persistence", "ewma_094", "garch_11"}
    assert "A_price_only__ridge" in res["vol_5d_ablation"]
    assert "B_price_onchain__rf" in res["vol_5d_ablation"]
    assert "caus" in res["shap_best_tree_top10"]["warning"].lower()
    assert len(res["shap_best_tree_top10"]["top_10"]) == 10
    saved = tmp_path / f"phase3_vol_v1_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    assert (saved / "metrics.json").exists()
