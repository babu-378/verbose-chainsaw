"""Phase 2 tests: chronological split (no overlap/order) and leakage verification."""
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from ml.features.technical import compute_technical_features
from ml.forecasting.baselines import (
    FEATURE_COLS,
    check_leakage,
    prepare_price_dataset,
    run_phase2_baselines,
    split_chronological,
    verify_no_split_overlap,
)


def _synthetic_features(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    base_ts = datetime(2023, 1, 1, tzinfo=timezone.utc)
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


def test_chronological_split_no_overlap_and_ordered():
    df = prepare_price_dataset(_synthetic_features(200))
    split = split_chronological(df, train_frac=0.70, val_frac=0.15)
    info = verify_no_split_overlap(split.train, split.val, split.test)
    assert info["overlap_count"] == 0
    assert len(split.train) + len(split.val) + len(split.test) == len(df)
    assert split.train["timestamp"].max() < split.val["timestamp"].min()
    assert split.val["timestamp"].max() < split.test["timestamp"].min()


def test_leakage_checks_catch_full_dataset_scaler_fit():
    df = prepare_price_dataset(_synthetic_features(200))
    split = split_chronological(df)

    # Proper scaler fit on train only -> passes
    good_scaler = StandardScaler().fit(split.train[FEATURE_COLS].to_numpy())
    report = check_leakage(split, good_scaler)
    assert report["scaler_matches_train_max_diff"] < 1e-9

    # Improper scaler fit on train+val+test -> must fail AssertionError
    bad_scaler = StandardScaler().fit(df[FEATURE_COLS].to_numpy())
    with pytest.raises(AssertionError, match="Scaler mean does not match train mean"):
        check_leakage(split, bad_scaler)


def test_future_perturbation_does_not_change_past_features_or_targets():
    feats_a = _synthetic_features(150)
    feats_b = feats_a.copy()
    # Perturb future rows (>= 120)
    feats_b.loc[120:, "return_1d"] = 0.5
    ds_a = prepare_price_dataset(feats_a)
    ds_b = prepare_price_dataset(feats_b)
    # Rows strictly before 119 (target at 118 uses 119) must remain identical
    mask = ds_a["timestamp"] < feats_a.loc[119, "timestamp"]
    pd.testing.assert_frame_equal(
        ds_a.loc[mask, FEATURE_COLS + ["target_return", "target_dir"]],
        ds_b.loc[mask, FEATURE_COLS + ["target_return", "target_dir"]],
    )


def test_run_phase2_baselines_and_save_artifacts(tmp_path):
    feats = _synthetic_features(200)
    res = run_phase2_baselines(feats, output_dir=tmp_path, version="baseline_v1")
    for key in ("a_majority_class", "b_persistence_today", "c_logistic_regression", "d_gradient_boosting"):
        assert key in res["direction_models"]
        for split_name in ("val", "test"):
            m = res["direction_models"][key][split_name]
            assert 0.0 <= m["accuracy"] <= 1.0
            assert 0.0 <= m["f1"] <= 1.0
            assert np.asarray(m["confusion_matrix"]).shape == (2, 2)
    saved = tmp_path / f"baseline_v1_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    assert (saved / "metrics.json").exists()
    assert (saved / "logistic_regression.joblib").exists()
    assert (saved / "gradient_boosting_clf.joblib").exists()
