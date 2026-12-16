"""Phase 2: Price-feature-only chronological baseline models & leakage verification."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "return_1d",
    "return_7d",
    "vol_14d",
    "sma_20_ratio",
    "rsi_14",
    "macd",
    "macd_signal",
    "bb_upper",
    "bb_lower",
    "atr_14",
    "volume_log_change",
]


@dataclass
class ChronologicalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def prepare_price_dataset(features_df: pd.DataFrame) -> pd.DataFrame:
    """Build supervised dataset from load_primary_features() output only.

    Target at day t is next-day return_1d (t+1) and direction (1 if > 0 else 0).
    """
    if features_df.empty:
        raise ValueError("features_df is empty")
    df = features_df.sort_values("timestamp").reset_index(drop=True).copy()
    df["target_return"] = df["return_1d"].shift(-1)
    df["target_dir"] = (df["target_return"] > 0.0).astype(float)
    # Drop warm-up NaNs and final row (no t+1 target)
    df = df.dropna(subset=FEATURE_COLS + ["target_return"]).reset_index(drop=True)
    df["target_dir"] = df["target_dir"].astype(int)
    return df


def split_chronological(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> ChronologicalSplit:
    """Split strictly by time order (no shuffling): 70% train, 15% val, 15% test."""
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    train = df.iloc[:i_train].copy()
    val = df.iloc[i_train:i_val].copy()
    test = df.iloc[i_val:].copy()
    verify_no_split_overlap(train, val, test)
    return ChronologicalSplit(train=train, val=val, test=test)


def verify_no_split_overlap(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Assert strict chronological ordering and zero timestamp overlap across splits."""
    assert not train.empty and not val.empty and not test.empty, "Splits must be non-empty"
    assert train["timestamp"].is_monotonic_increasing
    assert val["timestamp"].is_monotonic_increasing
    assert test["timestamp"].is_monotonic_increasing
    assert train["timestamp"].max() < val["timestamp"].min(), "Train/Val overlap!"
    assert val["timestamp"].max() < test["timestamp"].min(), "Val/Test overlap!"
    return {
        "train_range": [train["timestamp"].min().isoformat(), train["timestamp"].max().isoformat()],
        "val_range": [val["timestamp"].min().isoformat(), val["timestamp"].max().isoformat()],
        "test_range": [test["timestamp"].min().isoformat(), test["timestamp"].max().isoformat()],
        "overlap_count": 0,
    }


def check_leakage(split: ChronologicalSplit, scaler: StandardScaler) -> dict:
    """Run programmatic leakage checks on splits, scaler, and feature-target correlation."""
    split_info = verify_no_split_overlap(split.train, split.val, split.test)

    # 1. Verify scaler was fit strictly on train (mean matches train mean, not full dataset)
    train_means = split.train[FEATURE_COLS].mean().to_numpy()
    full_means = pd.concat([split.train, split.val, split.test])[FEATURE_COLS].mean().to_numpy()
    max_train_diff = float(np.max(np.abs(scaler.mean_ - train_means)))
    max_full_diff = float(np.max(np.abs(scaler.mean_ - full_means)))
    assert max_train_diff < 1e-9, f"Scaler mean does not match train mean (diff={max_train_diff})"

    # 2. Verify no feature is suspiciously correlated with next-day target
    corrs = {
        col: float(split.train[col].corr(split.train["target_return"]))
        for col in FEATURE_COLS
    }
    max_abs_corr = max(abs(v) for v in corrs.values())
    assert max_abs_corr < 0.90, f"Suspiciously high feature-target correlation: {max_abs_corr}"

    return {
        **split_info,
        "scaler_matches_train_max_diff": max_train_diff,
        "scaler_diff_from_full_dataset": max_full_diff,
        "max_abs_train_feature_target_corr": max_abs_corr,
        "feature_target_correlations": corrs,
    }


def _clf_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "directional_accuracy": float(np.mean((y_pred > 0) == (y_true > 0))),
    }


def run_phase2_baselines(
    features_df: pd.DataFrame,
    output_dir: Path | None = None,
    version: str = "baseline_v1",
) -> dict:
    """Train and evaluate (a) majority, (b) persistence, (c) logistic/ridge, (d) GBDT."""
    df = prepare_price_dataset(features_df)
    split = split_chronological(df)

    X_train = split.train[FEATURE_COLS].to_numpy()
    X_val = split.val[FEATURE_COLS].to_numpy()
    X_test = split.test[FEATURE_COLS].to_numpy()

    y_dir_train = split.train["target_dir"].to_numpy()
    y_dir_val = split.val["target_dir"].to_numpy()
    y_dir_test = split.test["target_dir"].to_numpy()

    y_ret_train = split.train["target_return"].to_numpy()
    y_ret_val = split.val["target_return"].to_numpy()
    y_ret_test = split.test["target_return"].to_numpy()

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    leakage_report = check_leakage(split, scaler)

    # (a) Majority class / mean return baseline
    maj_clf = DummyClassifier(strategy="most_frequent").fit(X_train, y_dir_train)
    mean_reg = DummyRegressor(strategy="mean").fit(X_train, y_ret_train)

    # (b) Persistence: predict same direction/return as today (return_1d at t)
    pers_val_dir = (split.val["return_1d"].to_numpy() > 0).astype(int)
    pers_test_dir = (split.test["return_1d"].to_numpy() > 0).astype(int)
    pers_val_ret = split.val["return_1d"].to_numpy()
    pers_test_ret = split.test["return_1d"].to_numpy()

    # (c) Logistic Regression & Ridge Regression
    log_clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_s, y_dir_train)
    ridge_reg = Ridge(alpha=10.0, random_state=42).fit(X_train_s, y_ret_train)

    # (d) Gradient Boosting Classifier & Regressor
    gb_clf = GradientBoostingClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42
    ).fit(X_train, y_dir_train)
    gb_reg = GradientBoostingRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42
    ).fit(X_train, y_ret_train)

    direction_results = {
        "a_majority_class": {
            "val": _clf_metrics(y_dir_val, maj_clf.predict(X_val)),
            "test": _clf_metrics(y_dir_test, maj_clf.predict(X_test)),
        },
        "b_persistence_today": {
            "val": _clf_metrics(y_dir_val, pers_val_dir),
            "test": _clf_metrics(y_dir_test, pers_test_dir),
        },
        "c_logistic_regression": {
            "val": _clf_metrics(y_dir_val, log_clf.predict(X_val_s)),
            "test": _clf_metrics(y_dir_test, log_clf.predict(X_test_s)),
        },
        "d_gradient_boosting": {
            "val": _clf_metrics(y_dir_val, gb_clf.predict(X_val)),
            "test": _clf_metrics(y_dir_test, gb_clf.predict(X_test)),
        },
    }

    return_results = {
        "a_mean_baseline": {
            "val": _reg_metrics(y_ret_val, mean_reg.predict(X_val)),
            "test": _reg_metrics(y_ret_test, mean_reg.predict(X_test)),
        },
        "b_persistence_today": {
            "val": _reg_metrics(y_ret_val, pers_val_ret),
            "test": _reg_metrics(y_ret_test, pers_test_ret),
        },
        "c_ridge_regression": {
            "val": _reg_metrics(y_ret_val, ridge_reg.predict(X_val_s)),
            "test": _reg_metrics(y_ret_test, ridge_reg.predict(X_test_s)),
        },
        "d_gradient_boosting": {
            "val": _reg_metrics(y_ret_val, gb_reg.predict(X_val)),
            "test": _reg_metrics(y_ret_test, gb_reg.predict(X_test)),
        },
    }

    results = {
        "version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "binance_public (BTC-USDT, is_primary=true, price features only)",
        "rows_total_after_dropna": len(df),
        "split_sizes": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
        "leakage_checks": leakage_report,
        "direction_models": direction_results,
        "return_models": return_results,
    }

    if output_dir is not None:
        date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        save_dir = output_dir / f"{version}_{date_tag}"
        save_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, save_dir / "scaler.joblib")
        joblib.dump(maj_clf, save_dir / "majority_clf.joblib")
        joblib.dump(log_clf, save_dir / "logistic_regression.joblib")
        joblib.dump(gb_clf, save_dir / "gradient_boosting_clf.joblib")
        joblib.dump(ridge_reg, save_dir / "ridge_reg.joblib")
        joblib.dump(gb_reg, save_dir / "gradient_boosting_reg.joblib")
        (save_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        results["saved_to"] = str(save_dir)

    return results


if __name__ == "__main__":
    from backend.app.db.session import SessionLocal
    from ml.features.loader import load_primary_features

    with SessionLocal() as db:
        feat_df = load_primary_features(db, interval="1d", feature_version="v1")
    out = run_phase2_baselines(feat_df, output_dir=Path("models"), version="baseline_v1")
    print(json.dumps(out, indent=2))
