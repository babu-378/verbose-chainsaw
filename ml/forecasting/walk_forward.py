"""Phase 2 extension: 5-fold expanding-window walk-forward evaluation (direction + volatility)."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from ml.forecasting.baselines import FEATURE_COLS, prepare_price_dataset


def generate_expanding_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    test_size: int = 120,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate n_folds strictly chronological expanding-window (train, test) pairs."""
    n = len(df)
    total_test = n_folds * test_size
    if n <= total_test + 50:
        raise ValueError(f"Not enough rows ({n}) for {n_folds} folds of size {test_size}")

    initial_train = n - total_test
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for k in range(n_folds):
        tr_end = initial_train + k * test_size
        te_end = tr_end + test_size
        train_df = df.iloc[:tr_end].copy()
        test_df = df.iloc[tr_end:te_end].copy()
        verify_fold_chronology(train_df, test_df)
        folds.append((train_df, test_df))

    # Verify test folds are pairwise disjoint and strictly ordered
    for idx in range(len(folds) - 1):
        assert folds[idx][1]["timestamp"].max() < folds[idx + 1][1]["timestamp"].min()
    return folds


def verify_fold_chronology(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Assert train strictly precedes test with zero timestamp overlap."""
    assert not train_df.empty and not test_df.empty
    assert train_df["timestamp"].is_monotonic_increasing
    assert test_df["timestamp"].is_monotonic_increasing
    assert train_df["timestamp"].max() < test_df["timestamp"].min()


def wilson_ci_95(k: int, n: int) -> list[float]:
    """95% Wilson score confidence interval for binomial proportion k/n."""
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z**2 / (4 * n)) / n)) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def run_walk_forward(
    features_df: pd.DataFrame,
    n_folds: int = 5,
    test_size: int = 120,
    output_dir: Path | None = None,
    version: str = "walk_forward_v1",
) -> dict:
    """Run 5-fold expanding walk-forward for next-day direction and next-day realised volatility."""
    df = prepare_price_dataset(features_df)
    df["target_vol"] = df["target_return"].abs()  # next-day realised volatility proxy |r_{t+1}|
    folds = generate_expanding_folds(df, n_folds=n_folds, test_size=test_size)

    dir_names = ("a_majority_class", "b_persistence_today", "c_logistic_regression", "d_gradient_boosting")
    vol_names = ("a_mean_baseline", "b_persistence_today", "c_ridge_regression", "d_gradient_boosting")

    dir_folds: dict[str, list[dict]] = {m: [] for m in dir_names}
    dir_oof_hits: dict[str, list[int]] = {m: [] for m in dir_names}
    vol_folds: dict[str, list[dict]] = {m: [] for m in vol_names}
    fold_ranges: list[dict] = []

    for fold_idx, (tr, te) in enumerate(folds, start=1):
        X_tr = tr[FEATURE_COLS].to_numpy()
        X_te = te[FEATURE_COLS].to_numpy()

        # Fit scaler strictly on training fold only
        scaler = StandardScaler().fit(X_tr)
        assert float(np.max(np.abs(scaler.mean_ - X_tr.mean(axis=0)))) < 1e-9
        X_tr_s = scaler.transform(X_tr)
        X_te_s = scaler.transform(X_te)

        y_dir_tr = tr["target_dir"].to_numpy()
        y_dir_te = te["target_dir"].to_numpy()
        y_vol_tr = tr["target_vol"].to_numpy()
        y_vol_te = te["target_vol"].to_numpy()

        fold_ranges.append(
            {
                "fold": fold_idx,
                "train_n": len(tr),
                "test_n": len(te),
                "train_range": [tr["timestamp"].min().isoformat(), tr["timestamp"].max().isoformat()],
                "test_range": [te["timestamp"].min().isoformat(), te["timestamp"].max().isoformat()],
            }
        )

        # --- Direction models ---
        maj_clf = DummyClassifier(strategy="most_frequent").fit(X_tr, y_dir_tr)
        log_clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_s, y_dir_tr)
        gb_clf = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42
        ).fit(X_tr, y_dir_tr)

        dir_preds = {
            "a_majority_class": maj_clf.predict(X_te),
            "b_persistence_today": (te["return_1d"].to_numpy() > 0).astype(int),
            "c_logistic_regression": log_clf.predict(X_te_s),
            "d_gradient_boosting": gb_clf.predict(X_te),
        }
        for name, pred in dir_preds.items():
            dir_folds[name].append(
                {
                    "fold": fold_idx,
                    "accuracy": float(accuracy_score(y_dir_te, pred)),
                    "f1": float(f1_score(y_dir_te, pred, zero_division=0)),
                }
            )
            dir_oof_hits[name].extend((pred == y_dir_te).astype(int).tolist())

        # --- Volatility models (target = |r_{t+1}|) ---
        mean_reg = DummyRegressor(strategy="mean").fit(X_tr, y_vol_tr)
        ridge_reg = Ridge(alpha=10.0, random_state=42).fit(X_tr_s, y_vol_tr)
        gb_reg = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42
        ).fit(X_tr, y_vol_tr)

        vol_preds = {
            "a_mean_baseline": mean_reg.predict(X_te),
            "b_persistence_today": np.abs(te["return_1d"].to_numpy()),
            "c_ridge_regression": ridge_reg.predict(X_te_s),
            "d_gradient_boosting": gb_reg.predict(X_te),
        }
        for name, pred in vol_preds.items():
            vol_folds[name].append(
                {
                    "fold": fold_idx,
                    "mae": float(mean_absolute_error(y_vol_te, pred)),
                }
            )

    direction_summary = {}
    for name in dir_names:
        accs = [f["accuracy"] for f in dir_folds[name]]
        f1s = [f["f1"] for f in dir_folds[name]]
        hits = dir_oof_hits[name]
        k_correct = int(sum(hits))
        n_total = len(hits)
        btest = binomtest(k_correct, n_total, p=0.5, alternative="two-sided")
        direction_summary[name] = {
            "per_fold": dir_folds[name],
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "oof_correct": k_correct,
            "oof_total": n_total,
            "oof_accuracy": float(k_correct / n_total),
            "ci_95_wilson": wilson_ci_95(k_correct, n_total),
            "binomial_p_vs_50pct": float(btest.pvalue),
        }

    volatility_summary = {}
    for name in vol_names:
        maes = [f["mae"] for f in vol_folds[name]]
        volatility_summary[name] = {
            "per_fold": vol_folds[name],
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes, ddof=1)),
        }

    results = {
        "version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "binance_public (BTC-USDT, is_primary=true, price features only)",
        "n_folds": n_folds,
        "test_size_days": test_size,
        "folds": fold_ranges,
        "direction_walk_forward": direction_summary,
        "volatility_walk_forward": volatility_summary,
    }

    if output_dir is not None:
        date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        save_dir = output_dir / f"{version}_{date_tag}"
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        results["saved_to"] = str(save_dir)

    return results


if __name__ == "__main__":
    from backend.app.db.session import SessionLocal
    from ml.features.loader import load_primary_features

    with SessionLocal() as db:
        feat_df = load_primary_features(db, interval="1d", feature_version="v1")
    out = run_walk_forward(feat_df, n_folds=5, test_size=120, output_dir=Path("models"), version="walk_forward_v1")
    print(json.dumps(out, indent=2))
