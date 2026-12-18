"""Partial-period Phase 3 ablation with Feature Set C (Price + On-chain + VADER Sentiment)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from ml.evaluation.phase3_volatility import prepare_phase3_dataset
from ml.features.onchain import ONCHAIN_FEATURE_COLS
from ml.forecasting.baselines import FEATURE_COLS as PRICE_FEATURE_COLS
from ml.forecasting.walk_forward import generate_expanding_folds

SENTIMENT_FEATURE_COLS = ["sent_article_count", "sent_mean_vader"]


def align_causal_sentiment_subset(
    merged_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    start_date: str = "2024-02-20",
    end_date: str = "2026-07-08",
) -> tuple[pd.DataFrame, dict]:
    """Align causal sentiment (news date d -> feature date d+1) on the covered subset only.

    Never fills or invents missing days.
    """
    full_ds = prepare_phase3_dataset(merged_df)
    start_dt = pd.Timestamp(start_date, tz="UTC")
    end_dt = pd.Timestamp(end_date, tz="UTC")

    sent = sentiment_df.copy()
    sent["_date"] = pd.to_datetime(sent["feature_timestamp"], utc=True).dt.date

    full_ds = full_ds.copy()
    full_ds["_date"] = full_ds["timestamp"].dt.date

    # Coverage stats on full range and covered range (using news_date/feature_date)
    full_joined = full_ds.merge(sent[["_date"] + SENTIMENT_FEATURE_COLS], on="_date", how="left")
    full_cov_days = int(full_joined["sent_mean_vader"].notna().sum())

    sub = full_joined[(full_joined["timestamp"] >= start_dt) & (full_joined["timestamp"] <= end_dt)].copy()
    sub_total_days = len(sub)
    sub_cov_days = int(sub["sent_mean_vader"].notna().sum())
    sub_ge5_days = int((sub["sent_article_count"].fillna(0) >= 5).sum())

    # Keep ONLY days with real sentiment (no filling/inventing missing days)
    sub_clean = sub.dropna(subset=SENTIMENT_FEATURE_COLS).drop(columns=["_date"]).sort_values("timestamp").reset_index(drop=True)

    coverage_report = {
        "full_range_days": len(full_ds),
        "full_range_days_with_sentiment": full_cov_days,
        "full_range_coverage_pct": round(100.0 * full_cov_days / max(len(full_ds), 1), 2),
        "covered_window": [start_date, end_date],
        "covered_window_market_days": sub_total_days,
        "covered_window_days_ge_1_article": sub_cov_days,
        "covered_window_days_ge_5_articles": sub_ge5_days,
        "covered_window_missing_days": sub_total_days - sub_cov_days,
        "covered_window_coverage_pct": round(100.0 * sub_cov_days / max(sub_total_days, 1), 2),
    }
    return sub_clean, coverage_report


def run_partial_period_sentiment_ablation(
    merged_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    n_folds: int = 5,
    test_size: int = 80,
    output_dir: Path | None = None,
    version: str = "phase3_sentiment_partial_v1",
) -> dict:
    """Run partial-period 5-fold ablation comparing A, B, C, and EWMA on the exact same subset."""
    sub_df, cov_report = align_causal_sentiment_subset(merged_df, sentiment_df)
    folds = generate_expanding_folds(sub_df, n_folds=n_folds, test_size=test_size)

    feature_sets = {
        "A_price_only": PRICE_FEATURE_COLS,
        "B_price_onchain": PRICE_FEATURE_COLS + ONCHAIN_FEATURE_COLS,
        "C_price_onchain_sentiment": PRICE_FEATURE_COLS + ONCHAIN_FEATURE_COLS + SENTIMENT_FEATURE_COLS,
    }
    reg_factories = {
        "ridge": lambda: Ridge(alpha=10.0, random_state=42),
        "gbr": lambda: GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42),
        "rf": lambda: RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42, n_jobs=-1),
    }

    fold_info = []
    ewma_folds = []
    ewma_oof_err = []
    mod_folds = {f"{fs}__{m}": [] for fs in feature_sets for m in reg_factories}
    mod_oof_err = {f"{fs}__{m}": [] for fs in feature_sets for m in reg_factories}

    for fold_idx, (tr_raw, te) in enumerate(folds, start=1):
        tr5 = tr_raw.iloc[:-4].copy()
        assert tr5["timestamp"].max() + pd.Timedelta(days=5) <= te["timestamp"].min()
        fold_info.append(
            {
                "fold": fold_idx,
                "train_n": len(tr5),
                "test_n": len(te),
                "train_range": [tr5["timestamp"].min().isoformat(), tr5["timestamp"].max().isoformat()],
                "test_range": [te["timestamp"].min().isoformat(), te["timestamp"].max().isoformat()],
            }
        )

        y5_tr = tr5["target_vol_5d"].to_numpy()
        y5_te = te["target_vol_5d"].to_numpy()
        ewma_p = te["ewma_vol_094"].to_numpy()
        ewma_folds.append({"fold": fold_idx, "mae": float(mean_absolute_error(y5_te, ewma_p))})
        ewma_oof_err.extend(np.abs(y5_te - ewma_p).tolist())

        for fs_name, cols in feature_sets.items():
            X_tr, X_te = tr5[cols].to_numpy(), te[cols].to_numpy()
            scaler = StandardScaler().fit(X_tr)
            X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
            for mname, factory in reg_factories.items():
                key = f"{fs_name}__{mname}"
                use_s = mname == "ridge"
                mdl = factory().fit(X_tr_s if use_s else X_tr, y5_tr)
                p = mdl.predict(X_te_s if use_s else X_te)
                mod_folds[key].append({"fold": fold_idx, "mae": float(mean_absolute_error(y5_te, p))})
                mod_oof_err[key].extend(np.abs(y5_te - p).tolist())

    ewma_arr = np.asarray(ewma_oof_err)
    ewma_maes = [x["mae"] for x in ewma_folds]
    ablation = {}
    for key, f_list in mod_folds.items():
        maes = [x["mae"] for x in f_list]
        err_arr = np.asarray(mod_oof_err[key])
        t_stat, p_val = ttest_rel(err_arr, ewma_arr)
        ablation[key] = {
            "per_fold": f_list,
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes, ddof=1)),
            "vs_ewma": {
                "mean_mae_diff": float(np.mean(err_arr - ewma_arr)),
                "t_stat": float(t_stat),
                "p_value": float(p_val),
            },
        }

    results = {
        "version": version,
        "experiment_label": "PARTIAL-PERIOD EXPERIMENT ONLY (2024-02-20..2026-07-08; not for full-range model)",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "coverage": cov_report,
        "folds": fold_info,
        "ewma_094": {
            "per_fold": ewma_folds,
            "mae_mean": float(np.mean(ewma_maes)),
            "mae_std": float(np.std(ewma_maes, ddof=1)),
        },
        "ablation": ablation,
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
    from ml.features.loader import load_primary_with_onchain
    from ml.sentiment.vader_pipeline import ingest_hf_sentiment, load_causal_daily_sentiment

    with SessionLocal() as db:
        ing_stats = ingest_hf_sentiment(db)
        print("INGEST_STATS:", json.dumps(ing_stats, indent=2))
        merged = load_primary_with_onchain(db, interval="1d", feature_version="v1")
        sent_df = load_causal_daily_sentiment(db)

    res = run_partial_period_sentiment_ablation(
        merged, sent_df, n_folds=5, test_size=80, output_dir=Path("models"), version="phase3_sentiment_partial_v1"
    )
    print("ABLATION_RESULTS:", json.dumps(res, indent=2))
