"""Phase 3: Volatility-first 5-fold walk-forward ablation, adaptive fusion, and SHAP."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import binomtest, ttest_rel
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from ml.features.onchain import ONCHAIN_FEATURE_COLS
from ml.forecasting.baselines import FEATURE_COLS as PRICE_FEATURE_COLS
from ml.forecasting.walk_forward import generate_expanding_folds, wilson_ci_95
from ml.volatility.models import ewma_volatility_series, garch11_forecast_per_fold


def prepare_phase3_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal dataset with 5d realised vol, 1d |return|, and 1d direction targets."""
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    # Causal trailing 5-day realised volatility (for persistence baseline)
    out["trailing_vol_5d"] = out["return_1d"].rolling(5, min_periods=5).std(ddof=1)
    # Causal EWMA (lambda=0.94)
    out["ewma_vol_094"] = ewma_volatility_series(out["return_1d"].to_numpy(), lam=0.94, init_window=14)

    # Targets: next 5-day realised std over t+1..t+5, next-day |r_{t+1}|, next-day direction
    r = out["return_1d"].to_numpy(dtype=float)
    n = len(out)
    vol_5d = np.full(n, np.nan, dtype=float)
    for t in range(n - 5):
        vol_5d[t] = float(np.std(r[t + 1 : t + 6], ddof=1))
    out["target_vol_5d"] = vol_5d
    out["target_vol_1d"] = out["return_1d"].shift(-1).abs()
    out["target_dir_1d"] = (out["return_1d"].shift(-1) > 0.0).astype(float)

    req_cols = PRICE_FEATURE_COLS + ONCHAIN_FEATURE_COLS + [
        "trailing_vol_5d",
        "ewma_vol_094",
        "target_vol_5d",
        "target_vol_1d",
        "target_dir_1d",
    ]
    out = out.dropna(subset=req_cols).reset_index(drop=True)
    out["target_dir_1d"] = out["target_dir_1d"].astype(int)
    return out


def _paired_summary(oof_err_model: np.ndarray, oof_err_ref: np.ndarray) -> dict:
    diff = oof_err_model - oof_err_ref  # negative = model has lower MAE than reference
    t_stat, p_val = ttest_rel(oof_err_model, oof_err_ref)
    return {
        "mean_mae_diff_vs_ref": float(np.mean(diff)),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def _make_reg_models():
    return {
        "ridge": lambda: Ridge(alpha=10.0, random_state=42),
        "gbr": lambda: GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42),
        "rf": lambda: RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42, n_jobs=-1),
    }


def run_phase3_evaluation(
    merged_df: pd.DataFrame,
    news_coverage: dict | None = None,
    n_folds: int = 5,
    test_size: int = 120,
    output_dir: Path | None = None,
    version: str = "phase3_vol_v1",
) -> dict:
    """Run 5-fold expanding walk-forward for 5d vol (main), 1d |return|, and 1d direction."""
    df = prepare_phase3_dataset(merged_df)
    folds = generate_expanding_folds(df, n_folds=n_folds, test_size=test_size)

    feature_sets = {
        "A_price_only": PRICE_FEATURE_COLS,
        "B_price_onchain": PRICE_FEATURE_COLS + ONCHAIN_FEATURE_COLS,
    }

    # --- 1. Volatility Baselines (5d main + 1d comparison) ---
    base_names = ("mean", "persistence", "ewma_094", "garch_11")
    vol5_base_folds = {b: [] for b in base_names}
    vol5_base_oof_err = {b: [] for b in base_names}
    vol1_base_folds = {b: [] for b in base_names}

    # --- 2. Ablation Models across Feature Sets A & B ---
    reg_factories = _make_reg_models()
    ablation_keys = [f"{fs}__{m}" for fs in feature_sets for m in reg_factories]
    vol5_mod_folds = {k: [] for k in ablation_keys}
    vol5_mod_oof_err = {k: [] for k in ablation_keys}
    vol1_mod_folds = {k: [] for k in ablation_keys}

    # --- 3. Adaptive Fusion (on B_price_onchain) & SHAP storage ---
    fusion_folds = []
    fusion_oof_err = []
    fusion_weights_per_fold = []
    shap_records: dict[str, list[np.ndarray]] = {f"{fs}__{m}": [] for fs in feature_sets for m in ("gbr", "rf")}

    # --- 4. Secondary Target: Next-Day Direction ---
    dir_keys = [f"{fs}__{m}" for fs in feature_sets for m in ("logreg", "gbc", "rfc")]
    dir_oof_hits = {k: [] for k in dir_keys}
    dir_oof_preds = {k: [] for k in dir_keys}
    dir_oof_true: list[int] = []

    for fold_idx, (tr_raw, te) in enumerate(folds, start=1):
        # Purge last 4 rows of train for 5d target so t+1..t+5 never overlaps test_fold
        tr5 = tr_raw.iloc[:-4].copy()
        assert tr5["timestamp"].max() + pd.Timedelta(days=5) <= te["timestamp"].min()

        y5_tr = tr5["target_vol_5d"].to_numpy()
        y5_te = te["target_vol_5d"].to_numpy()
        y1_tr = tr_raw["target_vol_1d"].to_numpy()
        y1_te = te["target_vol_1d"].to_numpy()
        ydir_tr = tr_raw["target_dir_1d"].to_numpy()
        ydir_te = te["target_dir_1d"].to_numpy()
        dir_oof_true.extend(ydir_te.tolist())

        # Baselines for vol_5d and vol_1d
        mean5_pred = DummyRegressor(strategy="mean").fit(np.zeros((len(tr5), 1)), y5_tr).predict(np.zeros((len(te), 1)))
        mean1_pred = DummyRegressor(strategy="mean").fit(np.zeros((len(tr_raw), 1)), y1_tr).predict(np.zeros((len(te), 1)))
        pers5_pred = te["trailing_vol_5d"].to_numpy()
        pers1_pred = te["return_1d"].abs().to_numpy()
        ewma_pred = te["ewma_vol_094"].to_numpy()
        garch5_pred = garch11_forecast_per_fold(tr_raw["return_1d"].to_numpy(), te["return_1d"].to_numpy(), horizon=5)
        garch1_pred = garch11_forecast_per_fold(tr_raw["return_1d"].to_numpy(), te["return_1d"].to_numpy(), horizon=1)

        for bname, p5, p1 in [
            ("mean", mean5_pred, mean1_pred),
            ("persistence", pers5_pred, pers1_pred),
            ("ewma_094", ewma_pred, ewma_pred),
            ("garch_11", garch5_pred, garch1_pred),
        ]:
            vol5_base_folds[bname].append({"fold": fold_idx, "mae": float(mean_absolute_error(y5_te, p5))})
            vol5_base_oof_err[bname].extend(np.abs(y5_te - p5).tolist())
            vol1_base_folds[bname].append({"fold": fold_idx, "mae": float(mean_absolute_error(y1_te, p1))})

        # Ablation models for Feature Sets A and B
        for fs_name, cols in feature_sets.items():
            X5_tr = tr5[cols].to_numpy()
            X1_tr = tr_raw[cols].to_numpy()
            X_te = te[cols].to_numpy()

            scaler5 = StandardScaler().fit(X5_tr)
            scaler1 = StandardScaler().fit(X1_tr)
            assert float(np.max(np.abs(scaler5.mean_ - X5_tr.mean(axis=0)))) < 1e-9

            X5_tr_s, X5_te_s = scaler5.transform(X5_tr), scaler5.transform(X_te)
            X1_tr_s, X1_te_s = scaler1.transform(X1_tr), scaler1.transform(X_te)

            for mname, factory in reg_factories.items():
                key = f"{fs_name}__{mname}"
                m5 = factory().fit(X5_tr_s if mname == "ridge" else X5_tr, y5_tr)
                p5 = m5.predict(X5_te_s if mname == "ridge" else X_te)
                vol5_mod_folds[key].append({"fold": fold_idx, "mae": float(mean_absolute_error(y5_te, p5))})
                vol5_mod_oof_err[key].extend(np.abs(y5_te - p5).tolist())

                if mname in ("gbr", "rf"):
                    explainer = shap.TreeExplainer(m5)
                    sv = explainer.shap_values(X_te)
                    shap_records[key].append(np.asarray(sv))

                m1 = factory().fit(X1_tr_s if mname == "ridge" else X1_tr, y1_tr)
                p1 = m1.predict(X1_te_s if mname == "ridge" else X_te)
                vol1_mod_folds[key].append({"fold": fold_idx, "mae": float(mean_absolute_error(y1_te, p1))})

            # Secondary target: next-day direction
            clf_specs = {
                "logreg": (LogisticRegression(max_iter=1000, random_state=42), True),
                "gbc": (GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42), False),
                "rfc": (RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42, n_jobs=-1), False),
            }
            for cname, (clf, use_scaled) in clf_specs.items():
                dkey = f"{fs_name}__{cname}"
                clf.fit(X1_tr_s if use_scaled else X1_tr, ydir_tr)
                dp = clf.predict(X1_te_s if use_scaled else X_te)
                dir_oof_hits[dkey].extend((dp == ydir_te).astype(int).tolist())
                dir_oof_preds[dkey].extend(dp.tolist())

        # --- Adaptive Fusion on B_price_onchain using trailing 90d internal val window ---
        cols_b = feature_sets["B_price_onchain"]
        tr_sub = tr5.iloc[:-90]
        val_sub = tr5.iloc[-90:]
        sc_sub = StandardScaler().fit(tr_sub[cols_b].to_numpy())
        sc_full = StandardScaler().fit(tr5[cols_b].to_numpy())

        val_maes = {}
        test_preds = {}
        for mname, factory in reg_factories.items():
            use_s = mname == "ridge"
            m_sub = factory().fit(sc_sub.transform(tr_sub[cols_b].to_numpy()) if use_s else tr_sub[cols_b].to_numpy(), tr_sub["target_vol_5d"].to_numpy())
            p_val = m_sub.predict(sc_sub.transform(val_sub[cols_b].to_numpy()) if use_s else val_sub[cols_b].to_numpy())
            val_maes[mname] = max(float(mean_absolute_error(val_sub["target_vol_5d"].to_numpy(), p_val)), 1e-8)

            m_full = factory().fit(sc_full.transform(tr5[cols_b].to_numpy()) if use_s else tr5[cols_b].to_numpy(), y5_tr)
            test_preds[mname] = m_full.predict(sc_full.transform(te[cols_b].to_numpy()) if use_s else te[cols_b].to_numpy())

        inv_err = {m: 1.0 / v for m, v in val_maes.items()}
        denom = sum(inv_err.values())
        weights = {m: float(v / denom) for m, v in inv_err.items()}
        fusion_weights_per_fold.append({"fold": fold_idx, **weights})

        fused_pred = sum(weights[m] * test_preds[m] for m in reg_factories)
        fusion_folds.append({"fold": fold_idx, "mae": float(mean_absolute_error(y5_te, fused_pred))})
        fusion_oof_err.extend(np.abs(y5_te - fused_pred).tolist())

    # Identify best baseline on vol_5d
    base_summary = {}
    for b in base_names:
        maes = [x["mae"] for x in vol5_base_folds[b]]
        base_summary[b] = {
            "per_fold": vol5_base_folds[b],
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes, ddof=1)),
        }
    best_baseline_name = min(base_summary, key=lambda k: base_summary[k]["mae_mean"])
    best_base_err = np.asarray(vol5_base_oof_err[best_baseline_name])

    # Ablation summary + paired t-test vs best baseline
    ablation_summary = {}
    for key in ablation_keys:
        maes = [x["mae"] for x in vol5_mod_folds[key]]
        ablation_summary[key] = {
            "per_fold": vol5_mod_folds[key],
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes, ddof=1)),
            "vs_best_baseline": _paired_summary(np.asarray(vol5_mod_oof_err[key]), best_base_err),
        }

    # Best single model & best tree model on vol_5d
    best_single_name = min(ablation_summary, key=lambda k: ablation_summary[k]["mae_mean"])
    tree_keys = [k for k in ablation_keys if k.endswith(("__gbr", "__rf"))]
    best_tree_name = min(tree_keys, key=lambda k: ablation_summary[k]["mae_mean"])

    # Adaptive fusion comparison vs best single model
    fus_maes = [x["mae"] for x in fusion_folds]
    adaptive_fusion_summary = {
        "per_fold": fusion_folds,
        "mae_mean": float(np.mean(fus_maes)),
        "mae_std": float(np.std(fus_maes, ddof=1)),
        "weights_per_fold": fusion_weights_per_fold,
        "vs_best_single_model": {
            "best_single_model": best_single_name,
            **_paired_summary(np.asarray(fusion_oof_err), np.asarray(vol5_mod_oof_err[best_single_name])),
        },
        "vs_best_baseline": {
            "best_baseline": best_baseline_name,
            **_paired_summary(np.asarray(fusion_oof_err), best_base_err),
        },
    }

    # SHAP top 10 for best tree model only
    shap_cat = np.concatenate(shap_records[best_tree_name], axis=0)
    fs_tree = best_tree_name.split("__")[0]
    tree_cols = feature_sets[fs_tree]
    mean_abs_shap = np.mean(np.abs(shap_cat), axis=0)
    top_10_shap = sorted(
        [{"feature": f, "mean_abs_shap": float(v)} for f, v in zip(tree_cols, mean_abs_shap)],
        key=lambda d: -d["mean_abs_shap"],
    )[:10]

    # 1d |return| summary
    vol1_summary = {
        "baselines": {
            b: {
                "mae_mean": float(np.mean([x["mae"] for x in vol1_base_folds[b]])),
                "mae_std": float(np.std([x["mae"] for x in vol1_base_folds[b]], ddof=1)),
            }
            for b in base_names
        },
        "models": {
            k: {
                "mae_mean": float(np.mean([x["mae"] for x in vol1_mod_folds[k]])),
                "mae_std": float(np.std([x["mae"] for x in vol1_mod_folds[k]], ddof=1)),
            }
            for k in ablation_keys
        },
    }

    # Secondary target: next-day direction
    dir_summary = {}
    y_true_arr = np.asarray(dir_oof_true)
    for dkey in dir_keys:
        k_corr = int(sum(dir_oof_hits[dkey]))
        n_tot = len(dir_oof_hits[dkey])
        dir_summary[dkey] = {
            "oof_accuracy": float(k_corr / n_tot),
            "oof_f1": float(f1_score(y_true_arr, np.asarray(dir_oof_preds[dkey]), zero_division=0)),
            "ci_95_wilson": wilson_ci_95(k_corr, n_tot),
            "binomial_p_vs_50pct": float(binomtest(k_corr, n_tot, p=0.5).pvalue),
        }

    results = {
        "version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_set_c_sentiment": news_coverage
        or {"status": "skipped", "reason": "Insufficient historical news coverage (<1%); no fake/filled data used."},
        "n_folds": n_folds,
        "test_size_days": test_size,
        "rows_after_dropna": len(df),
        "best_baseline_vol5d": best_baseline_name,
        "best_single_model_vol5d": best_single_name,
        "best_tree_model_vol5d": best_tree_name,
        "vol_5d_baselines": base_summary,
        "vol_5d_ablation": ablation_summary,
        "vol_5d_adaptive_fusion": adaptive_fusion_summary,
        "shap_best_tree_top10": {
            "model": best_tree_name,
            "warning": "SHAP feature importance reflects predictive association in the model, not causal effect.",
            "top_10": top_10_shap,
        },
        "vol_1d_comparison": vol1_summary,
        "direction_1d_secondary": dir_summary,
    }

    if output_dir is not None:
        date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        save_dir = output_dir / f"{version}_{date_tag}"
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        results["saved_to"] = str(save_dir)

    return results


if __name__ == "__main__":
    from sqlalchemy import func, select
    from backend.app.db.models import NewsItem
    from backend.app.db.session import SessionLocal
    from ml.features.loader import load_primary_with_onchain

    with SessionLocal() as db:
        merged = load_primary_with_onchain(db, interval="1d", feature_version="v1")
        news_days = db.scalar(select(func.count(func.distinct(func.date(NewsItem.published_at)))))
        cov = {
            "status": "skipped",
            "distinct_news_days": int(news_days or 0),
            "total_market_days": len(merged),
            "coverage_pct": round(100.0 * (news_days or 0) / max(len(merged), 1), 2),
            "reason": "Historical news coverage is <1% of the 4-year window; skipped Feature Set C without filling/faking.",
        }
    out = run_phase3_evaluation(merged, news_coverage=cov, output_dir=Path("models"), version="phase3_vol_v1")
    print(json.dumps(out, indent=2))
