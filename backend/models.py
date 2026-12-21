import re
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

NAMES = ["1-day return", "7-day return", "14-day volatility", "Price vs 20-day average", "Volume change"]
NAMES_HOURLY = ["1-hour return", "6-hour return", "24-hour volatility", "Price vs 12-hour average", "Hourly volume change"]


def features(close, vol):
    ret = np.diff(np.log(close), prepend=np.log(close[0]))
    X = np.full((len(close), 5), np.nan)
    for t in range(20, len(close)):
        X[t] = [ret[t], ret[t-6:t+1].sum(), ret[t-13:t+1].std(),
                close[t] / close[t-19:t+1].mean() - 1, np.log((vol[t]+1) / (vol[t-1]+1))]
    return X


def features_hourly(close, vol):
    ret = np.diff(np.log(close), prepend=np.log(close[0]))
    X = np.full((len(close), 5), np.nan)
    for t in range(24, len(close)):
        X[t] = [ret[t], ret[t-5:t+1].sum(), ret[t-23:t+1].std(),
                close[t] / close[t-11:t+1].mean() - 1, np.log((vol[t]+1) / (vol[t-1]+1))]
    return X


def fit_predict(X, y, x):
    sc = StandardScaler().fit(X)          # fitted on training rows only
    m = Ridge(alpha=10).fit(sc.transform(X), y)
    z = sc.transform(x[None])[0]
    return float(m.predict(z[None])[0]), m.coef_ * z


def fit_predict_xgb(X, y, x):
    if not HAS_XGBOOST:
        raise RuntimeError("XGBoost is required but not installed")
    sc = StandardScaler().fit(X)
    X_sc = sc.transform(X)
    x_sc = sc.transform(x[None])[0]

    dtrain = xgb.DMatrix(X_sc, label=y)
    params = {"max_depth": 3, "learning_rate": 0.05, "objective": "reg:squarederror", "nthread": 1, "verbosity": 0}
    booster = xgb.train(params, dtrain, num_boost_round=40)

    dtest = xgb.DMatrix(x_sc.reshape(1, -1))
    contribs = booster.predict(dtest, pred_contribs=True)[0]
    pred = float(contribs[-1] + contribs[:-1].sum())
    contrib = contribs[:-1]
    return pred, contrib


# ORIGINAL forecast() untouched and preserved exactly as required for /v1/forecast and Celery workers
def forecast(close, vol, h, test=90):
    close, vol = np.asarray(close, float), np.asarray(vol, float)
    X, n = features(close, vol), len(close)
    y = np.full(n, np.nan)
    y[:-h] = np.log(close[h:] / close[:-h])
    errs, naive, hits = [], [], []
    for i in range(n - h - test, n - h):  # walk-forward
        tr = slice(20, i - h + 1)         # only outcomes already known at day i
        p, _ = fit_predict(X[tr], y[tr], X[i])
        errs.append(y[i] - p); naive.append(y[i]); hits.append((p > 0) == (y[i] > 0))
    p, contrib = fit_predict(X[20:n-h], y[20:n-h], X[-1])
    lo, hi = np.quantile(errs, [0.1, 0.9])
    last = close[-1]
    mae = float(np.mean(np.abs(errs)))
    naive_mae = float(np.mean(np.abs(naive)))
    return {"horizon_days": h, "model": "ridge-v1", "last_close": last,
            "predicted": last*np.exp(p), "low": last*np.exp(p+lo), "high": last*np.exp(p+hi),
            "mae": mae, "naive_mae": naive_mae, "beats_naive": bool(mae < naive_mae),
            "directional_accuracy": float(np.mean(hits)), "test_days": test,
            "factors": sorted([{"name": a, "effect": float(b)} for a, b in zip(NAMES, contrib)],
                              key=lambda f: -abs(f["effect"]))}


def forecast_multi(close, vol, h, test=90, is_hourly=False):
    """Multi-horizon forecast function with XGBoost vs Ridge model selection and shrinkage (alpha)
    on validation window (>30 points), and evaluation strictly on held-out test data. No lookahead leakage.
    """
    close, vol = np.asarray(close, float), np.asarray(vol, float)
    X = features_hourly(close, vol) if is_hourly else features(close, vol)
    feature_names = NAMES_HOURLY if is_hourly else NAMES
    min_idx = 24 if is_hourly else 20
    n = len(close)

    required_len = min_idx + h + test + 30
    if n < required_len:
        raise ValueError(f"Insufficient data for horizon {h}: require at least {required_len} rows, got {n}")

    y = np.full(n, np.nan)
    y[:-h] = np.log(close[h:] / close[:-h])

    # Validation window for model & shrinkage selection (30 points)
    val_size = 30
    val_end = n - h - test
    val_start = val_end - val_size
    val_indices = range(val_start, val_end)

    best_score = float('inf')
    best_model_type = "ridge"
    best_alpha = 0.5

    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    model_types = ["ridge"]
    if HAS_XGBOOST:
        model_types.append("xgb")

    for m_type in model_types:
        trainer = fit_predict_xgb if m_type == "xgb" else fit_predict
        for alpha in alphas:
            val_errs = []
            for i in val_indices:
                tr_slice = slice(min_idx, i - h + 1)
                try:
                    p, _ = trainer(X[tr_slice], y[tr_slice], X[i])
                    p_shrunk = alpha * p
                    val_errs.append(abs(y[i] - p_shrunk))
                except Exception:
                    val_errs.append(float('inf'))
            mean_err = np.mean(val_errs) if val_errs else float('inf')
            if mean_err < best_score:
                best_score = mean_err
                best_model_type = m_type
                best_alpha = alpha

    chosen_model = f"{best_model_type}-v1"
    chosen_trainer = fit_predict_xgb if best_model_type == "xgb" else fit_predict

    # Evaluation strictly on held-out test window using best_alpha
    errs, naive, hits = [], [], []
    for i in range(n - h - test, n - h):
        tr = slice(min_idx, i - h + 1)
        p, _ = chosen_trainer(X[tr], y[tr], X[i])
        p_shrunk = best_alpha * p
        errs.append(y[i] - p_shrunk)
        naive.append(y[i])
        hits.append((p_shrunk > 0) == (y[i] > 0))

    # Final prediction on current state
    p_final, contrib = chosen_trainer(X[min_idx : n - h], y[min_idx : n - h], X[-1])
    p_final_shrunk = best_alpha * p_final
    lo, hi = np.quantile(errs, [0.1, 0.9]) if errs else (-0.05, 0.05)
    last = close[-1]
    mae = float(np.mean(np.abs(errs))) if errs else 0.0
    naive_mae = float(np.mean(np.abs(naive))) if naive else 0.0
    beats_naive = bool(mae < naive_mae) if naive_mae > 0 else False

    pred_val = float(last * np.exp(p_final_shrunk))
    low_val = float(last * np.exp(p_final_shrunk + lo))
    high_val = float(last * np.exp(p_final_shrunk + hi))

    if is_hourly:
        horizon_label = "1h"
        time_label = "next hour"
        res_dict = {
            "horizon_hours": 1,
            "horizon_label": horizon_label,
            "time_label": time_label,
        }
    else:
        horizon_label = f"{h}d"
        time_label = "next daily close" if h == 1 else f"over {h} days"
        res_dict = {
            "horizon_days": h,
            "horizon_label": horizon_label,
            "time_label": time_label,
        }

    return {
        **res_dict,
        "model": chosen_model,
        "last_close": float(last),
        "predicted": pred_val,
        "low": low_val,
        "high": high_val,
        "mae": mae,
        "naive_mae": naive_mae,
        "beats_naive": beats_naive,
        "baseline_warning": None if beats_naive else "Model does not beat baseline",
        "directional_accuracy": float(np.mean(hits)) if hits else 0.5,
        "test_days": test,
        "error_range_label": "80% error range",
        "factors": sorted(
            [{"name": a, "effect": float(b)} for a, b in zip(feature_names, contrib)],
            key=lambda f: -abs(f["effect"]),
        ),
    }


def volatility(close):
    r = np.diff(np.log(np.asarray(close, float)))
    roll = np.array([r[i-14:i].std() * np.sqrt(365) for i in range(14, len(r)+1)])
    now, q1, q2 = roll[-1], *np.quantile(roll, [0.33, 0.67])
    return {"annualised": float(now), "regime": "Low" if now < q1 else "High" if now > q2 else "Moderate"}


def market_direction(close, vol, eth_change=0.0):
    """Rule-based market indicator."""
    close = np.asarray(close, float)
    ret_7d = (close[-1] - close[-8]) / close[-8] if len(close) >= 8 else 0.0
    ret_30d = (close[-1] - close[-31]) / close[-31] if len(close) >= 31 else 0.0
    ma_20 = close[-20:].mean() if len(close) >= 20 else close[-1]
    ma_50 = close[-50:].mean() if len(close) >= 50 else close[-1]

    score = 0.0
    score += 0.3 if ret_7d > 0.02 else (-0.3 if ret_7d < -0.02 else 0.0)
    score += 0.3 if ret_30d > 0.05 else (-0.3 if ret_30d < -0.05 else 0.0)
    score += 0.2 if close[-1] > ma_20 else -0.2
    score += 0.2 if close[-1] > ma_50 else -0.2
    score += 0.1 if eth_change > 0.01 else (-0.1 if eth_change < -0.01 else 0.0)

    direction = "Bullish" if score >= 0.25 else ("Bearish" if score <= -0.25 else "Neutral")
    vol_stats = volatility(close)

    return {
        "direction": direction,
        "score": float(score),
        "indicator_type": "rule-based",
        "btc_trend_7d": "Bullish" if ret_7d > 0.01 else ("Bearish" if ret_7d < -0.01 else "Neutral"),
        "eth_change_24h": float(eth_change),
        "volatility_regime": vol_stats["regime"],
        "volatility_annualised": vol_stats["annualised"],
        "ret_7d": float(ret_7d),
        "ret_30d": float(ret_30d),
        "short_term_outlook": "Positive momentum with technical support above 20-day MA"
        if direction == "Bullish"
        else ("Negative momentum with technical resistance below 20-day MA" if direction == "Bearish" else "Ranging market with balanced buyers and sellers"),
        "long_term_outlook": "Macro trend supported by multi-week moving average structures"
        if ret_30d > 0
        else "Macro trend under pressure across multi-week timeframes",
    }


POS = {"surge","surges","rally","gain","gains","rise","rises","bullish","record","adoption","approval","soar","soars","jump","jumps"}
NEG = {"crash","fall","falls","drop","drops","hack","fraud","ban","bearish","lawsuit","plunge","plunges","loss","losses","slump"}

def sentiment(title):
    w = re.findall(r"[a-z]+", title.lower())
    s = sum(x in POS for x in w) - sum(x in NEG for x in w)
    return "positive" if s > 0 else "negative" if s < 0 else "neutral"

def anomalies(txs, top=8):
    X = np.log1p([[t["value"], t["fee"], t["vsize"], t["fee"]/t["vsize"]] for t in txs])
    score = -IsolationForest(random_state=42).fit(X).score_samples(X)
    med, std = np.median(X, 0), X.std(0) + 1e-9
    names = ["value", "fee", "size", "fee rate"]
    out = []
    for i in np.argsort(score)[::-1][:top]:
        d = (X[i] - med) / std
        k = int(np.argmax(np.abs(d)))
        out.append({"txid": txs[i]["txid"], "score": float(score[i]),
                    "reason": f"Unusually {'high' if d[k] > 0 else 'low'} {names[k]} in this sample"})
    return out
