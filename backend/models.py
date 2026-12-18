import re
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

NAMES = ["1-day return", "7-day return", "14-day volatility", "Price vs 20-day average", "Volume change"]

def features(close, vol):
    ret = np.diff(np.log(close), prepend=np.log(close[0]))
    X = np.full((len(close), 5), np.nan)
    for t in range(20, len(close)):
        X[t] = [ret[t], ret[t-6:t+1].sum(), ret[t-13:t+1].std(),
                close[t] / close[t-19:t+1].mean() - 1, np.log((vol[t]+1) / (vol[t-1]+1))]
    return X

def fit_predict(X, y, x):
    sc = StandardScaler().fit(X)          # fitted on training rows only
    m = Ridge(alpha=10).fit(sc.transform(X), y)
    z = sc.transform(x[None])[0]
    return float(m.predict(z[None])[0]), m.coef_ * z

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

def volatility(close):
    r = np.diff(np.log(np.asarray(close, float)))
    roll = np.array([r[i-14:i].std() * np.sqrt(365) for i in range(14, len(r)+1)])
    now, q1, q2 = roll[-1], *np.quantile(roll, [0.33, 0.67])
    return {"annualised": float(now), "regime": "Low" if now < q1 else "High" if now > q2 else "Moderate"}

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
