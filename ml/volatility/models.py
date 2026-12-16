"""Causal EWMA and per-fold GARCH(1,1) volatility forecasting."""
from __future__ import annotations

import numpy as np
from arch import arch_model


def ewma_volatility_series(returns: np.ndarray, lam: float = 0.94, init_window: int = 14) -> np.ndarray:
    """Compute strictly causal RiskMetrics EWMA daily volatility at each index t."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sigma = np.full(n, np.nan, dtype=float)
    valid = np.where(~np.isnan(r))[0]
    if len(valid) <= init_window:
        return sigma
    init_slice = r[valid[:init_window]]
    var = float(np.var(init_slice, ddof=1))
    start_pos = int(valid[init_window])
    for t in range(start_pos, n):
        if np.isnan(r[t]):
            continue
        var = lam * var + (1.0 - lam) * (r[t] ** 2)
        sigma[t] = float(np.sqrt(max(var, 1e-12)))
    return sigma


def garch11_forecast_per_fold(
    train_returns: np.ndarray,
    test_returns: np.ndarray,
    horizon: int = 5,
) -> np.ndarray:
    """Fit GARCH(1,1) strictly on train_returns, then produce causal h-step forecasts for test_returns.

    At each test index t, uses only information up to r_t (no refitting on future test data).
    For horizon=5, returns the square root of the mean 1..5-step conditional variance
    (matching realised daily return std over t+1..t+5).
    """
    r_tr_pct = np.asarray(train_returns, dtype=float) * 100.0
    r_te_pct = np.asarray(test_returns, dtype=float) * 100.0

    am = arch_model(r_tr_pct, vol="Garch", p=1, q=1, mean="Constant", dist="normal", rescale=False)
    res = am.fit(disp="off", show_warning=False)

    mu = float(res.params.get("mu", 0.0))
    omega = float(res.params["omega"])
    alpha = float(res.params["alpha[1]"])
    beta = float(res.params["beta[1]"])

    # Last conditional variance at end of train
    last_var = float(res.conditional_volatility[-1] ** 2)
    last_eps = float(r_tr_pct[-1] - mu)
    uncond_var = omega / max(1.0 - alpha - beta, 1e-6)

    preds = np.empty(len(r_te_pct), dtype=float)
    for i in range(len(r_te_pct)):
        # Update variance using observation r_te[i] (causal at day t = te[i])
        eps_i = float(r_te_pct[i] - mu)
        var_next = omega + alpha * (eps_i**2) + beta * last_var if i > 0 else omega + alpha * (last_eps**2) + beta * last_var
        if i > 0:
            last_var = var_next
        # Multi-step analytical GARCH(1,1) variance forecast for steps 1..horizon
        h_vars = [var_next]
        ab = alpha + beta
        for _ in range(1, horizon):
            h_vars.append(uncond_var + ab * (h_vars[-1] - uncond_var))
        # Convert from %^2 back to decimal daily std
        preds[i] = float(np.sqrt(max(np.mean(h_vars), 1e-12)) / 100.0)

    return preds
