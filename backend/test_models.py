import numpy as np, models

def test_forecast_interval_and_metrics():
    rng = np.random.default_rng(0)
    close = 100*np.exp(np.cumsum(rng.normal(0, .02, 250)))
    f = models.forecast(close, rng.random(250)*1000, 7)
    assert f["low"] < f["high"] and 0 <= f["directional_accuracy"] <= 1

def test_sentiment():
    assert models.sentiment("Bitcoin surges to record") == "positive"
    assert models.sentiment("Exchange hack, price drops") == "negative"
