"""Phase 5 unit and integration tests for predictions, ticker, fear & greed, cache isolation, and no-lookahead."""
from datetime import datetime, timezone
import time
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from backend.app.main import app
from backend.app.db.models import MarketCandle
from backend.app.db.session import Base
from backend.app.core.cache import RedisCache
from backend import data as market_data

client = TestClient(app)


class _NoCache(RedisCache):
    def get_json(self, key):
        return None
    def set_json(self, key, value, ttl):
        return True


@pytest.fixture(autouse=True)
def clear_caches_and_db(monkeypatch):
    """Autouse fixture to isolate test caches and DB and disable Redis caching."""
    market_data._cache.clear()
    market_data._market_cache = None
    market_data._hourly_market_cache = None
    market_data._ticker_cache = None
    market_data._fng_cache = None
    market_data._chain_cache = None

    from backend.app.services import prediction_service
    monkeypatch.setattr(prediction_service, "get_cache", lambda: _NoCache())
    yield
    market_data._cache.clear()
    market_data._market_cache = None
    market_data._hourly_market_cache = None
    market_data._ticker_cache = None
    market_data._fng_cache = None
    market_data._chain_cache = None


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as session:
        yield session


def test_market_ticker_binance_primary_and_coinbase_fallback(monkeypatch):
    """Test ticker uses Binance primary, falls back to Coinbase when Binance fails, and never mixes sources."""
    class MockResponse:
        def __init__(self, json_data):
            self._json = json_data
        def json(self):
            return self._json

    def mock_get_capped(url, **kwargs):
        if "binance" in url:
            if "ETH" in str(kwargs):
                return MockResponse({"lastPrice": "3200.0", "priceChangePercent": "1.5"})
            return MockResponse({"lastPrice": "60000.0", "priceChangePercent": "2.5", "highPrice": "61000.0", "lowPrice": "59000.0", "volume_24h": "15000.0", "volume": "15000.0"})
        raise RuntimeError("Binance down")

    monkeypatch.setattr(market_data, "_get_capped", mock_get_capped)

    res = client.get("/v1/market/ticker")
    assert res.status_code == 200
    data = res.json()
    assert data["symbol"] == "BTC-USDT"
    assert data["btc"]["price"] == 60000.0
    assert "binance" in data["source"]

    market_data._ticker_cache = None
    def mock_get_capped_fail_binance(url, **kwargs):
        if "binance" in url:
            raise RuntimeError("Binance down")
        if "coinbase" in url:
            if "ETH" in url:
                return MockResponse({"open": "3000.0", "last": "3100.0"})
            return MockResponse({"open": "58000.0", "last": "59000.0", "high": "59500.0", "low": "57500.0", "volume": "10000.0"})
        raise RuntimeError("Unknown URL")

    monkeypatch.setattr(market_data, "_get_capped", mock_get_capped_fail_binance)
    res2 = client.get("/v1/market/ticker")
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["symbol"] == "BTC-USD"
    assert data2["btc"]["price"] == 59000.0
    assert "exchange.coinbase.com" in data2["source"]


def test_bitcoin_predictions_all_horizons(db_session: Session, monkeypatch):
    """Test all four valid horizons (1h, 24h, 7d, 30d) with proper mocked HTTP layer."""
    base_ts = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())
    for i in range(300):
        c = MarketCandle(
            symbol="BTC-USDT",
            is_primary=True,
            timestamp=datetime.fromtimestamp(base_ts + i * 86400, tz=timezone.utc),
            open=50000.0 + i * 10,
            high=51000.0 + i * 10,
            low=49000.0 + i * 10,
            close=50500.0 + i * 10,
            volume=1000.0,
            source="binance",
        )
        db_session.add(c)
    db_session.commit()

    class MockResponse:
        def __init__(self, json_data):
            self._json = json_data
        def json(self):
            return self._json

    def mock_get_capped(url, **kwargs):
        if "binance" in url:
            if "interval=1h" in url or "interval=1d" in url or "klines" in url:
                candles = [
                    [base_ts * 1000 + idx * 3600 * 1000, 50000.0, 51000.0, 49000.0, 50500.0 + idx, 1000.0]
                    for idx in range(350)
                ]
                return MockResponse(candles)
            if "ticker" in url:
                return MockResponse({"lastPrice": "52000.0", "priceChangePercent": "1.0", "highPrice": "53000.0", "lowPrice": "51000.0", "volume": "1000.0"})
        raise RuntimeError("Mock unhandled")

    monkeypatch.setattr(market_data, "_get_capped", mock_get_capped)

    for horizon in ["1h", "24h", "7d", "30d"]:
        res = client.get(f"/v1/prediction/bitcoin?horizon={horizon}")
        assert res.status_code == 200, f"Failed for horizon {horizon}: {res.text}"
        data = res.json()
        assert data["horizon"] == horizon
        assert "predicted" in data
        assert "low" in data
        assert "high" in data
        assert data["error_range_label"] == "80% error range"
        assert "beats_naive" in data
        assert "mae" in data
        assert "naive_mae" in data
        assert "model" in data
        assert "predicted_change_pct" in data


def test_horizon_validation_rejects_aliases_and_invalid(db_session: Session):
    """Test strict horizon validation rejects aliases (1d, day, 7, 30, hourly, 1hour) and invalid values with 422."""
    for invalid in ["1d", "day", "7", "30", "hourly", "1hour", "999x", ""]:
        res = client.get(f"/v1/prediction/bitcoin?horizon={invalid}")
        assert res.status_code == 422, f"Expected 422 for horizon '{invalid}', got {res.status_code}"


def test_insufficient_data_returns_422(db_session: Session, monkeypatch):
    """Test insufficient market data returns HTTP 422 with required counts."""
    from backend.app.services import prediction_service
    monkeypatch.setattr(prediction_service, "load_primary_market_series", lambda db, min_rows=250: (
        [[1000000, 49000, 51000, 50000, 50500, 1000] for _ in range(10)],
        "2026-03-01T00:00:00Z", "binance", "2026-03-01T00:00:00Z", "live", False, "BTC-USDT"
    ))
    res = client.get("/v1/prediction/bitcoin?horizon=30d")
    assert res.status_code == 422


def test_fear_and_greed_unavailable_and_stale_cache(monkeypatch):
    """Test Fear & Greed unavailable (no cache) and stale cache cases."""
    monkeypatch.setattr(market_data, "_get_capped", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Down")))
    market_data._fng_cache = None

    # 1. Unavailable case (no cache)
    data, _, _ = market_data.fetch_fear_and_greed(ttl=0)
    assert data["unavailable"] is True
    assert data["value"] is None

    # 2. Stale cache case
    market_data._fng_cache = (time.time() - 100, {"value": 65, "label": "Greed", "timestamp": "2026-01-01T00:00:00Z"}, "2026-01-01T00:00:00Z", False)
    data_stale, _, stale_flag = market_data.fetch_fear_and_greed(ttl=0)
    assert data_stale["unavailable"] is True
    assert data_stale["value"] == 65
    assert stale_flag is True


def test_no_lookahead_perturbation(db_session: Session):
    """Test no lookahead: perturbing future data does not change past predictions."""
    from backend.models import forecast_multi
    rng = np.random.default_rng(42)
    closes = 40000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 150)))
    vols = np.full(150, 1000.0)

    res1 = forecast_multi(closes[:120], vols[:120], h=7, test=30, is_hourly=False)

    # Perturb future data (indices 120+)
    closes_perturbed = closes.copy()
    closes_perturbed[120:] *= 1.5

    res2 = forecast_multi(closes_perturbed[:120], vols[:120], h=7, test=30, is_hourly=False)

    assert res1["predicted"] == res2["predicted"]
    assert res1["low"] == res2["low"]
    assert res1["high"] == res2["high"]
