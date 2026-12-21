"""Phase 4.1 & 4.2 tests: Binance primary source, no USD/USDT mixing, CORS, and /v1/* routers."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend import data as market_data
from backend.app.core.config import Settings
from backend.app.db.models import MarketCandle
from backend.app.db.session import Base
from backend.app.main import app as app_main
from backend.main import app as shim_app
from ml.ingestion import market as market_ingestion


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    with Session() as session:
        yield session


def _sample_candles(n: int = 130, base_price: float = 40000.0):
    rng = np.random.default_rng(11)
    closes = base_price * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))
    base_ts = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp())
    return [
        [base_ts + i * 86400, float(closes[i] * 0.99), float(closes[i] * 1.01), float(closes[i] * 0.995), float(closes[i]), 1000.0 + i]
        for i in range(n)
    ]


def test_cors_settings_reject_wildcard_and_default_localhost():
    cfg = Settings(_env_file=None)
    assert cfg.cors_origins_list == ["http://localhost:8000", "http://127.0.0.1:8000"]
    assert "*" not in cfg.cors_origins_list
    with pytest.raises(ValidationError, match="Wildcard"):
        Settings(cors_allowed_origins="http://localhost:8000,*")


def test_ingest_market_candles_binance_default_and_coinbase_fallback(db_session, monkeypatch):
    ts1 = datetime(2026, 12, 16, tzinfo=timezone.utc)
    monkeypatch.setattr(
        market_ingestion,
        "fetch_binance_candles",
        lambda days=365, interval="1d": [
            {"timestamp": ts1, "open": 44000.0, "high": 45000.0, "low": 43000.0, "close": 44500.0, "volume": 1200.0}
        ],
    )
    run1 = market_ingestion.ingest_market_candles(db_session, days=5)
    assert run1.status == "success"
    assert run1.source == "binance_public"
    row1 = db_session.query(MarketCandle).filter_by(source="binance_public").one()
    assert row1.symbol == "BTC-USDT"
    assert row1.is_primary is True

    def fail_binance(**kwargs):
        raise RuntimeError("Binance 451")

    ts2 = datetime(2026, 12, 17, tzinfo=timezone.utc)
    monkeypatch.setattr(market_ingestion, "fetch_binance_candles", fail_binance)
    monkeypatch.setattr(
        market_ingestion,
        "fetch_coinbase_candles",
        lambda days=365: [
            {"timestamp": ts2, "open": 44100.0, "high": 45100.0, "low": 43100.0, "close": 44600.0, "volume": 900.0}
        ],
    )
    run2 = market_ingestion.ingest_market_candles(db_session, days=5)
    assert run2.status == "partial"
    assert run2.source == "coinbase_exchange"
    row2 = db_session.query(MarketCandle).filter_by(source="coinbase_exchange").one()
    assert row2.symbol == "BTC-USD"
    assert row2.is_primary is False


def test_fetch_market_with_fallback_never_mixes_sources(monkeypatch):
    monkeypatch.setattr(market_data, "_market_cache", None)
    now_day = int(datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    binance_klines = [
        [(now_day - 2 * 86400) * 1000, "44000", "45000", "43500", "44800", "1200"],
        [(now_day - 1 * 86400) * 1000, "44800", "45500", "44200", "45100", "1300"],
        [now_day * 1000, "45100", "45200", "44900", "45000", "100"],  # unfinished today -> dropped
    ]

    def fake_get(url, timeout=(3, 10), max_wall=8.0, **params):
        if "binance.vision" in url:
            return SimpleNamespace(json=lambda: binance_klines)
        raise AssertionError("Coinbase should not be called when Binance succeeds")

    monkeypatch.setattr(market_data, "_get_capped", fake_get)
    rows, _, src, candle_ts = market_data.fetch_market_with_fallback(ttl=0)
    assert src == market_data.SOURCES["market"]
    assert len(rows) == 2
    assert rows[-1][4] == 45100.0
    assert candle_ts == datetime.fromtimestamp((now_day - 86400) + 86399, tz=timezone.utc).isoformat()

    # Now simulate Binance failing -> pure Coinbase series returned
    monkeypatch.setattr(market_data, "_market_cache", None)
    cb_rows = [[now_day - 86400, 43900.0, 44900.0, 44000.0, 44700.0, 800.0]]

    def fake_get_fallback(url, timeout=(3, 10), max_wall=8.0, **params):
        if "binance.vision" in url:
            raise TimeoutError("binance down")
        return SimpleNamespace(json=lambda: cb_rows)

    monkeypatch.setattr(market_data, "_get_capped", fake_get_fallback)
    rows_fb, _, src_fb, _ = market_data.fetch_market_with_fallback(ttl=0)
    assert src_fb == market_data.SOURCES["market_fallback"]
    assert len(rows_fb) == 1
    assert rows_fb[0][4] == 44700.0


def test_v1_endpoints_and_shim_compatibility(monkeypatch, db_session):
    from backend.app.core.cache import RedisCache
    from backend.app.db.session import get_db

    class _NoCache(RedisCache):
        def get_json(self, key):
            return None
        def set_json(self, key, value, ttl):
            return False

    sample = _sample_candles()
    stamp = "2026-12-18T00:00:00+00:00"
    candle_ts = "2026-12-17T23:59:59+00:00"

    monkeypatch.setattr("backend.app.services.market_service.get_cache", lambda: _NoCache())
    monkeypatch.setattr("backend.app.services.forecast_service.get_cache", lambda: _NoCache())
    monkeypatch.setattr("backend.app.services.sentiment_service.get_cache", lambda: _NoCache())
    monkeypatch.setattr("backend.app.services.risk_service.get_cache", lambda: _NoCache())
    monkeypatch.setattr(
        market_data,
        "fetch_market_with_fallback",
        lambda ttl=300: (sample, stamp, market_data.SOURCES["market"], candle_ts),
    )
    monkeypatch.setattr(
        market_data,
        "headlines",
        lambda: ([{"title": "Bitcoin surges on adoption", "url": "https://example.com/a", "published": "Thu"}], stamp),
    )
    monkeypatch.setattr(
        market_data,
        "fetch_chain_with_fallback",
        lambda ttl=60: (
            [{"txid": f"tx{i}", "value": 1000 * (i + 1), "fee": 500 + i * 10, "vsize": 200} for i in range(10)],
            stamp,
            market_data.SOURCES["chain_fallback"],
            False,
            None,
        ),
    )

    for application in (app_main, shim_app):
        application.dependency_overrides[get_db] = lambda: (yield db_session)
        try:
            client = TestClient(application)
            h = client.get("/v1/health", headers={"Origin": "http://localhost:8000"})
            assert h.status_code == 200
            assert h.json() == {"status": "ok"}
            assert h.headers.get("access-control-allow-origin") == "http://localhost:8000"

            blocked = client.get("/v1/health", headers={"Origin": "https://evil.example.com"})
            assert "access-control-allow-origin" not in blocked.headers

            m = client.get("/v1/market")
            assert m.status_code == 200
            mj = m.json()
            assert {"price", "change", "history", "volatility", "source", "updated", "candle_timestamp", "disclaimer"} <= mj.keys()
            assert mj["candle_timestamp"] == candle_ts
            assert mj["source"] == market_data.SOURCES["market"]
            assert mj["data_source"] == "live"

            f = client.get("/v1/forecast?days=1")
            assert f.status_code == 200
            fj = f.json()
            assert isinstance(fj["beats_naive"], bool)
            assert "educational purposes" in fj["disclaimer"].lower()

            s = client.get("/v1/sentiment")
            assert s.status_code == 200
            assert s.json()["counts"]["positive"] == 1

            r = client.get("/v1/risk")
            assert r.status_code == 200
            assert r.json()["sample_size"] == 10
            assert r.json()["stale"] is False
        finally:
            application.dependency_overrides.clear()
