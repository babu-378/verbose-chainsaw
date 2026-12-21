"""Phase 4.3 & 4.4 tests: DB-backed services, prediction persistence, Redis cache, and degradation."""
from datetime import datetime, timedelta, timezone
import logging
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from backend import data as market_data
from backend.app.core.cache import RedisCache, make_cache_key
from backend.app.db.models import (
    AnomalyAlert,
    DailySentimentFeature,
    MarketCandle,
    NewsItem,
    OnchainSnapshot,
    PredictionRecord,
)
from backend.app.db.session import Base, get_db
from backend.app.main import app
from backend.app.services.forecast_service import get_forecast
from backend.app.services.market_service import get_market_overview
from backend.app.services.risk_service import get_risk
from backend.app.services.sentiment_service import get_sentiment


class MemoryRedisClient:
    def __init__(self):
        self.store: dict[str, tuple[int, str]] = {}
        self.gets = 0
        self.sets = 0

    def get(self, key: str):
        self.gets += 1
        item = self.store.get(key)
        return item[1] if item else None

    def setex(self, key: str, ttl: int, value: str):
        self.sets += 1
        self.store[key] = (ttl, value)


class BrokenRedisClient:
    def get(self, key: str):
        raise ConnectionError("Redis unavailable")

    def setex(self, key: str, ttl: int, value: str):
        raise ConnectionError("Redis unavailable")


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    with Session() as session:
        yield session


def _seed_primary_candles(db_session, n: int = 130, days_ago_end: int = 1):
    rng = np.random.default_rng(77)
    closes = 42000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))
    end_day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days_ago_end)
    start_day = end_day - timedelta(days=n - 1)
    for i in range(n):
        ts = start_day + timedelta(days=i)
        db_session.add(
            MarketCandle(
                symbol="BTC-USDT",
                interval="1d",
                timestamp=ts,
                open=float(closes[i] * 0.995),
                high=float(closes[i] * 1.015),
                low=float(closes[i] * 0.985),
                close=float(closes[i]),
                volume=float(1200.0 + i * 5),
                source="binance_public",
                is_primary=True,
            )
        )
    # Add non-primary Coinbase row with wildly different price that MUST be ignored
    db_session.add(
        MarketCandle(
            symbol="BTC-USD",
            interval="1d",
            timestamp=end_day,
            open=100.0,
            high=110.0,
            low=90.0,
            close=105.0,
            volume=50.0,
            source="coinbase_exchange",
            is_primary=False,
        )
    )
    db_session.commit()
    return float(closes[-1])


def test_db_hit_and_prediction_deduplication(db_session, monkeypatch):
    last_close = _seed_primary_candles(db_session, n=130, days_ago_end=1)
    monkeypatch.setattr(
        market_data,
        "fetch_market_with_fallback",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Live fetch must not run on fresh DB")),
    )
    cache = RedisCache(client=MemoryRedisClient())

    mkt = get_market_overview(db_session, cache=cache)
    assert mkt["data_source"] == "db"
    assert mkt["stale"] is False
    assert mkt["price"] == pytest.approx(last_close)

    fc1 = get_forecast(db_session, days=1, cache=cache)
    assert fc1["data_source"] == "db"
    assert fc1["stale"] is False
    assert db_session.query(PredictionRecord).count() == 1

    # Bypass cache and recompute same forecast -> must NOT create a duplicate PredictionRecord
    fc2 = get_forecast(db_session, days=1, cache=RedisCache(client=MemoryRedisClient()))
    assert fc2["predicted"] == pytest.approx(fc1["predicted"])
    assert db_session.query(PredictionRecord).count() == 1


def test_empty_and_unreachable_db_fallback(db_session, monkeypatch):
    now = datetime.now(timezone.utc)
    base = int((now - timedelta(days=130)).timestamp())
    live_rows = [[base + i * 86400, 39000.0, 41000.0, 39500.0, 40000.0 + i * 10, 500.0 + i] for i in range(130)]
    monkeypatch.setattr(
        market_data,
        "fetch_market_with_fallback",
        lambda *a, **kw: (live_rows, now.isoformat(), "https://data-api.binance.vision/api/v3/klines", now.isoformat()),
    )

    # Empty DB -> live fallback
    res = get_market_overview(db_session, cache=RedisCache(client=MemoryRedisClient()))
    assert res["data_source"] == "live"
    assert res["stale"] is False
    assert res["price"] == live_rows[-1][4]

    # Broken/unreachable DB -> live fallback without 500
    class BrokenDB:
        def scalars(self, *args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    res_broken = get_market_overview(BrokenDB(), cache=RedisCache(client=MemoryRedisClient()))
    assert res_broken["data_source"] == "live"
    assert res_broken["stale"] is False


def test_stale_db_fallback_when_live_fails(db_session, monkeypatch):
    last_close = _seed_primary_candles(db_session, n=130, days_ago_end=5)  # > 2 days threshold

    # When live fails too, stale DB data is returned with stale=True
    monkeypatch.setattr(
        market_data,
        "fetch_market_with_fallback",
        lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("binance+coinbase down")),
    )
    res = get_market_overview(db_session, cache=RedisCache(client=MemoryRedisClient()))
    assert res["data_source"] == "db"
    assert res["stale"] is True
    assert res["price"] == pytest.approx(last_close)


def test_sentiment_and_risk_db_primary_no_external_blocking(db_session, monkeypatch):
    now = datetime.now(timezone.utc)
    db_session.add(
        NewsItem(
            source="coindesk_rss",
            publisher="CoinDesk",
            title="Bitcoin rally continues on institutional adoption",
            url="https://example.com/news1",
            published_at=now - timedelta(hours=2),
            sentiment_label="positive",
        )
    )
    db_session.add(
        DailySentimentFeature(
            source="hf:test",
            news_date=now - timedelta(days=1),
            article_count=10,
            mean_vader_score=0.25,
        )
    )
    db_session.add(
        OnchainSnapshot(
            source="blockstream_esplora",
            timestamp=now - timedelta(minutes=3),  # < 15 minutes
            mempool_tx_count=95000,
            mempool_vsize=31000000,
            avg_fee_rate=8.5,
            median_fee_rate=5.0,
            total_value_btc=1200.0,
            sample_size=10,
        )
    )
    db_session.add(
        AnomalyAlert(
            source="blockstream_esplora",
            subject_type="tx",
            subject_id="abc123def456",
            timestamp=now - timedelta(minutes=3),
            model_name="IsolationForest",
            anomaly_score=0.61,
            severity="medium",
            reason="Unusually high fee rate in this sample",
        )
    )
    db_session.commit()

    monkeypatch.setattr(market_data, "headlines", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not hit live news")))
    monkeypatch.setattr(market_data, "fetch_chain_with_fallback", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not hit live chain")))

    cache = RedisCache(client=MemoryRedisClient())
    sent = get_sentiment(db_session, cache=cache)
    assert sent["data_source"] == "db"
    assert sent["stale"] is False
    assert sent["counts"]["positive"] == 1

    risk = get_risk(db_session, cache=cache)
    assert risk["data_source"] == "db"
    assert risk["stale"] is False
    assert risk["sample_size"] == 10
    assert risk["alerts"][0]["txid"] == "abc123def456"


def test_redis_cache_hit_miss_and_redis_down_degradation(db_session, monkeypatch, caplog):
    _seed_primary_candles(db_session, n=130, days_ago_end=1)
    mem_client = MemoryRedisClient()
    cache = RedisCache(client=mem_client)

    expected_key = make_cache_key("market", "BTC-USDT")
    assert expected_key == "cryptointel:v1:market:BTC-USDT"

    # First call -> cache miss -> stores with TTL 120s
    first = get_market_overview(db_session, cache=cache)
    assert mem_client.gets == 1
    assert mem_client.sets == 1
    assert mem_client.store[expected_key][0] == 120

    # Second call -> cache hit even if DB is broken
    class BrokenDB:
        def scalars(self, *args, **kwargs):
            raise AssertionError("DB should not be queried on cache hit")

    second = get_market_overview(BrokenDB(), cache=cache)
    assert second == first
    assert mem_client.gets == 2
    assert mem_client.sets == 1

    # Redis-down degradation -> logs warning, returns DB result, no 500
    broken_cache = RedisCache(client=BrokenRedisClient())
    with caplog.at_level(logging.WARNING):
        degraded = get_market_overview(db_session, cache=broken_cache)
    assert degraded["data_source"] == "db"
    assert "Redis cache" in caplog.text

    # End-to-end router check with broken Redis via TestClient
    monkeypatch.setattr("backend.app.services.market_service.get_cache", lambda: broken_cache)
    app.dependency_overrides[get_db] = lambda: (yield db_session)
    try:
        resp = TestClient(app).get("/v1/market")
        assert resp.status_code == 200
        assert resp.json()["data_source"] == "db"
    finally:
        app.dependency_overrides.clear()


def test_concurrent_insert_on_conflict_prevents_duplicates(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from backend.app.services.forecast_service import _persist_prediction
    from backend.app.workers.tasks import execute_anomaly_detection

    db_file = tmp_path / "concurrent_test.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False, "timeout": 30})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng)

    candle_open = datetime(2026, 12, 17, tzinfo=timezone.utc)
    res_dict = {
        "model": "ridge-v1",
        "predicted": 45000.0,
        "low": 44000.0,
        "high": 46000.0,
        "mae": 0.02,
        "naive_mae": 0.019,
        "beats_naive": False,
        "directional_accuracy": 0.45,
        "test_days": 90,
        "factors": [],
    }
    txs = [{"txid": f"conc_tx_{i}", "value": 1000 * (i + 1), "fee": 500 + i * 20, "vsize": 200} for i in range(10)]

    def _worker(_idx: int):
        with Session() as s:
            _persist_prediction(s, "BTC-USDT", 1, candle_open, candle_open.isoformat(), res_dict, "Moderate")
            execute_anomaly_detection(s, txs=txs, source_label="blockstream_esplora")

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_worker, range(6)))

    with Session() as s:
        assert s.query(PredictionRecord).count() == 1
        assert s.query(AnomalyAlert).count() == 8


def test_coinbase_fallback_forecast_tracks_btc_usd_symbol(db_session, monkeypatch):
    now = datetime.now(timezone.utc)
    base = int((now - timedelta(days=130)).timestamp())
    cb_rows = [[base + i * 86400, 39000.0, 41000.0, 39500.0, 40000.0 + i * 10, 500.0 + i] for i in range(130)]
    monkeypatch.setattr(
        market_data,
        "fetch_market_with_fallback",
        lambda *a, **kw: (
            cb_rows,
            now.isoformat(),
            market_data.SOURCES["market_fallback"],
            now.isoformat(),
        ),
    )

    fc = get_forecast(db_session, days=1, cache=RedisCache(client=MemoryRedisClient()))
    assert fc["data_source"] == "live"
    assert fc["symbol"] == "BTC-USD"
    rec = db_session.query(PredictionRecord).one()
    assert rec.symbol == "BTC-USD"
