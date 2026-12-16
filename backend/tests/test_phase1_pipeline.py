"""Phase 1 tests: schema, validation, deduplication, no-lookahead features, and lineage."""
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from backend.app.db.session import Base
from backend.app.db.models import (
    BackfillCheckpoint,
    IngestionRun,
    MarketCandle,
    MarketFeature,
    NewsItem,
    OnchainDailyMetric,
    OnchainSnapshot,
)
from ml.features.technical import compute_technical_features, materialize_market_features
from ml.ingestion.market import ingest_market_candles, validate_candle
from ml.ingestion.news import backfill_gdelt_news, ingest_news_items
from ml.ingestion.onchain import ingest_onchain_snapshot
from ml.ingestion.onchain_history import ingest_onchain_daily


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    with Session() as session:
        yield session


def test_validate_candle_rejects_invalid():
    assert validate_candle([1700000000, 100, 90, 95, 95, 10]) is None  # high < low
    assert validate_candle([1700000000, -1, 100, 95, 95, 10]) is None  # negative price
    valid = validate_candle([1700000000, 90, 110, 95, 105, 500])
    assert valid is not None
    assert valid["timestamp"].tzinfo == timezone.utc


def test_market_ingestion_deduplication_and_lineage(db_session):
    base_ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
    candles = [
        {"timestamp": base_ts + timedelta(days=i), "open": 100 + i, "high": 105 + i, "low": 95 + i, "close": 102 + i, "volume": 1000.0}
        for i in range(5)
    ]
    r1 = ingest_market_candles(db_session, candles=candles)
    assert r1.status == "success"
    assert r1.records_inserted == 5
    assert r1.records_skipped == 0

    # Re-ingest overlapping batch -> must deduplicate
    r2 = ingest_market_candles(db_session, candles=candles)
    assert r2.status == "success"
    assert r2.records_inserted == 0
    assert r2.records_skipped == 5
    assert db_session.query(MarketCandle).count() == 5


def test_news_and_onchain_ingestion(db_session):
    now = datetime(2025, 1, 2, tzinfo=timezone.utc)
    news = [
        {"source": "coindesk_rss", "publisher": "CoinDesk", "title": "BTC holds steady", "url": "https://example.com/1", "published_at": now},
        {"source": "coindesk_rss", "publisher": "CoinDesk", "title": "BTC holds steady", "url": "https://example.com/1", "published_at": now},
    ]
    r_news = ingest_news_items(db_session, items=news)
    assert r_news.status == "success"
    assert r_news.records_inserted == 1
    assert r_news.records_skipped == 1
    assert db_session.query(NewsItem).count() == 1

    snap = {
        "source": "mempool_space",
        "timestamp": now,
        "mempool_tx_count": 12000,
        "mempool_vsize": 8500000,
        "avg_fee_rate": 14.5,
        "median_fee_rate": 10.0,
        "total_value_btc": 420.5,
        "sample_size": 10,
    }
    r_chain = ingest_onchain_snapshot(db_session, snapshot=snap)
    assert r_chain.status == "success"
    assert db_session.query(OnchainSnapshot).count() == 1
    assert db_session.query(IngestionRun).count() == 2


def test_technical_features_no_lookahead_leakage(db_session):
    base_ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rng = np.random.default_rng(42)
    closes = 50000 * np.exp(np.cumsum(rng.normal(0, 0.02, 40)))
    candles = [
        {
            "timestamp": base_ts + timedelta(days=i),
            "open": float(closes[i] * 0.99),
            "high": float(closes[i] * 1.02),
            "low": float(closes[i] * 0.98),
            "close": float(closes[i]),
            "volume": float(1000 + i * 10),
        }
        for i in range(40)
    ]

    df_full = pd.DataFrame(candles)
    df_prefix = df_full.iloc[:30].copy()
    feat_full = compute_technical_features(df_full).iloc[:30]
    feat_prefix = compute_technical_features(df_prefix)

    # Values at t=25 must be identical whether future rows 30..39 exist or not
    for col in ("return_1d", "return_7d", "vol_14d", "sma_20_ratio", "rsi_14", "macd", "atr_14"):
        assert np.isclose(feat_full.loc[25, col], feat_prefix.loc[25, col], rtol=1e-12)

    ingest_market_candles(db_session, candles=candles)
    r_feat = materialize_market_features(db_session)
    assert r_feat.status == "success"
    assert r_feat.records_inserted == 40
    assert db_session.query(MarketFeature).count() == 40


def test_news_partial_status_on_source_failure(db_session):
    now = datetime(2025, 1, 3, tzinfo=timezone.utc)

    def ok_fetcher():
        return [{"source": "coindesk_rss", "publisher": "CoinDesk", "title": "OK item", "url": "https://example.com/ok", "published_at": now}]

    def failing_fetcher():
        raise RuntimeError("429 Too Many Requests")

    run = ingest_news_items(db_session, fetchers=(ok_fetcher, failing_fetcher))
    assert run.status == "partial"
    assert "failing_fetcher" in (run.error_message or "")
    assert run.records_inserted == 1


def test_gdelt_backfill_resumable_and_onchain_daily(db_session):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end = datetime(2025, 1, 29, tzinfo=timezone.utc)
    calls = []

    def mock_gdelt(max_records=50, start_dt=None, end_dt=None):
        calls.append((start_dt, end_dt))
        if len(calls) == 2:
            raise RuntimeError("simulated 429")
        return [
            {
                "source": "gdelt_v2",
                "publisher": "example.com",
                "title": f"Headline {start_dt.date()}",
                "url": f"https://example.com/{start_dt.date()}",
                "published_at": start_dt,
            }
        ]

    res1 = backfill_gdelt_news(db_session, start, end, chunk_days=14, sleep_seconds=0.0, max_retries=0, fetcher=mock_gdelt)
    assert res1["status"] == "partial"
    assert res1["chunks_done"] == 1
    assert db_session.query(BackfillCheckpoint).count() == 1

    # Resume from checkpoint -> should complete remaining chunk
    res2 = backfill_gdelt_news(db_session, start, end, chunk_days=14, sleep_seconds=0.0, max_retries=0, fetcher=mock_gdelt)
    assert res2["status"] == "success"
    assert res2["chunks_done"] == 1
    assert db_session.query(NewsItem).count() == 2

    daily_rows = [
        {"asset": "btc", "source": "coinmetrics_community", "timestamp": start + timedelta(days=i), "active_addresses": 700000.0 + i, "tx_count": 350000.0, "hash_rate": 8e8, "fee_total_usd": 5e5, "block_count": 144.0}
        for i in range(3)
    ]
    r_daily = ingest_onchain_daily(db_session, records=daily_rows)
    assert r_daily.status == "success"
    assert r_daily.records_inserted == 3
    assert db_session.query(OnchainDailyMetric).count() == 3
