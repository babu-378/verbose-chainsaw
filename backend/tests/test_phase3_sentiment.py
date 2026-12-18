"""Tests for VADER sentiment scoring, deduplication, no-invented-days, and d->d+1 alignment."""
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.db.models import DailySentimentFeature, HistoricalHeadline
from backend.app.db.session import Base
from ml.evaluation.phase3_sentiment_ablation import align_causal_sentiment_subset
from ml.features.onchain import ONCHAIN_FEATURE_COLS, compute_onchain_features
from ml.features.technical import compute_technical_features
from ml.sentiment.vader_pipeline import (
    aggregate_daily_sentiment,
    load_causal_daily_sentiment,
    score_and_prepare_headlines,
)


def test_vader_deduplication_and_no_invented_days():
    df = pd.DataFrame(
        [
            {"Date": "2024-03-01", "Headlines": "Bitcoin surges to new high", "Sentiment": "positive"},
            {"Date": "2024-03-01", "Headlines": "Bitcoin surges to new high", "Sentiment": "positive"},  # dup
            {"Date": "2024-03-03", "Headlines": "Market crashes on hack news", "Sentiment": "negative"},  # gap on Mar 2
        ]
    )
    scored, stats = score_and_prepare_headlines(df)
    assert stats["raw_rows"] == 3
    assert stats["unique_rows"] == 2
    assert stats["duplicates_removed"] == 1

    daily = aggregate_daily_sentiment(scored)
    # Gap day 2024-03-02 must NOT be invented
    assert len(daily) == 2
    dates = set(daily["news_date"].dt.strftime("%Y-%m-%d"))
    assert dates == {"2024-03-01", "2024-03-03"}


def test_causal_shift_d_to_d_plus_1_and_no_leakage():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    with Session() as db:
        d1 = datetime(2024, 3, 1, tzinfo=timezone.utc)
        db.add(
            DailySentimentFeature(
                source="hf:test", news_date=d1, article_count=5, mean_vader_score=0.42
            )
        )
        db.commit()

        sent_df = load_causal_daily_sentiment(db, source="hf:test")
        assert len(sent_df) == 1
        # News dated 2024-03-01 must appear as feature on 2024-03-02 (d+1), never 2024-03-01
        assert sent_df.loc[0, "news_date"] == d1
        assert sent_df.loc[0, "feature_timestamp"] == d1 + timedelta(days=1)

    # Verify align_causal_sentiment_subset drops gap days rather than filling them
    rng = np.random.default_rng(1)
    n = 150
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    closes = 50000 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    candles = pd.DataFrame(
        [
            {"timestamp": base + timedelta(days=i), "open": closes[i], "high": closes[i] * 1.01, "low": closes[i] * 0.99, "close": closes[i], "volume": 1000.0}
            for i in range(n)
        ]
    )
    p_df = compute_technical_features(candles)
    oc_df = compute_onchain_features(
        pd.DataFrame(
            [{"timestamp": base + timedelta(days=i), "active_addresses": 7e5, "tx_count": 3e5, "hash_rate": 8e8, "block_count": 144} for i in range(n)]
        )
    )
    merged = p_df.merge(oc_df[["timestamp"] + ONCHAIN_FEATURE_COLS], on="timestamp")
    sub, cov = align_causal_sentiment_subset(merged, sent_df, start_date="2024-02-20", end_date="2024-07-08")
    assert len(sub) == 1
    assert sub.loc[0, "timestamp"].strftime("%Y-%m-%d") == "2024-03-02"
    assert cov["covered_window_days_ge_1_article"] == 1
