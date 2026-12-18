"""Historical headline ingestion, VADER scoring, deduplication, and causal daily aggregation."""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from backend.app.db.models import DailySentimentFeature, HistoricalHeadline, IngestionRun

HF_SOURCE = "hf:HiyawErtiro/bitcoin-news-sentiments-latest"


def vader_label_from_score(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def score_and_prepare_headlines(df: pd.DataFrame, source: str = HF_SOURCE) -> tuple[pd.DataFrame, dict]:
    """Deduplicate headlines on (published_date, headline_hash) and score with VADER."""
    if df.empty:
        return pd.DataFrame(), {"raw_rows": 0, "unique_rows": 0, "duplicates_removed": 0, "agreement_rate": 0.0}

    work = df.copy()
    work["published_date"] = pd.to_datetime(work["Date"], utc=True).dt.normalize()
    work["headline"] = work["Headlines"].astype(str).str.strip()
    work = work[work["headline"] != ""].copy()
    work["headline_hash"] = work["headline"].map(
        lambda h: hashlib.sha256(h.lower().encode("utf-8")).hexdigest()
    )

    raw_count = len(work)
    work = work.drop_duplicates(subset=["published_date", "headline_hash"], keep="first").reset_index(drop=True)
    unique_count = len(work)

    analyzer = SentimentIntensityAnalyzer()
    scores = [float(analyzer.polarity_scores(h)["compound"]) for h in work["headline"]]
    work["vader_score"] = scores
    work["vader_label"] = [vader_label_from_score(s) for s in scores]
    work["dataset_label"] = work["Sentiment"].astype(str).str.strip().str.lower()
    work["source"] = source

    agreement = float((work["vader_label"] == work["dataset_label"]).mean())
    stats = {
        "raw_rows": raw_count,
        "unique_rows": unique_count,
        "duplicates_removed": raw_count - unique_count,
        "vader_vs_dataset_agreement_rate": agreement,
    }
    return work, stats


def aggregate_daily_sentiment(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate VADER scores per news_date without filling/inventing missing days."""
    if scored_df.empty:
        return pd.DataFrame()
    agg = (
        scored_df.groupby(["published_date", "source"], as_index=False)
        .agg(article_count=("vader_score", "count"), mean_vader_score=("vader_score", "mean"))
        .rename(columns={"published_date": "news_date"})
        .sort_values("news_date")
        .reset_index(drop=True)
    )
    return agg


def ingest_hf_sentiment(
    db: Session,
    parquet_path: Path = Path("data/raw/hf_bitcoin_news.parquet"),
    source: str = HF_SOURCE,
) -> dict:
    """Load, deduplicate, VADER-score, and store historical headlines + daily aggregates."""
    run = IngestionRun(pipeline_name="sentiment_hf", source=source, status="running")
    db.add(run)
    db.flush()

    raw_df = pd.read_parquet(parquet_path)
    scored_df, stats = score_and_prepare_headlines(raw_df, source=source)
    daily_df = aggregate_daily_sentiment(scored_df)

    existing_keys = set(
        db.execute(
            select(HistoricalHeadline.published_date, HistoricalHeadline.headline_hash).where(
                HistoricalHeadline.source == source
            )
        ).all()
    )
    existing_norm = {
        (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc), h)
        for dt, h in existing_keys
    }

    inserted_h = 0
    skipped_h = 0
    for row in scored_df.itertuples(index=False):
        dt = row.published_date.to_pydatetime()
        if (dt, row.headline_hash) in existing_norm:
            skipped_h += 1
            continue
        db.add(
            HistoricalHeadline(
                source=source,
                published_date=dt,
                headline=row.headline,
                headline_hash=row.headline_hash,
                dataset_label=row.dataset_label,
                vader_score=float(row.vader_score),
                vader_label=row.vader_label,
            )
        )
        existing_norm.add((dt, row.headline_hash))
        inserted_h += 1

    existing_dates = {
        (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc))
        for dt in db.scalars(
            select(DailySentimentFeature.news_date).where(DailySentimentFeature.source == source)
        )
    }
    inserted_d = 0
    for row in daily_df.itertuples(index=False):
        dt = row.news_date.to_pydatetime()
        if dt in existing_dates:
            continue
        db.add(
            DailySentimentFeature(
                source=source,
                news_date=dt,
                article_count=int(row.article_count),
                mean_vader_score=float(row.mean_vader_score),
            )
        )
        existing_dates.add(dt)
        inserted_d += 1

    run.records_fetched = stats["raw_rows"]
    run.records_inserted = inserted_h
    run.records_skipped = skipped_h + stats["duplicates_removed"]
    run.status = "success"
    run.finished_at = datetime.now(timezone.utc)
    db.commit()

    return {
        **stats,
        "headlines_inserted_to_db": inserted_h,
        "daily_rows_inserted_to_db": inserted_d,
        "total_daily_rows": len(daily_df),
    }


def load_causal_daily_sentiment(db: Session, source: str = HF_SOURCE) -> pd.DataFrame:
    """Load daily sentiment shifted by +1 day: news dated day d -> feature day d+1 (no leakage)."""
    rows = db.scalars(
        select(DailySentimentFeature)
        .where(DailySentimentFeature.source == source)
        .order_by(DailySentimentFeature.news_date.asc())
    ).all()
    records = []
    for r in rows:
        nd = r.news_date.replace(tzinfo=timezone.utc) if r.news_date.tzinfo is None else r.news_date.astimezone(timezone.utc)
        records.append(
            {
                "news_date": nd,
                "feature_timestamp": nd + timedelta(days=1),
                "sent_article_count": float(r.article_count),
                "sent_mean_vader": float(r.mean_vader_score),
            }
        )
    return pd.DataFrame(records)
