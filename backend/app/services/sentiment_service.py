"""Sentiment service (PostgreSQL news_items/daily_sentiment_features primary, live fallback, Redis cached)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend import data, models
from backend.app.api.v1.common import NOTE
from backend.app.core.cache import RedisCache, get_cache, make_cache_key
from backend.app.core.config import get_settings
from backend.app.db.models import DailySentimentFeature, NewsItem
from backend.app.services._common import get_cached_or_compute, utc_dt

logger = logging.getLogger(__name__)


def _format_db_news(rows: list[NewsItem]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for row in rows:
        label = row.sentiment_label if row.sentiment_label in {"positive", "neutral", "negative"} else models.sentiment(row.title)
        items.append(
            {
                "title": row.title,
                "url": row.url,
                "published": utc_dt(row.published_at).isoformat(),
                "label": label,
            }
        )
    return items


def get_sentiment(db: Session, cache: RedisCache | None = None) -> dict[str, Any]:
    """Return latest headline sentiment counts and items from DB or live RSS fallback."""
    cfg = get_settings()
    cache_client = cache or get_cache()
    key = make_cache_key("sentiment", cfg.primary_symbol)

    def _compute() -> dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        stale_items: list[dict[str, Any]] | None = None
        daily_summary: dict[str, Any] | None = None

        try:
            news_rows = list(
                db.scalars(select(NewsItem).order_by(NewsItem.published_at.desc()).limit(25)).all()
            )
            latest_daily = db.scalars(
                select(DailySentimentFeature).order_by(DailySentimentFeature.news_date.desc()).limit(1)
            ).first()
            if latest_daily is not None:
                daily_summary = {
                    "news_date": utc_dt(latest_daily.news_date).isoformat(),
                    "article_count": latest_daily.article_count,
                    "mean_vader_score": latest_daily.mean_vader_score,
                    "source": latest_daily.source,
                }

            if news_rows:
                items = _format_db_news(news_rows)
                newest_ts = utc_dt(news_rows[0].published_at)
                is_fresh = (now_utc - newest_ts) <= timedelta(hours=cfg.news_stale_max_hours)
                if is_fresh:
                    counts = {k: sum(i["label"] == k for i in items) for k in ("positive", "neutral", "negative")}
                    out: dict[str, Any] = {
                        "source": "postgresql:news_items",
                        "data_source": "db",
                        "stale": False,
                        "disclaimer": NOTE,
                        "counts": counts,
                        "items": items,
                        "updated": now_utc.isoformat(),
                    }
                    if daily_summary is not None:
                        out["daily_summary"] = daily_summary
                    return out
                stale_items = items
                logger.info("DB news_items are stale (newest=%s); attempting live fetch", newest_ts.isoformat())
        except Exception as exc:
            logger.warning("PostgreSQL sentiment read failed (%s); falling back to live fetch", exc)

        try:
            live_items, stamp = data.headlines()
            for item in live_items:
                item["label"] = models.sentiment(item["title"])
            counts = {k: sum(i["label"] == k for i in live_items) for k in ("positive", "neutral", "negative")}
            out = {
                "source": data.SOURCES["news"],
                "data_source": "live",
                "stale": False,
                "disclaimer": NOTE,
                "counts": counts,
                "items": live_items,
                "updated": stamp,
            }
            if daily_summary is not None:
                out["daily_summary"] = daily_summary
            return out
        except Exception as live_exc:
            if stale_items is not None:
                logger.warning("Live news fetch failed (%s); serving stale DB news", live_exc)
                counts = {k: sum(i["label"] == k for i in stale_items) for k in ("positive", "neutral", "negative")}
                out = {
                    "source": "postgresql:news_items",
                    "data_source": "db",
                    "stale": True,
                    "disclaimer": NOTE,
                    "counts": counts,
                    "items": stale_items,
                    "updated": now_utc.isoformat(),
                }
                if daily_summary is not None:
                    out["daily_summary"] = daily_summary
                return out
            raise

    return get_cached_or_compute(cache_client, key, cfg.cache_ttl_sentiment, _compute)
