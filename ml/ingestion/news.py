"""Permitted financial-news metadata ingestion (headline, URL, publisher, UTC timestamp only)."""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterable

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import IngestionRun, NewsItem

logger = logging.getLogger(__name__)
USER_AGENT = "cryptointel-research-pipeline/1.0"


def _parse_pub_date(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = parsedate_to_datetime(raw)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def fetch_coindesk_rss(url: str | None = None, limit: int = 25) -> list[dict]:
    """Fetch headline metadata from CoinDesk RSS (no full article bodies stored)."""
    endpoint = url or get_settings().coindesk_rss_url
    resp = requests.get(endpoint, headers={"User-Agent": USER_AGENT}, timeout=20)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    items: list[dict] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not title or not link:
            continue
        items.append(
            {
                "source": "coindesk_rss",
                "publisher": "CoinDesk",
                "title": title,
                "url": link,
                "published_at": _parse_pub_date(item.findtext("pubDate")),
            }
        )
        if len(items) >= limit:
            break
    return items


def fetch_gdelt_news(query: str = "Bitcoin", max_records: int = 50, url: str | None = None) -> list[dict]:
    """Fetch open-access news metadata from GDELT 2.0 Doc API (attribution: gdeltproject.org)."""
    endpoint = url or get_settings().gdelt_doc_api_url
    resp = requests.get(
        endpoint,
        params={"query": f"{query} sourcelang:eng", "mode": "ArtList", "maxrecords": max_records, "format": "json"},
        headers={"User-Agent": USER_AGENT},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    items: list[dict] = []
    for art in payload.get("articles", []):
        title = (art.get("title") or "").strip()
        link = (art.get("url") or "").strip()
        seendate = art.get("seendate") or ""
        if not title or not link:
            continue
        try:
            pub_dt = datetime.strptime(seendate, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        except Exception:
            pub_dt = datetime.now(timezone.utc)
        items.append(
            {
                "source": "gdelt_v2",
                "publisher": art.get("domain") or "GDELT",
                "title": title,
                "url": link,
                "published_at": pub_dt,
            }
        )
    return items


def ingest_news_items(
    db: Session,
    items: Iterable[dict] | None = None,
    source_name: str = "coindesk_rss+gdelt_v2",
) -> IngestionRun:
    """Deduplicate by URL and persist news metadata."""
    run = IngestionRun(pipeline_name="news", source=source_name, status="running")
    db.add(run)
    db.flush()

    try:
        if items is None:
            collected: list[dict] = []
            errors: list[str] = []
            for fetcher in (fetch_coindesk_rss, fetch_gdelt_news):
                try:
                    collected.extend(fetcher())
                except Exception as exc:
                    errors.append(f"{fetcher.__name__}: {type(exc).__name__}")
            if not collected and errors:
                raise RuntimeError("; ".join(errors))
            rows = collected
        else:
            rows = list(items)

        run.records_fetched = len(rows)
        existing_urls = set(db.scalars(select(NewsItem.url)))

        inserted = 0
        skipped = 0
        for row in rows:
            if row["url"] in existing_urls:
                skipped += 1
                continue
            db.add(
                NewsItem(
                    source=row["source"],
                    publisher=row.get("publisher"),
                    title=row["title"],
                    url=row["url"],
                    published_at=row["published_at"],
                )
            )
            existing_urls.add(row["url"])
            inserted += 1

        run.records_inserted = inserted
        run.records_skipped = skipped
        run.status = "success"
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        db.rollback()
        run.status = "failed"
        run.error_message = f"{type(exc).__name__}: {exc}"
        run.finished_at = datetime.now(timezone.utc)
        db.add(run)
        db.commit()
        logger.exception("News ingestion failed")

    return run
