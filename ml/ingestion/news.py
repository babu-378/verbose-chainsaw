"""Permitted financial-news metadata ingestion (headline, URL, publisher, UTC timestamp only)."""
from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Iterable

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import BackfillCheckpoint, IngestionRun, NewsItem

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


def fetch_gdelt_news(
    query: str = "Bitcoin",
    max_records: int = 50,
    url: str | None = None,
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> list[dict]:
    """Fetch open-access news metadata from GDELT 2.0 Doc API (attribution: gdeltproject.org)."""
    endpoint = url or get_settings().gdelt_doc_api_url
    params: dict[str, str | int] = {
        "query": f"{query} sourcelang:eng",
        "mode": "ArtList",
        "maxrecords": max_records,
        "format": "json",
    }
    if start_dt is not None:
        params["startdatetime"] = start_dt.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S")
    if end_dt is not None:
        params["enddatetime"] = end_dt.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S")

    resp = requests.get(
        endpoint,
        params=params,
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
    fetchers: tuple[Callable[[], list[dict]], ...] | None = None,
) -> IngestionRun:
    """Deduplicate by URL and persist news metadata."""
    run = IngestionRun(pipeline_name="news", source=source_name, status="running")
    db.add(run)
    db.flush()

    errors: list[str] = []
    try:
        if items is None:
            collected: list[dict] = []
            for fetcher in fetchers or (fetch_coindesk_rss, fetch_gdelt_news):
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
        if errors:
            run.status = "partial"
            run.error_message = "; ".join(errors)
        else:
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


def backfill_gdelt_news(
    db: Session,
    start_dt: datetime,
    end_dt: datetime,
    chunk_days: int = 14,
    sleep_seconds: float = 6.0,
    max_retries: int = 3,
    job_name: str = "gdelt_btc_backfill",
    fetcher: Callable[..., list[dict]] = fetch_gdelt_news,
) -> dict:
    """Slowly backfill GDELT news in small chunks with backoff and resumable checkpoints."""
    ckpt = db.scalar(select(BackfillCheckpoint).where(BackfillCheckpoint.job_name == job_name))
    cursor = start_dt.astimezone(timezone.utc)
    if ckpt is not None:
        ckpt_ts = ckpt.last_completed_until
        if ckpt_ts.tzinfo is None:
            ckpt_ts = ckpt_ts.replace(tzinfo=timezone.utc)
        if ckpt_ts > cursor:
            cursor = ckpt_ts

    end_utc = end_dt.astimezone(timezone.utc)
    existing_urls = set(db.scalars(select(NewsItem.url)))
    total_inserted = 0
    total_skipped = 0
    chunks_done = 0

    while cursor < end_utc:
        chunk_end = min(cursor + timedelta(days=chunk_days), end_utc)
        rows = None
        last_err = None
        for attempt in range(max_retries + 1):
            try:
                rows = fetcher(max_records=50, start_dt=cursor, end_dt=chunk_end)
                break
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    time.sleep(sleep_seconds * (2**attempt))

        if rows is None:
            run = IngestionRun(
                pipeline_name="news_backfill",
                source="gdelt_v2",
                status="partial" if chunks_done > 0 else "failed",
                records_inserted=total_inserted,
                records_skipped=total_skipped,
                error_message=f"Stopped at {cursor.isoformat()}: {type(last_err).__name__}: {last_err}",
                finished_at=datetime.now(timezone.utc),
            )
            db.add(run)
            db.commit()
            return {
                "status": run.status,
                "chunks_done": chunks_done,
                "inserted": total_inserted,
                "skipped": total_skipped,
                "resumable_from": cursor.isoformat(),
                "error": run.error_message,
            }

        for row in rows:
            if row["url"] in existing_urls:
                total_skipped += 1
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
            total_inserted += 1

        if ckpt is None:
            ckpt = BackfillCheckpoint(job_name=job_name, last_completed_until=chunk_end)
            db.add(ckpt)
        else:
            ckpt.last_completed_until = chunk_end
        db.commit()

        chunks_done += 1
        cursor = chunk_end
        if cursor < end_utc and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    run = IngestionRun(
        pipeline_name="news_backfill",
        source="gdelt_v2",
        status="success",
        records_fetched=total_inserted + total_skipped,
        records_inserted=total_inserted,
        records_skipped=total_skipped,
        finished_at=datetime.now(timezone.utc),
    )
    db.add(run)
    db.commit()
    return {
        "status": "success",
        "chunks_done": chunks_done,
        "inserted": total_inserted,
        "skipped": total_skipped,
        "resumable_from": end_utc.isoformat(),
        "error": None,
    }
