"""Permitted financial-news metadata ingestion (headline, URL, publisher, UTC timestamp only)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import logging
import random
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


def _get_capped(url: str, params: dict | None = None, timeout: tuple[float, float] = (3, 5), max_wall: float = 5.0) -> requests.Response:
    """GET with short timeout and wall-clock cap across DNS IPs."""
    ex = ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(requests.get, url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    try:
        resp = fut.result(timeout=max_wall)
        resp.raise_for_status()
        return resp
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def fetch_coindesk_rss(url: str | None = None, limit: int = 25) -> list[dict]:
    """Fetch headline metadata from CoinDesk RSS (no full article bodies stored)."""
    endpoint = url or get_settings().coindesk_rss_url
    resp = _get_capped(endpoint, timeout=(3, 5), max_wall=5.0)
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

    resp = _get_capped(endpoint, params=params, timeout=(3, 5), max_wall=5.0)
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
                    logger.warning("News fetcher %s failed: %s", fetcher.__name__, exc)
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


def _compute_backoff_seconds(
    exc: Exception,
    attempt: int,
    base_backoff: float = 60.0,
    max_backoff: float = 600.0,
) -> float:
    """Respect Retry-After header when present; otherwise exponential backoff (60s..600s)."""
    resp = getattr(exc, "response", None)
    if resp is not None:
        retry_after = resp.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return min(max_backoff, max(1.0, float(retry_after)))
            except ValueError:
                pass
    return min(max_backoff, base_backoff * (2**attempt))


def _is_retryable_error(exc: Exception) -> bool:
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "status_code"):
        return resp.status_code == 429 or 500 <= resp.status_code < 600
    return True


def backfill_gdelt_news(
    db: Session,
    start_dt: datetime,
    end_dt: datetime,
    chunk_days: int = 7,
    max_records: int = 50,
    sleep_seconds: float = 6.0,
    jitter_seconds: float = 2.0,
    base_backoff: float = 60.0,
    max_backoff: float = 600.0,
    max_retries: int = 6,
    max_chunks: int | None = None,
    dry_run: bool = False,
    job_name: str = "gdelt_btc_backfill",
    fetcher: Callable[..., list[dict]] = fetch_gdelt_news,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict:
    """Slowly backfill GDELT news backwards from newest to start_dt with backoff and checkpoints."""
    start_utc = start_dt.astimezone(timezone.utc)
    end_utc = end_dt.astimezone(timezone.utc)

    ckpt = db.scalar(select(BackfillCheckpoint).where(BackfillCheckpoint.job_name == job_name))
    cursor_end = end_utc
    if ckpt is not None:
        ckpt_ts = ckpt.last_completed_until
        if ckpt_ts.tzinfo is None:
            ckpt_ts = ckpt_ts.replace(tzinfo=timezone.utc)
        if start_utc <= ckpt_ts < cursor_end:
            cursor_end = ckpt_ts

    existing_urls = set(db.scalars(select(NewsItem.url)))
    seen_hashes = {
        hashlib.sha256(f"{u}".encode("utf-8")).hexdigest() for u in existing_urls
    }
    total_inserted = 0
    total_skipped = 0
    chunks_done = 0
    chunk_logs: list[dict] = []

    while cursor_end > start_utc:
        if max_chunks is not None and chunks_done >= max_chunks:
            break

        chunk_start = max(cursor_end - timedelta(days=chunk_days), start_utc)
        if dry_run:
            log_entry = {
                "start": chunk_start.isoformat(),
                "end": cursor_end.isoformat(),
                "inserted": 0,
                "skipped": 0,
                "retries": 0,
                "dry_run": True,
            }
            chunk_logs.append(log_entry)
            logger.info("GDELT dry-run chunk: %s", log_entry)
            chunks_done += 1
            cursor_end = chunk_start
            continue

        rows = None
        last_err = None
        retries = 0
        for attempt in range(max_retries + 1):
            try:
                rows = fetcher(max_records=max_records, start_dt=chunk_start, end_dt=cursor_end)
                break
            except Exception as exc:
                last_err = exc
                if attempt < max_retries and _is_retryable_error(exc):
                    retries += 1
                    wait_s = _compute_backoff_seconds(exc, attempt, base_backoff=base_backoff, max_backoff=max_backoff)
                    logger.warning(
                        "GDELT chunk %s..%s failed (%s); retry %d/%d after %.1fs",
                        chunk_start.isoformat(), cursor_end.isoformat(), type(exc).__name__, retries, max_retries, wait_s,
                    )
                    sleep_fn(wait_s)
                else:
                    break

        if rows is None:
            run = IngestionRun(
                pipeline_name="news_backfill",
                source="gdelt_v2",
                status="partial" if chunks_done > 0 else "failed",
                records_inserted=total_inserted,
                records_skipped=total_skipped,
                error_message=f"Stopped at {cursor_end.isoformat()}: {type(last_err).__name__}: {last_err}",
                finished_at=datetime.now(timezone.utc),
            )
            db.add(run)
            db.commit()
            return {
                "status": run.status,
                "chunks_done": chunks_done,
                "inserted": total_inserted,
                "skipped": total_skipped,
                "resumable_from": cursor_end.isoformat(),
                "chunks": chunk_logs,
                "error": run.error_message,
            }

        chunk_inserted = 0
        chunk_skipped = 0
        for row in rows:
            url_hash = hashlib.sha256(row["url"].encode("utf-8")).hexdigest()
            if row["url"] in existing_urls or url_hash in seen_hashes:
                chunk_skipped += 1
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
            seen_hashes.add(url_hash)
            chunk_inserted += 1
            total_inserted += 1

        if ckpt is None:
            ckpt = BackfillCheckpoint(job_name=job_name, last_completed_until=chunk_start)
            db.add(ckpt)
        else:
            ckpt.last_completed_until = chunk_start
        db.commit()

        log_entry = {
            "start": chunk_start.isoformat(),
            "end": cursor_end.isoformat(),
            "inserted": chunk_inserted,
            "skipped": chunk_skipped,
            "retries": retries,
        }
        chunk_logs.append(log_entry)
        logger.info("GDELT chunk done: %s", log_entry)

        chunks_done += 1
        cursor_end = chunk_start
        if cursor_end > start_utc and (max_chunks is None or chunks_done < max_chunks):
            delay = sleep_seconds + (random.uniform(0.0, jitter_seconds) if jitter_seconds > 0 else 0.0)
            if delay > 0:
                sleep_fn(delay)

    completed_all = cursor_end <= start_utc
    final_status = "success" if completed_all else "partial"
    if not dry_run:
        run = IngestionRun(
            pipeline_name="news_backfill",
            source="gdelt_v2",
            status=final_status,
            records_fetched=total_inserted + total_skipped,
            records_inserted=total_inserted,
            records_skipped=total_skipped,
            error_message=None if completed_all else f"Stopped early (max_chunks={max_chunks}) at {cursor_end.isoformat()}",
            finished_at=datetime.now(timezone.utc),
        )
        db.add(run)
        db.commit()

    return {
        "status": final_status,
        "chunks_done": chunks_done,
        "inserted": total_inserted,
        "skipped": total_skipped,
        "resumable_from": cursor_end.isoformat(),
        "chunks": chunk_logs,
        "error": None,
    }


if __name__ == "__main__":
    from backend.app.db.session import SessionLocal

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Resumable backward GDELT news backfill.")
    parser.add_argument("--start-date", default="2022-11-07", help="Oldest UTC date (YYYY-MM-DD).")
    parser.add_argument("--end-date", default=None, help="Newest UTC date (YYYY-MM-DD, default now).")
    parser.add_argument("--chunk-days", type=int, default=7, help="Days per GDELT chunk.")
    parser.add_argument("--max-chunks", type=int, default=None, help="Stop after N chunks.")
    parser.add_argument("--dry-run", action="store_true", help="Plan chunks without HTTP or DB writes.")
    args = parser.parse_args()

    s_dt = datetime.fromisoformat(args.start_date).replace(tzinfo=timezone.utc)
    e_dt = (
        datetime.fromisoformat(args.end_date).replace(tzinfo=timezone.utc)
        if args.end_date
        else datetime.now(timezone.utc)
    )
    with SessionLocal() as session:
        summary = backfill_gdelt_news(
            session,
            start_dt=s_dt,
            end_dt=e_dt,
            chunk_days=args.chunk_days,
            max_chunks=args.max_chunks,
            dry_run=args.dry_run,
        )
        print(summary)
