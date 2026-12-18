"""DEPRECATED: Lightweight scheduled mempool snapshot runner (Phase 1 pre-Celery).

Superseded by `backend.app.workers.celery_app` (`ingest_onchain` + Celery Beat).
Kept for backward compatibility only; prefer running Celery worker + Beat per `docs/RUNNING.md`.
"""
from __future__ import annotations

import argparse
import logging
import time
import warnings

from backend.app.db.session import SessionLocal
from ml.ingestion.onchain import ingest_onchain_snapshot

logger = logging.getLogger(__name__)


def run_scheduler(interval_seconds: int = 300, max_runs: int | None = None) -> list[dict]:
    """Collect mempool snapshots on a fixed interval (deprecated in favor of Celery Beat)."""
    warnings.warn(
        "mempool_scheduler is deprecated; use Celery Beat (`backend.app.workers.celery_app`) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    results: list[dict] = []
    count = 0
    while max_runs is None or count < max_runs:
        with SessionLocal() as db:
            run = ingest_onchain_snapshot(db)
            summary = {
                "run": count + 1,
                "status": run.status,
                "inserted": run.records_inserted,
                "error": run.error_message,
            }
            results.append(summary)
            logger.info("Mempool snapshot: %s", summary)
        count += 1
        if max_runs is not None and count >= max_runs:
            break
        time.sleep(interval_seconds)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Schedule regular mempool snapshots.")
    parser.add_argument("--interval", type=int, default=300, help="Seconds between snapshots.")
    parser.add_argument("--max-runs", type=int, default=1, help="Number of snapshots to run (default 1).")
    args = parser.parse_args()
    for r in run_scheduler(interval_seconds=args.interval, max_runs=args.max_runs):
        print(r)
