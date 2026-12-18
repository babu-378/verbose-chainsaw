"""End-to-end Phase 1 data ingestion & feature materialization CLI."""
from __future__ import annotations

import argparse
from backend.app.db.session import SessionLocal
from ml.features.technical import materialize_market_features
from ml.ingestion.market import ingest_market_candles
from ml.ingestion.news import ingest_news_items
from ml.ingestion.onchain import ingest_onchain_snapshot


def run_all(days: int = 365) -> list[dict]:
    with SessionLocal() as db:
        runs = [
            ingest_market_candles(db, days=days, symbol="BTC-USDT", source="binance_public"),
            ingest_news_items(db),
            ingest_onchain_snapshot(db),
            materialize_market_features(db, symbol="BTC-USDT"),
        ]
        return [
            {
                "pipeline": r.pipeline_name,
                "source": r.source,
                "status": r.status,
                "fetched": r.records_fetched,
                "inserted": r.records_inserted,
                "skipped": r.records_skipped,
                "error": r.error_message,
            }
            for r in runs
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CryptoIntel Phase 1 data pipeline.")
    parser.add_argument("--days", type=int, default=365, help="Historical market days to fetch.")
    args = parser.parse_args()
    results = run_all(days=args.days)
    for item in results:
        print(item)
