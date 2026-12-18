"""Celery application and Beat schedule for CryptoIntel background tasks."""
from __future__ import annotations

from celery import Celery
from celery.schedules import crontab

from backend.app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "cryptointel",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["backend.app.workers.tasks"],
)

celery_app.conf.update(
    timezone="UTC",
    enable_utc=True,
    task_soft_time_limit=60,
    task_time_limit=90,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    broker_transport_options={"socket_connect_timeout": 1.0, "socket_timeout": 1.0},
    result_backend_transport_options={"socket_connect_timeout": 1.0, "socket_timeout": 1.0},
    beat_schedule={
        "ingest-market-every-30m": {
            "task": "backend.app.workers.tasks.ingest_market",
            "schedule": settings.celery_market_interval_seconds,
        },
        "ingest-news-every-15m": {
            "task": "backend.app.workers.tasks.ingest_news",
            "schedule": settings.celery_news_interval_seconds,
        },
        "ingest-onchain-every-10m": {
            "task": "backend.app.workers.tasks.ingest_onchain",
            "schedule": settings.celery_onchain_interval_seconds,
        },
        "materialize-features-daily": {
            "task": "backend.app.workers.tasks.materialize_features",
            "schedule": crontab(
                hour=settings.celery_features_cron_hour,
                minute=settings.celery_features_cron_minute,
            ),
        },
        "refresh-forecast-daily": {
            "task": "backend.app.workers.tasks.refresh_forecast",
            "schedule": crontab(
                hour=settings.celery_forecast_cron_hour,
                minute=settings.celery_forecast_cron_minute,
            ),
        },
    },
)

# Standard Celery module attributes for `celery -A backend.app.workers.celery_app`
app = celery_app
celery = celery_app
