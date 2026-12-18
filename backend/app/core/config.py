"""Application configuration loaded from environment variables."""
from functools import lru_cache
from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_ENV = str(Path(__file__).resolve().parents[3] / ".env")


class Settings(BaseSettings):
    """Central settings for CryptoIntel backend and workers."""

    app_name: str = "CryptoIntel API"
    app_version: str = "1.0.0"
    environment: str = "development"

    # Database (defaults to local SQLite for zero-config dev/test; override with PostgreSQL in .env)
    database_url: str = "sqlite:///./cryptointel_dev.db"

    # Redis / Celery (cache uses db 0; Celery broker/backend use separate db 1)
    redis_url: str = "redis://localhost:6379/0"
    redis_socket_timeout: float = 1.0
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/1"
    celery_market_interval_seconds: int = 1800
    celery_news_interval_seconds: int = 900
    celery_onchain_interval_seconds: int = 600
    celery_features_cron_hour: int = 0
    celery_features_cron_minute: int = 5
    celery_forecast_cron_hour: int = 0
    celery_forecast_cron_minute: int = 10

    # Cache & data freshness
    primary_symbol: str = "BTC-USDT"
    market_stale_max_days: int = 2
    news_stale_max_hours: int = 48
    risk_fresh_max_minutes: int = 15
    cache_key_prefix: str = "cryptointel:v1"
    cache_ttl_market: int = 120
    cache_ttl_forecast: int = 900
    cache_ttl_sentiment: int = 300
    cache_ttl_risk: int = 60

    # Security (override via environment in production; never commit real secrets)
    jwt_secret_key: str = "CHANGE_ME_DEV_ONLY_SECRET"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    cors_allowed_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # Rate limiting & proxy trust
    rate_limit_public_per_min: int = 60
    rate_limit_auth_per_min: int = 120
    rate_limit_auth_endpoint_per_min: int = 5
    trusted_proxy: bool = False

    @field_validator("cors_allowed_origins")
    @classmethod
    def _reject_wildcard_cors(cls, v: str) -> str:
        origins = [o.strip() for o in v.split(",") if o.strip()]
        if "*" in origins:
            raise ValueError("Wildcard '*' is not allowed in cors_allowed_origins")
        return ",".join(origins)

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    # Data provider endpoints
    binance_klines_url: str = "https://data-api.binance.vision/api/v3/klines"
    coinbase_candles_url: str = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    coindesk_rss_url: str = "https://www.coindesk.com/arc/outboundfeeds/rss/"
    gdelt_doc_api_url: str = "https://api.gdeltproject.org/api/v2/doc/doc"
    coinmetrics_url: str = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    mempool_recent_url: str = "https://mempool.space/api/mempool/recent"
    mempool_stats_url: str = "https://mempool.space/api/mempool"
    mempool_blocks_url: str = "https://mempool.space/api/v1/blocks"
    blockstream_recent_url: str = "https://blockstream.info/api/mempool/recent"
    blockstream_stats_url: str = "https://blockstream.info/api/mempool"

    model_config = SettingsConfigDict(env_file=(".env", _ROOT_ENV), env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
