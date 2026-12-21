"""Phase 4.7 tests: Celery configuration, idempotent tasks, failure handling, and admin refresh."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend import data as market_data
from backend.app.core.cache import RedisCache
from backend.app.core.config import Settings
from backend.app.core.rate_limit import RateLimiter
from backend.app.core.security import create_access_token
from backend.app.db.models import (
    AnomalyAlert,
    AuditLog,
    IngestionRun,
    MarketCandle,
    MarketFeature,
    NewsItem,
    OnchainSnapshot,
    PredictionRecord,
    User,
)
from backend.app.db.session import Base, get_db
from backend.app.main import app
from backend.app.workers.celery_app import celery_app
from backend.app.workers.tasks import (
    REFRESH_TASKS,
    execute_anomaly_detection,
    execute_ingest_market,
    execute_ingest_news,
    execute_ingest_onchain,
    execute_materialize_features,
    execute_refresh_forecast,
)
from ml.ingestion import market as market_ingestion
from ml.ingestion import news as news_ingestion
from ml.ingestion import onchain as onchain_ingestion


class _NoCache(RedisCache):
    def get_json(self, key: str):
        return None

    def set_json(self, key: str, value: dict, ttl: int):
        return False


class _FakeRLRedis:
    def __init__(self):
        self.store: dict[str, int] = {}

    def pipeline(self):
        store = self.store

        class _Pipe:
            def __init__(self):
                self.ops = []

            def incr(self, k):
                self.ops.append(("incr", k))
                return self

            def expire(self, k, t, nx=False):
                self.ops.append(("expire", k))
                return self

            def ttl(self, k):
                self.ops.append(("ttl", k))
                return self

            def execute(self):
                out = []
                for op, k in self.ops:
                    if op == "incr":
                        store[k] = store.get(k, 0) + 1
                        out.append(store[k])
                    elif op == "expire":
                        out.append(True)
                    else:
                        out.append(60)
                return out

        return _Pipe()


@pytest.fixture()
def db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    with Session() as session:
        yield session


def test_celery_schedule_and_broker_config():
    cfg = Settings()
    assert cfg.celery_broker_url.endswith("/1")
    assert cfg.celery_result_backend.endswith("/1")
    assert cfg.celery_broker_url != cfg.redis_url

    assert celery_app.conf.task_soft_time_limit == 60
    assert celery_app.conf.task_time_limit == 90

    sched = celery_app.conf.beat_schedule
    expected = {
        "ingest-market-every-30m": "backend.app.workers.tasks.ingest_market",
        "ingest-news-every-15m": "backend.app.workers.tasks.ingest_news",
        "ingest-onchain-every-10m": "backend.app.workers.tasks.ingest_onchain",
        "materialize-features-daily": "backend.app.workers.tasks.materialize_features",
        "refresh-forecast-daily": "backend.app.workers.tasks.refresh_forecast",
    }
    for name, task_path in expected.items():
        assert name in sched
        assert sched[name]["task"] == task_path


def test_tasks_idempotent_and_eager_mode(db_session, monkeypatch):
    rng = np.random.default_rng(5)
    n = 130
    closes = 43000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))
    end_day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    start_day = end_day - timedelta(days=n - 1)
    candles = [
        {
            "timestamp": start_day + timedelta(days=i),
            "open": float(closes[i] * 0.995),
            "high": float(closes[i] * 1.015),
            "low": float(closes[i] * 0.985),
            "close": float(closes[i]),
            "volume": float(1000.0 + i),
        }
        for i in range(n)
    ]
    monkeypatch.setattr(market_ingestion, "fetch_binance_candles", lambda **kw: candles)
    monkeypatch.setattr(
        news_ingestion,
        "fetch_coindesk_rss",
        lambda: [
            {
                "source": "coindesk_rss",
                "publisher": "CoinDesk",
                "title": "Bitcoin rises steadily",
                "url": "https://example.com/btc-rises",
                "published_at": end_day,
            }
        ],
    )
    monkeypatch.setattr(news_ingestion, "fetch_gdelt_news", lambda: [])
    monkeypatch.setattr(
        onchain_ingestion,
        "fetch_mempool_snapshot",
        lambda: (
            {
                "source": "blockstream_esplora",
                "timestamp": datetime.now(timezone.utc),
                "mempool_tx_count": 90000,
                "mempool_vsize": 30000000,
                "avg_fee_rate": 9.0,
                "median_fee_rate": 6.0,
                "total_value_btc": 500.0,
                "sample_size": 10,
            },
            None,
        ),
    )
    txs = [
        {"txid": f"txid_{i:04d}", "value": 1000 * (i + 1), "fee": 500 + i * 25, "vsize": 200}
        for i in range(10)
    ]
    monkeypatch.setattr(
        market_data,
        "fetch_chain_with_fallback",
        lambda ttl=60: (txs, datetime.now(timezone.utc).isoformat(), market_data.SOURCES["chain_fallback"], False, None),
    )
    monkeypatch.setattr("backend.app.workers.tasks.get_cache", lambda: _NoCache())

    # Run twice -> must remain idempotent
    r_mkt_1 = execute_ingest_market(db_session)
    r_mkt_2 = execute_ingest_market(db_session)
    assert r_mkt_1["status"] == "success" and r_mkt_1["inserted"] == n
    assert r_mkt_2["status"] == "success" and r_mkt_2["inserted"] == 0
    assert db_session.query(MarketCandle).count() == n
    assert db_session.query(MarketFeature).count() == n

    r_news_1 = execute_ingest_news(db_session)
    r_news_2 = execute_ingest_news(db_session)
    assert r_news_1["inserted"] == 1 and r_news_2["inserted"] == 0
    assert db_session.query(NewsItem).count() == 1

    r_chain_1 = execute_ingest_onchain(db_session)
    r_chain_2 = execute_ingest_onchain(db_session)
    assert r_chain_1["status"] == "success"
    assert r_chain_1["anomaly_detection"]["inserted"] == 8
    assert r_chain_2["anomaly_detection"]["inserted"] == 0
    assert db_session.query(OnchainSnapshot).count() == 2
    assert db_session.query(AnomalyAlert).count() == 8

    r_fc_1 = execute_refresh_forecast(db_session)
    r_fc_2 = execute_refresh_forecast(db_session)
    assert r_fc_1["status"] == "success" and r_fc_1["inserted"] == 2
    assert r_fc_2["status"] == "success" and r_fc_2["inserted"] == 0
    assert db_session.query(PredictionRecord).count() == 2

    # Eager Celery task dispatch without running broker
    monkeypatch.setattr("backend.app.workers.tasks.SessionLocal", lambda: db_session)
    old_eager = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    try:
        res = REFRESH_TASKS["materialize_features"].apply_async().get()
        assert res["status"] == "success"
    finally:
        celery_app.conf.task_always_eager = old_eager


def test_task_external_failures_record_status_without_raising(db_session, monkeypatch):
    monkeypatch.setattr(market_ingestion, "fetch_binance_candles", lambda **kw: (_ for _ in ()).throw(TimeoutError("binance down")))
    monkeypatch.setattr(market_ingestion, "fetch_coinbase_candles", lambda **kw: (_ for _ in ()).throw(TimeoutError("coinbase down")))
    res_mkt = execute_ingest_market(db_session)
    assert res_mkt["status"] == "failed"

    monkeypatch.setattr(news_ingestion, "fetch_coindesk_rss", lambda: [{"source": "coindesk_rss", "publisher": "CoinDesk", "title": "Only RSS", "url": "https://example.com/1", "published_at": datetime.now(timezone.utc)}])
    monkeypatch.setattr(news_ingestion, "fetch_gdelt_news", lambda: (_ for _ in ()).throw(TimeoutError("gdelt timeout")))
    res_news = execute_ingest_news(db_session)
    assert res_news["status"] == "partial"

    monkeypatch.setattr(onchain_ingestion, "fetch_mempool_snapshot", lambda: (_ for _ in ()).throw(RuntimeError("all down")))
    res_chain = execute_ingest_onchain(db_session)
    assert res_chain["status"] == "failed"

    monkeypatch.setattr(market_data, "fetch_chain_with_fallback", lambda ttl=60: (None, datetime.now(timezone.utc).isoformat(), "db", True, {"sample_size": 0}))
    res_anom = execute_anomaly_detection(db_session)
    assert res_anom["status"] == "partial"
    assert db_session.query(IngestionRun).count() >= 4


def test_admin_refresh_endpoint_auth_whitelist_and_audit(db_session, monkeypatch):
    fake_rl = RateLimiter(client=_FakeRLRedis())
    monkeypatch.setattr("backend.app.core.rate_limit.get_rate_limiter", lambda: fake_rl)

    normal_user = User(email="user@example.com", password_hash="x", role="user", is_active=True)
    admin_user = User(email="admin@example.com", password_hash="x", role="admin", is_active=True)
    db_session.add_all([normal_user, admin_user])
    db_session.commit()

    user_tok = create_access_token(normal_user.id, "user")
    admin_tok = create_access_token(admin_user.id, "admin")

    enqueued = []
    monkeypatch.setattr(
        REFRESH_TASKS["ingest_onchain"],
        "apply_async",
        lambda *a, **kw: enqueued.append("ingest_onchain") or SimpleNamespace(id="mock-task-id-123"),
    )

    app.dependency_overrides[get_db] = lambda: (yield db_session)
    try:
        tc = TestClient(app)
        # 401 without token
        assert tc.post("/v1/admin/refresh/ingest_onchain").status_code == 401
        # 403 for non-admin
        assert tc.post("/v1/admin/refresh/ingest_onchain", headers={"Authorization": f"Bearer {user_tok}"}).status_code == 403
        # 400 for non-whitelisted task
        assert tc.post("/v1/admin/refresh/not_a_real_task", headers={"Authorization": f"Bearer {admin_tok}"}).status_code == 400

        # 202 for whitelisted task
        resp = tc.post("/v1/admin/refresh/ingest_onchain", headers={"Authorization": f"Bearer {admin_tok}"})
        assert resp.status_code == 202
        assert resp.json() == {"status": "accepted", "task_name": "ingest_onchain", "task_id": "mock-task-id-123"}
        assert enqueued == ["ingest_onchain"]

        audit = db_session.query(AuditLog).filter_by(event_type="admin.trigger_refresh").one()
        assert audit.actor_id == admin_user.id
        assert audit.resource == "task:ingest_onchain"

        # 503 when Celery broker is down
        monkeypatch.setattr(
            REFRESH_TASKS["ingest_onchain"],
            "apply_async",
            lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("redis broker down")),
        )
        down_resp = tc.post("/v1/admin/refresh/ingest_onchain", headers={"Authorization": f"Bearer {admin_tok}"})
        assert down_resp.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_ingest_onchain_reuses_fetched_txs_without_duplicate_http_call(db_session, monkeypatch):
    txs = [{"txid": f"single_call_{i}", "value": 1000 * (i + 1), "fee": 500 + i * 20, "vsize": 200} for i in range(10)]
    calls = []

    def fake_get_capped(url, timeout=(3, 5), max_wall=4.5):
        calls.append(url)
        if url.endswith("/recent"):
            return SimpleNamespace(json=lambda: txs)
        return SimpleNamespace(json=lambda: {"count": 1000, "vsize": 500000})

    monkeypatch.setattr(onchain_ingestion, "_get_capped", fake_get_capped)
    monkeypatch.setattr(
        market_data,
        "fetch_chain_with_fallback",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Duplicate fetch_chain_with_fallback must not be called")),
    )

    res = execute_ingest_onchain(db_session)
    assert res["status"] == "success"
    assert res["anomaly_detection"]["inserted"] == 8
    assert len(calls) == 2  # exactly 1 /recent + 1 /mempool stats call


def test_celery_retries_transient_infra_errors_but_not_partial_runs(db_session, monkeypatch):
    from sqlalchemy.exc import OperationalError
    from backend.app.workers.tasks import ingest_news, ingest_onchain

    # 1. Transient DB OperationalError -> invokes self.retry with backoff & max_retries=2
    class BrokenSessionCtx:
        def __enter__(self):
            raise OperationalError("SELECT 1", {}, Exception("db down"))

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("backend.app.workers.tasks.SessionLocal", lambda: BrokenSessionCtx())
    retry_calls = []

    def fake_retry(exc=None, countdown=None, **kw):
        retry_calls.append((type(exc).__name__, countdown))
        raise RuntimeError("retried")

    monkeypatch.setattr(ingest_onchain, "retry", fake_retry)
    assert ingest_onchain.max_retries == 2
    with pytest.raises(RuntimeError, match="retried"):
        ingest_onchain.run()
    assert retry_calls == [("OperationalError", 15)]

    # 2. External partial failure (e.g., GDELT down, CoinDesk ok) -> NO retry, recorded partial
    monkeypatch.setattr("backend.app.workers.tasks.SessionLocal", lambda: db_session)
    monkeypatch.setattr(
        news_ingestion,
        "fetch_coindesk_rss",
        lambda: [{"source": "coindesk_rss", "publisher": "CoinDesk", "title": "RSS ok", "url": "https://example.com/rss", "published_at": datetime.now(timezone.utc)}],
    )
    monkeypatch.setattr(news_ingestion, "fetch_gdelt_news", lambda: (_ for _ in ()).throw(TimeoutError("gdelt down")))
    retry_calls.clear()
    res_partial = ingest_news.run()
    assert res_partial["status"] == "partial"
    assert retry_calls == []
