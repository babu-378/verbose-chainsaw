"""Phase 4.5 & 4.6 tests: JWT auth, RBAC, watchlists, audit logs, and Redis rate limiting."""
from datetime import datetime, timedelta, timezone
import base64
import json
import logging
import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.config import Settings
from backend.app.core.rate_limit import RateLimiter
from backend.app.core.security import create_access_token, decode_access_token, validate_jwt_secret
from backend.app.db.models import AuditLog, IngestionRun, User
from backend.app.db.session import Base, get_db
from backend.app.main import app, create_app
from backend.app.scripts.create_admin import create_admin_user


class FakeRedisPipeline:
    def __init__(self, store: dict[str, int]):
        self.store = store
        self.ops: list[tuple[str, str]] = []

    def incr(self, key: str):
        self.ops.append(("incr", key))
        return self

    def expire(self, key: str, ttl: int, nx: bool = False):
        self.ops.append(("expire", key))
        return self

    def ttl(self, key: str):
        self.ops.append(("ttl", key))
        return self

    def execute(self):
        results = []
        for op, key in self.ops:
            if op == "incr":
                self.store[key] = self.store.get(key, 0) + 1
                results.append(self.store[key])
            elif op == "expire":
                results.append(True)
            elif op == "ttl":
                results.append(42)
        return results


class FakeRateLimitRedis:
    def __init__(self):
        self.store: dict[str, int] = {}

    def pipeline(self):
        return FakeRedisPipeline(self.store)


class BrokenRateLimitRedis:
    def pipeline(self):
        raise ConnectionError("Redis down")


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


@pytest.fixture()
def client(db_session, monkeypatch):
    fake_rl = RateLimiter(client=FakeRateLimitRedis())
    monkeypatch.setattr("backend.app.core.rate_limit.get_rate_limiter", lambda: fake_rl)
    monkeypatch.setattr(
        "backend.app.core.rate_limit.get_settings",
        lambda: Settings(rate_limit_auth_endpoint_per_min=20),
    )
    app.dependency_overrides[get_db] = lambda: (yield db_session)
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _register_and_login(client: TestClient, email: str, password: str = "StrongPass123!"):
    reg = client.post("/v1/auth/register", json={"email": email, "password": password})
    assert reg.status_code == 201
    login = client.post("/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    return reg.json(), login.json()["access_token"]


def test_register_login_me_and_audit_logs(client: TestClient, db_session):
    reg = client.post("/v1/auth/register", json={"email": "  Alice@Example.COM ", "password": "MySecurePassword123"})
    assert reg.status_code == 201
    body = reg.json()
    assert body["email"] == "alice@example.com"
    assert body["role"] == "user"
    assert "password" not in body and "password_hash" not in body

    # Short password rejected
    short = client.post("/v1/auth/register", json={"email": "bob@example.com", "password": "short"})
    assert short.status_code == 422

    # Duplicate email rejected (case-insensitive)
    dup = client.post("/v1/auth/register", json={"email": "ALICE@example.com", "password": "AnotherPassword123"})
    assert dup.status_code == 409

    # Login happy path
    login = client.post("/v1/auth/login", json={"email": "ALICE@example.com", "password": "MySecurePassword123"})
    assert login.status_code == 200
    token = login.json()["access_token"]
    assert login.json()["token_type"] == "bearer"

    me = client.get("/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"
    assert "password_hash" not in me.json()

    # Wrong password vs wrong email return identical generic error (no enumeration)
    bad_pw = client.post("/v1/auth/login", json={"email": "alice@example.com", "password": "WrongPassword123"})
    bad_email = client.post("/v1/auth/login", json={"email": "nobody@example.com", "password": "WrongPassword123"})
    assert bad_pw.status_code == 401
    assert bad_email.status_code == 401
    assert bad_pw.json()["detail"] == bad_email.json()["detail"]

    events = [a.event_type for a in db_session.query(AuditLog).all()]
    assert "auth.register" in events
    assert "auth.login_success" in events
    assert events.count("auth.login_failed") == 2


def test_jwt_rejects_expired_tampered_and_alg_none(client: TestClient, db_session):
    user_info, valid_token = _register_and_login(client, "jwtcheck@example.com")
    cfg = Settings()

    # Expired token
    expired_payload = {
        "sub": str(user_info["id"]),
        "role": "user",
        "iat": int((datetime.now(timezone.utc) - timedelta(minutes=60)).timestamp()),
        "exp": int((datetime.now(timezone.utc) - timedelta(minutes=5)).timestamp()),
    }
    expired_tok = jwt.encode(expired_payload, cfg.jwt_secret_key, algorithm="HS256")
    assert client.get("/v1/auth/me", headers={"Authorization": f"Bearer {expired_tok}"}).status_code == 401

    # Tampered token signature
    parts = valid_token.split(".")
    tampered_tok = f"{parts[0]}.{parts[1]}.tampered_sig"
    assert client.get("/v1/auth/me", headers={"Authorization": f"Bearer {tampered_tok}"}).status_code == 401

    # alg="none" unsigned token
    hdr_b64 = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).decode().rstrip("=")
    pl_b64 = base64.urlsafe_b64encode(
        json.dumps(
            {
                "sub": str(user_info["id"]),
                "role": "admin",
                "iat": int(datetime.now(timezone.utc).timestamp()),
                "exp": int((datetime.now(timezone.utc) + timedelta(minutes=15)).timestamp()),
            }
        ).encode()
    ).decode().rstrip("=")
    none_tok = f"{hdr_b64}.{pl_b64}."
    with pytest.raises(jwt.InvalidAlgorithmError):
        decode_access_token(none_tok, settings=cfg)
    assert client.get("/v1/auth/me", headers={"Authorization": f"Bearer {none_tok}"}).status_code == 401


def test_watchlist_isolation_between_users(client: TestClient):
    _, tok_a = _register_and_login(client, "usera@example.com")
    _, tok_b = _register_and_login(client, "userb@example.com")

    # Unauthenticated rejected
    assert client.get("/v1/watchlists").status_code == 401

    create_a = client.post(
        "/v1/watchlists",
        json={"item_type": "asset", "item_key": "BTC-USDT", "label": "Bitcoin Core"},
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert create_a.status_code == 201
    item_a_id = create_a.json()["id"]

    # User B sees empty list and cannot delete User A's item
    assert client.get("/v1/watchlists", headers={"Authorization": f"Bearer {tok_b}"}).json()["items"] == []
    assert client.delete(f"/v1/watchlists/{item_a_id}", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 404

    # User A sees and can delete own item
    list_a = client.get("/v1/watchlists", headers={"Authorization": f"Bearer {tok_a}"}).json()["items"]
    assert len(list_a) == 1
    assert client.delete(f"/v1/watchlists/{item_a_id}", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 204
    assert client.get("/v1/watchlists", headers={"Authorization": f"Bearer {tok_a}"}).json()["items"] == []


def test_admin_rbac_and_cli_provisioning(client: TestClient, db_session):
    db_session.add(IngestionRun(pipeline_name="market", source="binance_public", status="success"))
    db_session.commit()

    # No token -> 401
    assert client.get("/v1/admin/ingestion-runs").status_code == 401
    assert client.get("/v1/admin/audit-logs").status_code == 401

    # Normal user -> 403
    _, user_tok = _register_and_login(client, "normal@example.com")
    assert client.get("/v1/admin/ingestion-runs", headers={"Authorization": f"Bearer {user_tok}"}).status_code == 403
    assert client.get("/v1/admin/audit-logs", headers={"Authorization": f"Bearer {user_tok}"}).status_code == 403

    # CLI provisions admin -> 200 paginated
    admin_user = create_admin_user(db_session, "admin@example.com", "AdminPass12345")
    assert admin_user.role == "admin"
    admin_tok = client.post("/v1/auth/login", json={"email": "admin@example.com", "password": "AdminPass12345"}).json()["access_token"]

    runs_resp = client.get("/v1/admin/ingestion-runs?limit=10&offset=0", headers={"Authorization": f"Bearer {admin_tok}"})
    assert runs_resp.status_code == 200
    assert runs_resp.json()["total"] == 1

    logs_resp = client.get("/v1/admin/audit-logs?limit=10&offset=0", headers={"Authorization": f"Bearer {admin_tok}"})
    assert logs_resp.status_code == 200
    assert logs_resp.json()["total"] >= 2


def test_rate_limiting_429_retry_after_and_redis_fail_open(db_session, monkeypatch, caplog):
    fake_redis = FakeRateLimitRedis()
    fake_rl = RateLimiter(client=fake_redis)
    monkeypatch.setattr("backend.app.core.rate_limit.get_rate_limiter", lambda: fake_rl)
    monkeypatch.setattr(
        "backend.app.core.rate_limit.get_settings",
        lambda: Settings(
            rate_limit_public_per_min=3,
            rate_limit_auth_per_min=4,
            rate_limit_auth_endpoint_per_min=2,
            trusted_proxy=False,
        ),
    )
    app.dependency_overrides[get_db] = lambda: (yield db_session)
    try:
        tc = TestClient(app)

        # /docs and /openapi.json are exempt from rate limits
        for _ in range(5):
            assert tc.get("/openapi.json").status_code == 200

        # Public limit (3/min) + verify X-Forwarded-For is ignored when TRUSTED_PROXY=False
        for i in range(3):
            r = tc.get("/v1/health", headers={"X-Forwarded-For": f"1.2.3.{i}"})
            assert r.status_code == 200
        blocked = tc.get("/v1/health", headers={"X-Forwarded-For": "9.9.9.9"})
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
        assert any(":rl:ip:" in k for k in fake_redis.store)

        # Strict auth endpoint limit (2/min)
        for _ in range(2):
            r = tc.post("/v1/auth/login", json={"email": "x@example.com", "password": "Password123!"})
            assert r.status_code == 401
        auth_429 = tc.post("/v1/auth/login", json={"email": "x@example.com", "password": "Password123!"})
        assert auth_429.status_code == 429
        assert "Retry-After" in auth_429.headers

        # Authenticated user uses per-user bucket (4/min), separate from IP bucket
        u = User(email="rluser@example.com", password_hash="unused", role="user", is_active=True)
        db_session.add(u)
        db_session.commit()
        tok = create_access_token(u.id, u.role)
        for _ in range(4):
            assert tc.get("/v1/health", headers={"Authorization": f"Bearer {tok}"}).status_code == 200
        assert tc.get("/v1/health", headers={"Authorization": f"Bearer {tok}"}).status_code == 429
        assert any(f":rl:user:{u.id}:" in k for k in fake_redis.store)

        # Redis down -> general endpoint fails open with warning, login uses in-process fallback
        broken_rl = RateLimiter(client=BrokenRateLimitRedis())
        monkeypatch.setattr("backend.app.core.rate_limit.get_rate_limiter", lambda: broken_rl)
        with caplog.at_level(logging.WARNING):
            ok = tc.get("/v1/health")
        assert ok.status_code == 200
        assert "Redis rate limiter unavailable" in caplog.text

        assert tc.post("/v1/auth/login", json={"email": "x@example.com", "password": "Password123!"}).status_code == 401
        assert tc.post("/v1/auth/login", json={"email": "x@example.com", "password": "Password123!"}).status_code == 401
        assert tc.post("/v1/auth/login", json={"email": "x@example.com", "password": "Password123!"}).status_code == 429
    finally:
        app.dependency_overrides.clear()


def test_secret_validation_startup_check(caplog):
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        create_app(Settings(environment="production", jwt_secret_key="CHANGE_ME_DEV_ONLY_SECRET"))
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        create_app(Settings(environment="staging", jwt_secret_key="too_short_secret"))

    # Valid >=32 char non-placeholder secret starts cleanly in production
    prod_app = create_app(Settings(environment="production", jwt_secret_key="a" * 32))
    assert prod_app is not None
    # Development logs loud warning when using default placeholder secret
    with caplog.at_level(logging.WARNING):
        validate_jwt_secret(Settings(environment="development", jwt_secret_key="CHANGE_ME_DEV_ONLY_SECRET"))
    assert "SECURITY WARNING" in caplog.text


def test_inactive_user_and_constant_time_dummy_verify(client: TestClient, db_session, monkeypatch):
    from backend.app.api.v1 import auth as auth_mod

    _, token = _register_and_login(client, "inactive@example.com", "StrongPass123!")

    # Spy on verify_password to confirm Argon2 runs even when email does not exist
    calls = []
    orig_verify = auth_mod.verify_password

    def tracked_verify(plain, hashed):
        calls.append(hashed)
        return orig_verify(plain, hashed)

    monkeypatch.setattr(auth_mod, "verify_password", tracked_verify)

    miss = client.post("/v1/auth/login", json={"email": "missing@example.com", "password": "StrongPass123!"})
    assert miss.status_code == 401
    assert len(calls) == 1
    assert calls[0] == auth_mod.DUMMY_PASSWORD_HASH

    # Deactivate user -> login rejected with same generic detail & existing token rejected
    user = db_session.query(User).filter_by(email="inactive@example.com").one()
    user.is_active = False
    db_session.commit()

    inact_login = client.post("/v1/auth/login", json={"email": "inactive@example.com", "password": "StrongPass123!"})
    assert inact_login.status_code == 401
    assert inact_login.json()["detail"] == miss.json()["detail"]
    assert len(calls) == 2

    assert client.get("/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert client.get("/v1/watchlists", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_trusted_proxy_xff_and_auth_db_down_503(db_session, monkeypatch):
    from sqlalchemy.exc import OperationalError

    fake_redis = FakeRateLimitRedis()
    fake_rl = RateLimiter(client=fake_redis)
    monkeypatch.setattr("backend.app.core.rate_limit.get_rate_limiter", lambda: fake_rl)
    monkeypatch.setattr(
        "backend.app.core.rate_limit.get_settings",
        lambda: Settings(rate_limit_public_per_min=2, trusted_proxy=True),
    )

    class _DownDB:
        def get(self, *args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("postgres down"))

    tok = create_access_token(1, "user")

    # Trusted proxy separates buckets by first X-Forwarded-For IP
    app.dependency_overrides[get_db] = lambda: (yield db_session)
    try:
        tc = TestClient(app)
        for _ in range(2):
            assert tc.get("/v1/health", headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}).status_code == 200
        assert tc.get("/v1/health", headers={"X-Forwarded-For": "203.0.113.10"}).status_code == 429
        # Different client IP behind trusted proxy is NOT blocked
        assert tc.get("/v1/health", headers={"X-Forwarded-For": "203.0.113.11"}).status_code == 200
        assert any(":rl:ip:203.0.113.10:" in k for k in fake_redis.store)
        assert any(":rl:ip:203.0.113.11:" in k for k in fake_redis.store)
    finally:
        app.dependency_overrides.clear()

    # DB-down returns 503 on authenticated routes via security.get_current_user
    app.dependency_overrides[get_db] = lambda: (yield _DownDB())
    try:
        tc = TestClient(app)
        me_resp = tc.get("/v1/auth/me", headers={"Authorization": f"Bearer {tok}"})
        wl_resp = tc.get("/v1/watchlists", headers={"Authorization": f"Bearer {tok}"})
        assert me_resp.status_code == 503
        assert wl_resp.status_code == 503
    finally:
        app.dependency_overrides.clear()
