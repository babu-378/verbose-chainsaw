"""FastAPI entrypoint for CryptoIntel: serves saved results from DB/memory, refreshed in background."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from backend.app.api.v1 import router as v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.rate_limit import RateLimitMiddleware
from backend.app.core.security import validate_jwt_secret
from backend.app.db.models import PrecomputedPayload
from backend.app.db.session import SessionLocal, Base, engine

logger = logging.getLogger("uvicorn.error")

SAVED_PATHS = [
    "/v1/market",
    "/v1/market/ticker",
    "/v1/prediction/bitcoin?horizon=1h",
    "/v1/prediction/bitcoin?horizon=24h",
    "/v1/prediction/bitcoin?horizon=7d",
    "/v1/prediction/bitcoin?horizon=30d",
    "/v1/prediction/market",
    "/v1/ai/analysis",
    "/v1/risk",
]
SAVED: dict[str, bytes] = {}


def _load_saved_from_db() -> None:
    try:
        Base.metadata.create_all(bind=engine)
        with SessionLocal() as db:
            rows = db.scalars(db.query(PrecomputedPayload)).all()
            for r in rows:
                if r.cache_key and r.payload:
                    SAVED[r.cache_key] = json.dumps(r.payload).encode("utf-8")
            logger.info("Loaded %d precomputed payloads from database", len(SAVED))
    except Exception as exc:
        logger.warning("Could not load precomputed payloads from db: %s", exc)


def _save_to_db(url: str, body: bytes) -> None:
    try:
        parsed = json.loads(body.decode("utf-8"))
        with SessionLocal() as db:
            bind = db.get_bind()
            dialect_name = bind.dialect.name if bind is not None else "postgresql"
            values = {
                "cache_key": url,
                "payload": parsed,
                "updated_at": datetime.now(timezone.utc),
            }
            if dialect_name == "sqlite":
                stmt = sqlite_insert(PrecomputedPayload).values(**values).on_conflict_do_update(
                    index_elements=["cache_key"],
                    set_={"payload": parsed, "updated_at": values["updated_at"]}
                )
            else:
                stmt = pg_insert(PrecomputedPayload).values(**values).on_conflict_do_update(
                    constraint="precomputed_payloads_cache_key_key",
                    set_={"payload": parsed, "updated_at": values["updated_at"]}
                )
            db.execute(stmt)
            db.commit()
    except Exception as exc:
        logger.warning("Could not persist precomputed payload %s to db: %s", url, exc)


async def refresh(app: FastAPI, url: str) -> None:
    path, _, query = url.partition("?")
    done = asyncio.Event()
    status, body, sent = 500, b"", False
    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await done.wait()
        return {"type": "http.disconnect"}
    async def send(message):
        nonlocal status, body
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            body += message.get("body", b"")
            if not message.get("more_body"):
                done.set()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": query.encode(), "root_path": "", "headers": [(b"host", b"localhost")],
        "client": ("127.0.0.1", 0), "server": ("localhost", 80), "refresh": True,
    }
    await app(scope, receive, send)
    if status == 200:
        SAVED[url] = body
        _save_to_db(url, body)
        logger.info("Saved and persisted %s", url)
    else:
        logger.warning("Refresh %s returned %s", url, status)


async def refresh_loop(app: FastAPI) -> None:
    while True:
        for url in SAVED_PATHS:
            try:
                await refresh(app, url)
            except Exception as exc:
                logger.warning("Refresh %s failed: %s", url, exc)
        await asyncio.sleep(300)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_saved_from_db()
    task = asyncio.create_task(refresh_loop(app))
    yield
    task.cancel()


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = settings_override or get_settings()
    validate_jwt_secret(settings)
    application = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
    application.add_middleware(RateLimitMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_origin_regex=r"^http://(localhost|127\.0\.0.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @application.middleware("http")
    async def serve_saved(request: Request, call_next):
        query = request.url.query
        url = request.url.path + (f"?{query}" if query else "")
        if request.method == "GET" and not request.scope.get("refresh") and url in SAVED:
            return Response(content=SAVED[url], media_type="application/json")
        return await call_next(request)

    application.include_router(v1_router)
    return application


app = create_app()
