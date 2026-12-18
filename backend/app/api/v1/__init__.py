"""Version 1 API router aggregation."""
from fastapi import APIRouter

from backend.app.api.v1.admin import router as admin_router
from backend.app.api.v1.auth import router as auth_router
from backend.app.api.v1.forecast import router as forecast_router
from backend.app.api.v1.health import router as health_router
from backend.app.api.v1.market import router as market_router
from backend.app.api.v1.risk import router as risk_router
from backend.app.api.v1.sentiment import router as sentiment_router
from backend.app.api.v1.watchlists import router as watchlists_router

router = APIRouter(prefix="/v1")
router.include_router(health_router)
router.include_router(market_router)
router.include_router(forecast_router)
router.include_router(sentiment_router)
router.include_router(risk_router)
router.include_router(auth_router)
router.include_router(watchlists_router)
router.include_router(admin_router)
