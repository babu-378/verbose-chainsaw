"""Price and market prediction endpoints."""
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.api.v1.common import run_service
from backend.app.db.session import get_db
from backend.app.services.prediction_service import (
    get_bitcoin_predictions,
    get_market_prediction_dashboard,
)

router = APIRouter(prefix="/prediction", tags=["prediction"])


@router.get("/bitcoin")
def bitcoin_prediction(
    horizon: str = Query("24h", description="Forecast horizon: 1h, 24h, 7d, or 30d"),
    db: Session = Depends(get_db),
):
    """Get multi-horizon Bitcoin price predictions with 80% error range, metrics, and factor breakdown."""
    return run_service(lambda: get_bitcoin_predictions(db, horizon=horizon))


@router.get("/market")
def market_prediction(db: Session = Depends(get_db)):
    """Get overall crypto market prediction dashboard (Bullish/Bearish/Neutral, Fear & Greed, trends)."""
    return run_service(lambda: get_market_prediction_dashboard(db))
