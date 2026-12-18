"""Price forecasting endpoint."""
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.api.v1.common import run_service
from backend.app.db.session import get_db
from backend.app.services.forecast_service import get_forecast

router = APIRouter(tags=["forecast"])


@router.get("/forecast")
def forecast(days: int = Query(1, ge=1, le=7), db: Session = Depends(get_db)):
    return run_service(lambda: get_forecast(db, days=days))
