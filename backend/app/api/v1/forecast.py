"""Price forecasting endpoint."""
from fastapi import APIRouter, Query

from backend import data, models
from backend.app.api.v1.common import FORECAST_NOTE, safe

router = APIRouter(tags=["forecast"])


@router.get("/forecast")
def forecast(days: int = Query(1, ge=1, le=7)):
    def run():
        c, s, src, _ = data.fetch_market_with_fallback()
        res = models.forecast([x[4] for x in c], [x[5] for x in c], days)
        res["disclaimer"] = FORECAST_NOTE
        res["source"] = src
        return res, s, "market"

    return safe(run)
