"""Market overview endpoint."""
from fastapi import APIRouter

from backend import data, models
from backend.app.api.v1.common import safe

router = APIRouter(tags=["market"])


@router.get("/market")
def market():
    def run():
        c, s, src, candle_ts = data.fetch_market_with_fallback()
        close = [x[4] for x in c]
        return (
            {
                "price": close[-1],
                "change": close[-1] / close[-2] - 1,
                "history": close[-90:],
                "volatility": models.volatility(close),
                "candle_timestamp": candle_ts,
                "source": src,
            },
            s,
            "market",
        )

    return safe(run)
