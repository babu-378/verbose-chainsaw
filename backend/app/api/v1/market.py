"""Market overview and live ticker endpoints."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.v1.common import run_service
from backend.app.db.session import get_db
from backend.app.services.market_service import get_market_overview
from backend.data import fetch_live_ticker

router = APIRouter(tags=["market"])


@router.get("/market")
def market(db: Session = Depends(get_db)):
    return run_service(lambda: get_market_overview(db))


@router.get("/market/ticker")
def market_ticker():
    """Get live 24h ticker for BTC and ETH."""
    return run_service(lambda: fetch_live_ticker(ttl=30)[0])
