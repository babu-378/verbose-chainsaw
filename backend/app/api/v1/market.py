"""Market overview endpoint."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.v1.common import run_service
from backend.app.db.session import get_db
from backend.app.services.market_service import get_market_overview

router = APIRouter(tags=["market"])


@router.get("/market")
def market(db: Session = Depends(get_db)):
    return run_service(lambda: get_market_overview(db))
