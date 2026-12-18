"""On-chain mempool anomaly screening endpoint."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.v1.common import run_service
from backend.app.db.session import get_db
from backend.app.services.risk_service import get_risk

router = APIRouter(tags=["risk"])


@router.get("/risk")
def risk(db: Session = Depends(get_db)):
    return run_service(lambda: get_risk(db))
