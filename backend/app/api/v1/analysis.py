"""AI Market Analysis endpoint."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.v1.common import run_service
from backend.app.db.session import get_db
from backend.app.services.analysis_service import get_ai_market_analysis

router = APIRouter(prefix="/ai", tags=["ai-analysis"])


@router.get("/analysis")
def ai_analysis(db: Session = Depends(get_db)):
    """Get AI-powered market analysis combining ticker, Fear & Greed, and multi-horizon forecasts."""
    return run_service(lambda: get_ai_market_analysis(db))
