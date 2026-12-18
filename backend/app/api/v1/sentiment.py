"""News headline sentiment endpoint."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.v1.common import run_service
from backend.app.db.session import get_db
from backend.app.services.sentiment_service import get_sentiment

router = APIRouter(tags=["sentiment"])


@router.get("/sentiment")
def sentiment(db: Session = Depends(get_db)):
    return run_service(lambda: get_sentiment(db))
