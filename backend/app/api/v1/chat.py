"""AI Chatbot endpoint with security guardrails and rate limiting."""
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.v1.common import run_service
from backend.app.db.session import get_db
from backend.app.services.chat_service import process_chat_query

router = APIRouter(prefix="/ai", tags=["ai-chat"])


class ChatRequest(BaseModel):
    message: str = Field(..., description="User query message")
    history: list[dict[str, str]] | None = Field(None, description="Recent chat history turns")


@router.post("/chat")
def ai_chat(payload: ChatRequest, request: Request, db: Session = Depends(get_db)):
    """Process secure conversational AI query with guardrails and rate limiting."""
    client_ip = request.client.host if request.client else "127.0.0.1"
    if request.headers.get("x-forwarded-for"):
        client_ip = request.headers.get("x-forwarded-for").split(",")[0].strip()

    return run_service(lambda: process_chat_query(db, payload.message, payload.history, client_ip=client_ip))
