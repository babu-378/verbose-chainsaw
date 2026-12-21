"""Authentication endpoints (/v1/auth/register, /v1/auth/login, /v1/auth/me)."""
from __future__ import annotations

import re
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.audit import record_audit_log
from backend.app.core.config import get_settings
from backend.app.core.security import (
    DUMMY_PASSWORD_HASH,
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from backend.app.db.models import User
from backend.app.db.session import get_db

router = APIRouter(prefix="/auth", tags=["auth"])
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthCredentials(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=256)

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, v: str) -> str:
        normalized = v.strip().lower()
        if not _EMAIL_RE.match(normalized):
            raise ValueError("Invalid email address format")
        return normalized


class RegisterRequest(AuthCredentials):
    password: str = Field(..., min_length=10, max_length=256)


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    existing = db.scalars(select(User).where(User.email == payload.email)).first()
    if existing is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email is already registered")

    user = User(
        email=payload.email,
        password_hash=hash_password(payload.password),
        role="user",
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    record_audit_log(db, event_type="auth.register", resource="users", actor_id=user.id, detail="Account created")
    return {
        "id": user.id,
        "email": user.email,
        "role": user.role,
        "is_active": user.is_active,
        "created_at": user.created_at.isoformat(),
    }


@router.post("/login")
def login(payload: AuthCredentials, db: Session = Depends(get_db)):
    user = db.scalars(select(User).where(User.email == payload.email)).first()
    if user is None:
        verify_password(payload.password, DUMMY_PASSWORD_HASH)
        is_valid = False
    else:
        pw_ok = verify_password(payload.password, user.password_hash)
        is_valid = pw_ok and user.is_active

    if not is_valid:
        record_audit_log(
            db,
            event_type="auth.login_failed",
            resource="auth",
            actor_id=user.id if user is not None else None,
            detail="Authentication failed",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    settings = get_settings()
    token = create_access_token(user_id=user.id, role=user.role, settings=settings)
    record_audit_log(db, event_type="auth.login_success", resource="auth", actor_id=user.id, detail="Access token issued")
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": settings.access_token_expire_minutes * 60,
    }


@router.get("/me")
def me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "email": current_user.email,
        "role": current_user.role,
        "is_active": current_user.is_active,
        "created_at": current_user.created_at.isoformat(),
    }
