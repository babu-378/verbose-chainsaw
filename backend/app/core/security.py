"""Argon2 password hashing, HS256 JWT tokens, and FastAPI auth dependencies."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.db.models import User
from backend.app.db.session import get_db

_password_hash = PasswordHash.recommended()
_bearer_scheme = HTTPBearer(auto_error=False)
_PLACEHOLDER_PREFIXES = ("change_me", "replace_with", "changeme", "secret")


def hash_password(password: str) -> str:
    """Hash a plain password using Argon2id."""
    return _password_hash.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plain password against an Argon2 hash."""
    try:
        return _password_hash.verify(plain_password, password_hash)
    except Exception:
        return False


def validate_jwt_secret(settings: Settings | None = None) -> None:
    """Refuse non-development startup when JWT_SECRET_KEY is weak or a placeholder."""
    cfg = settings or get_settings()
    if cfg.environment.strip().lower() == "development":
        return
    key = (cfg.jwt_secret_key or "").strip()
    lower = key.lower()
    if len(key) < 32 or any(lower.startswith(p) for p in _PLACEHOLDER_PREFIXES):
        raise RuntimeError(
            "Invalid JWT_SECRET_KEY for non-development environment: "
            "must be at least 32 characters and not a placeholder."
        )


def create_access_token(
    user_id: int,
    role: str,
    settings: Settings | None = None,
    expires_minutes: int | None = None,
) -> str:
    """Issue an HS256-signed JWT access token."""
    cfg = settings or get_settings()
    if cfg.jwt_algorithm != "HS256":
        raise ValueError("Only HS256 JWT algorithm is permitted")
    ttl_minutes = expires_minutes if expires_minutes is not None else cfg.access_token_expire_minutes
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl_minutes)).timestamp()),
    }
    return jwt.encode(payload, cfg.jwt_secret_key, algorithm="HS256")


def decode_access_token(token: str, settings: Settings | None = None) -> dict[str, Any]:
    """Strictly verify HS256 signature, required claims, and expiration; reject alg=none."""
    cfg = settings or get_settings()
    header = jwt.get_unverified_header(token)
    if header.get("alg") != "HS256":
        raise jwt.InvalidAlgorithmError("Unsupported JWT algorithm")
    return jwt.decode(
        token,
        cfg.jwt_secret_key,
        algorithms=["HS256"],
        options={"require": ["sub", "role", "iat", "exp"]},
    )


def try_decode_user_id(authorization_header: str | None, settings: Settings | None = None) -> int | None:
    """Extract user_id from a Bearer token if valid, else return None (never raises)."""
    if not authorization_header or not authorization_header.lower().startswith("bearer "):
        return None
    token = authorization_header.split(" ", 1)[1].strip()
    if not token:
        return None
    try:
        payload = decode_access_token(token, settings=settings)
        return int(payload["sub"])
    except Exception:
        return None


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Validate Bearer JWT and load the active user from PostgreSQL."""
    auth_err = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise auth_err
    try:
        payload = decode_access_token(credentials.credentials)
        user_id = int(payload["sub"])
    except Exception:
        raise auth_err

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise auth_err
    return user


def require_admin(current_user: User = Depends(get_current_user)) -> User:
    """Restrict route access to authenticated users with role == 'admin'."""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required",
        )
    return current_user
