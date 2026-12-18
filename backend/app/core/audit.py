"""Audit log helper (never stores passwords, tokens, or secrets)."""
from __future__ import annotations

import logging
from sqlalchemy.orm import Session

from backend.app.db.models import AuditLog

logger = logging.getLogger(__name__)


def record_audit_log(
    db: Session,
    event_type: str,
    resource: str,
    actor_id: int | None = None,
    detail: str | None = None,
) -> None:
    """Insert an AuditLog row without breaking the caller if logging fails."""
    try:
        db.add(
            AuditLog(
                actor_id=actor_id,
                event_type=event_type,
                resource=resource,
                detail=detail,
            )
        )
        db.commit()
    except Exception as exc:
        logger.warning("Failed to record audit log (%s): %s", event_type, exc)
        try:
            db.rollback()
        except Exception:
            pass
