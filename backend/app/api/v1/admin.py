"""Admin monitoring endpoints (/v1/admin/*)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.audit import record_audit_log
from backend.app.core.security import require_admin
from backend.app.db.models import AuditLog, IngestionRun, User
from backend.app.db.session import get_db
from backend.app.workers.tasks import REFRESH_TASKS

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/ingestion-runs")
def list_ingestion_runs(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    total = db.scalar(select(func.count()).select_from(IngestionRun)) or 0
    rows = db.scalars(
        select(IngestionRun)
        .order_by(IngestionRun.started_at.desc(), IngestionRun.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    record_audit_log(
        db,
        event_type="admin.view_ingestion_runs",
        resource="ingestion_runs",
        actor_id=admin_user.id,
        detail=f"limit={limit},offset={offset}",
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "id": r.id,
                "pipeline_name": r.pipeline_name,
                "source": r.source,
                "status": r.status,
                "records_fetched": r.records_fetched,
                "records_inserted": r.records_inserted,
                "records_skipped": r.records_skipped,
                "error_message": r.error_message,
                "started_at": r.started_at.isoformat(),
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
            }
            for r in rows
        ],
    }


@router.get("/audit-logs")
def list_audit_logs(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    total = db.scalar(select(func.count()).select_from(AuditLog)) or 0
    rows = db.scalars(
        select(AuditLog)
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    record_audit_log(
        db,
        event_type="admin.view_audit_logs",
        resource="audit_logs",
        actor_id=admin_user.id,
        detail=f"limit={limit},offset={offset}",
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "id": r.id,
                "actor_id": r.actor_id,
                "event_type": r.event_type,
                "resource": r.resource,
                "detail": r.detail,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.post("/refresh/{task_name}", status_code=status.HTTP_202_ACCEPTED)
def trigger_refresh_task(
    task_name: str,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    task = REFRESH_TASKS.get(task_name)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported refresh task '{task_name}'",
        )
    try:
        async_result = task.apply_async()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Task broker unavailable ({type(exc).__name__})",
        ) from exc

    task_id = str(async_result.id)
    record_audit_log(
        db,
        event_type="admin.trigger_refresh",
        resource=f"task:{task_name}",
        actor_id=admin_user.id,
        detail=f"task_id={task_id}",
    )
    return {"status": "accepted", "task_name": task_name, "task_id": task_id}
