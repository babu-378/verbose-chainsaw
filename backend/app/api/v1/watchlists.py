"""User-scoped watchlist endpoints (/v1/watchlists)."""
from __future__ import annotations

from typing import Any, Literal
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.security import get_current_user
from backend.app.db.models import User, WatchlistItem
from backend.app.db.session import get_db

router = APIRouter(prefix="/watchlists", tags=["watchlists"])


class WatchlistCreate(BaseModel):
    item_type: Literal["asset", "indicator", "address"]
    item_key: str = Field(..., min_length=1, max_length=128)
    label: str = Field(..., min_length=1, max_length=128)
    alert_thresholds: dict[str, Any] | None = None
    notify_enabled: bool = True


def _serialize_item(item: WatchlistItem) -> dict[str, Any]:
    return {
        "id": item.id,
        "item_type": item.item_type,
        "item_key": item.item_key,
        "label": item.label,
        "alert_thresholds": item.alert_thresholds,
        "notify_enabled": item.notify_enabled,
        "created_at": item.created_at.isoformat(),
    }


@router.get("")
def list_watchlists(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = db.scalars(
        select(WatchlistItem)
        .where(WatchlistItem.user_id == current_user.id)
        .order_by(WatchlistItem.created_at.desc(), WatchlistItem.id.desc())
    ).all()
    return {"items": [_serialize_item(r) for r in rows]}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_watchlist_item(
    payload: WatchlistCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    item = WatchlistItem(
        user_id=current_user.id,
        item_type=payload.item_type,
        item_key=payload.item_key.strip(),
        label=payload.label.strip(),
        alert_thresholds=payload.alert_thresholds,
        notify_enabled=payload.notify_enabled,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return _serialize_item(item)


@router.delete("/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_watchlist_item(
    item_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    item = db.scalars(
        select(WatchlistItem).where(
            WatchlistItem.id == item_id,
            WatchlistItem.user_id == current_user.id,
        )
    ).first()
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Watchlist item not found")
    db.delete(item)
    db.commit()
