"""Shared helpers for v1 API routers."""
from __future__ import annotations

from typing import Any, Callable
from fastapi import HTTPException


def run_service(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Execute a service call, translating unexpected failures into 503."""
    try:
        return fn()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"Data source unavailable ({type(exc).__name__})") from exc
