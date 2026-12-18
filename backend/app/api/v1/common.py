"""Shared helpers for v1 API routers."""
from __future__ import annotations

from typing import Any, Callable
from fastapi import HTTPException

from backend import data

NOTE = "Research estimate, not financial advice. Unusual does not mean fraud."
FORECAST_NOTE = "Statistical baseline for educational purposes only, not financial advice."


def safe(fn: Callable[[], tuple[dict[str, Any], str, str]]) -> dict[str, Any]:
    """Execute endpoint handler and attach consistent metadata without fabricating data."""
    try:
        out, stamp, source = fn()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"Data source unavailable ({type(exc).__name__})") from exc
    return {"source": data.SOURCES[source], "disclaimer": NOTE, **out, "updated": stamp}


def run_service(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Execute a service call, translating unexpected failures into 503."""
    try:
        return fn()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"Data source unavailable ({type(exc).__name__})") from exc
