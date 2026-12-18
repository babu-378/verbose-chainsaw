"""On-chain mempool anomaly screening endpoint."""
from fastapi import APIRouter

from backend import data, models
from backend.app.api.v1.common import safe

router = APIRouter(tags=["risk"])


@router.get("/risk")
def risk():
    def run():
        t, s, src, stale, snap = data.fetch_chain_with_fallback()
        if t is not None:
            return {"alerts": models.anomalies(t), "sample_size": len(t), "stale": stale, "source": src}, s, "chain"
        return {
            "alerts": [],
            "sample_size": snap.get("sample_size") or 0,
            "snapshot": snap,
            "stale": True,
            "source": src,
        }, s, "chain"

    return safe(run)
