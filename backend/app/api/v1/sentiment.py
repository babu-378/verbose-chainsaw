"""News headline sentiment endpoint."""
from fastapi import APIRouter

from backend import data, models
from backend.app.api.v1.common import safe

router = APIRouter(tags=["sentiment"])


@router.get("/sentiment")
def sentiment():
    def run():
        items, s = data.headlines()
        for i in items:
            i["label"] = models.sentiment(i["title"])
        counts = {k: sum(i["label"] == k for i in items) for k in ("positive", "neutral", "negative")}
        return {"counts": counts, "items": items}, s, "news"

    return safe(run)
