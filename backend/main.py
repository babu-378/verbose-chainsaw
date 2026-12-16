from fastapi import FastAPI, HTTPException, Query
import data, models

app = FastAPI(title="CryptoIntel API", version="1.0")
NOTE = "Research estimate, not financial advice. Unusual does not mean fraud."

def safe(fn):
    try:
        out, stamp, source = fn()
    except Exception as e:
        raise HTTPException(503, f"Data source unavailable ({type(e).__name__})")
    return {**out, "source": data.SOURCES[source], "updated": stamp, "disclaimer": NOTE}

@app.get("/v1/health")
def health():
    return {"status": "ok"}

@app.get("/v1/market")
def market():
    def run():
        c, s = data.candles()
        close = [x[4] for x in c]
        return ({"price": close[-1], "change": close[-1]/close[-2]-1, "history": close[-90:],
                 "volatility": models.volatility(close)}, s, "market")
    return safe(run)

@app.get("/v1/forecast")
def forecast(days: int = Query(1, ge=1, le=7)):
    def run():
        c, s = data.candles()
        return models.forecast([x[4] for x in c], [x[5] for x in c], days), s, "market"
    return safe(run)

@app.get("/v1/sentiment")
def sentiment():
    def run():
        items, s = data.headlines()
        for i in items:
            i["label"] = models.sentiment(i["title"])
        counts = {k: sum(i["label"] == k for i in items) for k in ("positive", "neutral", "negative")}
        return {"counts": counts, "items": items}, s, "news"
    return safe(run)

@app.get("/v1/risk")
def risk():
    def run():
        t, s = data.transactions()
        return {"alerts": models.anomalies(t), "sample_size": len(t)}, s, "chain"
    return safe(run)
