import time
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

endpoints = [
    ("GET", "/v1/health"),
    ("GET", "/v1/market"),
    ("GET", "/v1/market/ticker"),
    ("GET", "/v1/prediction/bitcoin?horizon=1h"),
    ("GET", "/v1/prediction/bitcoin?horizon=24h"),
    ("GET", "/v1/prediction/bitcoin?horizon=7d"),
    ("GET", "/v1/prediction/bitcoin?horizon=30d"),
    ("GET", "/v1/prediction/market"),
    ("GET", "/v1/ai/analysis"),
    ("GET", "/v1/risk"),
    ("POST", "/v1/ai/chat", {"message": "What is the BTC price?"}),
]

print("Endpoint Timings Measurement:")
for item in endpoints:
    method = item[0]
    path = item[1]
    body = item[2] if len(item) > 2 else None

    # Warmup / first call
    t0 = time.time()
    if method == "GET":
        r = client.get(path)
    else:
        r = client.post(path, json=body)
    t1 = time.time()
    duration = t1 - t0
    print(f"{method} {path} -> status={r.status_code}, time={duration:.4f}s")
