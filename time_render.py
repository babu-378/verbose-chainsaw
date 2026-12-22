"""Timing script for deployed Render backend (https://bitsense-ai.onrender.com)."""
import requests
import time

base = "https://bitsense-ai.onrender.com"
urls = [
    ("GET", f"{base}/v1/health", None),
    ("GET", f"{base}/v1/market/ticker", None),
    ("GET", f"{base}/v1/prediction/bitcoin?horizon=1h", None),
    ("GET", f"{base}/v1/prediction/bitcoin?horizon=24h", None),
    ("GET", f"{base}/v1/prediction/bitcoin?horizon=7d", None),
    ("GET", f"{base}/v1/prediction/bitcoin?horizon=30d", None),
    ("GET", f"{base}/v1/prediction/market", None),
    ("GET", f"{base}/v1/ai/analysis", None),
    ("GET", f"{base}/v1/risk", None),
    ("POST", f"{base}/v1/ai/chat", {"message": "What is the BTC price?"}),
]

print(f"Timing endpoints against {base}...")
for method, url, body in urls:
    t0 = time.time()
    try:
        if method == "GET":
            r = requests.get(url, timeout=30)
        else:
            r = requests.post(url, json=body, timeout=30)
        dt = time.time() - t0
        print(f"{method} {url} -> status {r.status_code}, time: {dt:.4f}s")
    except Exception as exc:
        dt = time.time() - t0
        print(f"{method} {url} -> ERROR ({exc}), time: {dt:.4f}s")
