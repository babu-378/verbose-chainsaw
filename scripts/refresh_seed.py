"""Script to refresh seed JSON snapshots from the running backend into mobile/assets/seed/."""
import json
from pathlib import Path
import requests

BASE = "http://127.0.0.1:8001"
SEED_DIR = Path(__file__).resolve().parents[1] / "mobile" / "assets" / "seed"
SEED_DIR.mkdir(parents=True, exist_ok=True)

endpoints = {
    "ticker.json": "/v1/market/ticker",
    "forecast_1h.json": "/v1/prediction/bitcoin?horizon=1h",
    "forecast_24h.json": "/v1/prediction/bitcoin?horizon=24h",
    "forecast_7d.json": "/v1/prediction/bitcoin?horizon=7d",
    "forecast_30d.json": "/v1/prediction/bitcoin?horizon=30d",
    "market.json": "/v1/prediction/market",
    "analysis.json": "/v1/ai/analysis",
    "risk.json": "/v1/risk",
}

print("Refreshing seed snapshots...")
for filename, path in endpoints.items():
    try:
        r = requests.get(f"{BASE}{path}", timeout=10)
        if r.status_code == 200:
            data = r.json()
            file_path = SEED_DIR / filename
            file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"Saved {filename}")
        else:
            print(f"Failed {filename}: status {r.status_code}")
    except Exception as exc:
        print(f"Error fetching {filename}: {exc}")

print("Seed snapshots refreshed successfully.")
