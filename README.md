# CryptoIntel (Phase 4 Backend Complete)

Bitcoin market forecasting, volatility regime analytics, financial-news sentiment, and unsupervised mempool anomaly screening.

## Current Status
- **Backend & ML (Phases 1–4 complete)**:
  - PostgreSQL + Alembic schema (`market_candles`, `market_features`, `news_items`, `onchain_snapshots`, `onchain_daily_metrics`, `prediction_records`, `anomaly_alerts`, `users`, `watchlists`, `ingestion_runs`, `audit_logs`).
  - FastAPI `/v1/*` routers (`backend/app/api/v1/`), DB-primary services with live fallback, Redis response caching, Argon2id + HS256 JWT authentication, user-scoped watchlists, admin RBAC + audit logs, Redis fixed-window rate limiting, and Celery worker + Beat scheduled ingestion.
  - Primary market source: Binance Public (`BTC-USDT`, `is_primary=True`), with Coinbase (`BTC-USD`, `is_primary=False`) strictly isolated as fallback.
- **Full Runbook**: See [docs/RUNNING.md](docs/RUNNING.md) for PostgreSQL/Redis Docker startup, migrations, FastAPI, Celery worker (`--pool=solo` on Windows), Beat, admin provisioning, and tests.

## Quick Start (Python 3.13+)

From the repository root:

```powershell
# 1. Start PostgreSQL & Redis (Docker)
docker start cryptointel-postgres cryptointel-redis

# 2. Install pinned dependencies
pip install -r backend/requirements.txt      # API + Celery runtime
# or: pip install -r requirements-ml.txt     # includes ML/research + full test suite

# 3. Apply migrations & start API (reachable by emulator/device)
alembic upgrade head
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# 4. Run test suite
python -m pytest backend/tests -v
```

API docs: http://127.0.0.1:8000/docs

## Mobile App (`mobile/`, Flutter SDK needed)

The Flutter prototype lives in `mobile/`. After installing the Flutter and Android SDKs:

```powershell
cd mobile
flutter pub get
flutter run                                            # Android emulator defaults to 10.0.2.2:8000
flutter run --dart-define=API=http://192.168.1.20:8000 # physical device
flutter run -d chrome --web-port 5000 --dart-define=API=http://127.0.0.1:8000
```

For a physical Android device, replace `192.168.1.20` with the development
computer's LAN IPv4 address. Keep the phone and computer on the same network
and allow inbound TCP port 8000 through the computer's private-network
firewall. The backend must be bound to `0.0.0.0` as shown above. The Android
HTTP exception is limited to the debug manifest; use HTTPS for release builds.

## Methods & Honesty
- **Forecasting**: Ridge regression baseline with chronological walk-forward testing and explicit `beats_naive` (`mae < naive_mae`) reporting; Phase 3 volatility ablation (EWMA, GARCH(1,1), Ridge/GBR/RF + SHAP) in `ml/`.
- **Sentiment & Risk**: VADER/lexicon headline sentiment and Isolation Forest mempool anomaly scoring (*unusual pattern indicator requiring review — not confirmed fraud*).
- Check each data provider's terms before research use or publication (see `docs/plan.md` Section 5).

## Still to Do (Phases 5–8)
UI/UX design system & clickable prototype, 11-screen Flutter app (with JWT auth & watchlist screens), FCM push alerts, Play Store release prep, project report, IEEE paper, and presentation/viva deliverables.
