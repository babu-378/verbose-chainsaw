# Running CryptoIntel Locally

All commands below assume you are in the repository root (`cryptointel/`).

## 1. Infrastructure (PostgreSQL & Redis)

```powershell
docker start cryptointel-postgres cryptointel-redis
# Or first-time / compose:
cd infra; docker compose up -d; cd ..
```

Run database migrations:

```powershell
.\.venv\Scripts\alembic.exe upgrade head
```

## 2. FastAPI Backend

```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

- API base: `http://127.0.0.1:8000`
- API health: `http://127.0.0.1:8000/v1/health`
- Android emulator host address: `http://10.0.2.2:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

Binding to `0.0.0.0` lets an Android emulator or a phone on the same LAN reach
the host. For a physical phone, use the computer's LAN IPv4 address and allow
private-network inbound TCP port 8000 in Windows Firewall.

## 3. Mobile App (`mobile/`)

Run these commands from the repository root in another terminal. The Android
emulator uses `10.0.2.2` by default:

```powershell
cd mobile
flutter pub get
flutter run
```

For a physical Android device, replace `192.168.1.20` with the computer's LAN
IPv4 address (phone and computer must be on the same network):

```powershell
flutter run --dart-define=API=http://192.168.1.20:8000
```

If multiple Android devices are connected, select one with
`flutter run -d DEVICE_ID` (get IDs from `flutter devices`).

The Android HTTP exception is debug-only. Use an HTTPS `API` URL for release
builds. To run on web, use the localhost URL and port 5000 (allowed by the
development CORS configuration):

```powershell
flutter run -d chrome --web-port 5000 --dart-define=API=http://127.0.0.1:8000
```

Run mobile tests and build a debug APK from `mobile/`:

```powershell
flutter test
flutter build apk --debug
```

## 4. Celery Worker & Beat (Windows)

Celery's default `prefork` pool does not work on Windows. Run the worker and Beat scheduler as **two separate commands** from the repo root using `--pool=solo` (or `--pool=threads`):

```powershell
# Terminal 1 — Celery Worker
.\.venv\Scripts\celery.exe -A backend.app.workers.celery_app worker --pool=solo --loglevel=info

# Terminal 2 — Celery Beat Scheduler
.\.venv\Scripts\celery.exe -A backend.app.workers.celery_app beat --loglevel=info
```

(If `.venv` is activated in your shell, you can omit `.\.venv\Scripts\` and run `celery -A backend.app.workers.celery_app ...` directly.)

### Scheduled Tasks
- `ingest_market`: every 30 min (`CELERY_MARKET_INTERVAL_SECONDS=1800`); triggers `materialize_features` if new candles are inserted.
- `ingest_news`: every 15 min (`CELERY_NEWS_INTERVAL_SECONDS=900`).
- `ingest_onchain`: every 10 min (`CELERY_ONCHAIN_INTERVAL_SECONDS=600`); triggers `run_anomaly_detection` on success/partial.
- `materialize_features`: daily at `00:05 UTC`.
- `refresh_forecast`: daily at `00:10 UTC`.

### Stopping Cleanly
- Press `Ctrl+C` in the Beat terminal, Worker terminal, and Uvicorn terminal.
- Stop Docker services when finished: `docker stop cryptointel-postgres cryptointel-redis`.

## 5. Provisioning an Admin User

```powershell
.\.venv\Scripts\python.exe -m backend.app.scripts.create_admin --email admin@example.com
```

## 6. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```
