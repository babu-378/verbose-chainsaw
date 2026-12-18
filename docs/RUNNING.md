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
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

- API base: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

## 3. Celery Worker & Beat (Windows)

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

## 4. Provisioning an Admin User

```powershell
.\.venv\Scripts\python.exe -m backend.app.scripts.create_admin --email admin@example.com
```

## 5. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```
