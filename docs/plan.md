# CryptoIntel — Project Plan & Architecture

**Proposed Title:** *An Adaptive and Explainable Multimodal Intelligence Framework for Bitcoin Market Forecasting and Blockchain Transaction Risk Analytics*  
**Source of Truth:** `docs/requirements.pdf`  
**Status:** Phase 3 Complete — Awaiting User Approval for Phase 4

---

## 1. Baseline Audit (Existing Workspace)

The workspace currently contains a minimal, untested starter prototype at the root (`backend/`, `app/`, `README.md`) rather than a `starter/` folder:
- **Backend (`backend/`)**: FastAPI app (`main.py`) with 5 endpoints (`/v1/health`, `/v1/market`, `/v1/forecast`, `/v1/sentiment`, `/v1/risk`), in-memory TTL cache (`data.py`), Ridge regression walk-forward forecast, rolling-std volatility regime, keyword lexicon sentiment, and Isolation Forest on mempool transactions (`models.py`), plus 2 basic pytest functions (`test_models.py`).
- **Mobile (`app/`)**: Single-file Flutter prototype (`lib/main.dart`, 156 lines) with 4 tabs (Home, Forecast, News, Risk), dark theme only, custom `Line` painter, and no auth, watchlist, alerts, settings, legal, or model transparency screens.
- **Missing vs. Specification**: No PostgreSQL/TimescaleDB, no Redis + Celery workers, no XGBoost/LightGBM/PyTorch/GARCH/FinBERT/SHAP, no adaptive fusion or ablation framework, no auth/RBAC/admin/audit logging, no FCM push alerts, no Docker/CI, no UI/UX design system or clickable prototype, and no academic/Play Store deliverables.
- **Environment Check (Current Machine)**:
  - Python `3.13.9` — installed
  - Docker `29.8.2` — installed
  - Git `2.53.0` — installed (workspace is not yet initialized as a Git repo)
  - Flutter SDK / Android SDK — **not installed / not in PATH** (see Section 6: Feasibility & Gaps)

---

## 2. Target Repository Structure

Once approved, the codebase will be organized into the exact target structure:

```text
cryptointel/
├── backend/
│   ├── app/
│   │   ├── api/          # Versioned REST routers (/v1/*, /v1/admin/*, /v1/auth/*)
│   │   ├── core/         # Config, security (JWT, hashing, RBAC), rate limiting, logging
│   │   ├── db/           # SQLAlchemy models, Alembic migrations, session management
│   │   ├── services/     # Business logic, inference serving, FCM notifications, audit
│   │   └── workers/      # Celery app & scheduled tasks (ingestion, ML jobs, alerts)
│   └── tests/            # Unit, API, integration, security & performance tests
├── ml/
│   ├── ingestion/        # Market, news, on-chain fetchers + validation + lineage
│   ├── features/         # Technical indicators, sentiment aggregation, on-chain features
│   ├── forecasting/      # Naive, MA, Ridge, XGBoost, LightGBM, LSTM/GRU
│   ├── volatility/       # Historical vol, GARCH(1,1), ML comparison, regime classifier
│   ├── sentiment/        # Lexicon baseline + FinBERT classifier
│   ├── anomaly/          # Isolation Forest, LOF, PyTorch Autoencoder
│   ├── fusion/           # Fixed ensemble vs. regime-aware adaptive fusion
│   ├── explain/          # SHAP & model-specific feature attributions + uncertainty
│   └── evaluation/       # Walk-forward runner, ablation suite, regime-wise metrics
├── mobile/
│   ├── lib/
│   │   ├── core/         # API client, auth storage, state management, constants
│   │   ├── theme/        # Design system tokens (dark/light themes, typography, colors)
│   │   ├── widgets/      # Reusable charts, cards, status chips, error/stale banners
│   │   └── features/     # All 11 required screens & viewmodels
│   └── test/             # Widget, unit & responsive layout tests
├── infra/                # Dockerfile(s), docker-compose.yml, .env.example, GitHub Actions CI
└── docs/
    ├── diagrams/         # Architecture, DFD, ER, sequence, use-case (Mermaid + PNG/SVG)
    ├── api/              # OpenAPI spec, sample requests/responses, auth guide
    ├── research/         # Literature survey matrix, data dictionary, model cards, ablation logs
    ├── design/           # UI/UX design system, wireframes, clickable HTML/Figma prototype
    ├── report/           # Final-year project report (DOCX + PDF)
    ├── paper/            # IEEE-style manuscript (DOCX/LaTeX + PDF)
    ├── slides/           # Review PPTX decks (Proposal, Lit Survey, Design, Impl, Results, Viva)
    └── viva/             # Module walkthroughs, Q&A bank, demo script, handover runbook
```

---

## 3. Master Requirement Checklist

### 3.1 Functional Modules (PDF Section 5)

| ID | Module | Scope & Expected Output | Status |
|---|---|---|---|
| M-A | Market Data Intelligence | Collect & validate BTC-USD OHLCV, technical indicators (RSI, MACD, Bollinger, ATR, returns, MAs), UTC timestamps, lineage | `done` (4+ yr Binance BTC-USDT + Coinbase BTC-USD + causal features) |
| M-B | Market Forecasting | 24h & 7d horizons; Naive, MA, Ridge, XGBoost, LightGBM, LSTM/GRU; prediction intervals & uncertainty | `partial` (Phase 2 price-only baselines + leakage checks `done`; XGBoost/LightGBM/LSTM/7d pending Phase 3) |
| M-C | Volatility & Market-Regime | Historical vol, GARCH(1,1), ML comparison; regime classification (Low/Mod/High vol & trend); separate regime evaluation | `partial` (EWMA, GARCH(1,1), Ridge/GBR/RF 5-fold vol_5d & vol_1d ablation `done`; regime classifier pending) |
| M-D | Financial-News Sentiment | Permitted crypto news ingestion; FinBERT + lexicon baseline; temporal aggregation; source & timestamp storage | `partial` (HF MIT dataset VADER-scored + `d->d+1` causal aggregation `done`; **not used as a main feature in full-range model** due to 0% tail coverage `2026-07-09..2026-12-15` and non-significant partial-period gain; FinBERT pending if needed) |
| M-E | On-Chain Transaction Analytics | Public BTC network & mempool/block/tx indicators (size, fee rate, count, temporal & activity patterns within API limits) | `partial` (4+ yr CoinMetrics daily metrics + scheduled mempool snapshots; deeper analytics pending Phase 2/3) |
| M-F | Anomaly & Risk Screening | Unsupervised Isolation Forest, LOF, Autoencoder; anomaly score + reason + severity band; labeled as *indicator requiring review, not fraud* | `partial` (starter has IF only) |
| M-G | Adaptive Signal Fusion | Combine market, sentiment, on-chain; compare fixed ensemble vs. regime-aware adaptive weighting; ablation study | `partial` (Phase 3 rolling inverse-MAE adaptive fusion + price/on-chain ablation `done`; sentiment tested only in partial-period experiment `2024-02-20..2026-07-08` and **excluded from full-range main model**) |
| M-H | Explainable AI (XAI) | SHAP / model-specific attributions for forecasts & anomaly scores; uncertainty & model limitations | `partial` (Phase 3 TreeExplainer SHAP top-10 for best tree model `done`) |
| M-I | Mobile Application | Full Flutter Android app with all 11 screens, interactive charts, dark/light themes, offline/stale/error states | `partial` (starter has 4 basic tabs) |
| M-J | Admin / Monitoring | Protected RBAC admin routes/view: data freshness, API health, model version, failed jobs, alert delivery, audit logs | `not done` |

### 3.2 Mobile Screens & UI/UX Deliverables (PDF Sections 10, 21, 24)

| ID | Screen / UX Deliverable | Key Requirements | Status |
|---|---|---|---|
| S-01 | Splash / Onboarding | Brand identity, concise explanation, minimal permissions, clear entry | `not done` |
| S-02 | Sign-in / Sign-up / Recovery | Secure JWT auth, validation, password recovery flow, privacy notice | `not done` |
| S-03 | Home Dashboard | BTC price, change, time range, regime, sentiment summary, volatility, recent alerts, data freshness | `partial` |
| S-04 | Price Prediction / Forecast | 24h & 7d horizons, actual-vs-predicted chart, uncertainty interval, SHAP factors, historical metrics, limitations | `partial` |
| S-05 | Market Analytics | Volatility (GARCH vs historical), market regimes, historical regime chart, technical indicators | `not done` |
| S-06 | Sentiment Analysis | Aggregate sentiment, time trend, pos/neu/neg distribution, source attribution, time filters | `partial` |
| S-07 | Blockchain Analytics | Network activity, tx trends, address/wallet behavioural indicators, scope & data-source timestamp | `not done` |
| S-08 | Risk Alerts / Alert Detail | Severity band, anomaly score, detected pattern, SHAP/feature evidence, timestamp, disclaimer, acknowledge/save | `partial` |
| S-09 | Watchlist & Notifications | Track BTC/indicators/addresses, user-configured thresholds, FCM push toggles | `not done` |
| S-10 | Model Transparency | Active model version, walk-forward evaluation summary, ablation results, known limitations | `not done` |
| S-11 | Settings / Help / Legal | Profile, dark/light theme toggle, notification prefs, privacy policy, terms, support, financial-risk disclaimer | `not done` |
| UX-1 | Design System & Prototype | Documented design tokens, wireframes, clickable prototype approved before Phase 6 | `not done` |
| UX-2 | Play Store Visual Assets | App icon, splash screen, store screenshots, responsive & accessibility verification | `not done` |

### 3.3 Mandatory Deliverables (PDF Sections 14 & 15)

| No. | Deliverable | Minimum Contents | Status |
|---|---|---|---|
| D-01 | Complete working project | Integrated, tested end-to-end system | `not done` |
| D-02 | Full source code | Mobile, backend, ML pipelines, DB scripts, configs, deployment files | `partial` |
| D-03 | Model artefacts | Trained weights/checkpoints, scalers, feature definitions, model cards, training scripts | `partial` (Phase 2 `models/baseline_v1_2026-12-16/` artifacts + metrics saved) |
| D-04 | Dataset & data documentation | Retrieval scripts, permitted sample datasets, data dictionary, source/terms, preprocessing | `partial` (retrieval scripts & [data_dictionary.md](research/data_dictionary.md) `done`; sample export pending) |
| D-05 | Database & API documentation | ER diagram, Alembic migrations, OpenAPI/Swagger, sample req/res, auth guide | `partial` (PostgreSQL schema & Alembic migration `43228fa22131` `done`; ER diagram & API docs pending Phase 4/8) |
| D-06 | Android application | Release-ready APK/AAB build config, source, icon, splash, signing/release guide | `not done` |
| D-07 | Google Play Store support | Store listing copy/assets, privacy policy, data-safety & content-rating guide, testing track checklist | `not done` |
| D-08 | Project report | Editable DOCX + PDF (abstract through appendices) | `not done` |
| D-09 | IEEE-style paper | Editable DOCX/LaTeX + PDF with real experimental results & verified references | `not done` |
| D-10 | Review presentations | Editable PPTX decks (Proposal, Lit Survey, Design, Implementation, Results, Final Viva) | `not done` |
| D-11 | Explanation & viva prep | Module walkthroughs, architecture & model explanations, Q&A bank, demo script | `not done` |
| D-12 | Testing evidence | Unit, API, integration, model eval, security/perf tests, bug list, test reports | `not done` |
| D-13 | Deployment handover | Docker/cloud deployment, env templates, DB backup/restore, monitoring & runbook | `not done` |
| D-14 | Training & handover | Setup walkthrough & independent run guide | `not done` |

---

## 4. System Architecture

### 4.1 High-Level Component Architecture

```mermaid
flowchart LR
    Mobile["Flutter Android App\n(11 Screens, Charts, FCM)"] -->|HTTPS REST + JWT| API["FastAPI Backend\n(/v1/auth, /v1/market, /v1/admin)"]
    API --> PG[("PostgreSQL\nUsers, Watchlists, OHLCV,\nPredictions, Alerts, Audit")]
    API --> Redis[("Redis\nCache, Rate Limit,\nCelery Broker")]
    Celery["Celery Workers & Beat\n(Ingestion, ML Inference,\nSHAP, Alert Dispatch)"] --> PG
    Celery --> Redis
    Celery --> ML["ML & XAI Engine\n(Forecast, GARCH, FinBERT,\nAnomaly, Adaptive Fusion, SHAP)"]
    Celery --> Providers["External Data Providers\n(Coinbase/Binance, RSS/GDELT,\nMempool.space/Blockstream)"]
    Celery --> FCM["Firebase Cloud Messaging\n(Push Notifications)"]
    FCM --> Mobile
```

### 4.2 Architectural Principles (PDF Section 11)
1. **Strict Separation of Concerns**: Ingestion, preprocessing, feature engineering, model inference, SHAP explanation, notification dispatch, and REST serving are decoupled modules.
2. **Asynchronous Heavy Work**: Scheduled ingestion, FinBERT scoring, model retraining, and SHAP computation run in Celery workers—never blocking mobile API requests.
3. **Graceful Degradation**: If a market, news, or blockchain provider fails, the system serves the latest valid cached/DB snapshot with an explicit `stale: true` flag and last-updated UTC timestamp, or marks the module unavailable (`503`)—never fabricating data.
4. **Chronological & No-Leakage ML Design**:
   - All features at time $t$ use strictly data $\le t$.
   - Scalers, imputers, and regime thresholds are fit on training windows only inside walk-forward folds.
   - **Adaptive Fusion Method**: A regime-conditioned weighting mechanism (and ridge/softmax meta-learner) that adjusts the weights $(w_{\text{market}}, w_{\text{sentiment}}, w_{\text{onchain}})$ based on the detected volatility/trend regime (Low, Moderate, High), compared against individual modalities and a fixed-weight ensemble on identical chronological test windows.

---

## 5. Data Providers (Cost, Limits, Terms & Coverage)

| Domain | Primary Provider | Fallback / Historical | Cost | Rate Limits & Quotas | Terms & Governance |
|---|---|---|---|---|---|
| **Market (OHLCV)** | Binance Public Data API (`https://data-api.binance.vision/api/v3/klines`) | Kraken Public API / CoinGecko Demo (with attribution) | Free (no API key for Binance/Kraken) | Binance: IP/weight limits (cache on backend); CoinGecko Demo: 30 calls/min | Public app display permitted when cached on backend with disclaimer (see Section 5.1) |
| **Financial News** | CoinDesk RSS + GDELT 2.0 Doc API | CryptoCompare News API (free tier) | Free | RSS: >=15m poll; GDELT: slow chunked backfill + backoff (429 sensitive) | Store **only** URL, publisher, UTC timestamp, headline; cite `https://www.gdeltproject.org/` for GDELT |
| **Blockchain / On-Chain** | CoinMetrics Community API (`AdrActCnt,TxCnt,HashRate,BlkCnt`) + Mempool.space | Blockchain.com Charts API (`n-transactions`) | Free (CC BY-NC 4.0 for CoinMetrics) | CoinMetrics: 1d history (no `FeeTotUSD` on free tier); Mempool: ~250 req/min | CoinMetrics Community is **CC BY-NC 4.0** (attribution, non-commercial); public chain data only |
| **Push Notifications** | Firebase Cloud Messaging (FCM) | Local/in-app alert polling | Free (Spark plan) | Generous free push quota | Requires user-owned Firebase project & server-side service account secret (never in Git/APK) |

### 5.1 Market Data Provider Comparison (Public App Display Terms)

| Provider | Public App Display Permitted? | Quoted / Verified Terms & Conditions | Source Link |
|---|---|---|---|
| **Coinbase Exchange API** | **No** (without written consent) | *"You may not redistribute, display, or disseminate Coinbase Market Data—or any derived works—to any third party outside your organization without prior express written consent."* | [Coinbase Market Data Terms](https://www.coinbase.com/legal/market_data) |
| **Binance Public Data (`data-api.binance.vision`)** | **Yes** (with backend caching & disclaimer) | *"If a user redistributes any prices or data provided via a Binance API connection, Binance is not a party to, nor has any obligation regarding, any transactions or interactions between you and third parties."* Must cache on backend to respect weight/IP limits and disclaim responsibility. | [Binance Terms of Use](https://www.binance.com/en/terms) & [Binance Data API](https://data-api.binance.vision) |
| **CoinGecko API (Free / Demo)** | **Yes** (with mandatory visible attribution) | Must display *"Powered by CoinGecko"* (or *"Data provided by CoinGecko"*) with a clickable link to `https://www.coingecko.com/en/api` in legible font >= 10pt; no raw API resale or white-labeling. | [CoinGecko API Terms](https://www.coingecko.com/en/api_terms) |
| **Kraken Public API** | **Yes** (with attribution & backend caching) | Public REST/WebSocket endpoints require no key; displaying charts/prices in a free public app is permitted when cached on backend, attributed, and not resold as a standalone data feed or implying endorsement. | [Kraken Terms of Service](https://www.kraken.com/legal/terms) |

---

## 6. Risks, Feasibility & Honest Gaps

1. **Flutter & Android SDK Not Installed Locally**: `flutter` is not installed on this machine. We can write all Dart code, tests, and `pubspec.yaml`, but compiling the Android APK/AAB and running `flutter test` requires either installing the Flutter + Android SDK locally or running them in GitHub Actions CI.
2. **Historical News Depth for Multi-Year Backtesting**: Public RSS feeds (e.g., CoinDesk RSS) only return the latest ~25 headlines. For historical multimodal ablation studies, we must either use GDELT / CryptoCompare historical news endpoints or explicitly restrict the multimodal ablation window to the overlapping date range where historical news + market + on-chain data are all available, documenting this clearly.
3. **Lack of Ground-Truth Fraud Labels on Live Mempool Data**: Live mempool/on-chain transactions have no ground-truth fraud labels. Per PDF Section 9 & 13, live anomaly detection will be strictly unsupervised (Isolation Forest, LOF, Autoencoder), evaluated via stability, perturbation tests, and qualitative case studies, and always labeled *"unusual pattern requiring review — not confirmed fraud"*.
4. **Heavy ML Dependencies (PyTorch + FinBERT)**: Downloading FinBERT (~440 MB) and running transformer inference on CPU can be slow. We will run FinBERT in background Celery workers with batching/caching so API latency stays low (<200 ms for cached endpoints).
5. **External Accounts & Non-Guarantees (PDF Section 18)**: Google Play Developer account (\$25), cloud hosting, domain/SSL, and Firebase credentials must be provided by the user. Play Store approval and IEEE paper acceptance are subject to external review and cannot be guaranteed.

---

## 7. Answers to Pre-Work Questions (PDF Section 19)

1. **Horizons, Intervals & History**: Daily (`1d`) OHLCV for 24-hour (`1d`) and 7-day (`7d`) forecasting horizons; up to 3–5 years of historical BTC-USD daily candles (paginated from Coinbase/Binance), with hourly (`1h`) optional for short-term dashboard charts.
2. **Providers**: Coinbase/Binance (market), CoinDesk RSS + CryptoCompare/GDELT (news), Mempool.space + Blockstream (on-chain)—all free-tier, documented in Section 5.
3. **Anomaly Scope & Labels**: Analyses both individual recent transactions (mempool/block txs) and user-watchlisted public addresses (activity/flow indicators). No live fraud labels exist, so outputs are unsupervised anomaly scores & risk indicators.
4. **Adaptive Fusion & Experiment**: Regime-conditioned weighting combining market, sentiment, and on-chain predictions/features; evaluated via chronological walk-forward ablation comparing (a) Market-only, (b) Market+Sentiment, (c) Market+On-chain, (d) Fixed Multimodal Fusion, and (e) Regime-Aware Adaptive Fusion across Low/Moderate/High volatility regimes.
5. **Timeline & Phases**: 8 sequential phases with user approval gates after every phase (Section 8).
6. **Ownership**: Full ownership of all project-specific source code, model scripts, designs, and academic documents transfers to the student, subject to third-party open-source/data-provider licences.
7. **Play Console Support**: Full preparation of release build config, store listing copy, privacy policy, data-safety guide, and testing-track checklist; final submission uses the user's Play Console account.
8. **Viva Explanation**: Every phase includes plain-English code explanations, and Phase 8 delivers complete viva Q&A notes and a demo script.

---

## 8. Phased Execution Plan (Approval Gate After Each Phase)

| Phase | Focus | Key Deliverables & Exit Criteria |
|---|---|---|
| **Phase 1** | Data Pipeline & Database | Refactor repo structure; PostgreSQL + Alembic schema; ingestion & validation pipelines (`ml/ingestion`, `ml/features`); data dictionary; pytest suite passing |
| **Phase 2** | Baseline Models | Naive, MA, Ridge forecasts; rolling volatility + rule-based regime; lexicon sentiment; Isolation Forest anomaly; chronological walk-forward evaluator + baseline metrics report |
| **Phase 3** | Advanced Models, Fusion, Ablation & SHAP | XGBoost, LightGBM, PyTorch LSTM/GRU; GARCH(1,1); FinBERT; LOF & Autoencoder; Regime-Aware Adaptive Fusion; full ablation & regime-wise evaluation; SHAP explainability |
| **Phase 4** | API, Auth, Alerts, Admin & Monitoring | FastAPI `/v1/*` endpoints, JWT auth + RBAC, watchlists, Celery Beat + Redis workers, FCM alert dispatch, admin/monitoring endpoints, rate limiting, audit logs, API/integration tests |
| **Phase 5** | UI Wireframes & Clickable Prototype | Design system spec, user flow, wireframes, interactive HTML clickable prototype (`docs/design/`) for user review & approval |
| **Phase 6** | Flutter App (All 11 Screens) | Full `mobile/` implementation of all 11 screens, dark/light themes, interactive charts, offline/stale/error states, widget tests |
| **Phase 7** | Deployment & Play Store Preparation | `infra/` Docker Compose, CI pipeline, deployment runbook, backup/restore guide, Play Store listing, privacy policy, data-safety & signing guide |
| **Phase 8** | Academic & Viva Deliverables | Diagrams, API docs, editable DOCX+PDF Project Report, IEEE-style paper, 6 editable PPTX review decks, viva Q&A & demo script |

---

*Please review this plan and confirm if you approve moving into **Phase 1: Data pipeline and database**.*
