# CryptoIntel Data Dictionary (Phase 1)

All timestamps are stored in **UTC** (`DateTime(timezone=True)`). No full copyrighted news article bodies, private keys, or seed phrases are ever stored.

## 1. `market_candles`
| Column | Type | Description |
|---|---|---|
| `symbol` | `VARCHAR(32)` | Trading pair (default `BTC-USD`) |
| `interval` | `VARCHAR(16)` | Candle interval (`1d`, `1h`) |
| `timestamp` | `TIMESTAMPTZ` | Candle open time (UTC); unfinished current day excluded |
| `open`, `high`, `low`, `close` | `FLOAT` | Validated OHLC prices (`> 0`, `high >= low`) |
| `volume` | `FLOAT` | Base volume (`>= 0`) |
| `source` | `VARCHAR(64)` | Provider identifier (`coinbase_exchange`) |
| `ingested_at` | `TIMESTAMPTZ` | UTC ingestion timestamp |

## 2. `market_features`
Strictly causal technical indicators computed using only observations `<= timestamp` (no look-ahead bias):
- `return_1d`: 1-day log return $\ln(C_t / C_{t-1})$
- `return_7d`: 7-day log return $\ln(C_t / C_{t-7})$
- `vol_14d`: 14-day annualized rolling log-return volatility ($\sigma_{14} \sqrt{365}$)
- `sma_20_ratio`: $(C_t / \text{SMA}_{20}(C)) - 1$
- `rsi_14`: 14-period Wilder RSI
- `macd`, `macd_signal`: EMA(12) - EMA(26) and 9-period EMA signal
- `bb_upper`, `bb_lower`: 20-day SMA $\pm 2\sigma_{20}$
- `atr_14`: 14-period Average True Range
- `volume_log_change`: $\ln(1 + V_t) - \ln(1 + V_{t-1})$

## 3. `news_items`
| Column | Type | Description |
|---|---|---|
| `source` | `VARCHAR(64)` | `coindesk_rss` or `gdelt_v2` |
| `publisher` | `VARCHAR(128)` | Publisher or domain name |
| `title` | `TEXT` | Headline text only (licence-safe) |
| `url` | `VARCHAR(512)` | Unique article URL (deduplication key) |
| `published_at` | `TIMESTAMPTZ` | UTC publication timestamp |
| `sentiment_label`, `sentiment_score`, `model_name` | nullable | Populated in Phase 2/3 |

## 4. `onchain_snapshots`
| Column | Type | Description |
|---|---|---|
| `source` | `VARCHAR(64)` | `mempool_space` |
| `timestamp` | `TIMESTAMPTZ` | UTC snapshot timestamp |
| `mempool_tx_count`, `mempool_vsize` | `INTEGER` | Total unconfirmed tx count and virtual size (vB) |
| `avg_fee_rate`, `median_fee_rate` | `FLOAT` | Mean/median fee rate (sat/vB) across recent sample |
| `total_value_btc` | `FLOAT` | Sum of output values (BTC) in recent sample |
| `sample_size` | `INTEGER` | Number of recent mempool txs sampled |

## 5. `ingestion_runs` & `audit_logs`
Tracks `pipeline_name`, `source`, `status`, `records_fetched`, `records_inserted`, `records_skipped`, `error_message`, `started_at`, and `finished_at` for full data lineage and operational monitoring.
