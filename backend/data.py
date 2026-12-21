"""Public data sources. Failures raise or return explicit unavailable status, so nothing is ever fabricated."""
from datetime import datetime, timezone
import copy
from pathlib import Path
import logging
import sys
import time
import xml.etree.ElementTree as ET
from backend.app.core.http_client import get_capped

logger = logging.getLogger(__name__)

SOURCES = {
    "market": "https://data-api.binance.vision/api/v3/klines",
    "market_fallback": "https://api.exchange.coinbase.com/products/BTC-USD/candles",
    "ticker": "https://data-api.binance.vision/api/v3/ticker/24hr",
    "ticker_fallback": "https://api.exchange.coinbase.com/products/BTC-USD/stats",
    "ticker_eth": "https://data-api.binance.vision/api/v3/ticker/24hr",
    "ticker_eth_fallback": "https://api.exchange.coinbase.com/products/ETH-USD/stats",
    "fng": "https://api.alternative.me/fng/",
    "news": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "chain": "https://mempool.space/api/mempool/recent",
    "chain_fallback": "https://blockstream.info/api/mempool/recent",
}

_cache = {}
_market_cache = None  # (fetched_ts, rows, stamp, source_url, candle_ts)
_hourly_market_cache = None  # (fetched_ts, rows, stamp, source_url, candle_ts)
_ticker_cache = None  # (fetched_ts, ticker_data, stamp, source_url, is_stale)
_fng_cache = None  # (fetched_ts, fng_data, stamp, is_stale)
_chain_cache = None  # (fetched_ts, txs, stamp, source_url)
_HEADERS = {"User-Agent": "cryptointel-student-project"}


def _get_capped(url, timeout=(3, 5), max_wall=4.5, **params):
    """Run requests.get in a bounded daemon thread with (connect, read) timeout and wall-clock cap."""
    return get_capped(url, params=params or None, headers=_HEADERS, timeout=timeout, max_wall=max_wall)


def fetch(name, ttl, **params):
    hit = _cache.get(name)
    if hit and time.time() - hit[0] < ttl:
        return hit[1], hit[2]
    r = _get_capped(SOURCES[name], timeout=(3, 5), max_wall=5.0, **params)
    stamp = datetime.now(timezone.utc).isoformat()
    _cache[name] = (time.time(), r, stamp)
    return r, stamp


def fetch_live_ticker(ttl=30):
    """Fetch live 24h ticker for BTC and ETH. Primary: Binance; Fallback: Coinbase. Never mixed."""
    global _ticker_cache
    if _ticker_cache and time.time() - _ticker_cache[0] < ttl:
        _, data, stamp, src, stale = _ticker_cache
        return copy.deepcopy(data), stamp, src, stale

    stamp = datetime.now(timezone.utc).isoformat()
    # Try primary: Binance
    try:
        r_btc = _get_capped(SOURCES["ticker"], symbol="BTCUSDT", timeout=(3, 5), max_wall=4.5).json()
        btc_price = float(r_btc["lastPrice"])
        btc_change = float(r_btc["priceChangePercent"]) / 100.0
        btc_high = float(r_btc["highPrice"])
        btc_low = float(r_btc["lowPrice"])
        btc_volume = float(r_btc["volume"])

        eth_price, eth_change = None, None
        try:
            r_eth = _get_capped(SOURCES["ticker"], symbol="ETHUSDT", timeout=(3, 3), max_wall=3.0).json()
            eth_price = float(r_eth["lastPrice"])
            eth_change = float(r_eth["priceChangePercent"]) / 100.0
        except Exception:
            pass

        res = {
            "source": SOURCES["ticker"],
            "symbol": "BTC-USDT",
            "btc": {
                "price": btc_price,
                "change_24h": btc_change,
                "high_24h": btc_high,
                "low_24h": btc_low,
                "volume_24h": btc_volume,
            },
            "eth": {
                "price": eth_price,
                "change_24h": eth_change,
            },
        }
        _ticker_cache = (time.time(), res, stamp, SOURCES["ticker"], False)
        return copy.deepcopy(res), stamp, SOURCES["ticker"], False
    except Exception as exc:
        logger.warning("Primary Binance ticker failed (%s), trying Coinbase fallback", exc)

    # Try fallback: Coinbase (never mixed)
    try:
        r_btc = _get_capped(SOURCES["ticker_fallback"], timeout=(3, 5), max_wall=4.5).json()
        btc_open = float(r_btc["open"])
        btc_last = float(r_btc["last"])
        btc_high = float(r_btc["high"])
        btc_low = float(r_btc["low"])
        btc_volume = float(r_btc["volume"])
        btc_change = (btc_last - btc_open) / (btc_open + 1e-9)

        eth_price, eth_change = None, None
        try:
            r_eth = _get_capped(SOURCES["ticker_eth_fallback"], timeout=(3, 3), max_wall=3.0).json()
            eth_open = float(r_eth["open"])
            eth_last = float(r_eth["last"])
            eth_change = (eth_last - eth_open) / (eth_open + 1e-9)
            eth_price = eth_last
        except Exception:
            pass

        res = {
            "source": SOURCES["ticker_fallback"],
            "symbol": "BTC-USD",
            "btc": {
                "price": btc_last,
                "change_24h": btc_change,
                "high_24h": btc_high,
                "low_24h": btc_low,
                "volume_24h": btc_volume,
            },
            "eth": {
                "price": eth_price,
                "change_24h": eth_change,
            },
        }
        _ticker_cache = (time.time(), res, stamp, SOURCES["ticker_fallback"], False)
        return copy.deepcopy(res), stamp, SOURCES["ticker_fallback"], False
    except Exception as exc:
        logger.warning("Fallback Coinbase ticker failed (%s)", exc)

    if _ticker_cache is not None:
        _, data, stamp, src, _ = _ticker_cache
        return copy.deepcopy(data), stamp, src, True

    raise RuntimeError("All live ticker sources unavailable")


def fetch_fear_and_greed(ttl=3600):
    """Fetch Fear and Greed Index from alternative.me. If unavailable, returns timestamped stale cache copy."""
    global _fng_cache
    if _fng_cache and time.time() - _fng_cache[0] < ttl:
        _, data, stamp, stale = _fng_cache
        return copy.deepcopy(data), stamp, stale

    stamp = datetime.now(timezone.utc).isoformat()
    try:
        r = _get_capped(SOURCES["fng"], timeout=(3, 5), max_wall=4.5).json()
        item = r["data"][0]
        val = int(item["value"])
        label = item["value_classification"]
        data = {
            "value": val,
            "label": label,
            "timestamp": stamp,
            "source": SOURCES["fng"],
            "unavailable": False,
        }
        _fng_cache = (time.time(), data, stamp, False)
        return copy.deepcopy(data), stamp, False
    except Exception as exc:
        logger.warning("Fear and Greed API failed (%s)", exc)

    if _fng_cache is not None:
        _, data, stamp, _ = _fng_cache
        data_copy = copy.deepcopy(data)
        data_copy["unavailable"] = True
        data_copy["stale_reason"] = "API unreachable; returning timestamped stale cache"
        return data_copy, stamp, True

    unavailable_data = {
        "value": None,
        "label": "Unavailable",
        "timestamp": stamp,
        "source": SOURCES["fng"],
        "unavailable": True,
        "error": "Fear and Greed Index source unavailable",
    }
    return unavailable_data, stamp, True


def _last_db_onchain_snapshot():
    """Return latest stored OnchainSnapshot from PostgreSQL, or None if unavailable."""
    try:
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        from sqlalchemy import select
        from backend.app.db.models import OnchainSnapshot
        from backend.app.db.session import SessionLocal

        with SessionLocal() as db:
            row = db.scalars(select(OnchainSnapshot).order_by(OnchainSnapshot.timestamp.desc()).limit(1)).first()
            if row is None:
                return None
            ts = (
                row.timestamp.astimezone(timezone.utc).isoformat()
                if row.timestamp.tzinfo
                else row.timestamp.replace(tzinfo=timezone.utc).isoformat()
            )
            return {
                "source": row.source,
                "timestamp": ts,
                "mempool_tx_count": row.mempool_tx_count,
                "mempool_vsize": row.mempool_vsize,
                "avg_fee_rate": row.avg_fee_rate,
                "median_fee_rate": row.median_fee_rate,
                "total_value_btc": row.total_value_btc,
                "sample_size": row.sample_size,
            }
    except Exception as exc:
        logger.warning("PostgreSQL on-chain snapshot fallback failed: %s", exc)
        return None


def fetch_chain_with_fallback(ttl=60):
    """Fetch recent mempool txs from mempool.space -> Blockstream -> stale cache / PostgreSQL."""
    global _chain_cache
    if _chain_cache and time.time() - _chain_cache[0] < ttl:
        _, txs, stamp, src = _chain_cache
        return txs, stamp, src, False, None

    for key in ("chain", "chain_fallback"):
        url = SOURCES[key]
        try:
            r = _get_capped(url, timeout=(3, 5), max_wall=4.5)
            txs = r.json()
            stamp = datetime.now(timezone.utc).isoformat()
            _chain_cache = (time.time(), txs, stamp, url)
            return txs, stamp, url, False, None
        except Exception as exc:
            logger.warning("On-chain fetch failed for %s: %s", url, exc)

    if _chain_cache is not None:
        _, txs, stamp, src = _chain_cache
        return txs, stamp, src, True, None

    snap = _last_db_onchain_snapshot()
    if snap is not None:
        return None, snap["timestamp"], f"postgresql:onchain_snapshots ({snap['source']})", True, snap

    raise RuntimeError("All on-chain sources and fallbacks unavailable")


def _parse_binance_klines(klines, cutoff_sec):
    rows = []
    for k in klines:
        ts = int(k[0]) // 1000
        if ts < cutoff_sec:
            rows.append([ts, float(k[3]), float(k[2]), float(k[1]), float(k[4]), float(k[5])])
    return sorted(rows, key=lambda r: r[0])


def fetch_market_with_fallback(ttl=300, limit=1000):
    global _market_cache
    if _market_cache and time.time() - _market_cache[0] < ttl and len(_market_cache[1]) >= min(limit, 300):
        _, rows, stamp, src, candle_ts = _market_cache
        return rows, stamp, src, candle_ts

    today = int(time.time() // 86400 * 86400)
    try:
        r = _get_capped(SOURCES["market"], timeout=(3, 10), max_wall=8.0, symbol="BTCUSDT", interval="1d", limit=limit)
        rows = _parse_binance_klines(r.json(), today)
        src = SOURCES["market"]
    except Exception as exc:
        logger.warning("Primary market fetch (%s) failed (%s), falling back to Coinbase", SOURCES["market"], exc)
        r = _get_capped(SOURCES["market_fallback"], timeout=(3, 10), max_wall=8.0, granularity=86400)
        rows = sorted([c for c in r.json() if c[0] < today], key=lambda c: c[0])
        src = SOURCES["market_fallback"]

    if not rows:
        raise RuntimeError("No closed market candles returned")
    stamp = datetime.now(timezone.utc).isoformat()
    candle_ts = datetime.fromtimestamp(rows[-1][0] + 86399, tz=timezone.utc).isoformat()
    _market_cache = (time.time(), rows, stamp, src, candle_ts)
    return rows, stamp, src, candle_ts


def fetch_hourly_market_with_fallback(ttl=300, limit=500):
    global _hourly_market_cache
    if _hourly_market_cache and time.time() - _hourly_market_cache[0] < ttl:
        _, rows, stamp, src, candle_ts = _hourly_market_cache
        return rows, stamp, src, candle_ts

    this_hour = int(time.time() // 3600 * 3600)
    try:
        r = _get_capped(SOURCES["market"], timeout=(3, 10), max_wall=8.0, symbol="BTCUSDT", interval="1h", limit=limit)
        rows = _parse_binance_klines(r.json(), this_hour)
        src = f"{SOURCES['market']}?interval=1h"
    except Exception as exc:
        logger.warning("Primary 1h market fetch failed (%s), falling back to Coinbase 1h", exc)
        r = _get_capped(SOURCES["market_fallback"], timeout=(3, 10), max_wall=8.0, granularity=3600)
        rows = sorted([c for c in r.json() if c[0] < this_hour], key=lambda c: c[0])
        src = f"{SOURCES['market_fallback']}?granularity=3600"

    if not rows:
        raise RuntimeError("No closed 1h market candles returned")
    stamp = datetime.now(timezone.utc).isoformat()
    candle_ts = datetime.fromtimestamp(rows[-1][0] + 3599, tz=timezone.utc).isoformat()
    _hourly_market_cache = (time.time(), rows, stamp, src, candle_ts)
    return rows, stamp, src, candle_ts


def headlines():
    r, stamp = fetch("news", 900)
    return [
        {"title": i.findtext("title"), "url": i.findtext("link"), "published": i.findtext("pubDate")}
        for i in ET.fromstring(r.content).iter("item")
    ][:25], stamp
