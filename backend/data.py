"""Public data sources. Failures raise, so nothing is ever fabricated."""
from datetime import datetime, timezone
from pathlib import Path
import logging
import sys
import threading
import time
import xml.etree.ElementTree as ET
import requests

logger = logging.getLogger(__name__)

SOURCES = {"market": "https://data-api.binance.vision/api/v3/klines",
           "market_fallback": "https://api.exchange.coinbase.com/products/BTC-USD/candles",
           "news": "https://www.coindesk.com/arc/outboundfeeds/rss/",
           "chain": "https://mempool.space/api/mempool/recent",
           "chain_fallback": "https://blockstream.info/api/mempool/recent"}
_cache = {}
_market_cache = None  # (fetched_ts, rows, stamp, source_url, candle_ts)
_chain_cache = None  # (fetched_ts, txs, stamp, source_url)
_HEADERS = {"User-Agent": "cryptointel-student-project"}


def _get_capped(url, timeout=(3, 5), max_wall=4.5, **params):
    """Run requests.get in a daemon thread with (connect, read) timeout and wall-clock cap."""
    result = {}
    done = threading.Event()

    def _worker():
        try:
            r = requests.get(url, params=params or None, timeout=timeout, headers=_HEADERS)
            r.raise_for_status()
            result["resp"] = r
        except Exception as exc:
            result["err"] = exc
        finally:
            done.set()

    threading.Thread(target=_worker, daemon=True).start()
    if not done.wait(max_wall):
        raise TimeoutError(f"Request to {url} exceeded {max_wall}s wall-clock cap")
    if "err" in result:
        raise result["err"]
    return result["resp"]


def fetch(name, ttl, **params):
    hit = _cache.get(name)
    if hit and time.time() - hit[0] < ttl:
        return hit[1], hit[2]
    r = requests.get(SOURCES[name], params=params, timeout=(3, 10), headers=_HEADERS)
    r.raise_for_status()
    stamp = datetime.now(timezone.utc).isoformat()
    _cache[name] = (time.time(), r, stamp)
    return r, stamp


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
            ts = row.timestamp.astimezone(timezone.utc).isoformat() if row.timestamp.tzinfo else row.timestamp.replace(tzinfo=timezone.utc).isoformat()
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


def _parse_binance_klines(klines, today_sec):
    """Normalize Binance klines [open_ms, o, h, l, c, v, ...] to [ts, low, high, open, close, vol]."""
    rows = []
    for k in klines:
        ts = int(k[0]) // 1000
        if ts < today_sec:
            rows.append([ts, float(k[3]), float(k[2]), float(k[1]), float(k[4]), float(k[5])])
    return sorted(rows, key=lambda r: r[0])


def fetch_market_with_fallback(ttl=300):
    """Fetch closed daily BTC candles from Binance public (primary), falling back to Coinbase (never mixed)."""
    global _market_cache
    if _market_cache and time.time() - _market_cache[0] < ttl:
        _, rows, stamp, src, candle_ts = _market_cache
        return rows, stamp, src, candle_ts

    today = int(time.time() // 86400 * 86400)
    try:
        r = _get_capped(SOURCES["market"], timeout=(3, 10), max_wall=8.0, symbol="BTCUSDT", interval="1d", limit=365)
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


def candles():
    rows, stamp, _, _ = fetch_market_with_fallback()
    return rows, stamp


def headlines():
    r, stamp = fetch("news", 900)
    return [{"title": i.findtext("title"), "url": i.findtext("link"),
             "published": i.findtext("pubDate")}
            for i in ET.fromstring(r.content).iter("item")][:25], stamp


def transactions():
    txs, stamp, _, _, _ = fetch_chain_with_fallback()
    return txs, stamp
