"""Public data sources. Failures raise, so nothing is ever fabricated."""
import time, requests, xml.etree.ElementTree as ET
from datetime import datetime, timezone

SOURCES = {"market": "https://api.exchange.coinbase.com/products/BTC-USD/candles",
           "news": "https://www.coindesk.com/arc/outboundfeeds/rss/",
           "chain": "https://mempool.space/api/mempool/recent"}
_cache = {}

def fetch(name, ttl, **params):
    hit = _cache.get(name)
    if hit and time.time() - hit[0] < ttl:
        return hit[1], hit[2]
    r = requests.get(SOURCES[name], params=params, timeout=15,
                     headers={"User-Agent": "cryptointel-student-project"})
    r.raise_for_status()
    stamp = datetime.now(timezone.utc).isoformat()
    _cache[name] = (time.time(), r, stamp)
    return r, stamp

def candles():
    r, stamp = fetch("market", 300, granularity=86400)
    today = int(time.time() // 86400 * 86400)
    # rows: [time, low, high, open, close, volume]; drop the unfinished day
    return sorted(c for c in r.json() if c[0] < today), stamp

def headlines():
    r, stamp = fetch("news", 900)
    return [{"title": i.findtext("title"), "url": i.findtext("link"),
             "published": i.findtext("pubDate")}
            for i in ET.fromstring(r.content).iter("item")][:25], stamp

def transactions():
    r, stamp = fetch("chain", 60)
    return r.json(), stamp
