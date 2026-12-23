"""Secure AI Chatbot service with input validation, in-memory fallback rate limiting, and guardrails via Groq."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import re
import time
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.services.llm_client import call_groq_llm
from backend.app.services.prediction_service import get_bitcoin_predictions, get_market_prediction_dashboard
from backend.data import fetch_fear_and_greed, fetch_live_ticker

logger = logging.getLogger(__name__)

# In-memory fallback rate limiter storage: {ip_str: [timestamps]}
_IN_MEMORY_RATE_LIMIT: dict[str, list[float]] = {}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_price_history",
            "description": "Fetch historical daily price candles (open, high, low, close, volume) for BTC or ETH over a date range. Call this tool when asked about historical prices for specific dates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "coin": {
                        "type": "string",
                        "enum": ["BTC", "ETH"],
                        "description": "Cryptocurrency symbol, either BTC or ETH"
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date in YYYY-MM-DD format"
                    }
                },
                "required": ["coin", "start_date", "end_date"]
            }
        }
    }
]


def _has_word(text: str, words: list[str]) -> bool:
    """Check if text contains any of words as a whole word (using regex \\b)."""
    for w in words:
        if re.search(r"\b" + re.escape(w) + r"\b", text, re.IGNORECASE):
            return True
    return False


def check_in_memory_rate_limit(client_ip: str, limit_per_min: int = 20) -> bool:
    """Sliding-window in-memory rate limiter fallback when Redis is unreachable."""
    now = time.time()
    window = 60.0
    timestamps = _IN_MEMORY_RATE_LIMIT.setdefault(client_ip, [])
    timestamps[:] = [t for t in timestamps if now - t < window]
    if len(timestamps) >= limit_per_min:
        return False
    timestamps.append(now)
    return True


def sanitize_input(text: str, max_len: int) -> str:
    """Sanitize and validate chat input."""
    if not text or not isinstance(text, str):
        raise HTTPException(status_code=422, detail="Message cannot be empty.")
    cleaned = text.strip()
    if len(cleaned) > max_len:
        raise HTTPException(
            status_code=422,
            detail=f"Message exceeds maximum length of {max_len} characters.",
        )
    return cleaned


def get_price_history(coin: str, start_date: str, end_date: str, db: Session | None = None) -> dict[str, Any]:
    """Fetch historical daily price candles for BTC or ETH between start_date and end_date (YYYY-MM-DD)."""
    norm_coin = (coin or "BTC").upper().strip()
    if any(k in norm_coin for k in ["ETH", "ETHER", "ETHIRIUM", "ETHEREUM"]):
        symbol_pair = "ETHUSDT"
        db_symbol = "ETH-USDT"
        coin_code = "ETH"
    else:
        symbol_pair = "BTCUSDT"
        db_symbol = "BTC-USDT"
        coin_code = "BTC"

    try:
        dt_start = datetime.strptime(start_date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        dt_end = datetime.strptime(end_date.strip(), "%Y-%m-%d").replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
    except Exception as exc:
        return {"error": f"Invalid date format: {exc}. Required YYYY-MM-DD."}

    start_ms = int(dt_start.timestamp() * 1000)
    end_ms = int(dt_end.timestamp() * 1000)

    candles = []

    # 1. Query DB first if session available
    if db is not None:
        try:
            from sqlalchemy import select
            from backend.app.db.models import MarketCandle
            stmt = (
                select(MarketCandle)
                .where(MarketCandle.symbol == db_symbol)
                .where(MarketCandle.timestamp >= dt_start)
                .where(MarketCandle.timestamp <= dt_end)
                .order_by(MarketCandle.timestamp.asc())
            )
            rows = db.scalars(stmt).all()
            if rows:
                candles = [
                    {
                        "date": r.timestamp.strftime("%Y-%m-%d"),
                        "open": float(r.open),
                        "high": float(r.high),
                        "low": float(r.low),
                        "close": float(r.close),
                        "volume": float(r.volume),
                    }
                    for r in rows
                ]
        except Exception as db_exc:
            logger.warning("DB query for price history failed: %s", db_exc)

    # 2. Query Binance klines API (https://data-api.binance.vision/api/v3/klines)
    if not candles:
        try:
            from backend.app.core.http_client import get_capped
            from backend.data import SOURCES, _HEADERS
            url = SOURCES.get("market", "https://data-api.binance.vision/api/v3/klines")
            params = {
                "symbol": symbol_pair,
                "interval": "1d",
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": 1000,
            }
            resp = get_capped(url, params=params, headers=_HEADERS, timeout=(3, 8), max_wall=6.0)
            data = resp.json()
            if isinstance(data, list):
                for k in data:
                    ts_sec = int(k[0]) // 1000
                    d_str = datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%d")
                    candles.append({
                        "date": d_str,
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                    })
        except Exception as api_exc:
            logger.warning("Binance klines API fetch failed: %s", api_exc)

    if not candles:
        return {
            "coin": coin_code,
            "start_date": start_date,
            "end_date": end_date,
            "status": "No historical price data available for this range."
        }

    start_price = candles[0]["close"]
    end_price = candles[-1]["close"]
    high_price = max(c["high"] for c in candles)
    low_price = min(c["low"] for c in candles)
    pct_change = ((end_price - start_price) / (start_price + 1e-9)) * 100

    return {
        "coin": coin_code,
        "start_date": start_date,
        "end_date": end_date,
        "start_price": start_price,
        "end_price": end_price,
        "highest_price": high_price,
        "lowest_price": low_price,
        "period_change_pct": round(pct_change, 2),
        "total_days": len(candles),
        "sample_candles": candles if len(candles) <= 7 else [candles[0], candles[len(candles)//2], candles[-1]],
    }


def _detect_relative_date_query(q_low: str, today_dt: datetime) -> tuple[str | None, str | None, str | None, str | None]:
    """Detect relative date queries in Python and calculate exact start_date and end_date (YYYY-MM-DD)."""
    is_eth = _has_word(q_low, ["eth", "ethereum", "ethirium", "etherium", "etheream", "etherum"])
    coin = "ETH" if is_eth else "BTC"

    if _has_word(q_low, ["yesterday"]):
        s_date = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        return coin, s_date, s_date, "yesterday"
    if "last week" in q_low or "past week" in q_low:
        s_date = (today_dt - timedelta(days=7)).strftime("%Y-%m-%d")
        e_date = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        return coin, s_date, e_date, "last week"
    if "last month" in q_low or "past month" in q_low:
        s_date = (today_dt - timedelta(days=30)).strftime("%Y-%m-%d")
        e_date = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        return coin, s_date, e_date, "last month"
    if "last year" in q_low or "past year" in q_low:
        s_date = (today_dt - timedelta(days=365)).strftime("%Y-%m-%d")
        e_date = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        return coin, s_date, e_date, "last year"

    return None, None, None, None


def _format_forecast_context(fc: dict[str, Any], label: str) -> str:
    """Format forecast dict into context string for Groq system prompt."""
    if not fc or not isinstance(fc, dict):
        return f"- {label}: Forecast data unavailable"
    pred = fc.get("predicted", 0.0)
    if not pred or float(pred) <= 0:
        return f"- {label}: Forecast data unavailable"
    curr = fc.get("current_price") or fc.get("last_close") or 0.0
    low = fc.get("low", 0.0)
    high = fc.get("high", 0.0)
    acc = fc.get("directional_accuracy")
    acc_str = f"{acc * 100:.1f}%" if (acc is not None and float(acc) > 0) else "N/A"
    beats = fc.get("beats_naive")
    return (
        f"- {label}: Predicted ${float(pred):,.2f} (Current: ${float(curr):,.2f}, 80% Range: ${float(low):,.2f} - ${float(high):,.2f}, "
        f"Directional Accuracy: {acc_str}, Beats Baseline: {beats})"
    )


def process_chat_query(db: Session, message: str, history: list[dict[str, str]] | None = None, client_ip: str = "127.0.0.1") -> dict[str, Any]:
    """Process chat query securely with system guardrails, pre-computed Python dates, and historical price tools."""
    cfg = get_settings()

    # 1. Input length validation
    clean_msg = sanitize_input(message, cfg.chat_max_input_length)

    # 2. History cap (max chat_history_limit turns)
    safe_history = []
    if history and isinstance(history, list):
        safe_history = history[-cfg.chat_history_limit:]

    # 3. Rate limiting (Redis / fallback in-memory)
    try:
        from backend.app.core.cache import get_cache
        cache = get_cache()
        r_client = cache.client
        rate_key = f"rate_limit:chat:{client_ip}"
        current_count = r_client.get(rate_key)
        if current_count is not None and int(current_count) >= cfg.chat_rate_limit_per_min:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again later.")
        pipe = r_client.pipeline()
        pipe.incr(rate_key)
        pipe.expire(rate_key, 60)
        pipe.execute()
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Redis rate limiter failed (%s); using in-memory fallback rate limiter", exc)
        if not check_in_memory_rate_limit(client_ip, cfg.chat_rate_limit_per_min):
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again later.")

    # 4. Gather live backend market context & multi-horizon forecasts
    try:
        ticker, _, _, _ = fetch_live_ticker(ttl=30)
        fng, _, _ = fetch_fear_and_greed(ttl=3600)
        fc_1h = get_bitcoin_predictions(db, horizon="1h")
        fc_24h = get_bitcoin_predictions(db, horizon="24h")
        fc_7d = get_bitcoin_predictions(db, horizon="7d")
        fc_30d = get_bitcoin_predictions(db, horizon="30d")
        market_dash = get_market_prediction_dashboard(db)
    except Exception as exc:
        logger.warning("Could not fetch full market context for chat: %s", exc)
        ticker, fng, fc_1h, fc_24h, fc_7d, fc_30d, market_dash = {}, {}, {}, {}, {}, {}, {}

    today_dt = datetime.now(timezone.utc)
    today_str = today_dt.strftime("%Y-%m-%d")

    btc_price = ticker.get("btc", {}).get("price", 0.0)
    btc_change = ticker.get("btc", {}).get("change_24h", 0.0) * 100

    eth_price = ticker.get("eth", {}).get("price")
    eth_change = ticker.get("eth", {}).get("change_24h")
    eth_change_str = f"{eth_change * 100:+.2f}%" if eth_change is not None else "N/A"
    eth_price_str = f"${eth_price:,.2f} ({eth_change_str} 24h)" if eth_price else "Unavailable"

    direction = market_dash.get("market_direction", "Neutral")
    fng_val = fng.get("value", "N/A")
    fng_label = fng.get("label", "Unknown")

    q_low = clean_msg.lower()

    # Pre-compute relative dates in Python & pre-fetch price history to eliminate 2-step LLM tool calls & model year hallucinations
    rel_coin, rel_start, rel_end, rel_label = _detect_relative_date_query(q_low, today_dt)
    pre_fetched_history_ctx = ""
    if rel_coin and rel_start and rel_end:
        hist_data = get_price_history(rel_coin, rel_start, rel_end, db=db)
        if hist_data and "start_price" in hist_data:
            sp = hist_data["start_price"]
            ep = hist_data["end_price"]
            hp = hist_data["highest_price"]
            lp = hist_data["lowest_price"]
            chg = hist_data["period_change_pct"]
            pre_fetched_history_ctx = (
                f"\nPre-fetched Historical Price Data ({rel_coin} for {rel_label}, {rel_start} to {rel_end}):\n"
                f"- Start Price on {rel_start}: ${sp:,.2f}\n"
                f"- End Price on {rel_end}: ${ep:,.2f}\n"
                f"- Period Highest: ${hp:,.2f}\n"
                f"- Period Lowest: ${lp:,.2f}\n"
                f"- Period Change: {chg:+.2f}%\n"
            )

    system_prompt = (
        "You are CryptoIntel AI, an expert cryptocurrency and Bitcoin/Ethereum assistant. "
        f"Today's Date is {today_str} (UTC).\n"
        "Understand and reply naturally in the user's language (English, Tamil script, or Tanglish/Tamil written in Latin script).\n"
        "Guidelines:\n"
        "1. Greetings (e.g. 'hi', 'hello', 'vanakkam'): reply warmly and naturally in the user's language.\n"
        "2. General questions (e.g. 'what is bitcoin', 'India pm'): answer naturally, completely, and clearly using your general knowledge. Do not cut off mid-sentence.\n"
        "3. Live Price questions (e.g. 'bitcoin price now', 'ethirium price'): use the live market data provided in context. Understand spelling variations like 'ethirium', 'etherium', 'etheream' as Ethereum (ETH).\n"
        "4. Historical Price questions (e.g. 'bitcoin price last week', 'ethereum price yesterday', 'bitcoin price last year'): Use the exact Pre-fetched Historical Price Data provided in context (or call get_price_history for specific custom dates). Report the exact dates, start price, end price, highest/lowest, or period change. Do NOT invent dates or change the year.\n"
        "5. Future Price questions (e.g. 'bitcoin price next week' means 7d horizon): use the saved prediction for the matching horizon (1h, 24h, 7d, 30d) from context. Show current price, predicted price or range, direction, and confidence/directional accuracy only if those fields exist. State clearly that it is an estimate, not a guarantee.\n"
        "6. Forecast availability: Project forecasts exist ONLY for Bitcoin (BTC). For Ethereum (ETH) or any period without project predictions, explicitly state that forecasts are unavailable for ETH. NEVER invent numbers or forecasts.\n"
        "7. Format output as clean, plain text only: no markdown, no asterisks, no bullet points, no tables."
    )

    market_context = (
        f"Live Market Data & Forecast Context (As of {today_str}):\n"
        f"- BTC Current Price: ${btc_price:,.2f} ({btc_change:+.2f}% 24h)\n"
        f"- ETH Current Price: {eth_price_str}\n"
        f"- Market Direction: {direction} (Score: {market_dash.get('market_score', 0)})\n"
        f"- Fear & Greed Index: {fng_val}/100 ({fng_label})\n"
        f"- BTC 1h Forecast: {_format_forecast_context(fc_1h, '1h')}\n"
        f"- BTC 24h Forecast: {_format_forecast_context(fc_24h, '24h')}\n"
        f"- BTC 7d Forecast (Next Week): {_format_forecast_context(fc_7d, '7d')}\n"
        f"- BTC 30d Forecast (Next Month): {_format_forecast_context(fc_30d, '30d')}\n"
        f"- ETH Forecast: Forecast unavailable for Ethereum\n"
        f"{pre_fetched_history_ctx}"
    )

    def tool_executor(fn_name: str, fn_args: dict[str, Any]) -> dict[str, Any]:
        if fn_name == "get_price_history":
            coin = fn_args.get("coin", "BTC")
            start = fn_args.get("start_date", today_str)
            end = fn_args.get("end_date", today_str)
            # Correct any year hallucinations < 2024 to current year
            current_year = today_str[:4]
            try:
                s_yr = start.split("-")[0]
                if len(s_yr) == 4 and int(s_yr) < 2024:
                    start = f"{current_year}{start[4:]}"
                e_yr = end.split("-")[0]
                if len(e_yr) == 4 and int(e_yr) < 2024:
                    end = f"{current_year}{end[4:]}"
            except Exception:
                pass
            return get_price_history(coin, start, end, db)
        return {"error": f"Unknown tool '{fn_name}'"}

    logger.info("Processing chat query (length=%d, history_turns=%d)", len(clean_msg), len(safe_history))

    response_text, engine_str, err_reason = call_groq_llm(
        system_prompt=system_prompt,
        messages=safe_history + [{"role": "user", "content": clean_msg}],
        market_context=market_context,
        tools=TOOLS_SCHEMA,
        tool_executor=tool_executor,
    )

    forecasts_map = {"1h": fc_1h, "24h": fc_24h, "7d": fc_7d, "30d": fc_30d}
    if "Rule-based" in engine_str:
        response_text = generate_rule_based_chat_response(clean_msg, ticker, fng, forecasts_map, market_dash, db=db)

    response_text = post_process_chat_response(response_text)

    return {
        "response": response_text,
        "engine": engine_str,
        "disclaimer": "Educational only, not financial advice.",
    }


def post_process_chat_response(text: str) -> str:
    """Post-process chat response for plain text, removing markdown formatting."""
    if not text or not text.strip():
        return "I am CryptoIntel AI assistant. How can I help you with Bitcoin and Ethereum today?"
    cleaned = text
    for char in ('*', '#', '|'):
        cleaned = cleaned.replace(char, '')
    cleaned = cleaned.replace('\u202f', ' ').replace('\u2011', '-')
    cleaned = ' '.join(cleaned.split())
    sentences = re.split(r'(?<=[.!?])\s+', cleaned)
    if len(sentences) > 6:
        sentences = sentences[:6]
    return ' '.join(sentences).strip()


def generate_rule_based_chat_response(msg: str, ticker: dict, fng: dict, forecasts: dict, market: dict, db: Session | None = None) -> str:
    """Generate intelligent responses using backend market context without disclosing system prompt."""
    q = msg.lower().strip()
    btc_price = ticker.get("btc", {}).get("price", 0.0)
    btc_change = ticker.get("btc", {}).get("change_24h", 0.0) * 100

    eth_price = ticker.get("eth", {}).get("price")
    eth_change = ticker.get("eth", {}).get("change_24h")
    eth_change_pct = eth_change * 100 if eth_change is not None else 0.0

    direction = market.get("market_direction", "Neutral")
    fng_val = fng.get("value", "N/A")
    fng_label = fng.get("label", "Unknown")

    is_tamil_script = any('\u0b80' <= c <= '\u0bff' for c in msg)
    is_tanglish = any(w in q for w in ["vanakkam", "vanakam", "enna", "pathu", "sollo", "theriuma", "ilaya", "ama", "nalla", "kudungu", "varum", "pogum", "ippo", "udhavi", "pathi"])

    # Strict whole-word ETH match (prevents false matches on "whether", "together", "something")
    is_eth = _has_word(q, ["eth", "ethereum", "ethirium", "etherium", "etheream", "etherum", "எத்திரியம்"])

    # 1. Greetings (Strict whole-word matching prevents false matches on "ethirium" or "history")
    if _has_word(q, ["hi", "hello", "hey", "vanakkam", "vanakam", "namaste", "greetings", "வணக்கம்", "start"]):
        if is_tamil_script:
            return "வணக்கம்! பிட்காயின் மற்றும் எத்திரியம் கிரிப்டோ தகவல்களுக்கு எவ்வாறு உதவ வேண்டும்?"
        elif is_tanglish or "vanakkam" in q or "vanakam" in q:
            return "Vanakkam! Bitcoin matrum Ethereum crypto analysis pathi enna udhavi venum?"
        return "Hello! How can I help you with Bitcoin and Ethereum crypto insights today?"

    # 2. General questions (India pm, what is bitcoin, etc.)
    if "india pm" in q or "pm of india" in q or "prime minister of india" in q:
        return "The Prime Minister of India is Narendra Modi, who has been serving in office since May 2014."

    if any(k in q for k in ["what is bitcoin", "bitcoin na enna", "what is crypto", "crypto na enna", "bitcoin explanation", "பிட்காயின் என்றால் என்ன", "tell me about bitcoin"]):
        if is_tamil_script:
            return "பிட்காயின் என்பது 2009 இல் உருவாக்கப்பட்ட ஒரு பரவலாக்கப்பட்ட டிஜிட்டல் நாணயம் ஆகும்."
        elif is_tanglish:
            return "Bitcoin enbadhu 2009-il uruvakappatta decentralized digital currency."
        return "Bitcoin is a decentralized digital currency created in 2009 that enables peer-to-peer transactions without a central bank."

    # 3. Historical Price Questions (last week, yesterday, last month, last year)
    if any(k in q for k in ["last week", "yesterday", "last month", "last year", "history", "historical"]):
        today_dt = datetime.now(timezone.utc)
        coin_target = "ETH" if is_eth else "BTC"

        if "yesterday" in q:
            target_start = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
            target_end = target_start
            label = "yesterday"
        elif "last week" in q:
            target_start = (today_dt - timedelta(days=7)).strftime("%Y-%m-%d")
            target_end = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
            label = "last week"
        elif "last month" in q:
            target_start = (today_dt - timedelta(days=30)).strftime("%Y-%m-%d")
            target_end = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
            label = "last month"
        elif "last year" in q:
            target_start = (today_dt - timedelta(days=365)).strftime("%Y-%m-%d")
            target_end = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
            label = "last year"
        else:
            target_start = (today_dt - timedelta(days=7)).strftime("%Y-%m-%d")
            target_end = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
            label = "historical range"

        res_hist = get_price_history(coin_target, target_start, target_end, db=db)
        if res_hist and "start_price" in res_hist:
            sp = res_hist["start_price"]
            ep = res_hist["end_price"]
            hp = res_hist["highest_price"]
            lp = res_hist["lowest_price"]
            chg = res_hist["period_change_pct"]
            return (
                f"For {coin_target} {label} ({target_start} to {target_end}), "
                f"the start price was ${sp:,.2f} and end price was ${ep:,.2f} "
                f"(highest: ${hp:,.2f}, lowest: ${lp:,.2f}, period change: {chg:+.2f}%)."
            )
        else:
            return f"Historical price data for {coin_target} {label} ({target_start} to {target_end}) is currently unavailable."

    # 4. Future price / Horizon matching (7d, 24h, 1h, 30d)
    if any(k in q for k in ["next week", "7d", "7 days", "week", "tomorrow", "24h", "24 hour", "1h", "next hour", "30d", "next month", "forecast", "prediction", "predict", "future"]):
        if is_eth:
            eth_p_str = f"${eth_price:,.2f}" if eth_price else "N/A"
            return f"Ethereum (ETH) is currently trading at {eth_p_str}. Project forecasts are currently available only for Bitcoin (BTC). Ethereum forecasts are currently unavailable."

        fc_1h = forecasts.get("1h", {})
        fc_24h = forecasts.get("24h", {})
        fc_7d = forecasts.get("7d", {})
        fc_30d = forecasts.get("30d", {})

        target_horizon = "24h"
        horizon_label = "24h"
        fc_target = fc_24h

        if any(k in q for k in ["next week", "7d", "7 days", "week", "weekly"]):
            target_horizon = "7d"
            horizon_label = "next week (7d)"
            fc_target = fc_7d
        elif any(k in q for k in ["tomorrow", "24h", "24 hour", "next day"]):
            target_horizon = "24h"
            horizon_label = "24h (tomorrow)"
            fc_target = fc_24h
        elif any(k in q for k in ["1h", "next hour", "hour"]):
            target_horizon = "1h"
            horizon_label = "1h (next hour)"
            fc_target = fc_1h
        elif any(k in q for k in ["next month", "30d", "30 days", "month"]):
            target_horizon = "30d"
            horizon_label = "30d (next month)"
            fc_target = fc_30d

        pred = fc_target.get("predicted", 0.0)
        low = fc_target.get("low", 0.0)
        high = fc_target.get("high", 0.0)
        acc = fc_target.get("directional_accuracy")

        if pred and float(pred) > 0:
            pred_f = float(pred)
            low_f = float(low) if low else 0.0
            high_f = float(high) if high else 0.0
            acc_f = float(acc) if acc else None

            msg_parts = [f"For {horizon_label}, Bitcoin's current price is ${btc_price:,.2f}."]
            if low_f > 0 and high_f > 0:
                msg_parts.append(f"The predicted price is ${pred_f:,.2f} (80% range: ${low_f:,.2f} - ${high_f:,.2f}).")
            else:
                msg_parts.append(f"The predicted price is ${pred_f:,.2f}.")
            if direction:
                msg_parts.append(f"Market direction is {direction}.")
            if acc_f is not None and acc_f > 0:
                msg_parts.append(f"Directional accuracy is {acc_f * 100:.1f}%.")
            msg_parts.append("Note: This is an algorithmic estimate, not a guarantee.")
            return " ".join(msg_parts)
        else:
            return f"Bitcoin's current price is ${btc_price:,.2f}. The forecast for {horizon_label} is currently unavailable. Note: Forecasts are algorithmic estimates, not guarantees."

    # 5. Live price questions
    if is_eth:
        if eth_price:
            return f"Ethereum (ETH) is currently trading at ${eth_price:,.2f} ({eth_change_pct:+.2f}% over the last 24 hours)."
        else:
            return "Ethereum (ETH) live price data is currently unavailable."

    if any(k in q for k in ["price", "how much is btc", "btc price", "cost of btc", "worth", "now", "current"]):
        return f"Bitcoin is currently trading at ${btc_price:,.2f} ({btc_change:+.2f}% over the last 24 hours)."

    # 6. Fallback: If query is not a price/market question, say assistant is busy instead of giving a BTC price!
    if not any(k in q for k in ["btc", "bitcoin", "eth", "ethereum", "price", "market", "crypto", "trend", "sentiment", "predict", "forecast"]):
        return "The AI assistant is currently busy. Please try again in a moment."

    eth_p_str = f"${eth_price:,.2f}" if eth_price else "N/A"
    return f"Bitcoin is trading at ${btc_price:,.2f} ({btc_change:+.2f}% 24h) and Ethereum is at {eth_p_str}. Market direction is {direction}. Feel free to ask about historical prices or forecasts!"
