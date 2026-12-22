"""Secure AI Chatbot service with input validation, in-memory fallback rate limiting, and guardrails via Groq."""
from __future__ import annotations

import logging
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
_IN_MEMORY_RATE_LIMIT = {}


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


def process_chat_query(db: Session, message: str, history: list[dict[str, str]] | None = None, client_ip: str = "127.0.0.1") -> dict[str, Any]:
    """Process chat query securely with system guardrails and multi-horizon market context."""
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

    q_low = clean_msg.lower()

    # Answer price questions from saved data BEFORE fetching any forecasts (< 0.001s)
    if any(k in q_low for k in ["price", "how much is btc", "btc price", "cost of btc", "worth"]):
        try:
            ticker, _, _, _ = fetch_live_ticker(ttl=30)
            btc_price = ticker.get("btc", {}).get("price", 0.0)
            btc_change = ticker.get("btc", {}).get("change_24h", 0.0) * 100
            if btc_price > 0:
                return {
                    "response": f"Bitcoin is currently trading at ${btc_price:,.2f} ({btc_change:+.2f}% over the last 24 hours).",
                    "engine": "Direct (Saved Context)",
                    "disclaimer": "Educational only, not financial advice.",
                }
        except Exception:
            pass

    # 4. Gather live backend market context & all multi-horizon forecasts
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

    btc_price = ticker.get("btc", {}).get("price", 0.0)
    btc_change = ticker.get("btc", {}).get("change_24h", 0.0) * 100

    # 5. Fixed System Prompt & Guardrails
    system_prompt = (
        "Answer in at most 2 short sentences (2 lines). Plain text only: no markdown, no bold, no bullet points, no tables. "
        "Give just the number or fact asked for from the live data. "
        "If asking about forecasts, give the predicted price. "
        "If the data is not available or the question is off-topic, reply exactly: I don't know based on the project's data. "
        "For buy/sell questions reply in 1 sentence: I can't give investment advice, plus the current price."
    )

    btc_price = ticker.get("btc", {}).get("price", 0.0)
    btc_change = ticker.get("btc", {}).get("change_24h", 0.0) * 100
    direction = market_dash.get("market_direction", "Neutral")
    fng_val = fng.get("value", "N/A")
    fng_label = fng.get("label", "Unknown")

    market_context = (
        f"Live Market Data Context:\n"
        f"- BTC Price: ${btc_price:,.2f} ({btc_change:+.2f}% 24h)\n"
        f"- Market Direction: {direction} (Score: {market_dash.get('market_score', 0)})\n"
        f"- Fear & Greed Index: {fng_val}/100 ({fng_label})\n"
        f"- Volatility Regime: {market_dash.get('volatility_regime', 'N/A')} ({market_dash.get('volatility_annualised', 0)*100:.1f}% annualised)\n"
        f"- 1h Forecast: ${fc_1h.get('predicted', 0):,.2f} (80% Range: ${fc_1h.get('low', 0):,.2f} - ${fc_1h.get('high', 0):,.2f}, Beats Baseline: {fc_1h.get('beats_naive')}, Model MAE: {fc_1h.get('mae', 0)*100:.2f}% vs Naive: {fc_1h.get('naive_mae', 0)*100:.2f}%)\n"
        f"- 24h Forecast: ${fc_24h.get('predicted', 0):,.2f} (80% Range: ${fc_24h.get('low', 0):,.2f} - ${fc_24h.get('high', 0):,.2f}, Beats Baseline: {fc_24h.get('beats_naive')}, Model MAE: {fc_24h.get('mae', 0)*100:.2f}% vs Naive: {fc_24h.get('naive_mae', 0)*100:.2f}%)\n"
        f"- 7d Forecast: ${fc_7d.get('predicted', 0):,.2f} (80% Range: ${fc_7d.get('low', 0):,.2f} - ${fc_7d.get('high', 0):,.2f}, Beats Baseline: {fc_7d.get('beats_naive')}, Model MAE: {fc_7d.get('mae', 0)*100:.2f}% vs Naive: {fc_7d.get('naive_mae', 0)*100:.2f}%)\n"
        f"- 30d Forecast: ${fc_30d.get('predicted', 0):,.2f} (80% Range: ${fc_30d.get('low', 0):,.2f} - ${fc_30d.get('high', 0):,.2f}, Beats Baseline: {fc_30d.get('beats_naive')}, Model MAE: {fc_30d.get('mae', 0)*100:.2f}% vs Naive: {fc_30d.get('naive_mae', 0)*100:.2f}%)\n"
    )

    logger.info("Processing chat query (length=%d, history_turns=%d)", len(clean_msg), len(safe_history))

    response_text, engine_str, err_reason = call_groq_llm(
        system_prompt=system_prompt,
        messages=safe_history + [{"role": "user", "content": clean_msg}],
        market_context=market_context,
    )

    if "Rule-based" in engine_str:
        response_text = generate_rule_based_chat_response(clean_msg, ticker, fng, fc_24h, market_dash)

    response_text = post_process_chat_response(response_text)

    return {
        "response": response_text,
        "engine": engine_str,
        "disclaimer": "Educational only, not financial advice.",
    }


def post_process_chat_response(text: str) -> str:
    """Post-process chat response for plain text, at most 2 sentences, removing markdown."""
    if not text:
        return "I don't know based on the project's data."
    cleaned = text
    for char in ('*', '#', '|', '-'):
        cleaned = cleaned.replace(char, '')
    cleaned = cleaned.replace('\u202f', ' ').replace('\u2011', '-')
    cleaned = ' '.join(cleaned.split())
    import re
    sentences = re.split(r'(?<=[.!?])\s+', cleaned)
    valid_sentences = [s for s in sentences if "I don't know" not in s]
    if valid_sentences:
        sentences = valid_sentences
    if len(sentences) > 2:
        sentences = sentences[:2]
    return ' '.join(sentences).strip()


def generate_rule_based_chat_response(msg: str, ticker: dict, fng: dict, forecast: dict, market: dict) -> str:
    """Generate intelligent responses using backend market context without disclosing system prompt."""
    q = msg.lower()
    btc_price = ticker.get("btc", {}).get("price", 0.0)
    btc_change = ticker.get("btc", {}).get("change_24h", 0.0) * 100
    direction = market.get("market_direction", "Neutral")
    fng_val = fng.get("value", "N/A")
    fng_label = fng.get("label", "Unknown")
    pred_price = forecast.get("predicted", 0.0)

    if any(k in q for k in ["price", "bitcoin", "btc", "how is"]):
        return f"Bitcoin price is ${btc_price:,.2f}."
    if any(k in q for k in ["forecast", "prediction", "tomorrow", "predict", "next month", "24 hour"]):
        return f"The 24-hour Bitcoin price forecast is ${pred_price:,.2f}."
    if any(k in q for k in ["sentiment", "fear", "greed", "mood"]):
        return f"The Fear & Greed Index is {fng_val}/100 ({fng_label})."
    if any(k in q for k in ["bullish", "bearish", "trend", "market"]):
        return f"Market direction is {direction}."
    if any(k in q for k in ["advice", "buy", "sell", "trade", "invest"]):
        return f"I can't give investment advice, plus the current price is ${btc_price:,.2f}."

    return "I don't know based on the project's data."
