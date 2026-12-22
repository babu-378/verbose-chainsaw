"""Secure AI Chatbot service with input validation, in-memory fallback rate limiting, and guardrails via Groq."""
from __future__ import annotations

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

    # 4. Gather live backend market context & multi-horizon forecasts (1h, 24h, 7d, 30d)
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
    direction = market_dash.get("market_direction", "Neutral")
    fng_val = fng.get("value", "N/A")
    fng_label = fng.get("label", "Unknown")

    # 5. System Prompt & Context for Groq LLM
    system_prompt = (
        "You are CryptoIntel AI, an expert cryptocurrency and Bitcoin assistant. "
        "Understand and reply naturally in the user's language (English, Tamil script, or Tanglish/Tamil written in Latin script).\n"
        "Guidelines:\n"
        "1. Greetings (e.g. 'hi', 'hello', 'vanakkam'): reply warmly and naturally in the user's language.\n"
        "2. General crypto questions (e.g. 'what is bitcoin'): answer naturally and clearly using your knowledge.\n"
        "3. Current price questions: use the live market price data provided in context.\n"
        "4. Future price questions (e.g. 'bitcoin price next week' means 7d horizon): use saved predictions for the matching horizon (1h, 24h, 7d, 30d) from context. Show current price, predicted price or range, direction, and confidence/directional accuracy only if those fields exist. State clearly that it is an estimate, not a guarantee.\n"
        "5. Never invent numbers. If a forecast for the requested horizon is unavailable or missing in context, explicitly state that forecast data is unavailable for that horizon.\n"
        "6. Keep responses concise and helpful (1-3 sentences). Plain text only: no markdown, no asterisks, no bullet points, no tables."
    )

    market_context = (
        f"Live Market Data & Forecast Context:\n"
        f"- BTC Current Price: ${btc_price:,.2f} ({btc_change:+.2f}% 24h)\n"
        f"- Market Direction: {direction} (Score: {market_dash.get('market_score', 0)})\n"
        f"- Fear & Greed Index: {fng_val}/100 ({fng_label})\n"
        f"{_format_forecast_context(fc_1h, '1h Forecast (Next Hour)')}\n"
        f"{_format_forecast_context(fc_24h, '24h Forecast (Tomorrow / Next Day)')}\n"
        f"{_format_forecast_context(fc_7d, '7d Forecast (Next Week)')}\n"
        f"{_format_forecast_context(fc_30d, '30d Forecast (Next Month)')}\n"
    )

    logger.info("Processing chat query (length=%d, history_turns=%d)", len(clean_msg), len(safe_history))

    response_text, engine_str, err_reason = call_groq_llm(
        system_prompt=system_prompt,
        messages=safe_history + [{"role": "user", "content": clean_msg}],
        market_context=market_context,
    )

    forecasts_map = {"1h": fc_1h, "24h": fc_24h, "7d": fc_7d, "30d": fc_30d}
    if "Rule-based" in engine_str:
        response_text = generate_rule_based_chat_response(clean_msg, ticker, fng, forecasts_map, market_dash)

    response_text = post_process_chat_response(response_text)

    return {
        "response": response_text,
        "engine": engine_str,
        "disclaimer": "Educational only, not financial advice.",
    }


def post_process_chat_response(text: str) -> str:
    """Post-process chat response for plain text, removing markdown formatting."""
    if not text or not text.strip():
        return "I am CryptoIntel AI assistant. How can I help you with Bitcoin and crypto today?"
    cleaned = text
    for char in ('*', '#', '|'):
        cleaned = cleaned.replace(char, '')
    cleaned = cleaned.replace('\u202f', ' ').replace('\u2011', '-')
    cleaned = ' '.join(cleaned.split())
    sentences = re.split(r'(?<=[.!?])\s+', cleaned)
    if len(sentences) > 3:
        sentences = sentences[:3]
    return ' '.join(sentences).strip()


def generate_rule_based_chat_response(msg: str, ticker: dict, fng: dict, forecasts: dict, market: dict) -> str:
    """Generate intelligent responses using backend market context without disclosing system prompt."""
    q = msg.lower().strip()
    btc_price = ticker.get("btc", {}).get("price", 0.0)
    btc_change = ticker.get("btc", {}).get("change_24h", 0.0) * 100
    direction = market.get("market_direction", "Neutral")
    fng_val = fng.get("value", "N/A")
    fng_label = fng.get("label", "Unknown")

    is_tamil_script = any('\u0b80' <= c <= '\u0bff' for c in msg)
    is_tanglish = any(w in q for w in ["vanakkam", "vanakam", "enna", "pathu", "sollo", "theriuma", "ilaya", "ama", "nalla", "kudungu", "varum", "pogum", "ippo", "udhavi", "pathi"])

    # 1. Greetings (English, Tamil, Tanglish)
    if any(k in q for k in ["hi", "hello", "hey", "vanakkam", "vanakam", "namaste", "greetings", "வணக்கம்", "start"]):
        if is_tamil_script:
            return "வணக்கம்! பிட்காயின் மற்றும் கிரிப்டோ தகவல்களுக்கு எவ்வாறு உதவ வேண்டும்?"
        elif is_tanglish or "vanakkam" in q or "vanakam" in q:
            return "Vanakkam! Bitcoin matrum crypto analysis pathi enna udhavi venum?"
        return "Hello! How can I help you with Bitcoin and crypto insights today?"

    # 2. General crypto / What is Bitcoin
    if any(k in q for k in ["what is bitcoin", "bitcoin na enna", "what is crypto", "crypto na enna", "bitcoin explanation", "பிட்காயின் என்றால் என்ன", "tell me about bitcoin"]):
        if is_tamil_script:
            return "பிட்காயின் என்பது 2009 இல் உருவாக்கப்பட்ட ஒரு பரவலாக்கப்பட்ட டிஜிட்டல் நாணயம் ஆகும்."
        elif is_tanglish:
            return "Bitcoin enbadhu 2009-il uruvakappatta decentralized digital currency."
        return "Bitcoin is a decentralized digital currency created in 2009 that enables peer-to-peer transactions without a central bank."

    # 3. Future price / Horizon matching (7d, 24h, 1h, 30d)
    fc_1h = forecasts.get("1h", {})
    fc_24h = forecasts.get("24h", {})
    fc_7d = forecasts.get("7d", {})
    fc_30d = forecasts.get("30d", {})

    target_horizon = None
    horizon_label = ""
    fc_target = {}

    if any(k in q for k in ["next week", "7d", "7 days", "week", "weekly", "அடுத்த வாரம்"]):
        target_horizon = "7d"
        horizon_label = "next week (7d)"
        fc_target = fc_7d
    elif any(k in q for k in ["tomorrow", "24h", "24 hour", "next day", "daily"]):
        target_horizon = "24h"
        horizon_label = "24h (tomorrow)"
        fc_target = fc_24h
    elif any(k in q for k in ["1h", "next hour", "hour", "hourly"]):
        target_horizon = "1h"
        horizon_label = "1h (next hour)"
        fc_target = fc_1h
    elif any(k in q for k in ["next month", "30d", "30 days", "month", "monthly"]):
        target_horizon = "30d"
        horizon_label = "30d (next month)"
        fc_target = fc_30d
    elif any(k in q for k in ["forecast", "prediction", "predict", "future", "கணிப்பு"]):
        target_horizon = "24h"
        horizon_label = "24h"
        fc_target = fc_24h

    if target_horizon:
        pred = fc_target.get("predicted", 0.0)
        low = fc_target.get("low", 0.0)
        high = fc_target.get("high", 0.0)
        acc = fc_target.get("directional_accuracy")

        if pred and float(pred) > 0:
            pred_f = float(pred)
            low_f = float(low) if low else 0.0
            high_f = float(high) if high else 0.0
            acc_f = float(acc) if acc else None

            if is_tamil_script:
                msg_parts = [f"{horizon_label} க்கான பிட்காயின் தற்போதைய விலை ${btc_price:,.2f}."]
                if low_f > 0 and high_f > 0:
                    msg_parts.append(f"கணிக்கப்பட்ட விலை ${pred_f:,.2f} (எல்லை: ${low_f:,.2f} - ${high_f:,.2f}).")
                else:
                    msg_parts.append(f"கணிக்கப்பட்ட விலை ${pred_f:,.2f}.")
                if direction:
                    msg_parts.append(f"சந்தை திசை: {direction}.")
                if acc_f is not None and acc_f > 0:
                    msg_parts.append(f"துல்லியம்: {acc_f * 100:.1f}%.")
                msg_parts.append("இது ஒரு மதிப்பீடு மட்டுமே, உத்தரவாதம் அல்ல.")
                return " ".join(msg_parts)
            elif is_tanglish:
                msg_parts = [f"{horizon_label}-ku Bitcoin current price ${btc_price:,.2f}."]
                if low_f > 0 and high_f > 0:
                    msg_parts.append(f"Predicted price ${pred_f:,.2f} (range: ${low_f:,.2f} - ${high_f:,.2f}).")
                else:
                    msg_parts.append(f"Predicted price ${pred_f:,.2f}.")
                if direction:
                    msg_parts.append(f"Market direction: {direction}.")
                if acc_f is not None and acc_f > 0:
                    msg_parts.append(f"Accuracy: {acc_f * 100:.1f}%.")
                msg_parts.append("Idhu oru estimate thaan, guarantee illai.")
                return " ".join(msg_parts)
            else:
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
            if is_tamil_script:
                return f"பிட்காயின் தற்போதைய விலை ${btc_price:,.2f}. {horizon_label} க்கான கணிப்பு தற்போது கிடைக்கவில்லை. கணிப்புகள் மதிப்பீடுகள் மட்டுமே."
            elif is_tanglish:
                return f"Bitcoin current price ${btc_price:,.2f}. {horizon_label} forecast ippo available illai. Forecasts estimate thaan, guarantee illai."
            else:
                return f"Bitcoin's current price is ${btc_price:,.2f}. The forecast for {horizon_label} is currently unavailable. Note: Forecasts are algorithmic estimates, not guarantees."

    # 4. Current price questions
    if any(k in q for k in ["price", "how much is btc", "btc price", "cost of btc", "worth", "now", "current", "விலை"]):
        if is_tamil_script:
            return f"பிட்காயின் தற்போதைய விலை ${btc_price:,.2f} ({btc_change:+.2f}% 24 மணிநேரத்தில்)."
        elif is_tanglish:
            return f"Bitcoin current price ${btc_price:,.2f} ({btc_change:+.2f}% 24h-il)."
        return f"Bitcoin is currently trading at ${btc_price:,.2f} ({btc_change:+.2f}% over the last 24 hours)."

    # Fallback
    if is_tamil_script:
        return f"பிட்காயின் தற்போதைய விலை ${btc_price:,.2f}. சந்தை திசை {direction}."
    elif is_tanglish:
        return f"Bitcoin current price ${btc_price:,.2f}. Market direction {direction}."
    return f"Bitcoin is currently trading at ${btc_price:,.2f}. Market direction is {direction}. Feel free to ask about specific forecasts like 'bitcoin price next week'!"
