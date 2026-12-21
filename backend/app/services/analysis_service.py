"""AI Market Analysis service combining ticker, Fear & Greed, and multi-horizon forecasts via xAI Grok."""
from datetime import datetime, timezone
import logging
from typing import Any

from sqlalchemy.orm import Session

from backend.app.core.cache import RedisCache, get_cache, make_cache_key
from backend.app.core.config import get_settings
from backend.app.services._common import FORECAST_NOTE, get_cached_or_compute
from backend.app.services.llm_client import call_grok_llm
from backend.app.services.prediction_service import get_bitcoin_predictions, get_market_prediction_dashboard
from backend.data import fetch_fear_and_greed, fetch_live_ticker

logger = logging.getLogger(__name__)


def get_ai_market_analysis(db: Session, cache: RedisCache | None = None) -> dict[str, Any]:
    """Build AI market analysis from existing backend endpoints using xAI Grok."""
    cfg = get_settings()
    cache_client = cache or get_cache()
    key = make_cache_key("ai_analysis", "market")

    def _compute() -> dict[str, Any]:
        stamp = datetime.now(timezone.utc).isoformat()

        # Gather underlying indicators & multi-horizon forecasts
        try:
            ticker, _, ticker_src, _ = fetch_live_ticker(ttl=30)
        except Exception:
            ticker = {"btc": {"price": 0.0, "change_24h": 0.0}, "eth": {"price": 0.0, "change_24h": 0.0}}

        try:
            fng, _, _ = fetch_fear_and_greed(ttl=3600)
        except Exception:
            fng = {"value": None, "label": "Unavailable", "unavailable": True}

        try:
            fc_1h = get_bitcoin_predictions(db, horizon="1h", cache=cache_client)
        except Exception:
            fc_1h = {}
        try:
            fc_24h = get_bitcoin_predictions(db, horizon="24h", cache=cache_client)
        except Exception:
            fc_24h = {"predicted": 0.0, "beats_naive": False, "mae": 0.0, "naive_mae": 0.0}
        try:
            fc_7d = get_bitcoin_predictions(db, horizon="7d", cache=cache_client)
        except Exception:
            fc_7d = {}
        try:
            fc_30d = get_bitcoin_predictions(db, horizon="30d", cache=cache_client)
        except Exception:
            fc_30d = {}

        try:
            market_dash = get_market_prediction_dashboard(db, cache=cache_client)
        except Exception:
            market_dash = {"market_direction": "Neutral", "btc_trend": "Neutral", "eth_trend": "Neutral"}

        indicators = {
            "ticker": ticker,
            "fear_and_greed": fng,
            "forecast_1h": fc_1h,
            "forecast_24h": fc_24h,
            "forecast_7d": fc_7d,
            "forecast_30d": fc_30d,
            "market_prediction": market_dash,
        }

        evidence = [
            {"field": "btc_price", "value": ticker.get("btc", {}).get("price"), "source": ticker.get("source", "ticker")},
            {"field": "btc_change_24h", "value": ticker.get("btc", {}).get("change_24h"), "source": ticker.get("source", "ticker")},
            {"field": "fear_and_greed_score", "value": fng.get("value"), "source": fng.get("source", "fng")},
            {"field": "market_direction", "value": market_dash.get("market_direction"), "source": "rule-based-indicator"},
            {"field": "forecast_beats_naive", "value": fc_24h.get("beats_naive"), "source": fc_24h.get("model", "model")},
        ]

        beats_naive = fc_24h.get("beats_naive", False)
        warning = None if beats_naive else "Model does not beat baseline"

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
            f"- 1h Forecast: ${fc_1h.get('predicted', 0):,.2f} (Range: ${fc_1h.get('low', 0):,.2f} - ${fc_1h.get('high', 0):,.2f}, Beats Baseline: {fc_1h.get('beats_naive')})\n"
            f"- 24h Forecast: ${fc_24h.get('predicted', 0):,.2f} (Range: ${fc_24h.get('low', 0):,.2f} - ${fc_24h.get('high', 0):,.2f}, Beats Baseline: {fc_24h.get('beats_naive')})\n"
            f"- 7d Forecast: ${fc_7d.get('predicted', 0):,.2f} (Range: ${fc_7d.get('low', 0):,.2f} - ${fc_7d.get('high', 0):,.2f}, Beats Baseline: {fc_7d.get('beats_naive')})\n"
            f"- 30d Forecast: ${fc_30d.get('predicted', 0):,.2f} (Range: ${fc_30d.get('low', 0):,.2f} - ${fc_30d.get('high', 0):,.2f}, Beats Baseline: {fc_30d.get('beats_naive')})\n"
        )

        system_prompt = (
            "You are CryptoIntel AI, a professional, factual cryptocurrency analyst. "
            "Provide a comprehensive multi-horizon market analysis based ONLY on the provided market data context. "
            "Include short-term and long-term outlooks, uncertainty ranges, and model baseline performance notes. "
            "You MUST NOT provide buy, sell, or financial investment advice."
        )

        user_prompt = "Provide a comprehensive market analysis overview combining current indicators and multi-horizon forecasts."

        summary, engine_str, err_reason = call_grok_llm(
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            market_context=market_context,
        )

        summary = post_process_summary(summary)

        ai_unavailable = not cfg.xai_api_key.strip() or "Rule-based" in engine_str

        if ai_unavailable:
            summary = (
                f"Market direction is currently {direction} "
                f"with BTC trading at ${btc_price:,.2f} ({btc_change:+.2f}% 24h). "
                f"Fear & Greed Index is {fng_val} ({fng_label})."
            )

        return {
            "ai_unavailable": ai_unavailable,
            "engine": engine_str,
            "summary": summary,
            "indicators": indicators,
            "evidence": evidence,
            "beats_naive": beats_naive,
            "beats_naive_warning": warning,
            "disclaimer": "Educational only, not financial advice.",
            "updated": stamp,
        }

    return get_cached_or_compute(cache_client, key, cfg.cache_ttl_analysis, _compute)


def post_process_summary(text: str) -> str:
    if not text:
        return ""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    filtered = [s for s in sentences if not any(k in s.lower() for k in ["baseline", "beats baseline", "does not beat", "model prediction status"])]
    return ' '.join(filtered).strip()
