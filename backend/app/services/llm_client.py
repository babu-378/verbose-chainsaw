"""Shared LLM client helper for Groq (and optional xAI Grok) API."""
from __future__ import annotations

import logging
from typing import Any
import requests

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)

# Startup logging of AI provider and key status
def _log_ai_status() -> tuple[str, str, bool]:
    cfg = get_settings()
    provider = cfg.ai_provider.strip().lower()
    key = cfg.groq_api_key.strip() or cfg.xai_api_key.strip()
    logger.info("AI provider: %s, key loaded: %s", provider, bool(key))
    return provider, key, bool(key)

_PROVIDER, _KEY, _KEY_LOADED = _log_ai_status()


def call_groq_llm(system_prompt: str, messages: list[dict[str, str]], market_context: str) -> tuple[str, str, str]:
    """Call Groq API (or xAI fallback). Returns (response_text, engine_str, error_reason)."""
    cfg = get_settings()
    provider = cfg.ai_provider.strip().lower()
    key = cfg.groq_api_key.strip() or cfg.xai_api_key.strip()

    if not key:
        return "", "Rule-based (no API key)", "no API key"

    full_system = f"{system_prompt}\n\n{market_context}"
    full_messages = [{"role": "system", "content": full_system}]
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or m.get("text") or ""
        if role in ("user", "assistant") and content:
            full_messages.append({"role": role, "content": content})

    try:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": cfg.ai_model,
            "messages": full_messages,
            "temperature": cfg.ai_temperature,
            "max_tokens": cfg.ai_max_output_tokens,
        }
        resp = requests.post(url, json=payload, headers=headers, timeout=cfg.chat_timeout_seconds)
        if resp.status_code == 200:
            data = resp.json()
            choices = data.get("choices", [])
            if choices:
                msg_obj = choices[0].get("message", {})
                content = msg_obj.get("content", "").strip()
                if not content:
                    return "", "Rule-based (Groq error: empty response)", "empty response"
                return content, f"Groq ({cfg.ai_model})", ""
            return "", "Rule-based (Groq error: empty response)", "empty response"
        else:
            err_body = resp.text
            reason = f"HTTP {resp.status_code}"
            try:
                err_json = resp.json()
                if isinstance(err_json, dict):
                    err_detail = err_json.get("error") or err_json.get("message")
                    if isinstance(err_detail, dict):
                        err_msg = err_detail.get("message")
                        if err_msg:
                            reason = f"HTTP {resp.status_code} {err_msg}"
                    elif isinstance(err_detail, str):
                        reason = f"HTTP {resp.status_code} {err_detail}"
            except Exception:
                if err_body:
                    reason = f"HTTP {resp.status_code} {err_body[:100]}"
            return "", f"Rule-based (Groq error: {reason})", err_body
    except Exception as exc:
        err_msg = str(exc)
        logger.error("Groq API call exception: %s", err_msg)
        return "", f"Rule-based (Groq error: {type(exc).__name__})", err_msg


# Backward-compatible alias
def call_grok_llm(system_prompt: str, messages: list[dict[str, str]], market_context: str) -> tuple[str, str, str]:
    return call_groq_llm(system_prompt, messages, market_context)
