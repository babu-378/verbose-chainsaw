"""Shared LLM client helper for Groq (and optional xAI Grok) API."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable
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


def _post_with_429_retry(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> requests.Response:
    """Send POST request to Groq API with automatic HTTP 429 retry logic (once after suggested delay)."""
    resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    if resp.status_code == 429:
        retry_seconds = 3.0
        try:
            retry_after_hdr = resp.headers.get("Retry-After")
            if retry_after_hdr and retry_after_hdr.isdigit():
                retry_seconds = float(retry_after_hdr)
            else:
                m = re.search(r"try again in ([\d\.]+)s", resp.text, re.IGNORECASE)
                if m:
                    retry_seconds = float(m.group(1)) + 0.5
        except Exception:
            pass
        retry_seconds = max(1.0, min(10.0, retry_seconds))
        logger.warning("Groq API rate limit HTTP 429 received. Waiting %.1fs before retrying ONCE...", retry_seconds)
        time.sleep(retry_seconds)
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    return resp


def call_groq_llm(
    system_prompt: str,
    messages: list[dict[str, str]],
    market_context: str,
    tools: list[dict[str, Any]] | None = None,
    tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[str, str, str]:
    """Call Groq API (or xAI fallback) with tool execution support and HTTP 429 retry. Returns (response_text, engine_str, error_reason)."""
    cfg = get_settings()
    provider = cfg.ai_provider.strip().lower()
    key = cfg.groq_api_key.strip() or cfg.xai_api_key.strip()

    if not key:
        return "", "Rule-based (no API key)", "no API key"

    full_system = f"{system_prompt}\n\n{market_context}"
    full_messages: list[dict[str, Any]] = [{"role": "system", "content": full_system}]
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or m.get("text") or ""
        if role in ("user", "assistant") and content:
            full_messages.append({"role": role, "content": content})

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    payload: dict[str, Any] = {
        "model": cfg.ai_model,
        "messages": full_messages,
        "temperature": cfg.ai_temperature,
        "max_tokens": cfg.ai_max_output_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    try:
        resp = _post_with_429_retry(url, payload, headers, cfg.chat_timeout_seconds)
        if resp.status_code != 200:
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

        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            return "", "Rule-based (Groq error: empty response)", "empty response"

        msg_obj = choices[0].get("message", {})
        tool_calls = msg_obj.get("tool_calls")

        # Handle tool calling
        if tool_calls and tool_executor:
            logger.info("Groq returned %d tool call(s)", len(tool_calls))
            full_messages.append(msg_obj)

            for tc in tool_calls:
                fn_info = tc.get("function", {})
                fn_name = fn_info.get("name")
                raw_args = fn_info.get("arguments", "{}")
                try:
                    fn_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    fn_args = {}

                logger.info("Executing LLM tool call '%s' with args %s", fn_name, fn_args)
                tool_res = tool_executor(fn_name, fn_args)

                full_messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "name": fn_name,
                    "content": json.dumps(tool_res),
                })

            # Send second request with tool outputs
            payload_step2 = {
                "model": cfg.ai_model,
                "messages": full_messages,
                "temperature": cfg.ai_temperature,
                "max_tokens": cfg.ai_max_output_tokens,
            }
            resp2 = _post_with_429_retry(url, payload_step2, headers, cfg.chat_timeout_seconds)
            if resp2.status_code == 200:
                data2 = resp2.json()
                choices2 = data2.get("choices", [])
                if choices2:
                    content2 = choices2[0].get("message", {}).get("content", "").strip()
                    if content2:
                        return content2, f"Groq ({cfg.ai_model})", ""

        content = msg_obj.get("content", "").strip()
        if not content:
            return "", "Rule-based (Groq error: empty response)", "empty response"
        return content, f"Groq ({cfg.ai_model})", ""

    except Exception as exc:
        err_msg = str(exc)
        logger.error("Groq API call exception: %s", err_msg)
        return "", f"Rule-based (Groq error: {type(exc).__name__})", err_msg


# Backward-compatible alias
def call_grok_llm(system_prompt: str, messages: list[dict[str, str]], market_context: str) -> tuple[str, str, str]:
    return call_groq_llm(system_prompt, messages, market_context)
