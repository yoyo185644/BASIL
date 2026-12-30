"""Minimal chat client. Every setting comes from environment variables; nothing is read from the repository.

  BASIL_LLM_PROVIDER   "anthropic" (Anthropic Messages API or a compatible endpoint; default) or
                       "openai" (OpenAI chat completions API or a compatible endpoint)
  BASIL_LLM_MODEL      model name (required)
  BASIL_LLM_API_KEY    API key (required)
  BASIL_LLM_BASE_URL   endpoint URL (required, so that a key is never sent to an endpoint you did not name)
  BASIL_LLM_MAX_TOKENS output limit per call (default 4096)

The SDKs' own variables (ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, OPENAI_API_KEY, ...) are deliberately ignored.
The call structure (system / user messages, retry on empty reply and on HTTP 429) follows OpenRCA's api_router.py.
"""
from __future__ import annotations

import os
import time

TIMEOUT_S = 600.0
# real usage from API responses. input_tokens counts all prompt tokens; cached_input_tokens is the cache-read part of it
USAGE = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "cached_input_tokens": 0}


def _setting(name, default=None):
    value = str(os.environ.get(name, "") or "").strip()
    if value:
        return value
    if default is None:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env, fill it in and run `set -a; . ./.env; set +a`.")
    return default


def check_settings():
    """Fail early, before any index is built, if the LLM is not configured."""
    for name in ("BASIL_LLM_MODEL", "BASIL_LLM_API_KEY", "BASIL_LLM_BASE_URL"):
        _setting(name)
    if _setting("BASIL_LLM_PROVIDER", "anthropic") not in ("anthropic", "openai"):
        raise RuntimeError("BASIL_LLM_PROVIDER must be 'anthropic' or 'openai'.")


def _add_usage(inp, out, cached=0):
    USAGE["input_tokens"] += int(inp or 0)
    USAGE["output_tokens"] += int(out or 0)
    USAGE["calls"] += 1
    USAGE["cached_input_tokens"] += int(cached or 0)


def _anthropic_chat(messages, temperature, disable_thinking):
    import anthropic

    system = "\n\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
    kwargs = {
        "model": _setting("BASIL_LLM_MODEL"),
        "messages": [{"role": m["role"], "content": m.get("content", "")} for m in messages if m.get("role") in ("user", "assistant")],
        "max_tokens": int(_setting("BASIL_LLM_MAX_TOKENS", "4096")),
        # sent as raw body fields: newer SDK versions no longer accept `temperature` as an argument
        "extra_body": {"temperature": temperature},
    }
    if system:
        kwargs["system"] = system
    if disable_thinking:
        # DeepSeek's Anthropic-compatible endpoint thinks by default, which can use up the whole output budget
        kwargs["extra_body"]["thinking"] = {"type": "disabled"}
    client = anthropic.Anthropic(api_key=_setting("BASIL_LLM_API_KEY"), base_url=_setting("BASIL_LLM_BASE_URL"), timeout=TIMEOUT_S)
    resp = client.messages.create(**kwargs)
    u = getattr(resp, "usage", None)
    read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
    write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
    _add_usage(int(getattr(u, "input_tokens", 0) or 0) + read + write, getattr(u, "output_tokens", 0), read)
    return "\n".join(str(b.text) for b in resp.content if getattr(b, "text", None))


def _openai_chat(messages, temperature):
    from openai import OpenAI

    client = OpenAI(api_key=_setting("BASIL_LLM_API_KEY"), base_url=_setting("BASIL_LLM_BASE_URL"), timeout=TIMEOUT_S)
    resp = client.chat.completions.create(model=_setting("BASIL_LLM_MODEL"), messages=messages, temperature=temperature)
    u = getattr(resp, "usage", None)
    _add_usage(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0))
    return resp.choices[0].message.content


def chat(messages, temperature=0.0, disable_thinking=True):
    """One chat completion; retries an empty reply and HTTP 429, at most 3 attempts."""
    provider = _setting("BASIL_LLM_PROVIDER", "anthropic")
    for attempt in range(3):
        try:
            if provider == "openai":
                text = _openai_chat(messages, temperature)
            else:
                text = _anthropic_chat(messages, temperature, disable_thinking)
            if not str(text or "").strip():
                raise RuntimeError("Empty model response content")
            return text
        except Exception as exc:
            retryable = "Empty model response content" in str(exc) or "429" in str(exc)
            if not retryable or attempt == 2:
                raise
            print(f"LLM call failed ({exc}); retrying", flush=True)
            time.sleep(1)
