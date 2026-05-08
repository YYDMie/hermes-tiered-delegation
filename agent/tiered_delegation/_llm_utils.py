"""Lightweight LLM call utility for tiered delegation.

Used by the classifier to call a cheap model without depending on the full
agent loop. This is intentionally minimal to avoid circular imports.
"""

import os
from typing import Optional


def call_llm_sync(
    model: str,
    provider: str,
    api_key: Optional[str],
    base_url: Optional[str],
    messages: list,
    max_tokens: int = 100,
    temperature: float = 0.0,
) -> dict:
    """Synchronous LLM call returning {"content": str, "usage": dict}.

    Tries to use the Anthropic SDK first, then falls back to a generic
    OpenAI-compatible HTTP call. This avoids importing the full Hermes
    model routing stack.
    """
    resolved_key = api_key or _resolve_api_key(provider)
    resolved_url = base_url or _resolve_base_url(provider)

    # --- Anthropic provider ---
    if provider in ("anthropic", "claude"):
        return _call_anthropic(
            model=model,
            api_key=resolved_key,
            base_url=resolved_url,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    # --- OpenAI-compatible (OpenAI, DeepSeek, OpenRouter, etc.) ---
    return _call_openai_compatible(
        model=model,
        api_key=resolved_key,
        base_url=resolved_url,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )


def _call_anthropic(
    model: str,
    api_key: str,
    base_url: Optional[str],
    messages: list,
    max_tokens: int,
    temperature: float,
) -> dict:
    try:
        import anthropic

        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = anthropic.Anthropic(**kwargs)

        # Extract system message if present
        system = None
        user_messages = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                user_messages.append(m)

        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system or "",
            messages=user_messages,
        )

        input_tokens = resp.usage.input_tokens if resp.usage else 0
        output_tokens = resp.usage.output_tokens if resp.usage else 0

        return {
            "content": resp.content[0].text if resp.content else "",
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        }
    except Exception:
        raise


def _call_openai_compatible(
    model: str,
    api_key: str,
    base_url: Optional[str],
    messages: list,
    max_tokens: int,
    temperature: float,
) -> dict:
    import json
    import urllib.request
    import urllib.error

    url = (base_url or "https://api.openai.com/v1") + "/chat/completions"

    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=body)
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {api_key}")

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            choice = data.get("choices", [{}])[0]
            usage = data.get("usage", {})
            return {
                "content": choice.get("message", {}).get("content", ""),
                "usage": {
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                },
            }
    except Exception:
        raise


def _resolve_api_key(provider: str) -> str:
    """Resolve API key from environment, following Hermes conventions."""
    env_map = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "google": "GOOGLE_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "xai": "XAI_API_KEY",
        "groq": "GROQ_API_KEY",
    }
    var = env_map.get(provider, f"{provider.upper()}_API_KEY")
    return os.environ.get(var, "")


def _resolve_base_url(provider: str) -> Optional[str]:
    """Resolve base URL from environment."""
    env_map = {
        "openrouter": "https://openrouter.ai/api/v1",
        "deepseek": "https://api.deepseek.com/v1",
        "openai": "https://api.openai.com/v1",
    }
    return env_map.get(provider)
