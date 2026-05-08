"""Model resolution per tier.

Resolves model, provider, API key, and base URL for each complexity tier.
Reuses Hermes credential pools and environment variable conventions.
"""

import os
from typing import Optional

from .config import TieredDelegationConfig, get_cached_config, load_tiered_config
from .schema import ModelConfig

# Environment variable mapping for common providers
PROVIDER_ENV_MAP = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "google": ["GOOGLE_API_KEY", "GEMINI_API_KEY"],
    "xai": "XAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "cohere": "COHERE_API_KEY",
    "nous": "NOUS_API_KEY",
}


def _resolve_api_key(provider: str, api_key: Optional[str] = None) -> str:
    """Resolve API key: explicit > env var > credential pool > empty."""
    if api_key:
        return api_key

    env_var = PROVIDER_ENV_MAP.get(provider)
    if isinstance(env_var, str):
        return os.environ.get(env_var, "")
    if isinstance(env_var, list):
        for var in env_var:
            val = os.environ.get(var)
            if val:
                return val

    # Try credential pool (Hermes-specific)
    try:
        from hermes_cli.config import get_config
        pools = get_config().get("credential_pools", {})
        provider_pool = pools.get(provider, [])
        if provider_pool:
            return provider_pool[0].get("api_key", "")
    except ImportError:
        pass

    return ""


def _resolve_base_url(
    provider: str,
    base_url: Optional[str] = None,
) -> Optional[str]:
    """Resolve base URL: explicit > env var > known defaults."""
    if base_url:
        return base_url

    env_key = f"{provider.upper()}_BASE_URL"
    env_val = os.environ.get(env_key)
    if env_val:
        return env_val

    default_urls = {
        "openrouter": "https://openrouter.ai/api/v1",
        "deepseek": "https://api.deepseek.com/v1",
        "openai": "https://api.openai.com/v1",
        "groq": "https://api.groq.com/openai/v1",
        "xai": "https://api.x.ai/v1",
        "mistral": "https://api.mistral.ai/v1",
    }
    return default_urls.get(provider)


def resolve_tier_model(
    tier: str,
    config: Optional[TieredDelegationConfig] = None,
) -> ModelConfig:
    """Resolve ModelConfig for a given tier.

    Args:
        tier: "simple" | "medium" | "complex" | "reasoning"
        config: TieredDelegationConfig (loaded if None)

    Returns:
        ModelConfig with model, provider, api_key, max_tokens.

    Raises:
        ValueError: if the tier is not configured.
    """
    if config is None:
        config = get_cached_config() or load_tiered_config()

    tier_cfg = config.get_tier(tier)
    if tier_cfg is None:
        raise ValueError(
            f"Tier '{tier}' is not configured. Available: "
            f"{list(config.tiers.keys())}"
        )

    api_key = _resolve_api_key(tier_cfg.provider, tier_cfg.api_key)
    base_url = _resolve_base_url(tier_cfg.provider, tier_cfg.base_url)

    return ModelConfig(
        model=tier_cfg.model,
        provider=tier_cfg.provider,
        api_key=api_key,
        base_url=base_url,
        max_tokens=tier_cfg.max_tokens,
        reasoning_effort=tier_cfg.reasoning_effort,
    )


def is_tier_available(tier: str, config: Optional[TieredDelegationConfig] = None) -> bool:
    """Check if a tier has a configured model and available credentials."""
    if config is None:
        config = get_cached_config() or load_tiered_config()

    if not config.is_tier_available(tier):
        return False

    try:
        mc = resolve_tier_model(tier, config)
        if not mc.api_key:
            return False
        return True
    except ValueError:
        return False


def get_tiered_status(
    config: Optional[TieredDelegationConfig] = None,
) -> dict:
    """Return a status dict for display (used by /tiered command)."""
    if config is None:
        config = get_cached_config() or load_tiered_config()

    tiers_status = {}
    for name in ["simple", "medium", "complex", "reasoning"]:
        if name in config.tiers:
            tier = config.tiers[name]
            tiers_status[name] = {
                "model": tier.model,
                "provider": tier.provider,
                "max_tokens": tier.max_tokens,
                "available": is_tier_available(name, config),
                "description": tier.description,
            }

    return {
        "enabled": config.enabled,
        "default_tier": config.default_tier,
        "classification_method": config.classification.method,
        "cascade_enabled": config.cascade.enabled,
        "max_escalations": config.cascade.max_escalations,
        "budget_mode": config.budget.mode,
        "session_budget": config.budget.session_budget_usd,
        "tiers": tiers_status,
    }
