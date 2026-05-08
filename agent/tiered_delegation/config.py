"""Tiered delegation configuration loader.

Loads tiered_delegation config from Hermes config.yaml, validates it,
and provides hot-reload support. Falls back to safe defaults when
config is missing or disabled.
"""

from dataclasses import dataclass, field
from typing import Optional

from .schema import TIER_LADDER

# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TierConfig:
    model: str = "claude-haiku-4-5"
    provider: str = "anthropic"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 4096
    reasoning_effort: Optional[str] = None
    description: str = ""


@dataclass
class ClassificationConfig:
    method: str = "hybrid"               # "rule" | "llm" | "hybrid"
    llm_model: str = "claude-haiku-4-5"
    llm_provider: str = "anthropic"
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    max_input_chars: int = 4000
    cache_ttl_seconds: int = 300
    heuristic_confidence_threshold: float = 0.6


@dataclass
class CascadeConfig:
    enabled: bool = True
    max_escalations: int = 2
    retry_on_timeout: bool = True
    retry_on_rate_limit: bool = True
    retry_on_bad_output: bool = False


@dataclass
class BudgetConfig:
    mode: str = "session"                # "session" | "daily" | "per_task" | "unlimited"
    session_budget_usd: float = 0.50
    daily_budget_usd: float = 2.00
    per_task_budget_usd: float = 0.25
    warn_at_pct: float = 80.0
    # Per-1K-token input pricing for cost estimation
    pricing: dict = field(default_factory=lambda: {
        "haiku": 0.00025,
        "sonnet": 0.003,
        "opus": 0.015,
        "flash": 0.00015,
    })


@dataclass
class CostTrackingConfig:
    log_to_state: bool = True
    log_csv: bool = False
    log_csv_path: str = "logs/tiered_delegation_cost.csv"


@dataclass
class TieredDelegationConfig:
    enabled: bool = False
    default_tier: str = "auto"
    tiers: dict = field(default_factory=dict)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    cost_tracking: CostTrackingConfig = field(default_factory=CostTrackingConfig)

    def get_tier(self, name: str) -> Optional[TierConfig]:
        return self.tiers.get(name)

    def is_tier_available(self, name: str) -> bool:
        return name in self.tiers and self.enabled


# ---------------------------------------------------------------------------
# Default tier definitions
# ---------------------------------------------------------------------------

DEFAULT_TIERS = {
    "simple": TierConfig(
        model="claude-haiku-4-5",
        provider="anthropic",
        max_tokens=4096,
        description="单步查找、格式化、翻译、基础问答",
    ),
    "medium": TierConfig(
        model="claude-sonnet-4-6",
        provider="anthropic",
        max_tokens=8192,
        description="多步任务、代码编写、摘要、结构化输出",
    ),
    "complex": TierConfig(
        model="claude-opus-4-6",
        provider="anthropic",
        max_tokens=16384,
        description="架构设计、调试、重构、分析",
    ),
    "reasoning": TierConfig(
        model="claude-opus-4-6",
        provider="anthropic",
        max_tokens=32768,
        reasoning_effort="high",
        description="数学证明、逻辑推理、研究级分析",
    ),
}


# ---------------------------------------------------------------------------
# DEFAULT_CONFIG entry for hermes_cli/config.py
# ---------------------------------------------------------------------------

DEFAULT_TIERED_DELEGATION_CONFIG = {
    "enabled": False,
    "default_tier": "auto",
    "tiers": {
        "simple": {
            "model": "claude-haiku-4-5",
            "provider": "anthropic",
            "max_tokens": 4096,
            "description": "单步查找、格式化、翻译、基础问答",
        },
        "medium": {
            "model": "claude-sonnet-4-6",
            "provider": "anthropic",
            "max_tokens": 8192,
            "description": "多步任务、代码编写、摘要、结构化输出",
        },
        "complex": {
            "model": "claude-opus-4-6",
            "provider": "anthropic",
            "max_tokens": 16384,
            "description": "架构设计、调试、重构、分析",
        },
        "reasoning": {
            "model": "claude-opus-4-6",
            "provider": "anthropic",
            "max_tokens": 32768,
            "reasoning_effort": "high",
            "description": "数学证明、逻辑推理、研究级分析",
        },
    },
    "classification": {
        "method": "hybrid",
        "llm_model": "claude-haiku-4-5",
        "llm_provider": "anthropic",
        "max_input_chars": 4000,
        "cache_ttl_seconds": 300,
        "heuristic_confidence_threshold": 0.6,
    },
    "cascade": {
        "enabled": True,
        "max_escalations": 2,
        "retry_on_timeout": True,
        "retry_on_rate_limit": True,
        "retry_on_bad_output": False,
    },
    "budget": {
        "mode": "session",
        "session_budget_usd": 0.50,
        "daily_budget_usd": 2.00,
        "per_task_budget_usd": 0.25,
        "warn_at_pct": 80.0,
        "pricing": {
            "haiku": 0.00025,
            "sonnet": 0.003,
            "opus": 0.015,
            "flash": 0.00015,
        },
    },
    "cost_tracking": {
        "log_to_state": True,
        "log_csv": False,
        "log_csv_path": "logs/tiered_delegation_cost.csv",
    },
}


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

_config_cache: Optional[TieredDelegationConfig] = None


def _parse_tier_config(data: dict) -> TierConfig:
    return TierConfig(
        model=data.get("model", ""),
        provider=data.get("provider", "anthropic"),
        api_key=data.get("api_key"),
        base_url=data.get("base_url"),
        max_tokens=data.get("max_tokens", 4096),
        reasoning_effort=data.get("reasoning_effort"),
        description=data.get("description", ""),
    )


def load_tiered_config(
    raw_config: Optional[dict] = None,
) -> TieredDelegationConfig:
    """Load TieredDelegationConfig from raw Hermes config dict.

    Args:
        raw_config: The tiered_delegation section from config.yaml.
                    If None, tries to import from hermes_cli.config.

    Returns:
        TieredDelegationConfig (defaults if disabled or missing).
    """
    global _config_cache

    if raw_config is None:
        try:
            from hermes_cli.config import get_config
            raw_config = get_config().get("tiered_delegation", {})
        except ImportError:
            raw_config = {}

    if not raw_config:
        return TieredDelegationConfig()

    tiers = {}
    for name, tier_data in raw_config.get("tiers", {}).items():
        tiers[name] = _parse_tier_config(tier_data)

    # If no tiers configured, use defaults with enabled=False
    if not tiers:
        return TieredDelegationConfig()

    class_raw = raw_config.get("classification", {})
    classification = ClassificationConfig(
        method=class_raw.get("method", "hybrid"),
        llm_model=class_raw.get("llm_model", "claude-haiku-4-5"),
        llm_provider=class_raw.get("llm_provider", "anthropic"),
        llm_api_key=class_raw.get("llm_api_key"),
        llm_base_url=class_raw.get("llm_base_url"),
        max_input_chars=class_raw.get("max_input_chars", 4000),
        cache_ttl_seconds=class_raw.get("cache_ttl_seconds", 300),
        heuristic_confidence_threshold=class_raw.get(
            "heuristic_confidence_threshold", 0.6
        ),
    )

    cascade_raw = raw_config.get("cascade", {})
    cascade = CascadeConfig(
        enabled=cascade_raw.get("enabled", True),
        max_escalations=cascade_raw.get("max_escalations", 2),
        retry_on_timeout=cascade_raw.get("retry_on_timeout", True),
        retry_on_rate_limit=cascade_raw.get("retry_on_rate_limit", True),
        retry_on_bad_output=cascade_raw.get("retry_on_bad_output", False),
    )

    budget_raw = raw_config.get("budget", {})
    pricing = budget_raw.get("pricing", {})
    budget = BudgetConfig(
        mode=budget_raw.get("mode", "session"),
        session_budget_usd=budget_raw.get("session_budget_usd", 0.50),
        daily_budget_usd=budget_raw.get("daily_budget_usd", 2.00),
        per_task_budget_usd=budget_raw.get("per_task_budget_usd", 0.25),
        warn_at_pct=budget_raw.get("warn_at_pct", 80.0),
        pricing={
            "haiku": pricing.get("haiku", 0.00025),
            "sonnet": pricing.get("sonnet", 0.003),
            "opus": pricing.get("opus", 0.015),
            "flash": pricing.get("flash", 0.00015),
        },
    )

    cost_raw = raw_config.get("cost_tracking", {})
    cost_tracking = CostTrackingConfig(
        log_to_state=cost_raw.get("log_to_state", True),
        log_csv=cost_raw.get("log_csv", False),
        log_csv_path=cost_raw.get(
            "log_csv_path", "logs/tiered_delegation_cost.csv"
        ),
    )

    config = TieredDelegationConfig(
        enabled=raw_config.get("enabled", False),
        default_tier=raw_config.get("default_tier", "auto"),
        tiers=tiers,
        classification=classification,
        cascade=cascade,
        budget=budget,
        cost_tracking=cost_tracking,
    )

    _config_cache = config
    return config


def reload_tiered_config(raw_config: dict) -> TieredDelegationConfig:
    """Force-reload config (for hot-reload / SIGHUP)."""
    global _config_cache
    _config_cache = None
    return load_tiered_config(raw_config)


def get_cached_config() -> Optional[TieredDelegationConfig]:
    """Return the cached config if available, without reloading."""
    global _config_cache
    return _config_cache
