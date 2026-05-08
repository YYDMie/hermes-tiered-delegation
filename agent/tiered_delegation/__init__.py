"""Tiered Delegation for Hermes Agent.

Delegates tasks to sub-agents using the cheapest capable model,
with automatic escalation on failure and budget enforcement.

Usage:
    from agent.tiered_delegation import (
        classify_task, resolve_tier_model, cascade_invoke,
        get_tiered_status, check_budget, reset_budget,
    )

    # Classify a task
    result = classify_task("Design a distributed cache system")
    # ClassificationResult(tier="complex", confidence=0.85, ...)

    # Delegate with automatic tier selection and cascade
    cascade = cascade_invoke(task="Design a distributed cache system")
    # CascadeResult(success=True, final_tier="complex", ...)
"""

from .config import (
    TieredDelegationConfig,
    load_tiered_config,
    reload_tiered_config,
    get_cached_config,
    DEFAULT_TIERED_DELEGATION_CONFIG,
)
from .schema import (
    ClassificationResult,
    CascadeResult,
    CascadeAttempt,
    ModelConfig,
    TierUsage,
    BudgetStatus,
    TIER_LADDER,
    next_tier,
)
from .classifier import classify_task
from .router import resolve_tier_model, is_tier_available
from .cascade import cascade_invoke
from .cost_tracker import (
    CostTracker,
    get_tracker,
    check_budget,
    reset_budget,
    get_session_total,
    record_usage,
)

__all__ = [
    # Config
    "TieredDelegationConfig",
    "load_tiered_config",
    "reload_tiered_config",
    "get_cached_config",
    "DEFAULT_TIERED_DELEGATION_CONFIG",
    # Schema
    "ClassificationResult",
    "CascadeResult",
    "CascadeAttempt",
    "ModelConfig",
    "TierUsage",
    "BudgetStatus",
    "TIER_LADDER",
    "next_tier",
    # Classifier
    "classify_task",
    # Router
    "resolve_tier_model",
    "is_tier_available",
    # Cascade
    "cascade_invoke",
    # Cost
    "CostTracker",
    "get_tracker",
    "check_budget",
    "reset_budget",
    "get_session_total",
    "record_usage",
]
