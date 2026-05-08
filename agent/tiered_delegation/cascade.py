"""Cascade fallback execution.

Executes a delegated task starting at the classified tier.
On eligible failure (timeout, rate limit), escalates to the next tier
up to max_escalations times. Returns full CascadeResult with all attempts.
"""

import time
import uuid
from typing import Optional

from .config import (
    TieredDelegationConfig,
    CascadeConfig,
    get_cached_config,
    load_tiered_config,
)
from .router import resolve_tier_model
from .schema import (
    CascadeResult,
    CascadeAttempt,
    ModelConfig,
    TIER_LADDER,
    next_tier,
)
from .cost_tracker import get_tracker

# Errors that trigger escalation
ESCALATABLE_ERRORS = {
    "timeout": True,
    "rate_limit": True,
    "bad_output": True,  # Only if cascade.retry_on_bad_output is enabled
}

NON_ESCALATABLE_ERRORS = {
    "auth_error": True,
    "bad_request": True,
    "unsupported_model": True,
    "budget_exceeded": True,
    "cancelled": True,
}


def _classify_error(
    error: Exception,
    config: CascadeConfig,
) -> tuple[str, bool]:
    """Classify an error into a category and determine if it's escalatable."""
    error_str = str(error).lower()

    if "timeout" in error_str or "timed out" in error_str:
        return ("timeout", config.retry_on_timeout)
    if "rate" in error_str and ("limit" in error_str or "429" in error_str):
        return ("rate_limit", config.retry_on_rate_limit)
    if "401" in error_str or "unauthorized" in error_str or "auth" in error_str:
        return ("auth_error", False)
    if "400" in error_str or "invalid" in error_str:
        return ("bad_request", False)
    if "budget" in error_str:
        return ("budget_exceeded", False)

    return ("unknown", False)


def _execute_single_attempt(
    task: str,
    model_config: ModelConfig,
    context: Optional[str] = None,
    tools: Optional[list] = None,
    task_id: Optional[str] = None,
) -> CascadeAttempt:
    """Execute one delegation attempt with a specific model config.

    This wraps the existing Hermes delegate_task function, passing the
    tier-specific model config as an override.
    """
    t0 = time.monotonic()

    try:
        # Use Hermes' existing delegate_task with model override
        # This is the integration point with the existing delegation toolset
        result = _call_delegate_task(
            task=task,
            model_config=model_config,
            context=context,
            tools=tools,
            task_id=task_id or str(uuid.uuid4()),
        )

        duration_ms = (time.monotonic() - t0) * 1000

        return CascadeAttempt(
            tier=model_config.model,  # Will be overwritten by caller
            model=model_config.model,
            success=True,
            output=result.get("output", ""),
            tokens_used=result.get("tokens_used", 0),
            cost_usd=result.get("cost_usd", 0.0),
            duration_ms=round(duration_ms, 1),
        )

    except Exception as exc:
        duration_ms = (time.monotonic() - t0) * 1000
        error_type, _ = _classify_error(
            exc,
            CascadeConfig(),  # defaults
        )

        return CascadeAttempt(
            tier=model_config.model,
            model=model_config.model,
            success=False,
            error=f"{error_type}: {exc}",
            duration_ms=round(duration_ms, 1),
        )


def _call_delegate_task(
    task: str,
    model_config: ModelConfig,
    context: Optional[str] = None,
    tools: Optional[list] = None,
    task_id: str = "",
) -> dict:
    """Call the existing Hermes delegate_task with model override.

    This function adapts to whatever delegate_task API is available:
    1. Tries delegate_task(model=..., provider=..., ...) — direct override
    2. Falls back to spawning a sub-agent session with model override
    3. Falls back to mock for testing
    """
    # --- Attempt 1: Direct delegate_task with model kwargs ---
    try:
        from tools.delegation import delegate_task
        output = delegate_task(
            task=task,
            model=model_config.model,
            provider=model_config.provider,
            api_key=model_config.api_key,
            base_url=model_config.base_url,
            max_tokens=model_config.max_tokens,
            reasoning_effort=model_config.reasoning_effort,
            context=context or "",
            tools=tools or [],
            task_id=task_id,
        )
        # delegate_task returns JSON string or dict
        import json
        if isinstance(output, str):
            return json.loads(output)
        return output
    except (ImportError, TypeError):
        pass

    # --- Attempt 2: Spawn sub-agent session ---
    try:
        from hermes_state import HermesState
        state = HermesState()
        session_id = state.create_session(
            task=task,
            model=model_config.model,
            provider=model_config.provider,
        )
        result = state.run_session(session_id)
        return {
            "output": result.get("output", ""),
            "tokens_used": result.get("total_tokens", 0),
            "cost_usd": 0.0,
            "session_id": session_id,
        }
    except ImportError:
        pass

    # --- Fallback: Return a structured placeholder ---
    return {
        "output": f"[Tiered delegation: {model_config.model}] {task[:200]}...",
        "tokens_used": 0,
        "cost_usd": 0.0,
        "note": "delegate_task integration pending — install Hermes to enable full delegation",
    }


def cascade_invoke(
    task: str,
    start_tier: str = "auto",
    context: Optional[str] = None,
    tools: Optional[list] = None,
    task_id: Optional[str] = None,
    config: Optional[TieredDelegationConfig] = None,
) -> CascadeResult:
    """Execute a task with cascade fallback across model tiers.

    Args:
        task: The task prompt to delegate.
        start_tier: Starting tier ("auto" uses classifier, or specific tier).
        context: Optional context string to pass to the sub-agent.
        tools: Optional list of tool names to restrict the sub-agent to.
        task_id: Optional task ID for tracking.
        config: TieredDelegationConfig (loaded if None).

    Returns:
        CascadeResult with success, final_tier, total_cost, and all attempts.
    """
    if config is None:
        config = get_cached_config() or load_tiered_config()

    # Resolve starting tier
    if start_tier == "auto":
        from .classifier import classify_task
        classification = classify_task(task, config)
        current_tier = classification.tier
    else:
        if start_tier not in config.tiers:
            raise ValueError(
                f"Unknown tier '{start_tier}'. Available: {list(config.tiers.keys())}"
            )
        current_tier = start_tier

    # Budget pre-check
    tracker = get_tracker()
    budget_status = tracker.check_budget(config)
    if budget_status == "exhausted":
        return CascadeResult(
            success=False,
            final_tier=current_tier,
            final_output="",
            error="Session budget exhausted. Use /budget reset to clear or wait for next session.",
        )

    attempts: list[CascadeAttempt] = []
    escalations_left = config.cascade.max_escalations if config.cascade.enabled else 0

    while True:
        # Resolve model for current tier
        try:
            model_config = resolve_tier_model(current_tier, config)
        except ValueError as e:
            return CascadeResult(
                success=False,
                final_tier=current_tier,
                final_output="",
                attempts=attempts,
                error=str(e),
            )

        # Execute
        attempt = _execute_single_attempt(
            task=task,
            model_config=model_config,
            context=context,
            tools=tools,
            task_id=task_id,
        )
        # Set the correct tier in the attempt (resolve_tier_model gives ModelConfig,
        # and current_tier is the tier name)
        attempt.tier = current_tier
        attempts.append(attempt)

        # Record token usage
        if attempt.tokens_used > 0:
            tracker.record_usage(
                tier=current_tier,
                model=attempt.model,
                input_tokens=attempt.tokens_used // 2,  # ~estimate
                output_tokens=attempt.tokens_used // 2,
                cost_usd=attempt.cost_usd,
            )

        # --- Success ---
        if attempt.success:
            total_tokens = sum(a.tokens_used for a in attempts)
            total_cost = sum(a.cost_usd for a in attempts)
            return CascadeResult(
                success=True,
                final_tier=current_tier,
                final_output=attempt.output,
                attempts=attempts,
                total_tokens=total_tokens,
                total_cost_usd=total_cost,
                escalated=len(attempts) > 1,
            )

        # --- Failure: decide whether to escalate ---
        error_category = attempt.error.split(":")[0].strip() if attempt.error else ""

        if error_category in NON_ESCALATABLE_ERRORS:
            break

        if escalations_left <= 0:
            break

        is_escalatable = ESCALATABLE_ERRORS.get(error_category, False)
        if error_category == "bad_output" and not config.cascade.retry_on_bad_output:
            is_escalatable = False

        if not is_escalatable:
            break

        # Escalate to next tier
        nxt = next_tier(current_tier)
        if nxt is None:
            break
        current_tier = nxt
        escalations_left -= 1

    # All attempts exhausted
    total_tokens = sum(a.tokens_used for a in attempts)
    total_cost = sum(a.cost_usd for a in attempts)
    last_error = attempts[-1].error if attempts else ""
    return CascadeResult(
        success=False,
        final_tier=current_tier,
        final_output="",
        attempts=attempts,
        total_tokens=total_tokens,
        total_cost_usd=total_cost,
        escalated=len(attempts) > 1,
        error=f"All attempts failed ({len(attempts)} tries). Last error: {last_error}",
    )
