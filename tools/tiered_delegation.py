"""Tiered delegation tool registration for Hermes Agent.

Registers the `delegate_tiered` tool in Hermes' central tool registry.
The main agent calls this tool via function calling to delegate tasks
with automatic tier-based model selection.

Follows the exact pattern from tools/registry.py:
    registry.register(name=..., toolset=..., schema=..., handler=..., check_fn=...)
"""

import json
import traceback
from typing import Optional

# Lazy import — tools.registry is only available inside Hermes
try:
    from tools.registry import registry
except ImportError:
    # Standalone / testing mode — define a no-op registry stub
    class _StubRegistry:
        def register(self, **kwargs):
            pass
    registry = _StubRegistry()


# ---------------------------------------------------------------------------
# Tool handler
# ---------------------------------------------------------------------------

def delegate_tiered(
    task: str,
    tier: str = "auto",
    context: Optional[str] = None,
    tools: Optional[list] = None,
    task_id: Optional[str] = None,
) -> str:
    """Delegate a task with automatic tier selection and cascade fallback.

    Args:
        task: The task prompt to delegate to a sub-agent.
        tier: Override tier. "auto" uses classification. Also: simple/medium/complex/reasoning.
        context: Optional context to pass to the sub-agent.
        tools: Optional list of tool names to restrict the sub-agent to.
        task_id: Optional task ID for tracking.

    Returns:
        JSON string with CascadeResult fields.
    """
    try:
        from agent.tiered_delegation import (
            classify_task,
            cascade_invoke,
            load_tiered_config,
        )

        config = load_tiered_config()

        if not config.enabled:
            return json.dumps({
                "success": False,
                "error": "Tiered delegation is not enabled. Set tiered_delegation.enabled=true in config.yaml",
            })

        # Classify if auto
        resolved_tier = tier
        classification = None
        if tier == "auto":
            classification = classify_task(task, config)
            resolved_tier = classification.tier

        # Execute with cascade
        result = cascade_invoke(
            task=task,
            start_tier=resolved_tier,
            context=context,
            tools=tools,
            task_id=task_id,
            config=config,
        )

        # Build response
        response = {
            "success": result.success,
            "tier_used": result.final_tier,
            "escalated": result.escalated,
            "total_tokens": result.total_tokens,
            "total_cost_usd": round(result.total_cost_usd, 8),
            "attempts": len(result.attempts),
            "output": result.final_output,
            "error": result.error if not result.success else None,
        }

        if classification:
            response["classification"] = {
                "tier": classification.tier,
                "confidence": classification.confidence,
                "method": classification.method,
            }

        # Add attempt details if escalated
        if result.escalated:
            response["attempt_details"] = [
                {
                    "tier": a.tier,
                    "model": a.model,
                    "success": a.success,
                    "error": a.error,
                    "duration_ms": a.duration_ms,
                }
                for a in result.attempts
            ]

        return json.dumps(response, ensure_ascii=False)

    except Exception as exc:
        return json.dumps({
            "success": False,
            "error": f"delegate_tiered failed: {exc}",
            "traceback": traceback.format_exc(),
        }, ensure_ascii=False)


def budget_status(args: Optional[dict] = None) -> str:
    """Get current budget status."""
    try:
        from agent.tiered_delegation import get_tracker, load_tiered_config

        config = load_tiered_config()
        tracker = get_tracker()
        summary = tracker.get_session_summary()
        status = tracker.check_budget(config)

        mode = config.budget.mode
        cap = (
            config.budget.session_budget_usd if mode == "session"
            else config.budget.daily_budget_usd if mode == "daily"
            else None
        )

        result = {
            "budget_status": status,
            "budget_mode": mode,
            "session_total_usd": summary["total_cost_usd"],
            "session_tokens": summary["total_tokens"],
            "session_calls": summary["total_calls"],
        }

        if cap is not None:
            result["budget_cap_usd"] = cap
            result["remaining_usd"] = round(max(0, cap - summary["total_cost_usd"]), 8)

        result["per_tier"] = summary["tiers"]

        return json.dumps(result, ensure_ascii=False)

    except Exception as exc:
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# Check function — tool only available when tiered_delegation is configured
# ---------------------------------------------------------------------------

def _check_tiered_delegation() -> bool:
    """Tool is available if the tiered_delegation module can be loaded."""
    try:
        from agent.tiered_delegation import load_tiered_config
        config = load_tiered_config()
        return config.enabled
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Register tools
# ---------------------------------------------------------------------------

registry.register(
    name="delegate_tiered",
    toolset="delegation",
    schema={
        "name": "delegate_tiered",
        "description": (
            "Delegate a task to a sub-agent with automatic model tier selection. "
            "The system classifies task complexity (simple/medium/complex/reasoning) "
            "and uses the cheapest capable model. Failed tasks auto-escalate to "
            "better models. Use this for any task that can be done independently "
            "by a sub-agent — it saves cost by using cheaper models for simple work."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": (
                        "The task to delegate. Be specific and include all context "
                        "the sub-agent needs to complete it independently."
                    ),
                },
                "tier": {
                    "type": "string",
                    "enum": ["auto", "simple", "medium", "complex", "reasoning"],
                    "description": (
                        "Model tier to use. 'auto' (default) classifies automatically. "
                        "Use 'simple' for lookups/formatting, 'medium' for basic code/writing, "
                        "'complex' for architecture/debugging, 'reasoning' for math/logic."
                    ),
                    "default": "auto",
                },
                "context": {
                    "type": "string",
                    "description": "Additional context for the sub-agent (file paths, requirements, etc.)",
                },
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names to restrict the sub-agent to. Empty = all available.",
                },
            },
            "required": ["task"],
        },
    },
    handler=lambda args, **kw: delegate_tiered(
        task=args.get("task"),
        tier=args.get("tier", "auto"),
        context=args.get("context"),
        tools=args.get("tools"),
        task_id=kw.get("task_id"),
    ),
    check_fn=_check_tiered_delegation,
)

registry.register(
    name="budget_status",
    toolset="delegation",
    schema={
        "name": "budget_status",
        "description": (
            "Check tiered delegation budget status. Returns current spending, "
            "remaining budget, and per-tier usage breakdown."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    handler=lambda args, **kw: budget_status(args),
    check_fn=_check_tiered_delegation,
)
