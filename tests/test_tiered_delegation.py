"""Integration smoke-test for tiered delegation module.

Run from hermes-agent/ root:
    python -m pytest tests/test_tiered_delegation.py -v
"""

import json
import sys
import time
from pathlib import Path

import pytest

# Add the parent directory to path so we can import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Tests for schema
# ============================================================================

class TestSchema:
    def test_tier_ladder_order(self):
        from agent.tiered_delegation.schema import TIER_LADDER
        assert TIER_LADDER == ["simple", "medium", "complex", "reasoning"]

    def test_next_tier_basic(self):
        from agent.tiered_delegation.schema import next_tier
        assert next_tier("simple") == "medium"
        assert next_tier("medium") == "complex"
        assert next_tier("complex") == "reasoning"

    def test_next_tier_at_max(self):
        from agent.tiered_delegation.schema import next_tier
        assert next_tier("reasoning") is None

    def test_next_tier_unknown(self):
        from agent.tiered_delegation.schema import next_tier
        assert next_tier("nonexistent") is None

    def test_classification_result_defaults(self):
        from agent.tiered_delegation.schema import ClassificationResult
        r = ClassificationResult(tier="simple", confidence=0.9, method="heuristic")
        assert r.tier == "simple"
        assert r.confidence == 0.9
        assert r.method == "heuristic"
        assert r.tokens_used == 0

    def test_cascade_result_defaults(self):
        from agent.tiered_delegation.schema import CascadeResult
        r = CascadeResult(success=True, final_tier="medium", final_output="done")
        assert r.success is True
        assert r.final_tier == "medium"
        assert r.escalated is False
        assert r.attempts == []

    def test_tier_usage_accumulation(self):
        from agent.tiered_delegation.schema import TierUsage
        u = TierUsage(tier="simple", model="claude-haiku")
        u.call_count += 1
        u.total_tokens += 150
        u.estimated_cost_usd += 0.00004
        assert u.call_count == 1
        assert u.total_tokens == 150


# ============================================================================
# Tests for config
# ============================================================================

class TestConfig:
    def test_load_disabled_default(self):
        from agent.tiered_delegation.config import load_tiered_config
        config = load_tiered_config({})
        assert config.enabled is False

    def test_load_with_custom_tiers(self):
        from agent.tiered_delegation.config import load_tiered_config
        raw = {
            "enabled": True,
            "default_tier": "auto",
            "tiers": {
                "simple": {"model": "claude-haiku-4-5", "provider": "anthropic", "max_tokens": 2048},
                "medium": {"model": "claude-sonnet-4-6", "provider": "anthropic", "max_tokens": 4096},
                "complex": {"model": "claude-opus-4-6", "provider": "anthropic", "max_tokens": 8192},
                "reasoning": {"model": "claude-opus-4-6", "provider": "anthropic", "max_tokens": 16384},
            },
        }
        config = load_tiered_config(raw)
        assert config.enabled is True
        assert config.tiers["simple"].model == "claude-haiku-4-5"
        assert config.tiers["simple"].max_tokens == 2048
        assert config.tiers["complex"].max_tokens == 8192
        assert config.is_tier_available("simple") is True

    def test_load_with_cascade_config(self):
        from agent.tiered_delegation.config import load_tiered_config
        raw = {
            "enabled": True,
            "tiers": {
                "simple": {"model": "h", "provider": "a", "max_tokens": 100},
                "medium": {"model": "s", "provider": "a", "max_tokens": 200},
                "complex": {"model": "o", "provider": "a", "max_tokens": 300},
                "reasoning": {"model": "o", "provider": "a", "max_tokens": 400},
            },
            "cascade": {
                "enabled": True,
                "max_escalations": 3,
                "retry_on_timeout": False,
                "retry_on_rate_limit": True,
            },
        }
        config = load_tiered_config(raw)
        assert config.cascade.max_escalations == 3
        assert config.cascade.retry_on_timeout is False

    def test_load_with_budget_config(self):
        from agent.tiered_delegation.config import load_tiered_config
        raw = {
            "enabled": True,
            "tiers": {
                "simple": {"model": "h", "provider": "a", "max_tokens": 100},
                "medium": {"model": "s", "provider": "a", "max_tokens": 200},
                "complex": {"model": "o", "provider": "a", "max_tokens": 300},
                "reasoning": {"model": "o", "provider": "a", "max_tokens": 400},
            },
            "budget": {
                "mode": "session",
                "session_budget_usd": 1.00,
                "warn_at_pct": 50.0,
                "pricing": {"haiku": 0.00025, "sonnet": 0.003, "opus": 0.015},
            },
        }
        config = load_tiered_config(raw)
        assert config.budget.mode == "session"
        assert config.budget.session_budget_usd == 1.00
        assert config.budget.warn_at_pct == 50.0
        assert config.budget.pricing["haiku"] == 0.00025

    def test_get_tier_returns_none_for_missing(self):
        from agent.tiered_delegation.config import load_tiered_config
        config = load_tiered_config({})
        assert config.get_tier("simple") is None

    def test_backward_compat_empty_config(self):
        from agent.tiered_delegation.config import load_tiered_config
        config = load_tiered_config({})
        assert config.enabled is False
        assert config.tiers == {}


# ============================================================================
# Tests for classifier
# ============================================================================

class TestClassifier:
    def test_classify_empty(self):
        from agent.tiered_delegation.classifier import classify_task
        result = classify_task("")
        assert result.tier == "simple"
        assert result.confidence == 1.0

    def test_classify_simple_lookup(self):
        from agent.tiered_delegation.classifier import classify_task
        tasks = [
            "what is port 443",
            "translate this to French: hello world",
            "format this JSON",
            "find the definition of entropy",
            "list all files in /etc",
            "convert 100 USD to EUR",
            "spell check this sentence",
        ]
        for task in tasks:
            result = classify_task(task)
            assert result.tier in ("simple", "medium"), \
                f"Task '{task}' classified as {result.tier}, expected simple or medium"

    def test_classify_medium_tasks(self):
        from agent.tiered_delegation.classifier import classify_task
        tasks = [
            "write a function that sorts a list",
            "explain how DNS resolution works",
            "create a draft email for the team",
            "implement a REST endpoint for user login",
            "add tests for the payment module",
            "compare PostgreSQL vs MySQL for this use case",
        ]
        for task in tasks:
            result = classify_task(task)
            assert result.tier in ("medium", "complex"), \
                f"Task '{task}' classified as {result.tier}, expected medium or complex"

    def test_classify_complex_tasks(self):
        from agent.tiered_delegation.classifier import classify_task
        tasks = [
            "refactor the authentication module to use JWT",
            "design a distributed cache system",
            "debug why the production database is deadlocking",
            "audit our codebase for security vulnerabilities",
            "optimize the query that's causing 10s page loads",
            "plan migration from monolith to microservices",
        ]
        for task in tasks:
            result = classify_task(task)
            assert result.tier in ("complex", "reasoning"), \
                f"Task '{task}' classified as {result.tier}, expected complex or reasoning"

    def test_classify_reasoning_tasks(self):
        from agent.tiered_delegation.classifier import classify_task
        tasks = [
            "prove that sqrt(2) is irrational",
            "calculate the time complexity of this recursive algorithm",
            "solve this logic puzzle: three gods, one always lies...",
            "derive the formula for the sum of squares",
        ]
        for task in tasks:
            result = classify_task(task)
            # Reasoning tasks may be classified as complex or reasoning
            assert result.tier in ("complex", "reasoning"), \
                f"Task '{task}' classified as {result.tier}, expected complex or reasoning"

    def test_classify_long_code_tasks(self):
        from agent.tiered_delegation.classifier import classify_task
        # Simulate a long code review task
        task = (
            "Please review the following code:\n\n"
            + "```python\ndef foo():\n    pass\n```\n" * 50
            + "\nThe architecture needs refactoring."
        )
        result = classify_task(task)
        assert result.tier in ("complex", "reasoning")

    def test_classify_with_method_rule(self):
        from agent.tiered_delegation.classifier import classify_task
        result = classify_task("summarize this article", force_method="rule")
        assert result.method == "heuristic"
        assert result.tier == "simple"

    def test_classification_cache(self):
        from agent.tiered_delegation.classifier import (
            classify_task,
            clear_classification_cache,
        )
        import time

        task = "translate this document to Spanish"
        r1 = classify_task(task)
        t0 = time.monotonic()
        r2 = classify_task(task)  # Should hit cache
        cache_latency = (time.monotonic() - t0) * 1000

        assert r1.tier == r2.tier
        assert r1.confidence == r2.confidence
        assert cache_latency < 10, f"Cache lookup took {cache_latency:.1f}ms — should be near-instant"

        clear_classification_cache()

    def test_hybrid_falls_back_to_llm_on_ambiguous(self):
        from agent.tiered_delegation.classifier import classify_task
        # A very short, ambiguous task — should trigger LLM fallback
        # (In standalone mode without API keys, this falls back to heuristic)
        result = classify_task("do it")
        assert result.tier in ("simple", "medium", "complex", "reasoning")
        assert result.confidence > 0


# ============================================================================
# Tests for router
# ============================================================================

class TestRouter:
    def _make_config(self):
        from agent.tiered_delegation.config import load_tiered_config
        return load_tiered_config({
            "enabled": True,
            "tiers": {
                "simple": {"model": "claude-haiku-4-5", "provider": "anthropic", "max_tokens": 2048},
                "medium": {"model": "claude-sonnet-4-6", "provider": "anthropic", "max_tokens": 4096},
                "complex": {"model": "claude-opus-4-6", "provider": "anthropic", "max_tokens": 8192},
                "reasoning": {"model": "claude-opus-4-6", "provider": "anthropic", "max_tokens": 16384},
            },
        })

    def test_resolve_simple_tier(self):
        from agent.tiered_delegation.router import resolve_tier_model
        config = self._make_config()
        mc = resolve_tier_model("simple", config)
        assert mc.model == "claude-haiku-4-5"
        assert mc.provider == "anthropic"
        assert mc.max_tokens == 2048

    def test_resolve_complex_tier(self):
        from agent.tiered_delegation.router import resolve_tier_model
        config = self._make_config()
        mc = resolve_tier_model("complex", config)
        assert mc.model == "claude-opus-4-6"
        assert mc.max_tokens == 8192

    def test_resolve_reasoning_has_effort(self):
        from agent.tiered_delegation.router import resolve_tier_model
        config = self._make_config()
        # Override to add reasoning_effort
        config = self._make_config()
        config.tiers["reasoning"].reasoning_effort = "high"
        mc = resolve_tier_model("reasoning", config)
        assert mc.reasoning_effort == "high"

    def test_resolve_unknown_tier_raises(self):
        from agent.tiered_delegation.router import resolve_tier_model
        import pytest
        config = self._make_config()
        with pytest.raises(ValueError, match="not configured"):
            resolve_tier_model("nonexistent", config)

    def test_get_tiered_status(self):
        from agent.tiered_delegation.router import get_tiered_status
        config = self._make_config()
        status = get_tiered_status(config)
        assert status["enabled"] is True
        assert "simple" in status["tiers"]
        assert status["tiers"]["simple"]["model"] == "claude-haiku-4-5"


# ============================================================================
# Tests for cost tracker
# ============================================================================

class TestCostTracker:
    def test_singleton(self):
        from agent.tiered_delegation.cost_tracker import get_tracker
        t1 = get_tracker()
        t2 = get_tracker()
        assert t1 is t2

    def test_reset_session(self):
        from agent.tiered_delegation.cost_tracker import get_tracker
        tracker = get_tracker()
        tracker.record_usage("simple", "haiku", 100, 50, 0.00004)
        tracker.reset_session()
        total = tracker.get_session_total()
        assert total == 0.0

    def test_record_and_check_ok(self):
        from agent.tiered_delegation.cost_tracker import get_tracker
        tracker = get_tracker()
        tracker.reset_session()

        tracker.record_usage("simple", "haiku", 1000, 500, 0.001)
        total = tracker.get_session_total()
        assert total == 0.001

    def test_budget_warn_threshold(self):
        from agent.tiered_delegation.cost_tracker import get_tracker
        from agent.tiered_delegation.config import load_tiered_config

        tracker = get_tracker()
        tracker.reset_session()

        config = load_tiered_config({
            "enabled": True,
            "tiers": {
                "simple": {"model": "h", "provider": "a", "max_tokens": 100},
                "medium": {"model": "s", "provider": "a", "max_tokens": 200},
                "complex": {"model": "o", "provider": "a", "max_tokens": 300},
                "reasoning": {"model": "o", "provider": "a", "max_tokens": 400},
            },
            "budget": {
                "mode": "session",
                "session_budget_usd": 1.00,
                "warn_at_pct": 80.0,
            },
        })

        # Cost = 0.85, cap = 1.00, warn at 80% = 0.80
        tracker.record_usage("complex", "opus", 5000, 2000, 0.85)
        status = tracker.check_budget(config)
        assert status == "warn"

    def test_budget_exhausted(self):
        from agent.tiered_delegation.cost_tracker import get_tracker
        from agent.tiered_delegation.config import load_tiered_config

        tracker = get_tracker()
        tracker.reset_session()

        config = load_tiered_config({
            "enabled": True,
            "tiers": {
                "simple": {"model": "h", "provider": "a", "max_tokens": 100},
                "medium": {"model": "s", "provider": "a", "max_tokens": 200},
                "complex": {"model": "o", "provider": "a", "max_tokens": 300},
                "reasoning": {"model": "o", "provider": "a", "max_tokens": 400},
            },
            "budget": {
                "mode": "session",
                "session_budget_usd": 0.50,
                "warn_at_pct": 80.0,
            },
        })

        tracker.record_usage("complex", "opus", 100000, 50000, 0.55)
        status = tracker.check_budget(config)
        assert status == "exhausted"

    def test_estimate_cost(self):
        from agent.tiered_delegation.cost_tracker import estimate_cost
        # 1000 input + 500 output, haiku rate $0.00025/1K input, 3x output
        cost = estimate_cost("simple", 1000, 500)
        # input: 1 * 0.00025 = 0.00025
        # output: 0.5 * 0.00025 * 3 = 0.000375
        # total: 0.000625
        expected = (1000/1000) * 0.00025 + (500/1000) * 0.00025 * 3
        assert cost == pytest.approx(expected, rel=0.01)

    def test_tier_usage_aggregation(self):
        from agent.tiered_delegation.cost_tracker import get_tracker
        tracker = get_tracker()
        tracker.reset_session()

        tracker.record_usage("simple", "haiku", 100, 50, 0.00005)
        tracker.record_usage("simple", "haiku", 200, 100, 0.00010)
        tracker.record_usage("medium", "sonnet", 500, 200, 0.002)

        summary = tracker.get_session_summary()
        assert summary["total_calls"] == 3
        assert summary["tiers"]["simple"]["calls"] == 2
        assert summary["tiers"]["medium"]["calls"] == 1
        assert summary["tiers"]["simple"]["cost"] == pytest.approx(0.00015, rel=0.01)


# ============================================================================
# Tests for cascade
# ============================================================================

class TestCascade:
    def _make_config(self):
        from agent.tiered_delegation.config import load_tiered_config
        return load_tiered_config({
            "enabled": True,
            "default_tier": "auto",
            "tiers": {
                "simple": {"model": "claude-haiku-4-5", "provider": "anthropic", "max_tokens": 2048},
                "medium": {"model": "claude-sonnet-4-6", "provider": "anthropic", "max_tokens": 4096},
                "complex": {"model": "claude-opus-4-6", "provider": "anthropic", "max_tokens": 8192},
                "reasoning": {"model": "claude-opus-4-6", "provider": "anthropic", "max_tokens": 16384},
            },
            "cascade": {
                "enabled": True,
                "max_escalations": 2,
                "retry_on_timeout": True,
                "retry_on_rate_limit": True,
            },
        })

    def test_cascade_with_auto_tier(self):
        from agent.tiered_delegation.cascade import cascade_invoke
        config = self._make_config()
        result = cascade_invoke(
            task="translate hello to Spanish",
            start_tier="auto",
            config=config,
        )
        # In standalone mode (no real delegate_task), should succeed via fallback
        assert result.success is True
        assert result.final_tier in ("simple", "medium", "complex", "reasoning")

    def test_cascade_with_explicit_tier(self):
        from agent.tiered_delegation.cascade import cascade_invoke
        config = self._make_config()
        result = cascade_invoke(
            task="write a hello world function",
            start_tier="medium",
            config=config,
        )
        assert result.final_tier == "medium"
        assert result.success is True
        assert len(result.attempts) == 1

    def test_cascade_with_unknown_tier_raises(self):
        from agent.tiered_delegation.cascade import cascade_invoke
        import pytest
        config = self._make_config()
        with pytest.raises(ValueError, match="Unknown tier"):
            cascade_invoke(task="test", start_tier="impossible", config=config)

    def test_cascade_result_has_cost_fields(self):
        from agent.tiered_delegation.cascade import cascade_invoke
        config = self._make_config()
        result = cascade_invoke(task="simple task", start_tier="simple", config=config)
        assert hasattr(result, "total_cost_usd")
        assert hasattr(result, "total_tokens")
        assert hasattr(result, "escalated")


# ============================================================================
# Integration tests
# ============================================================================

class TestIntegration:
    def test_full_classify_to_delegate_pipeline(self):
        """End-to-end: classify a task, then delegate with the result."""
        from agent.tiered_delegation import classify_task, cascade_invoke, load_tiered_config

        config = load_tiered_config({
            "enabled": True,
            "default_tier": "auto",
            "tiers": {
                "simple": {"model": "claude-haiku-4-5", "provider": "anthropic", "max_tokens": 2048},
                "medium": {"model": "claude-sonnet-4-6", "provider": "anthropic", "max_tokens": 4096},
                "complex": {"model": "claude-opus-4-6", "provider": "anthropic", "max_tokens": 8192},
                "reasoning": {"model": "claude-opus-4-6", "provider": "anthropic", "max_tokens": 16384},
            },
        })

        task = "summarize the key points from this article about climate change"
        classification = classify_task(task, config)
        result = cascade_invoke(task=task, start_tier=classification.tier, config=config)

        assert result.success is True
        assert result.final_tier == classification.tier

    def test_budget_exhausted_blocks_delegation(self):
        """When budget is exhausted, cascade_invoke returns early with error."""
        from agent.tiered_delegation import cascade_invoke, load_tiered_config, get_tracker

        config = load_tiered_config({
            "enabled": True,
            "tiers": {
                "simple": {"model": "h", "provider": "a", "max_tokens": 100},
                "medium": {"model": "s", "provider": "a", "max_tokens": 200},
                "complex": {"model": "o", "provider": "a", "max_tokens": 300},
                "reasoning": {"model": "o", "provider": "a", "max_tokens": 400},
            },
            "budget": {
                "mode": "session",
                "session_budget_usd": 0.01,
            },
        })

        # Exhaust the budget
        tracker = get_tracker()
        tracker.reset_session()
        tracker.record_usage("complex", "opus", 0, 0, 0.02)

        result = cascade_invoke(task="test", start_tier="simple", config=config)
        assert result.success is False
        assert "budget" in result.error.lower()

        # Clean up
        tracker.reset_session()

    def test_tool_handler_returns_valid_json(self):
        """Verify delegate_tiered tool handler returns parseable JSON."""
        from tools.tiered_delegation import delegate_tiered
        output = delegate_tiered(task="translate hello to French", tier="simple")
        data = json.loads(output)
        assert "success" in data
        # May be False if tiered_delegation not enabled in standalone config
        if data["success"]:
            assert "tier_used" in data
        else:
            assert "error" in data

    def test_budget_status_tool(self):
        from tools.tiered_delegation import budget_status
        output = budget_status()
        data = json.loads(output)
        assert "budget_status" in data
        assert "session_total_usd" in data
        assert "per_tier" in data


# ============================================================================
# Slash command tests
# ============================================================================

class TestSlashCommands:
    def test_cmd_tiered(self):
        from hermes_cli.commands.tiered_delegation import TieredCommandHandler
        output = TieredCommandHandler.cmd_tiered("")
        assert isinstance(output, str)
        # When disabled, should mention it
        assert "enable" in output.lower() or "tiered" in output.lower()

    def test_cmd_tiers(self):
        from hermes_cli.commands.tiered_delegation import TieredCommandHandler
        output = TieredCommandHandler.cmd_tiers("")
        assert isinstance(output, str)
        assert "Tiers" in output or "tiered" in output.lower()

    def test_cmd_classify_with_args(self):
        from hermes_cli.commands.tiered_delegation import TieredCommandHandler
        output = TieredCommandHandler.cmd_classify("design a distributed database")
        assert "Classification:" in output
        assert "Confidence:" in output
        assert "Method:" in output

    def test_cmd_classify_no_args(self):
        from hermes_cli.commands.tiered_delegation import TieredCommandHandler
        output = TieredCommandHandler.cmd_classify("")
        assert "Usage:" in output

    def test_cmd_budget(self):
        from hermes_cli.commands.tiered_delegation import TieredCommandHandler
        output = TieredCommandHandler.cmd_budget("")
        assert "Budget status" in output or "Session total" in output

    def test_cmd_budget_reset(self):
        from hermes_cli.commands.tiered_delegation import TieredCommandHandler
        output = TieredCommandHandler.cmd_budget("reset")
        assert "reset" in output.lower()
