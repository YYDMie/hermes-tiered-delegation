"""Cost tracking and budget enforcement for tiered delegation.

Tracks token usage per tier, enforces session/daily/per-task budgets,
and persists data to HermesState SQLite or CSV.

Thread-safe singleton pattern — one tracker per process.
"""

import csv
import os
import threading
import time
from pathlib import Path
from typing import Optional

from .config import (
    TieredDelegationConfig,
    BudgetConfig,
    get_cached_config,
    load_tiered_config,
)
from .schema import TierUsage, BudgetStatus, TIER_LADDER


# ---------------------------------------------------------------------------
# Cost estimation helpers
# ---------------------------------------------------------------------------

def estimate_cost(
    tier: str,
    input_tokens: int,
    output_tokens: int,
    config: Optional[TieredDelegationConfig] = None,
) -> float:
    """Estimate USD cost from token counts.

    Output tokens typically cost 3-5x more than input tokens depending on provider.
    """
    if config is None:
        config = get_cached_config() or load_tiered_config()

    pricing = config.budget.pricing
    tier_to_key = {
        "simple": "haiku",
        "medium": "sonnet",
        "complex": "opus",
        "reasoning": "opus",
    }
    key = tier_to_key.get(tier, "sonnet")
    rate = pricing.get(key, 0.003)  # $/1K input tokens

    input_cost = (input_tokens / 1000.0) * rate
    output_cost = (output_tokens / 1000.0) * rate * 3.0  # output ~3x input

    return input_cost + output_cost


def estimate_tokens_from_chars(char_count: int) -> int:
    """Rough token estimation: ~4 chars per token."""
    return max(1, char_count // 4)


# ---------------------------------------------------------------------------
# CostTracker singleton
# ---------------------------------------------------------------------------

class CostTracker:
    """Thread-safe cost tracker with budget enforcement."""

    def __init__(self):
        self._lock = threading.RLock()
        self._session_usage: dict[str, TierUsage] = {}
        self._task_usage: dict[str, TierUsage] = {}
        self._daily_total: float = 0.0
        self._session_start: float = time.time()
        self._csv_path: Optional[str] = None
        self._csv_initialized: bool = False
        self._reset_session()

    def _reset_session(self):
        """Initialize/reset per-session tracking."""
        with self._lock:
            self._session_usage = {
                tier: TierUsage(tier=tier) for tier in TIER_LADDER
            }
            self._task_usage = {}
            self._daily_total = 0.0
            self._session_start = time.time()

    def record_usage(
        self,
        tier: str,
        model: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        config: Optional[TieredDelegationConfig] = None,
    ):
        """Record token usage for a tier."""
        if config is None:
            config = get_cached_config() or load_tiered_config()

        total_tokens = input_tokens + output_tokens

        if cost_usd <= 0 and total_tokens > 0:
            cost_usd = estimate_cost(tier, input_tokens, output_tokens, config)

        with self._lock:
            if tier not in self._session_usage:
                self._session_usage[tier] = TierUsage(tier=tier)

            u = self._session_usage[tier]
            u.call_count += 1
            u.model = model or u.model
            u.input_tokens += input_tokens
            u.output_tokens += output_tokens
            u.total_tokens += total_tokens
            u.estimated_cost_usd += cost_usd
            u.last_used = time.time()

            self._daily_total += cost_usd

            # Persist to SQLite if available
            self._persist_to_state(tier, model, input_tokens, output_tokens, cost_usd, config)

            # Log to CSV if enabled
            self._log_to_csv(tier, model, input_tokens, output_tokens, cost_usd, config)

    def record_error(self, tier: str):
        """Increment error count for a tier."""
        with self._lock:
            if tier in self._session_usage:
                self._session_usage[tier].error_count += 1

    def check_budget(
        self,
        config: Optional[TieredDelegationConfig] = None,
        estimated_task_cost: float = 0.0,
    ) -> BudgetStatus:
        """Check current budget status.

        Returns:
            "ok" — within budget
            "warn" — approaching limit (>warn_at_pct%)
            "exhausted" — over budget
        """
        if config is None:
            config = get_cached_config() or load_tiered_config()

        budget = config.budget

        if budget.mode == "unlimited":
            return "ok"

        with self._lock:
            session_total = sum(
                u.estimated_cost_usd for u in self._session_usage.values()
            )

        if budget.mode == "session":
            cap = budget.session_budget_usd
            projected = session_total + estimated_task_cost
            if projected >= cap:
                return "exhausted"
            if projected >= cap * (budget.warn_at_pct / 100.0):
                return "warn"
            return "ok"

        if budget.mode == "daily":
            if self._daily_total + estimated_task_cost >= budget.daily_budget_usd:
                return "exhausted"
            if self._daily_total >= budget.daily_budget_usd * (budget.warn_at_pct / 100.0):
                return "warn"
            return "ok"

        if budget.mode == "per_task":
            if estimated_task_cost >= budget.per_task_budget_usd:
                return "exhausted"
            return "ok"

        return "ok"

    def get_session_total(self) -> float:
        """Total USD spent this session."""
        with self._lock:
            return sum(u.estimated_cost_usd for u in self._session_usage.values())

    def get_session_usage(self) -> dict[str, TierUsage]:
        """Get per-tier usage for the current session."""
        with self._lock:
            return {k: v for k, v in self._session_usage.items()}

    def get_session_summary(self) -> dict:
        """Return a summary dict for display."""
        with self._lock:
            total = sum(u.estimated_cost_usd for u in self._session_usage.values())
            total_tokens = sum(u.total_tokens for u in self._session_usage.values())
            total_calls = sum(u.call_count for u in self._session_usage.values())
            return {
                "total_cost_usd": round(total, 6),
                "total_tokens": total_tokens,
                "total_calls": total_calls,
                "tiers": {
                    tier: {
                        "calls": u.call_count,
                        "tokens": u.total_tokens,
                        "cost": round(u.estimated_cost_usd, 6),
                    }
                    for tier, u in self._session_usage.items()
                    if u.call_count > 0
                },
            }

    def reset_session(self):
        """Reset session-level counters (used by /budget reset)."""
        self._reset_session()

    def reset_daily(self):
        """Reset daily counter."""
        with self._lock:
            self._daily_total = 0.0

    # ---- Persistence ----

    def _persist_to_state(
        self,
        tier: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        config: TieredDelegationConfig,
    ):
        """Persist usage record to HermesState SQLite."""
        if not config.cost_tracking.log_to_state:
            return

        try:
            from hermes_state import HermesState
            state = HermesState()
            state.execute(
                """INSERT INTO tiered_delegation_usage
                   (session_id, tier, model, input_tokens, output_tokens, estimated_cost)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    getattr(state, 'current_session_id', 'unknown'),
                    tier,
                    model,
                    input_tokens,
                    output_tokens,
                    round(cost_usd, 8),
                ),
            )
        except ImportError:
            pass  # Not running inside Hermes
        except Exception:
            pass  # Table might not exist yet

    def _log_to_csv(
        self,
        tier: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        config: TieredDelegationConfig,
    ):
        """Append usage record to CSV file."""
        if not config.cost_tracking.log_csv:
            return

        csv_path = config.cost_tracking.log_csv_path
        if not csv_path:
            return

        with self._lock:
            try:
                path = Path(csv_path)
                path.parent.mkdir(parents=True, exist_ok=True)

                file_exists = path.exists()
                with open(path, "a", newline="") as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        writer.writerow([
                            "timestamp", "tier", "model",
                            "input_tokens", "output_tokens", "total_tokens",
                            "estimated_cost_usd",
                        ])
                    writer.writerow([
                        time.strftime("%Y-%m-%dT%H:%M:%S"),
                        tier,
                        model,
                        input_tokens,
                        output_tokens,
                        input_tokens + output_tokens,
                        round(cost_usd, 8),
                    ])
            except Exception:
                pass  # Non-critical


# ---------------------------------------------------------------------------
# Singleton access
# ---------------------------------------------------------------------------

_tracker: Optional[CostTracker] = None
_tracker_lock = threading.Lock()


def get_tracker() -> CostTracker:
    """Get or create the global CostTracker singleton."""
    global _tracker
    if _tracker is None:
        with _tracker_lock:
            if _tracker is None:
                _tracker = CostTracker()
    return _tracker


# ---------------------------------------------------------------------------
# Convenience functions (used by __init__.py exports)
# ---------------------------------------------------------------------------

def check_budget(config: Optional[TieredDelegationConfig] = None) -> BudgetStatus:
    return get_tracker().check_budget(config)


def reset_budget():
    get_tracker().reset_session()


def get_session_total(config: Optional[TieredDelegationConfig] = None) -> float:
    return get_tracker().get_session_total()


def record_usage(
    tier: str,
    model: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
):
    get_tracker().record_usage(tier, model, input_tokens, output_tokens, cost_usd)
