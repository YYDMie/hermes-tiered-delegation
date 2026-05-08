"""Data models for tiered delegation."""

from dataclasses import dataclass, field
from typing import Literal, Optional

TIER_LADDER = ["simple", "medium", "complex", "reasoning"]

TIER_DESCRIPTIONS = {
    "simple": "Factual lookups, single-step formatting, translation, basic Q&A",
    "medium": "Multi-step tasks, basic code generation, summarization, structured output",
    "complex": "Code generation, architecture design, debugging, refactoring, analysis",
    "reasoning": "Mathematical proofs, logic puzzles, multi-step planning, research-grade analysis",
}

TIER_COST_WEIGHTS = {
    "simple": 1.0,
    "medium": 3.0,
    "complex": 10.0,
    "reasoning": 20.0,
}

TierLabel = Literal["simple", "medium", "complex", "reasoning"]


@dataclass
class ClassificationResult:
    tier: TierLabel
    confidence: float
    method: Literal["heuristic", "llm"]
    signals: Optional[dict] = None
    tokens_used: int = 0
    latency_ms: float = 0.0


@dataclass
class ModelConfig:
    model: str
    provider: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 4096
    reasoning_effort: Optional[str] = None


@dataclass
class CascadeAttempt:
    tier: str
    model: str
    success: bool
    output: str = ""
    tokens_used: int = 0
    cost_usd: float = 0.0
    error: str = ""
    duration_ms: float = 0.0


@dataclass
class CascadeResult:
    success: bool
    final_tier: str
    final_output: str
    attempts: list = field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    escalated: bool = False
    error: str = ""


@dataclass
class TierUsage:
    tier: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    call_count: int = 0
    error_count: int = 0
    last_used: float = 0.0


BudgetStatus = Literal["ok", "warn", "exhausted"]


def next_tier(current: str) -> Optional[str]:
    """Return the next tier in the escalation ladder, or None if at max."""
    try:
        idx = TIER_LADDER.index(current)
    except ValueError:
        return None
    if idx + 1 < len(TIER_LADDER):
        return TIER_LADDER[idx + 1]
    return None
