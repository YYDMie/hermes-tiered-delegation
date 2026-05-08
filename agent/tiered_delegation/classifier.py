"""Task complexity classifier — heuristic + LLM hybrid.

Classification flow:
1. Heuristic scoring (always runs, <1ms)
2. If confidence >= threshold: return heuristic result
3. If confidence < threshold: run cheap LLM classification (~200ms)
4. Cache results (LRU + TTL)
"""

import hashlib
import re
import threading
import time
from typing import Optional

from .config import (
    ClassificationConfig,
    TieredDelegationConfig,
    get_cached_config,
    load_tiered_config,
)
from .schema import ClassificationResult, TIER_DESCRIPTIONS, TierLabel


# ---------------------------------------------------------------------------
# Keyword / signal definitions
# ---------------------------------------------------------------------------

SIMPLE_KEYWORDS = [
    "summarize", "translate", "format", "look up",
    "what is", "who is", "convert", "count",
    "how many", "when was", "where is", "define", "spell",
    "extract", "read the file", "cat ", "show me",
]

MEDIUM_KEYWORDS = [
    "compare", "explain", "write a", "create a", "draft",
    "outline", "describe", "implement", "generate",
    "summarize the", "rewrite", "fix this", "add a", "update the",
    "remove the", "build a", "create an endpoint", "add tests",
    "function", "sort", "write code", "refactor this function",
    "handle", "validate", "parse", "fetch", "connect",
]

COMPLEX_KEYWORDS = [
    "refactor", "design", "architecture", "debug", "optimize",
    "migrate", "integrate", "plan", "audit", "review the codebase",
    "restructure", "redesign", "scale", "production",
    "deploy", "pipeline", "security review", "performance",
    "benchmark", "concurrent", "distributed",
]

REASONING_KEYWORDS = [
    "prove", "calculate", "solve", "reason", "derive",
    "logic puzzle", "math", "equation", "theorem",
    "proof", "algorithm complexity", "big o", "np-complete",
    "formal verification", "type system", "category theory",
]

# Code indicators
CODE_INDICATORS = [
    "```", "def ", "class ", "function ", "import ",
    "const ", "let ", "var ", "async ", "await ",
    "SELECT ", "FROM ", "WHERE ",
]

# ---------------------------------------------------------------------------
# Classification prompt for LLM fallback
# ---------------------------------------------------------------------------

CLASSIFICATION_PROMPT = """You are a task complexity classifier. Analyze the user's task and classify it into exactly ONE tier.

Tiers (choose exactly one):
- simple: factual lookups, single-step formatting, translation, basic Q&A, file reading
- medium: multi-step instructions, basic code changes, summarization, structured output
- complex: code generation, architecture design, debugging, refactoring, analysis, optimization
- reasoning: mathematical proofs, logic, algorithm analysis, formal verification, research

Rules:
1. If the task can be done in 1-2 tool calls, it's "simple"
2. If the task needs 3-10 tool calls and moderate reasoning, it's "medium"
3. If the task needs deep analysis, multiple files changed, or system design, it's "complex"
4. If the task requires mathematical reasoning, proofs, or formal logic, it's "reasoning"
5. When unsure between two tiers, choose the LOWER one (cheaper model)

Output ONLY one word: simple, medium, complex, or reasoning.

Task:
{task_text}"""


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class ClassificationCache:
    """Thread-safe LRU cache with TTL."""

    def __init__(self, max_size: int = 256, ttl_seconds: int = 300):
        self._cache: dict[str, tuple[float, ClassificationResult]] = {}
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._lock = threading.Lock()

    def _make_key(self, task_text: str, max_chars: int) -> str:
        truncated = task_text[:max_chars]
        return hashlib.sha256(truncated.encode("utf-8")).hexdigest()[:16]

    def get(self, task_text: str, max_chars: int) -> Optional[ClassificationResult]:
        key = self._make_key(task_text, max_chars)
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            ts, result = entry
            if time.monotonic() - ts > self._ttl:
                del self._cache[key]
                return None
            return result

    def set(self, task_text: str, max_chars: int, result: ClassificationResult):
        key = self._make_key(task_text, max_chars)
        with self._lock:
            if len(self._cache) >= self._max_size:
                oldest = min(self._cache, key=lambda k: self._cache[k][0])
                del self._cache[oldest]
            self._cache[key] = (time.monotonic(), result)

    def clear(self):
        with self._lock:
            self._cache.clear()


_cache = ClassificationCache()


# ---------------------------------------------------------------------------
# Heuristic classifier
# ---------------------------------------------------------------------------

def _heuristic_classify(
    task_text: str,
    threshold: float = 0.6,
) -> Optional[ClassificationResult]:
    """Score task against keyword groups and structural signals.

    Returns ClassificationResult if confidence >= threshold, else None.
    """
    text_lower = task_text.lower()
    scores = {"simple": 0, "medium": 0, "complex": 0, "reasoning": 0}

    # --- Length-based signals ---
    est_tokens = len(task_text) // 4
    if est_tokens > 5000:
        scores["reasoning"] += 3
    elif est_tokens > 2000:
        scores["complex"] += 2
    elif est_tokens < 50 and not any(ind in text_lower for ind in CODE_INDICATORS):
        scores["simple"] += 1

    # --- Keyword scoring ---
    for kw in SIMPLE_KEYWORDS:
        if kw in text_lower:
            scores["simple"] += 1

    for kw in MEDIUM_KEYWORDS:
        if kw in text_lower:
            scores["medium"] += 1

    for kw in COMPLEX_KEYWORDS:
        if kw in text_lower:
            scores["complex"] += 1

    for kw in REASONING_KEYWORDS:
        if kw in text_lower:
            scores["reasoning"] += 1

    # --- Structural signals ---
    line_count = task_text.count("\n")

    if line_count > 30:
        scores["complex"] += 2
    elif line_count > 10:
        scores["medium"] += 1

    # Code blocks present
    code_block_count = task_text.count("```")
    if code_block_count >= 2:
        scores["complex"] += 2
    elif "`" in task_text and len(task_text) > 200:
        scores["medium"] += 1

    # Multiple file paths mentioned
    file_paths = len(re.findall(r'[\w/]+\.[\w]+', task_text))
    if file_paths > 3:
        scores["complex"] += 2
    elif file_paths > 1:
        scores["medium"] += 1

    # Step-by-step instructions
    step_markers = len(re.findall(r'(?m)^\d+[\.\)] ', task_text))
    if step_markers > 3:
        scores["medium"] += 1

    # --- Multiplier for combined signals ---
    # If a task matches keywords from multiple tiers, bump medium/complex
    tier_hits = sum(1 for s in scores.values() if s > 0)
    if tier_hits >= 3:
        scores["complex"] += 1

    # --- Compute confidence ---
    total = sum(scores.values())
    if total == 0:
        # No signals at all — default to medium with low confidence
        return ClassificationResult(
            tier="medium",
            confidence=0.4,
            method="heuristic",
            signals=scores,
        )

    max_score = max(scores.values())
    # Break ties by preferring the higher tier
    candidates = [t for t in ("reasoning", "complex", "medium", "simple") if scores[t] == max_score]
    max_tier = candidates[0]  # Highest tier among tied candidates
    confidence = max_score / total

    # Boost confidence for clear-cut cases
    second_best = sorted(scores.values(), reverse=True)[1] if len(scores) > 1 else 0
    margin = (max_score - second_best) / total if total > 0 else 0
    confidence = (confidence + margin) / 2

    if confidence >= threshold:
        return ClassificationResult(
            tier=max_tier,
            confidence=round(confidence, 4),
            method="heuristic",
            signals=scores,
        )

    return None


# ---------------------------------------------------------------------------
# LLM classifier
# ---------------------------------------------------------------------------

def _llm_classify(
    task_text: str,
    config: ClassificationConfig,
) -> ClassificationResult:
    """Use a cheap LLM to classify task complexity."""
    t0 = time.monotonic()

    prompt = CLASSIFICATION_PROMPT.format(
        task_text=task_text[: config.max_input_chars]
    )

    try:
        # Use the configured cheap model for classification.
        # This calls the LLM directly — we import lazily to avoid
        # circular deps with the agent loop.
        from agent.tiered_delegation._llm_utils import call_llm_sync

        response = call_llm_sync(
            model=config.llm_model,
            provider=config.llm_provider,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0.0,
        )

        output = response.get("content", "").strip().lower()
        tokens_used = response.get("usage", {}).get("total_tokens", 0)

        # Greedy tier extraction from the response
        detected_tier = _parse_llm_tier(output)

    except Exception:
        # LLM call failed — fall back to heuristic with defaults
        heuristic = _heuristic_classify(task_text, threshold=0.0)
        if heuristic:
            return heuristic
        detected_tier = "medium"
        tokens_used = 0

    latency_ms = (time.monotonic() - t0) * 1000

    return ClassificationResult(
        tier=detected_tier,
        confidence=0.85,
        method="llm",
        tokens_used=tokens_used,
        latency_ms=round(latency_ms, 1),
    )


def _parse_llm_tier(output: str) -> TierLabel:
    """Extract tier from LLM output."""
    for tier in ["simple", "medium", "complex", "reasoning"]:
        if tier in output:
            return tier
    # Default fallback
    if any(w in output for w in ["math", "proof", "reason", "logic", "equation"]):
        return "reasoning"
    if any(w in output for w in ["code", "design", "architect", "debug", "refactor"]):
        return "complex"
    if any(w in output for w in ["write", "create", "implement", "explain", "draft"]):
        return "medium"
    return "simple"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_task(
    task_text: str,
    config: Optional[TieredDelegationConfig] = None,
    force_method: Optional[str] = None,
) -> ClassificationResult:
    """Classify a task into a complexity tier.

    Args:
        task_text: The task to classify.
        config: TieredDelegationConfig (loads cached if None).
        force_method: Override classification method ("rule", "llm", "hybrid").

    Returns:
        ClassificationResult with tier, confidence, and method.
    """
    if not task_text.strip():
        return ClassificationResult(
            tier="simple",
            confidence=1.0,
            method="heuristic",
            signals={"simple": 1},
        )

    if config is None:
        config = get_cached_config() or load_tiered_config()

    if not config.enabled:
        return ClassificationResult(
            tier="medium",
            confidence=0.5,
            method="heuristic",
        )

    cls_cfg = config.classification
    method = force_method or cls_cfg.method

    # Check cache
    cached = _cache.get(task_text, cls_cfg.max_input_chars)
    if cached is not None:
        return cached

    t0 = time.monotonic()

    # --- Heuristic path ---
    if method in ("rule", "hybrid"):
        result = _heuristic_classify(
            task_text,
            threshold=cls_cfg.heuristic_confidence_threshold,
        )
        if result is not None and method == "rule":
            result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
            _cache.set(task_text, cls_cfg.max_input_chars, result)
            return result
        if result is not None and method == "hybrid":
            result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
            _cache.set(task_text, cls_cfg.max_input_chars, result)
            return result
        # Heuristic returned None — fall through to LLM
    else:
        result = None

    # --- LLM path ---
    if method in ("llm", "hybrid"):
        result = _llm_classify(task_text, cls_cfg)
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        _cache.set(task_text, cls_cfg.max_input_chars, result)
        return result

    # Fallback (shouldn't normally reach here)
    fallback = ClassificationResult(
        tier="medium",
        confidence=0.3,
        method="heuristic",
        latency_ms=round((time.monotonic() - t0) * 1000, 1),
    )
    _cache.set(task_text, cls_cfg.max_input_chars, fallback)
    return fallback


def clear_classification_cache():
    """Clear the classification cache."""
    _cache.clear()
