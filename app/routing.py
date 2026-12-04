"""Cost aware routing: classify a query as simple or complex.

The rules are deliberately explicit and deterministic, so every routing
decision can be explained and tested. They are checked in order and the
first rule that fires decides the outcome and the reason string.

1. Long question: more than 180 characters -> complex.
2. Multi part: two or more sentence ending marks (. ! ?) -> complex.
3. Comparison: a comparison word is present -> complex.
4. Reasoning: a reasoning word is present -> complex.
5. Multiple question words: two or more distinct question words -> complex.
6. Otherwise the question is simple.

Simple questions go to the small model, complex questions go to the
large model. With no provider key both models are the local model, and
the routing decision is still recorded.
"""

import re

from . import config

_COMPARISON_WORDS = {
    "compare",
    "comparison",
    "versus",
    "difference",
    "differences",
    "better",
    "best",
    "pros",
    "cons",
    "trade",
    "tradeoff",
    "trade off",
}

_REASONING_WORDS = {
    "why",
    "explain",
    "how",
    "analyse",
    "analyze",
    "evaluate",
    "derive",
    "what if",
    "what happens",
    "reason",
}

_QUESTION_WORDS = {
    "what",
    "why",
    "how",
    "when",
    "where",
    "which",
    "who",
    "whose",
    "whom",
}

_SENTENCE_END_RE = re.compile(r"[.!?]")


def classify(question: str) -> tuple[str, str]:
    """Return (tier, reason) where tier is 'simple' or 'complex'."""
    text = question.strip()
    lowered = text.lower()

    if len(text) > 180:
        return "complex", "long question over 180 characters"

    ends = _SENTENCE_END_RE.findall(text)
    if len(ends) >= 2:
        return "complex", "multi part question with several sentences"

    tokens = set(re.findall(r"[a-z]+", lowered))
    if tokens & _COMPARISON_WORDS or "trade off" in lowered:
        return "complex", "comparison question"

    if tokens & _REASONING_WORDS or "what if" in lowered or "what happens" in lowered:
        return "complex", "reasoning question"

    found = tokens & _QUESTION_WORDS
    if len(found) >= 2:
        return "complex", "multiple question words"

    return "simple", "short factual question"


def route(question: str) -> dict:
    """Route a question and return tier, model, and reason."""
    tier, reason = classify(question)
    model = config.small_model() if tier == "simple" else config.large_model()
    return {"tier": tier, "model": model, "reason": reason}
