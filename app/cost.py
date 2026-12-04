"""Cost model: per model prices and per query cost accounting.

Token counts are estimated from text length at roughly one token per
four characters, which is the usual rough estimate for English text.
The estimate is recorded alongside every cost so the numbers stay
auditable. Cache hits make no model call and cost nothing.

The hosted projection replays the same routing and cache decisions with
hosted model prices, so the savings of caching and routing are visible
even when the service runs in local only mode at zero actual cost.
"""

import math

from . import config


def estimate_tokens(text: str) -> int:
    """Rough token estimate: one token per four characters, at least one."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    """Cost in dollars for a call with the given token counts."""
    price_in, price_out = config.price_for(model)
    return (tokens_in / 1000.0) * price_in + (tokens_out / 1000.0) * price_out


def query_cost(
    question: str, chunks: list[dict], answer: str, model: str
) -> tuple[float, int, int]:
    """Cost and token counts for one answered query.

    Input tokens cover the question plus the retrieved context; output
    tokens cover the generated answer.
    """
    context = "\n\n".join(f"[{c['id']}] {c['text']}" for c in chunks)
    tokens_in = estimate_tokens(question) + estimate_tokens(context)
    tokens_out = estimate_tokens(answer)
    return cost_usd(model, tokens_in, tokens_out), tokens_in, tokens_out


def hosted_projection(records: list[dict]) -> dict:
    """Replay query records with hosted prices.

    Each record needs cache_hit, tier, tokens_in and tokens_out. A cache
    hit costs nothing in both the projected and the baseline run. A miss
    is priced at the hosted small model in the projected run and at the
    hosted large model in the baseline run. The baseline also assumes no
    cache, so every query pays the large model price.
    """
    small = config.HOSTED_SMALL_MODEL
    large = config.HOSTED_LARGE_MODEL
    projected = 0.0
    baseline = 0.0
    for record in records:
        tokens_in = record.get("tokens_in", 0)
        tokens_out = record.get("tokens_out", 0)
        baseline += cost_usd(large, tokens_in, tokens_out)
        if record.get("cache_hit"):
            continue
        tier = record.get("tier", "simple")
        model = small if tier == "simple" else large
        projected += cost_usd(model, tokens_in, tokens_out)
    savings = baseline - projected
    return {
        "projected_cost_usd": round(projected, 6),
        "baseline_cost_usd": round(baseline, 6),
        "savings_usd": round(savings, 6),
        "savings_pct": round(100.0 * savings / baseline, 2) if baseline > 0 else 0.0,
        "small_model": small,
        "large_model": large,
    }
