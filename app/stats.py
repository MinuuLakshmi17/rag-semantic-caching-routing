"""Stats: aggregate the query history into hit rate, cost, and savings.

All numbers come from the recorded query history. The baseline is what
the same queries would have cost if every one of them had gone to the
large model with no cache, so savings are a measured difference, not a
claim. The hosted projection replays the same decisions with hosted
model prices, so the value of caching and routing is visible even when
the service runs in local only mode at zero actual cost.
"""

from . import config, cost


def compute_stats(records: list[dict]) -> dict:
    """Aggregate query history records into the stats response."""
    total = len(records)
    hits = [r for r in records if r.get("cache_hit")]
    misses = [r for r in records if not r.get("cache_hit")]
    hit_rate = len(hits) / total if total else 0.0

    total_cost = sum(r.get("cost_usd", 0.0) for r in records)
    # Baseline: every recorded query priced at the large model, as if
    # there had been no cache and no routing. Cache hits carry the token
    # counts of the answer they returned, so the baseline is complete.
    baseline_cost = 0.0
    for record in records:
        baseline_cost += cost.cost_usd(
            config.large_model(),
            record.get("tokens_in", 0),
            record.get("tokens_out", 0),
        )
    savings = baseline_cost - total_cost

    hit_latencies = [r.get("latency_ms", 0.0) for r in hits]
    miss_latencies = [r.get("latency_ms", 0.0) for r in misses]
    avg_hit_latency = (
        sum(hit_latencies) / len(hit_latencies) if hit_latencies else 0.0
    )
    avg_miss_latency = (
        sum(miss_latencies) / len(miss_latencies) if miss_latencies else 0.0
    )

    per_model: dict[str, int] = {}
    for record in misses:
        model = record.get("routed_model") or "unknown"
        per_model[model] = per_model.get(model, 0) + 1

    return {
        "total_queries": total,
        "cache_hits": len(hits),
        "cache_misses": len(misses),
        "cache_hit_rate": round(hit_rate, 4),
        "total_cost_usd": round(total_cost, 6),
        "baseline_cost_usd": round(baseline_cost, 6),
        "savings_usd": round(savings, 6),
        "savings_pct": round(100.0 * savings / baseline_cost, 2) if baseline_cost > 0 else 0.0,
        "avg_hit_latency_ms": round(avg_hit_latency, 2),
        "avg_miss_latency_ms": round(avg_miss_latency, 2),
        "per_model_counts": per_model,
        "small_model": config.small_model(),
        "large_model": config.large_model(),
        "routing_mode": config.routing_mode(),
        "hosted_projection": cost.hosted_projection(records),
    }
