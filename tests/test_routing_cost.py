"""Routing and cost tests."""

from app import cost
from app.routing import classify, route


def test_simple_short_factual_question():
    tier, reason = classify("What does a vector database do?")
    assert tier == "simple"
    assert "factual" in reason


def test_long_question_is_complex():
    tier, _ = classify(
        "What does a vector database do and how does it store embeddings "
        "for millions of passages while keeping queries fast and accurate "
        "for a production workload with many concurrent users?"
    )
    assert tier == "complex"


def test_multi_part_question_is_complex():
    tier, reason = classify("What is BM25? How does it score documents?")
    assert tier == "complex"
    assert "multi part" in reason


def test_comparison_question_is_complex():
    tier, reason = classify("Compare dense retrieval with BM25 for keyword queries.")
    assert tier == "complex"
    assert "comparison" in reason


def test_reasoning_question_is_complex():
    tier, reason = classify("Why combine dense and sparse retrieval in hybrid search?")
    assert tier == "complex"
    assert "reasoning" in reason


def test_how_question_is_complex():
    tier, _ = classify("How does dense retrieval use embeddings and cosine similarity?")
    assert tier == "complex"


def test_multiple_question_words_is_complex():
    tier, _ = classify("What is chunking and where is it used and when does it help?")
    assert tier == "complex"


def test_route_maps_simple_to_small_and_complex_to_large(monkeypatch):
    monkeypatch.setenv("RAG_SMALL_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("RAG_LARGE_MODEL", "gpt-4o")
    assert route("What does a vector database do?")["model"] == "gpt-4o-mini"
    assert route("Why combine dense and sparse retrieval in hybrid search?")["model"] == "gpt-4o"


def test_route_maps_both_to_local_with_no_key():
    simple = route("What does a vector database do?")
    complex_q = route("Why combine dense and sparse retrieval in hybrid search?")
    assert simple["model"] == "local"
    assert complex_q["model"] == "local"
    assert simple["tier"] == "simple"
    assert complex_q["tier"] == "complex"


def test_local_model_costs_nothing():
    assert cost.cost_usd("local", 1000, 500) == 0.0


def test_hosted_prices_scale_with_tokens():
    small = cost.cost_usd("gpt-4o-mini", 1000, 1000)
    large = cost.cost_usd("gpt-4o", 1000, 1000)
    assert small == 0.00015 + 0.0006
    assert large == 0.0025 + 0.01
    assert large > small


def test_token_estimate_is_roughly_one_per_four_chars():
    assert cost.estimate_tokens("a" * 40) == 10
    assert cost.estimate_tokens("") == 0


def test_query_cost_uses_question_context_and_answer():
    chunks = [{"id": "x-0", "text": "a" * 400}]
    value, tokens_in, tokens_out = cost.query_cost("What?", chunks, "Yes." * 10, "gpt-4o")
    assert tokens_in == cost.estimate_tokens("What?") + cost.estimate_tokens("[x-0] " + "a" * 400)
    assert tokens_out == cost.estimate_tokens("Yes." * 10)
    assert value == cost.cost_usd("gpt-4o", tokens_in, tokens_out)


def test_hosted_projection_savings_math():
    records = [
        {"cache_hit": False, "tier": "simple", "tokens_in": 1000, "tokens_out": 1000},
        {"cache_hit": False, "tier": "complex", "tokens_in": 1000, "tokens_out": 1000},
        {"cache_hit": True, "tier": "simple", "tokens_in": 1000, "tokens_out": 1000},
    ]
    proj = cost.hosted_projection(records)
    baseline = 3 * cost.cost_usd("gpt-4o", 1000, 1000)
    projected = cost.cost_usd("gpt-4o-mini", 1000, 1000) + cost.cost_usd("gpt-4o", 1000, 1000)
    assert proj["baseline_cost_usd"] == round(baseline, 6)
    assert proj["projected_cost_usd"] == round(projected, 6)
    assert proj["savings_usd"] == round(baseline - projected, 6)
    assert proj["savings_pct"] == round(100.0 * (baseline - projected) / baseline, 2)


def test_hosted_projection_with_no_records_is_zero():
    proj = cost.hosted_projection([])
    assert proj["projected_cost_usd"] == 0.0
    assert proj["baseline_cost_usd"] == 0.0
    assert proj["savings_pct"] == 0.0
