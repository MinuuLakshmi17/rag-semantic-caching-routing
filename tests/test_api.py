"""API tests: documents, query with cache and routing, stats, cache admin."""

import pytest

from conftest import _ask, _ingest


def test_health_reports_backends(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["embedding_provider"] == "hash"
    assert body["vector_backend"] == "memory"
    assert body["cache_backend"] == "sqlite"
    assert body["cache_threshold"] == 0.85
    assert body["routing_mode"] == "local-only"
    assert body["small_model"] == "local"
    assert body["large_model"] == "local"


def test_metrics_expose_cache_counters(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    text = resp.text
    assert "rag_queries_total" in text
    assert "rag_cache_hits_total" in text
    assert "rag_query_cost_usd" in text


def test_seed_is_idempotent(seeded_client):
    second = seeded_client.post("/seed")
    assert second.json()["ingested"] == 0
    assert len(seeded_client.get("/documents").json()) == 8


def test_ingest_list_get_delete_document(client):
    doc = _ingest(client)
    assert doc["title"] == "Test doc"
    assert len(doc["chunks"]) == 1
    listed = client.get("/documents").json()
    assert len(listed) == 1
    assert listed[0]["chunk_count"] == 1
    got = client.get(f"/documents/{doc['id']}").json()
    assert got["id"] == doc["id"]
    deleted = client.delete(f"/documents/{doc['id']}")
    assert deleted.status_code == 200
    assert client.get(f"/documents/{doc['id']}").status_code == 404
    assert client.delete(f"/documents/{doc['id']}").status_code == 404


def test_query_end_to_end_with_citations(seeded_client):
    result = _ask(seeded_client, "What does a vector database do?")
    assert result["cache_hit"] is False
    assert result["routed_model"] == "local"
    assert result["tier"] == "simple"
    assert result["routing_reason"]
    assert result["cost_usd"] == 0.0
    assert result["latency_ms"] > 0
    assert result["citations"]
    assert "vector database" in result["answer"].lower()
    assert result["chunks"]
    assert result["chunks"][0]["dense_score"] is not None


def test_complex_query_routes_to_large_tier(seeded_client):
    result = _ask(seeded_client, "Why combine dense and sparse retrieval in hybrid search?")
    assert result["tier"] == "complex"
    assert result["cache_hit"] is False


def test_query_history_records_hits_and_misses(seeded_client):
    _ask(seeded_client, "What does a vector database do?")
    _ask(seeded_client, "What does a vector database do for you?")
    history = seeded_client.get("/query/history").json()
    assert len(history) == 2
    assert history[0]["cache_hit"] is True
    assert history[1]["cache_hit"] is False


def test_stats_reports_hit_rate_cost_and_savings(seeded_client):
    _ask(seeded_client, "What does a vector database do?")
    _ask(seeded_client, "What does a vector database do for you?")
    _ask(seeded_client, "Why combine dense and sparse retrieval in hybrid search?")
    stats = seeded_client.get("/stats").json()
    assert stats["total_queries"] == 3
    assert stats["cache_hits"] == 1
    assert stats["cache_misses"] == 2
    assert stats["cache_hit_rate"] == pytest.approx(1 / 3, abs=0.001)
    assert stats["total_cost_usd"] == 0.0
    assert stats["per_model_counts"] == {"local": 2}
    assert stats["avg_hit_latency_ms"] < stats["avg_miss_latency_ms"]
    proj = stats["hosted_projection"]
    assert proj["savings_usd"] > 0
    assert proj["savings_pct"] > 0
    assert proj["baseline_cost_usd"] > proj["projected_cost_usd"]


def test_stats_with_no_queries_is_zero(client):
    stats = client.get("/stats").json()
    assert stats["total_queries"] == 0
    assert stats["cache_hit_rate"] == 0.0
    assert stats["total_cost_usd"] == 0.0
    assert stats["savings_pct"] == 0.0


def test_cache_list_delete_and_clear(seeded_client):
    _ask(seeded_client, "What does a vector database do?")
    entries = seeded_client.get("/cache").json()
    assert len(entries) == 1
    assert entries[0]["question"] == "What does a vector database do?"
    assert entries[0]["hits"] == 0
    assert "question_embedding" not in entries[0]
    entry_id = entries[0]["id"]
    assert seeded_client.delete(f"/cache/{entry_id}").status_code == 200
    assert seeded_client.delete(f"/cache/{entry_id}").status_code == 404
    assert seeded_client.get("/cache").json() == []
    _ask(seeded_client, "What does a vector database do?")
    cleared = seeded_client.post("/cache/clear").json()
    assert cleared["cleared"] == 1
    assert seeded_client.get("/cache").json() == []


def test_cache_hit_increments_entry_hits(seeded_client):
    _ask(seeded_client, "What does a vector database do?")
    _ask(seeded_client, "What does a vector database do for you?")
    _ask(seeded_client, "What does a vector database do exactly?")
    entries = seeded_client.get("/cache").json()
    assert len(entries) == 1
    assert entries[0]["hits"] == 2


def test_evaluate_endpoint_reports_measured_numbers(seeded_client):
    result = seeded_client.post("/evaluate").json()
    assert result["n_paraphrase_questions"] == 16
    assert result["n_unrelated_questions"] == 8
    assert result["paraphrase_hit_rate"] == 1.0
    assert result["false_hit_rate"] == 0.0
    assert result["corpus_documents"] == 8
    assert result["threshold"] == 0.85
    stats = result["stats"]
    assert stats["total_queries"] == 32
    assert stats["cache_hits"] == 16


def test_empty_corpus_query_returns_no_passages(client):
    result = _ask(client, "What does a vector database do?")
    assert result["answer"].startswith("No relevant passages")
    assert result["citations"] == []
    assert result["cache_hit"] is False


def test_demo_page_returns_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Semantic Caching and Cost Aware Routing" in resp.text
    assert "fetch('/documents'" in resp.text
    assert "fetch('/query'" in resp.text
    assert "fetch('/stats'" in resp.text
    assert "fetch('/cache'" in resp.text
    assert "cdn" not in resp.text.lower()
