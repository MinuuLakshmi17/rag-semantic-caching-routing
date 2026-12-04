"""Query pipeline: cache check, routing, retrieval, generation, cost.

The order is fixed: embed the question and check the semantic cache
first, because a hit means no retrieval and no model call at all. On a
miss the question is routed to the small or the large model, retrieval
runs, the answer is generated with that model, the cost is recorded,
and the result is stored in the cache for the next similar question.
Every query, hit or miss, is recorded in the query history so the
stats endpoint can report hit rate, cost, and savings from real data.
"""

import time

from . import cache, config, cost, routing
from .llm import generate_answer
from .retrieval import retrieve
from .store import get_store


def answer_question(
    question: str,
    top_k: int | None = None,
    threshold: float | None = None,
) -> dict:
    """Answer a question through the cache, routing, and RAG pipeline."""
    started = time.perf_counter()
    store = get_store()

    hit = cache.lookup(question, threshold=threshold)
    if hit is not None:
        latency_ms = (time.perf_counter() - started) * 1000.0
        record = {
            "question": question,
            "answer": hit["answer"],
            "chunk_ids": hit["chunk_ids"],
            "cache_hit": True,
            "matched_question": hit["question"],
            "similarity": hit["similarity"],
            "routed_model": None,
            "tier": hit["tier"],
            "routing_reason": "cache hit, no model call",
            "cost_usd": 0.0,
            "tokens_in": hit.get("tokens_in", 0),
            "tokens_out": hit.get("tokens_out", 0),
            "latency_ms": latency_ms,
        }
        store.record_query(record)
        return {
            "question": question,
            "answer": hit["answer"],
            "citations": hit["chunk_ids"],
            "chunks": _chunks_for(hit["chunk_ids"]),
            "cache_hit": True,
            "matched_question": hit["question"],
            "similarity": hit["similarity"],
            "routed_model": None,
            "tier": hit["tier"],
            "routing_reason": "cache hit, no model call",
            "cost_usd": 0.0,
            "tokens_in": hit.get("tokens_in", 0),
            "tokens_out": hit.get("tokens_out", 0),
            "latency_ms": latency_ms,
        }

    decision = routing.route(question)
    model = decision["model"]
    tier = decision["tier"]
    chunks, _retrieval_latency = retrieve(question, top_k=top_k)
    answer = generate_answer(question, chunks, model=model)
    cost_value, tokens_in, tokens_out = cost.query_cost(
        question, chunks, answer, model
    )
    latency_ms = (time.perf_counter() - started) * 1000.0
    chunk_ids = [c["id"] for c in chunks]
    cache.store_result(
        question=question,
        answer=answer,
        chunk_ids=chunk_ids,
        model=model,
        tier=tier,
        cost_usd=cost_value,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=latency_ms,
    )
    record = {
        "question": question,
        "answer": answer,
        "chunk_ids": chunk_ids,
        "cache_hit": False,
        "matched_question": None,
        "similarity": None,
        "routed_model": model,
        "tier": tier,
        "routing_reason": decision["reason"],
        "cost_usd": cost_value,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_ms": latency_ms,
    }
    store.record_query(record)
    return {
        "question": question,
        "answer": answer,
        "citations": chunk_ids,
        "chunks": chunks,
        "cache_hit": False,
        "matched_question": None,
        "similarity": None,
        "routed_model": model,
        "tier": tier,
        "routing_reason": decision["reason"],
        "cost_usd": cost_value,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_ms": latency_ms,
    }


def _chunks_for(chunk_ids: list[str]) -> list[dict]:
    """Return the stored chunks for a cache hit, with scores omitted."""
    store = get_store()
    chunks = []
    for chunk_id in chunk_ids:
        chunk = store.get_chunk(chunk_id)
        if chunk is not None:
            chunks.append(
                {
                    "id": chunk["id"],
                    "doc_id": chunk["doc_id"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"],
                    "metadata": chunk.get("metadata", {}),
                    "dense_score": None,
                    "bm25_score": None,
                    "fusion_score": None,
                    "rerank_score": None,
                }
            )
    return chunks
