"""Semantic cache: match a new question against cached questions.

A new question is embedded with the active embedding provider and
compared by cosine similarity against every cached question embedding.
When the best similarity reaches the configured threshold the cached
answer is returned as a hit, with the matched question shown so the
caller can judge whether the match was fair. Otherwise the caller runs
the full pipeline and stores the result for the next similar question.
"""

from . import config
from .embeddings import cosine, embed_text
from .store import get_store


def best_match(question: str) -> dict | None:
    """Return the closest cache entry and its similarity, no side effects.

    Unlike lookup, this never counts a hit. It is used by the evaluation
    to report how close the nearest miss was.
    """
    store = get_store()
    entries = store.list_cache_entries()
    if not entries:
        return None
    query_embedding = embed_text(question)
    best: dict | None = None
    best_similarity = -1.0
    for entry in entries:
        stored = entry.get("question_embedding") or []
        if not stored:
            continue
        similarity = cosine(query_embedding, stored)
        if similarity > best_similarity:
            best_similarity = similarity
            best = entry
    if best is None:
        return None
    return dict(best, similarity=best_similarity)


def lookup(
    question: str,
    threshold: float | None = None,
) -> dict | None:
    """Return the best matching cache entry, or None on a miss.

    The returned dict carries the entry plus the measured similarity.
    A hit also increments the entry hit counter.
    """
    threshold = threshold if threshold is not None else config.cache_threshold()
    store = get_store()
    entries = store.list_cache_entries()
    if not entries:
        return None
    query_embedding = embed_text(question)
    best: dict | None = None
    best_similarity = -1.0
    for entry in entries:
        stored = entry.get("question_embedding") or []
        if not stored:
            continue
        similarity = cosine(query_embedding, stored)
        if similarity > best_similarity:
            best_similarity = similarity
            best = entry
    if best is None or best_similarity < threshold:
        return None
    store.record_cache_hit(best["id"])
    best = store.get_cache_entry(best["id"])
    return dict(best, similarity=best_similarity)


def store_result(
    question: str,
    answer: str,
    chunk_ids: list[str],
    model: str,
    tier: str,
    cost_usd: float,
    tokens_in: int,
    tokens_out: int,
    latency_ms: float,
) -> dict:
    """Store a freshly generated answer in the cache."""
    store = get_store()
    embedding = embed_text(question)
    return store.add_cache_entry(
        question=question,
        question_embedding=embedding,
        answer=answer,
        chunk_ids=chunk_ids,
        model=model,
        tier=tier,
        cost_usd=cost_usd,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=latency_ms,
    )
