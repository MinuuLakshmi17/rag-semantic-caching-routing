"""FastAPI application for rag-semantic-caching-routing."""

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from . import cache, config
from .chunking import chunk_text
from .embeddings import embed_texts
from .query import answer_question
from .seed_data import run_evaluation, seed_corpus
from .stats import compute_stats
from .store import get_store

app = FastAPI(
    title="rag-semantic-caching-routing",
    version="1.0.0",
    # FastAPI 0.165.1 ships native telemetry that crashes against the
    # opentelemetry 1.46.0 API it pulls in as a dependency, so it is
    # switched off here. Prometheus metrics are served separately.
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False},
)

QUERIES_TOTAL = Counter("rag_queries_total", "Total queries handled")
CACHE_HITS_TOTAL = Counter("rag_cache_hits_total", "Cache hits served")
DOCUMENTS_TOTAL = Counter("rag_documents_ingested_total", "Total documents ingested")
RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_latency_seconds", "Retrieval latency in seconds"
)
QUERY_LATENCY = Histogram("rag_query_latency_seconds", "End to end query latency in seconds")
QUERY_COST = Histogram("rag_query_cost_usd", "Estimated cost per query in dollars")


class DocumentIn(BaseModel):
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    metadata: dict = Field(default_factory=dict)
    chunk_size: int | None = None
    chunk_overlap: int | None = None


class QueryIn(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = 5
    threshold: float | None = None


def _public_chunk(chunk: dict) -> dict:
    return {
        "id": chunk["id"],
        "doc_id": chunk["doc_id"],
        "chunk_index": chunk["chunk_index"],
        "text": chunk["text"],
        "metadata": chunk.get("metadata", {}),
        "dense_score": chunk.get("dense_score"),
        "bm25_score": chunk.get("bm25_score"),
        "fusion_score": chunk.get("fusion_score"),
        "rerank_score": chunk.get("rerank_score"),
    }


def _public_document(doc: dict) -> dict:
    public = dict(doc)
    public["chunks"] = [
        {k: v for k, v in chunk.items() if k != "embedding"}
        for chunk in doc.get("chunks", [])
    ]
    return public


def _public_cache_entry(entry: dict) -> dict:
    public = dict(entry)
    public.pop("question_embedding", None)
    return public


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "embedding_provider": config.embedding_provider(),
        "vector_backend": config.vector_backend(),
        "llm_provider": config.large_model(),
        "cache_backend": "sqlite",
        "cache_threshold": config.cache_threshold(),
        "routing_mode": config.routing_mode(),
        "small_model": config.small_model(),
        "large_model": config.large_model(),
        "reranker": config.reranker_provider(),
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/documents", status_code=201)
def create_document(payload: DocumentIn) -> dict:
    store = get_store()
    doc = store.create_document(payload.title, payload.content, payload.metadata)
    size = payload.chunk_size or config.chunk_size()
    overlap = payload.chunk_overlap if payload.chunk_overlap is not None else config.chunk_overlap()
    chunks = chunk_text(payload.content, size, overlap)
    embeddings = embed_texts(chunks)
    for index, (text, emb) in enumerate(zip(chunks, embeddings)):
        store.add_chunk(doc["id"], index, text, emb, payload.metadata)
    DOCUMENTS_TOTAL.inc()
    doc = store.get_document(doc["id"])
    return _public_document(doc)  # type: ignore[arg-type]


@app.get("/documents")
def list_documents() -> list[dict]:
    return get_store().list_documents()


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict:
    doc = get_store().get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="document not found")
    return _public_document(doc)


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    if not get_store().delete_document(doc_id):
        raise HTTPException(status_code=404, detail="document not found")
    return {"deleted": doc_id}


@app.post("/query")
def query(payload: QueryIn) -> dict:
    started = time.perf_counter()
    result = answer_question(
        payload.question, top_k=payload.top_k, threshold=payload.threshold
    )
    QUERY_LATENCY.observe((time.perf_counter() - started))
    QUERIES_TOTAL.inc()
    QUERY_COST.observe(result["cost_usd"])
    if result["cache_hit"]:
        CACHE_HITS_TOTAL.inc()
    result["chunks"] = [_public_chunk(c) for c in result["chunks"]]
    return result


@app.get("/query/history")
def query_history(limit: int = 50) -> list[dict]:
    return get_store().list_query_history(limit=limit)


@app.get("/stats")
def stats() -> dict:
    records = get_store().list_query_history(limit=10000)
    return compute_stats(records)


@app.get("/cache")
def list_cache() -> list[dict]:
    return [_public_cache_entry(e) for e in get_store().list_cache_entries()]


@app.delete("/cache/{entry_id}")
def delete_cache_entry(entry_id: str) -> dict:
    if not get_store().delete_cache_entry(entry_id):
        raise HTTPException(status_code=404, detail="cache entry not found")
    return {"deleted": entry_id}


@app.post("/cache/clear")
def clear_cache() -> dict:
    removed = get_store().clear_cache()
    return {"cleared": removed}


@app.post("/seed")
def seed() -> dict:
    ingested = seed_corpus()
    return {"ingested": len(ingested), "titles": [d["title"] for d in ingested]}


@app.post("/evaluate")
def evaluate() -> dict:
    return run_evaluation()


@app.get("/", response_class=HTMLResponse)
def demo_page() -> str:
    page = Path(__file__).resolve().parent / "static" / "index.html"
    return page.read_text(encoding="utf-8")
