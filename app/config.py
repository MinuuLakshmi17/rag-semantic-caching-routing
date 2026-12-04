"""Configuration for rag-semantic-caching-routing.

Every setting is read from the environment at call time so tests can
point the app at a throwaway data directory without a restart.

Pricing is per 1k tokens and follows the public list prices of the
hosted providers. The local model is priced at zero because it runs
inside this process and costs nothing per call.
"""

import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("RAG_DATA_DIR", "./data"))


def db_path() -> Path:
    return data_dir() / "rag.db"


def chunk_size() -> int:
    return int(os.environ.get("RAG_CHUNK_SIZE", "800"))


def chunk_overlap() -> int:
    return int(os.environ.get("RAG_CHUNK_OVERLAP", "100"))


def embedding_dim() -> int:
    return int(os.environ.get("RAG_EMBEDDING_DIM", "384"))


def rrf_k() -> int:
    return int(os.environ.get("RAG_RRF_K", "60"))


def default_top_k() -> int:
    return int(os.environ.get("RAG_TOP_K", "5"))


def cache_threshold() -> float:
    return float(os.environ.get("RAG_CACHE_THRESHOLD", "0.85"))


def openai_api_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "")


def anthropic_api_key() -> str:
    return os.environ.get("ANTHROPIC_API_KEY", "")


def chroma_url() -> str:
    return os.environ.get("CHROMA_URL", "").rstrip("/")


def small_model() -> str:
    """Model for simple queries. Local by default; override to host it."""
    return os.environ.get("RAG_SMALL_MODEL", "local")


def large_model() -> str:
    """Model for complex queries. Hosted when a key is set, else local."""
    override = os.environ.get("RAG_LARGE_MODEL", "")
    if override:
        return override
    if openai_api_key():
        return "gpt-4o"
    if anthropic_api_key():
        return "claude-sonnet-4"
    return "local"


def routing_mode() -> str:
    """'hosted' when a provider key is set, else 'local-only'."""
    if openai_api_key() or anthropic_api_key():
        return "hosted"
    return "local-only"


def embedding_provider() -> str:
    return "openai" if openai_api_key() else "hash"


def vector_backend() -> str:
    return "chroma" if chroma_url() else "memory"


def reranker_name() -> str:
    return os.environ.get("RAG_RERANKER", "local")


def reranker_provider() -> str:
    if reranker_name() == "cross-encoder":
        try:
            import sentence_transformers  # noqa: F401

            return "cross-encoder"
        except Exception:
            return "local"
    return "local"


# Price per 1k tokens: (input price, output price) in US dollars.
PRICES_PER_1K: dict[str, tuple[float, float]] = {
    "local": (0.0, 0.0),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    "claude-sonnet-4": (0.003, 0.015),
}

# Hosted projection: the small and large models a hosted deployment
# would route to. Used to project what the same traffic would cost
# on hosted models, so savings are visible even in local only mode.
HOSTED_SMALL_MODEL = "gpt-4o-mini"
HOSTED_LARGE_MODEL = "gpt-4o"


def price_for(model: str) -> tuple[float, float]:
    return PRICES_PER_1K.get(model, (0.0, 0.0))
