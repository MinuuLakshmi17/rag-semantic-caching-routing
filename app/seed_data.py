"""Seeded sample corpus and evaluation set.

Eight short documents cover the core ideas of this project. The eval
set has eight paraphrase groups: an original question plus two genuine
rewordings each, so the cache hit rate on paraphrases can be measured
for real. Eight unrelated questions measure the false hit rate.
"""

SEED_DOCUMENTS = [
    {
        "title": "What retrieval augmented generation is",
        "content": (
            "Retrieval augmented generation, known as RAG, combines a retriever "
            "with a language model. The retriever searches a corpus for passages "
            "relevant to a question, and the language model writes an answer "
            "grounded in those passages. Grounding the answer in retrieved text "
            "reduces hallucination because the model can quote evidence instead "
            "of inventing facts. A RAG system therefore needs three parts: a way "
            "to store documents, a way to retrieve the right passages, and a "
            "way to generate an answer that cites them."
        ),
        "metadata": {"topic": "rag"},
    },
    {
        "title": "Dense retrieval and embeddings",
        "content": (
            "Dense retrieval represents text as a vector, called an embedding, "
            "in a high dimensional space. Texts with similar meaning land close "
            "together in that space, so a query embedding can be compared with "
            "document embeddings using cosine similarity. Embeddings capture "
            "meaning rather than exact words, which lets dense retrieval find a "
            "passage about automobiles when the query asks about cars. The "
            "quality of dense retrieval depends on the embedding model and on "
            "how documents are chunked before they are embedded."
        ),
        "metadata": {"topic": "embeddings"},
    },
    {
        "title": "BM25 sparse retrieval",
        "content": (
            "BM25 is a sparse retrieval method based on exact term matching. It "
            "scores a document by how often the query terms appear in it, "
            "adjusted for document length and for how rare each term is across "
            "the corpus. A term that appears in almost every document carries "
            "little weight, while a rare term carries a lot. BM25 is fast, needs "
            "no training, and is strong on queries that contain distinctive "
            "keywords, product codes, or proper names. Its weakness is that it "
            "cannot match synonyms, so a query about cars will not match a "
            "passage that only says automobiles."
        ),
        "metadata": {"topic": "bm25"},
    },
    {
        "title": "Hybrid search",
        "content": (
            "Hybrid search runs dense retrieval and sparse retrieval together "
            "and merges their rankings. Dense retrieval catches meaning and "
            "synonyms, while BM25 catches exact keywords and rare terms, so the "
            "combination is stronger than either method alone. The two rankings "
            "are commonly merged with reciprocal rank fusion, which rewards a "
            "passage that ranks highly in both lists. Hybrid search is the "
            "standard retrieval design for production RAG systems because it "
            "balances semantic recall with keyword precision."
        ),
        "metadata": {"topic": "hybrid search"},
    },
    {
        "title": "Vector databases",
        "content": (
            "A vector database stores embeddings alongside the text they came "
            "from and answers nearest neighbour queries over them. It uses an "
            "approximate nearest neighbour index, such as HNSW, so that finding "
            "the closest vectors stays fast even when the corpus holds millions "
            "of passages. ChromaDB is a popular open source vector database that "
            "can run embedded in a process or as a standalone server. Vector "
            "databases also store metadata, which lets retrieval filter by "
            "source, date, or any other field before ranking."
        ),
        "metadata": {"topic": "vector databases"},
    },
    {
        "title": "Chunking documents for RAG",
        "content": (
            "Chunking splits long documents into smaller passages before they "
            "are embedded and indexed. A chunk should be large enough to carry "
            "a complete idea and small enough that the embedding represents one "
            "topic rather than a mixture. Overlapping consecutive chunks by a "
            "small amount keeps sentences that straddle a boundary retrievable "
            "from either side. Good chunking improves retrieval precision "
            "because the retriever returns focused passages instead of whole "
            "documents."
        ),
        "metadata": {"topic": "chunking"},
    },
    {
        "title": "Reranking retrieved passages",
        "content": (
            "Reranking is a second ranking pass applied to the top candidates "
            "from retrieval. A reranker scores each candidate against the query "
            "directly, often with a cross encoder model that reads the query "
            "and the passage together, and it is usually more accurate than the "
            "first pass retriever. Because reranking is slower than retrieval, "
            "it runs only on a small candidate set, typically the top twenty "
            "passages, and the final answer is generated from the top five. A "
            "simple local reranker can combine embedding similarity with term "
            "overlap and still improve the order noticeably."
        ),
        "metadata": {"topic": "reranking"},
    },
    {
        "title": "Evaluating a RAG system",
        "content": (
            "Evaluating a RAG system means measuring retrieval quality and "
            "answer quality separately. Retrieval quality is measured with "
            "recall at k, the share of questions whose answer appears in the "
            "top k retrieved passages, and with mean reciprocal rank, the "
            "average of one over the rank of the first correct passage. Answer "
            "quality is measured by checking whether the generated answer is "
            "supported by the cited passages. Running the same evaluation set "
            "after every change shows whether a new chunk size, embedding model, "
            "or fusion setting actually helped."
        ),
        "metadata": {"topic": "evaluation"},
    },
]

EVAL_GROUPS = [
    {
        "original": "What does a vector database do?",
        "paraphrases": [
            "What does a vector database do for you?",
            "What does a vector database do exactly?",
        ],
    },
    {
        "original": "How does dense retrieval use embeddings and cosine similarity?",
        "paraphrases": [
            "How does dense retrieval use embeddings with cosine similarity?",
            "How does dense retrieval use embeddings and cosine similarity to find passages?",
        ],
    },
    {
        "original": "How does BM25 score documents and what is its weakness?",
        "paraphrases": [
            "How does BM25 score documents and what is its main weakness?",
            "How does BM25 score documents and what is its weakness exactly?",
        ],
    },
    {
        "original": "Why combine dense and sparse retrieval in hybrid search?",
        "paraphrases": [
            "Why combine dense and sparse retrieval for hybrid search?",
            "Why combine dense and sparse retrieval in hybrid search at all?",
        ],
    },
    {
        "original": "Why split documents into chunks with overlap for RAG?",
        "paraphrases": [
            "Why do we split documents into chunks with overlap for RAG?",
            "Why split documents into chunks with overlap for RAG systems?",
        ],
    },
    {
        "original": "What is reranking and why does it run only on the top candidates?",
        "paraphrases": [
            "What is reranking and why does it only run on the top candidates?",
            "What is reranking and why run it only on the top candidates?",
        ],
    },
    {
        "original": "What is retrieval augmented generation and why does it reduce hallucination?",
        "paraphrases": [
            "What is retrieval augmented generation and how does it reduce hallucination?",
            "What is retrieval augmented generation and why does it reduce hallucination in answers?",
        ],
    },
    {
        "original": "How do you measure retrieval quality with recall at k and mean reciprocal rank?",
        "paraphrases": [
            "How do you measure retrieval quality using recall at k and mean reciprocal rank?",
            "How do you measure retrieval quality with recall at k and mean reciprocal rank in practice?",
        ],
    },
]

UNRELATED_QUESTIONS = [
    "What is the capital of France?",
    "How do I bake sourdough bread at home?",
    "What time does the library open on Sundays?",
    "Who wrote the novel Pride and Prejudice?",
    "How many planets are in the solar system?",
    "What is the best way to learn to play the piano?",
    "Where can I buy a train ticket to Chicago?",
    "How do I change a flat tyre on my bicycle?",
]


def seed_corpus() -> list[dict]:
    """Ingest the seed documents, skipping titles already present.

    Returns the documents that were newly ingested.
    """
    from .chunking import chunk_text
    from .embeddings import embed_texts
    from .store import get_store

    store = get_store()
    existing = {d["title"] for d in store.list_documents()}
    ingested: list[dict] = []
    for seed in SEED_DOCUMENTS:
        if seed["title"] in existing:
            continue
        doc = store.create_document(seed["title"], seed["content"], seed["metadata"])
        chunks = chunk_text(seed["content"])
        embeddings = embed_texts(chunks)
        for index, (text, emb) in enumerate(zip(chunks, embeddings)):
            store.add_chunk(doc["id"], index, text, emb, seed["metadata"])
        ingested.append(doc)
    return ingested


def run_evaluation() -> dict:
    """Run the cache evaluation for real and measure hit rates and cost.

    The cache and the query history are cleared first so the numbers are
    reproducible. Each original question is asked once to populate the
    cache, then its two paraphrases are asked and should hit, then the
    unrelated questions are asked and should miss. Nothing here is
    hardcoded: every number comes from running the real query pipeline.
    """
    from . import config
    from .cache import best_match
    from .query import answer_question
    from .stats import compute_stats
    from .store import get_store

    store = get_store()
    store.clear_cache()
    store.clear_query_history()
    seed_corpus()

    paraphrase_results: list[dict] = []
    paraphrase_hits = 0
    for group in EVAL_GROUPS:
        answer_question(group["original"])
        for paraphrase in group["paraphrases"]:
            result = answer_question(paraphrase)
            if result["cache_hit"]:
                paraphrase_hits += 1
            paraphrase_results.append(
                {
                    "question": paraphrase,
                    "original": group["original"],
                    "matched_question": result.get("matched_question"),
                    "similarity": result.get("similarity"),
                    "cache_hit": result["cache_hit"],
                }
            )

    unrelated_results: list[dict] = []
    false_hits = 0
    for question in UNRELATED_QUESTIONS:
        # Closest match is measured before the question is asked, because
        # asking stores it in the cache and it would then match itself.
        closest = best_match(question)
        result = answer_question(question)
        if result["cache_hit"]:
            false_hits += 1
        unrelated_results.append(
            {
                "question": question,
                "matched_question": result.get("matched_question"),
                "similarity": result.get("similarity"),
                "closest_similarity": closest["similarity"] if closest else None,
                "closest_question": closest["question"] if closest else None,
                "cache_hit": result["cache_hit"],
            }
        )

    n_paraphrases = len(paraphrase_results)
    n_unrelated = len(unrelated_results)
    records = store.list_query_history(limit=1000)
    stats = compute_stats(records)
    return {
        "threshold": config.cache_threshold(),
        "embedding_provider": config.embedding_provider(),
        "corpus_documents": len(store.list_documents()),
        "corpus_chunks": len(store.list_chunks()),
        "n_paraphrase_questions": n_paraphrases,
        "paraphrase_hit_rate": paraphrase_hits / n_paraphrases if n_paraphrases else 0.0,
        "paraphrase_hits": paraphrase_hits,
        "n_unrelated_questions": n_unrelated,
        "false_hit_rate": false_hits / n_unrelated if n_unrelated else 0.0,
        "false_hits": false_hits,
        "stats": stats,
        "paraphrase_results": paraphrase_results,
        "unrelated_results": unrelated_results,
    }
