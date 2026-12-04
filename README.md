# RAG Semantic Caching and Routing

> A RAG service that answers repeat questions from a semantic cache for free, and routes new questions to a small model or a large model by how complex they are.

> **Try it live:** [Open the live demo](https://rag-semantic-caching-routing.onrender.com)
>
> Ask a question, then ask it again in different words and watch the second one come back as a cache hit. No setup, no key, no install.

**Stack:** Python 3.12 · FastAPI · SQLite · Prometheus · Docker

## What it does

Ask a question and the service first checks a semantic cache: every earlier question is stored with its embedding, so a new question that means the same thing returns the cached answer with no retrieval and no model call. On a miss the question is routed by complexity, simple questions go to the small model and complex questions go to the large model, then hybrid retrieval runs and the answer is generated with citations. Every query records its cost and latency, so the savings of caching and routing are measured from real traffic, not assumed.

The defaults are deliberately self contained: a deterministic hash embedding, a local reranker, and a local model that quotes retrieved sentences, so the service runs with no key and no external service. Set an OpenAI key to switch embeddings and generation to hosted models, or an Anthropic key to switch generation to Claude Sonnet 4. The health endpoint always reports which backend is active.

## How a question flows

```mermaid
flowchart LR
    Q[Question] --> Emb[Embed question]
    Emb --> Cache{Cache hit?}
    Cache -->|Yes, similarity at or above threshold| Answer[Cached answer]
    Cache -->|No| Route[Route by complexity]
    Route --> Small[Small model]
    Route --> Large[Large model]
    Small --> Ret[Hybrid retrieval]
    Large --> Ret
    Ret --> Gen[Generate with citations]
    Gen --> Store[Store in cache]
    Store --> Answer
```

## How routing decides

The rules are explicit and checked in order. The first rule that fires decides the tier and the reason string, which is returned with every answer.

| Rule | Outcome |
| --- | --- |
| More than 180 characters | complex |
| Two or more sentence ending marks | complex |
| A comparison word such as compare, versus, or difference | complex |
| A reasoning word such as why, explain, or how | complex |
| Two or more distinct question words | complex |
| None of the above | simple |

## Cost model

Token counts are estimated at roughly one token per four characters of text, and the estimate is recorded with every query. Prices are per 1k tokens and follow the public list prices of the hosted providers. The local model costs nothing.

| Model | Input per 1k tokens | Output per 1k tokens |
| --- | --- | --- |
| `local` | $0.0000 | $0.0000 |
| `gpt-4o-mini` | $0.00015 | $0.0006 |
| `gpt-4o` | $0.0025 | $0.0100 |
| `claude-sonnet-4` | $0.0030 | $0.0150 |

The baseline is what the same queries would have cost if every one of them had gone to the large model with no cache. Savings are the baseline minus the actual cost. The hosted projection replays the same routing and cache decisions with hosted model prices, so the value of caching and routing is visible even when the service runs in local only mode at zero actual cost.

## API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | `/documents` | Ingest a document, returns it with its chunks |
| GET | `/documents` | List all documents with chunk counts |
| GET | `/documents/{id}` | Return one document with its chunks |
| DELETE | `/documents/{id}` | Delete a document and all of its chunks |
| POST | `/query` | Ask a question, returns the answer with citations, cache status, routing, cost, and latency |
| GET | `/query/history` | List past queries with answers, cache status, and cost |
| GET | `/stats` | Totals, cache hit rate, cost, baseline, savings, latency, per model counts |
| GET | `/cache` | List cache entries with hit counts |
| DELETE | `/cache/{id}` | Delete one cache entry |
| POST | `/cache/clear` | Clear the whole cache |
| POST | `/seed` | Load the sample corpus, skipping titles already present |
| POST | `/evaluate` | Run the evaluation set, report hit rates and cost saving |
| GET | `/health` | Status and the active backends |
| GET | `/metrics` | Prometheus counters and histograms |
| GET | `/` | Demo page, plain HTML with no external assets |

A query response reports the answer, the cited chunk identifiers, the full retrieved chunks with all four scores, and the cache status. On a hit it also reports the matched question and the measured similarity, and the cost is zero. On a miss it reports the routed model, the tier, the routing reason, the estimated cost in dollars, and the latency in milliseconds.

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `RAG_DATA_DIR` | `./data` | Data directory for the SQLite database |
| `RAG_CHUNK_SIZE` | `800` | Default chunk size in characters |
| `RAG_CHUNK_OVERLAP` | `100` | Default chunk overlap in characters |
| `RAG_EMBEDDING_DIM` | `384` | Hash embedding dimension |
| `RAG_RRF_K` | `60` | Reciprocal rank fusion constant |
| `RAG_TOP_K` | `5` | Default chunks returned per query |
| `RAG_CACHE_THRESHOLD` | `0.85` | Minimum cosine similarity for a cache hit |
| `RAG_SMALL_MODEL` | `local` | Model for simple questions |
| `RAG_LARGE_MODEL` | unset | Model for complex questions, hosted when a key is set, else local |
| `RAG_RERANKER` | `local` | Reranker selection |
| `OPENAI_API_KEY` | unset | Enables OpenAI embeddings and hosted generation |
| `ANTHROPIC_API_KEY` | unset | Enables Claude Sonnet 4 generation |
| `CHROMA_URL` | unset | Enables ChromaDB as the vector store |

With no keys set the health endpoint reports hash embeddings, the memory vector store, the local model for both tiers, and local only routing. Setting an OpenAI key changes the large model to GPT 4o; setting an Anthropic key as well keeps GPT 4o as the large model unless `RAG_LARGE_MODEL` is set to Claude Sonnet 4.

## Evaluation

| Metric | Measured value |
| --- | --- |
| Paraphrase hit rate | 1.000 (16 of 16) |
| False hit rate | 0.000 (0 of 8) |
| Lowest paraphrase similarity | 0.866 |
| Closest unrelated similarity | 0.527 |
| Hosted projected savings | 64.37% ($0.0610 of $0.0948) |
| Average cache hit latency | 1.45 ms |
| Average cache miss latency | 5.07 ms |

Measured with the built in evaluation set: 8 paraphrase groups, each an original question plus two rewordings, and 8 unrelated questions, over a corpus of 8 documents and 8 chunks, at a cache threshold of 0.85 with the default hash embeddings. Each original question was asked once to populate the cache, then its two paraphrases were asked, then the unrelated questions. All 16 paraphrases hit the cache and none of the 8 unrelated questions did, with a clear margin: the lowest paraphrase similarity was 0.866 and the closest unrelated question reached only 0.527. The same measurement is available live from `POST /evaluate`, which clears the cache and the query history first so the numbers are reproducible.

The hosted projection for the same 32 evaluation queries priced the traffic at $0.0338 against a baseline of $0.0948 for sending every query to the large model with no cache, a saving of $0.0610 or 64.37%. The actual cost of the evaluation run was $0.00 because it ran in local only mode. Cache hits also answered about three times faster than misses, at 1.45 ms against 5.07 ms on average.

## Run it locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/seed.py
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000 for the demo page, or call the API directly:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does a vector database do?"}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does a vector database do for you?"}'
```

The second question is a paraphrase of the first and returns the cached answer with a similarity of 0.866.

## Evaluation script

```bash
.venv/bin/python scripts/evaluate.py
curl -X POST http://localhost:8000/evaluate
```

The script clears the cache and the query history, seeds the corpus if needed, runs the original and paraphrase questions plus the unrelated questions through the real query pipeline, and prints the hit rates, the similarity of every paraphrase, the closest similarity of every unrelated question, and the cost saving.

## Docker

```bash
docker compose up --build
```

The image installs the pinned requirements and starts uvicorn on port 8000 with the data directory mounted as a volume. Compose adds an optional ChromaDB service on port 8001; the application does not use it unless `CHROMA_URL` is set, so the stack runs fully with the defaults and no external service.

## Deploying on Render

The `render.yaml` at the repository root defines a Python web service that installs the requirements and starts uvicorn on the port Render provides. It sets `PYTHON_VERSION` to 3.12.0 and `RAG_DATA_DIR` to the project data directory. No external service is needed: with no keys set the service runs on hash embeddings, the memory vector store, the local model, and the local reranker, and the demo page works immediately. Optional keys can be added as environment variables in the Render dashboard to enable hosted generation.

## Demo page

The demo page at the root route is a single plain HTML page served by the FastAPI application, with no build step and no external assets. It opens with a live health line and a stats strip showing queries, cache hit rate, total cost, and projected savings. It offers four cards: ingest a pasted document, ask a question, load the sample corpus, and view the cache. A question answer shows the routing and cache panel with the hit or miss status, the matched question, the routed model, the routing reason, the cost, and the latency, plus the cited chunks with their four retrieval scores as bars. The cache view lists every cached question with its model, hit count, and cost, and lets you delete single entries or clear the whole cache. The page calls the same `/documents`, `/query`, `/stats`, and `/cache` endpoints as any other client.

## Tests

46 tests, all passing. Coverage: chunking behaviour including overlap and edge cases, deterministic hash embeddings, paraphrase similarity above the threshold and unrelated similarity below it, cache hits on paraphrases and misses on unrelated questions, threshold behaviour at both extremes, routing decisions for simple and complex questions, cost accounting and savings math, the stats endpoint with hit rate and savings, cache list, delete, and clear, the query endpoint from ingestion to cited answer, query history recording, the evaluation endpoint with a real run, the empty corpus case, and the demo page returning HTML that calls the documents, query, stats, and cache endpoints. Tests run against a temporary data directory, so they never touch a real corpus.

```bash
.venv/bin/python -m pytest -q
```

## Project layout

```
app/main.py             FastAPI application, endpoints, metrics, demo page
app/static/index.html   Demo page served at the root route
app/config.py           Environment based configuration and model prices
app/store.py            SQLite persistence for documents, chunks, cache, history
app/chunking.py         Word boundary chunking with configurable size and overlap
app/embeddings.py       Deterministic hash embeddings and OpenAI embeddings
app/vector_store.py     Memory vector store and ChromaDB vector store
app/bm25.py             BM25 sparse retrieval
app/fusion.py           Reciprocal rank fusion
app/reranker.py         Local reranker and optional cross encoder reranker
app/retrieval.py        Hybrid retrieval pipeline
app/llm.py              Local, OpenAI, and Anthropic answer generation
app/routing.py          Simple or complex classification with documented rules
app/cost.py             Token estimates, per model prices, savings projection
app/cache.py            Semantic cache lookup and storage
app/query.py            Query pipeline: cache, routing, retrieval, generation
app/stats.py            Hit rate, cost, baseline, and savings aggregation
app/seed_data.py        Seeded corpus, paraphrase groups, evaluation runner
scripts/evaluate.py     Command line evaluation runner
scripts/seed.py         Command line corpus seeder
tests/                  Pytest suite, 46 tests
requirements.txt        Pinned dependencies
Dockerfile              Container image for the service
docker-compose.yml      Application service with an optional ChromaDB service
render.yaml             Render web service definition
```

## Design decisions

### The cache is checked before anything else

A cache hit skips retrieval and the model call entirely, which is where the savings come from: no tokens are spent and the answer returns in about a millisecond. The matched question is returned with every hit so the caller can judge whether the match was fair, and the similarity is recorded with the query.

### Routing rules are explicit, not learned

The classifier is five documented rules checked in order, not a model call, so every routing decision can be explained and tested, and routing itself costs nothing. Simple questions go to the small model and complex questions go to the large model. With no key both models are local, and the routing decision is still recorded so the distribution is visible.

### Cost is a ledger, not a claim

Every query records its token counts, its cost, and its routing decision, and the stats endpoint aggregates them into a total, a baseline, and a saving. The baseline prices every query at the large model with no cache, so the saving is a measured difference. The hosted projection replays the same decisions with hosted prices so the value is visible in local only mode too.

### The corpus lives in SQLite

Documents, chunks, cache entries, and query history share one SQLite file, and the memory vector store rebuilds from it on each retrieval. That keeps the vector store in step with the persisted corpus, including after a restart, with no separate index file to keep in sync. The ChromaDB backend exists for deployments where a dedicated vector store is wanted.

### Native FastAPI telemetry is disabled

The bundled telemetry crashes against the OpenTelemetry 1.46.0 API that FastAPI pulls in as a dependency, so the application turns telemetry off in the FastAPI constructor and serves Prometheus metrics separately. No OpenTelemetry package appears in the requirements file.

## Limitations

The hash embedding is a deliberate trade off: deterministic and free, but it measures token overlap rather than meaning, so a paraphrase that swaps a content word for a synonym may fall below the threshold even though a trained embedding would match it. Setting an OpenAI key replaces it with a trained model and no other code changes. Cache entries are not invalidated when the corpus changes, so after ingesting or deleting a document the cache can hold answers grounded in older passages; use the clear endpoint when the corpus changes. The local answer builder quotes the best matching sentences rather than composing new prose, which is precise and fully grounded, while the hosted language models compose fluent answers from the same retrieved passages. The cross encoder reranker is available behind an environment flag and requires the sentence transformers package, which is intentionally left out of the requirements to keep the default install light. Natural next steps are streaming answers, time based cache expiry, and a larger evaluation set with paraphrased questions that swap content words.
