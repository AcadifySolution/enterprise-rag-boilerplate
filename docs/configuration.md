# Configuration

Copy `.env.example` to `.env`; environment variables override file values. Keep credentials out of commits, shell transcripts and issue reports.

## Local reference mode

```dotenv
APP_ENV=development
VECTOR_DB_TYPE=sqlite
SQLITE_PATH=.data/rag.sqlite3
EMBEDDING_PROVIDER=local
EMBEDDING_DIMENSIONS=1536
GENERATION_PROVIDER=extractive
```

Relative SQLite paths resolve from the server working directory. Keep that directory consistent on restart and back up the database before destructive experiments. Use a fresh path for independent datasets. SQLite is a small-corpus development adapter, with exact vector scans rather than a scalable vector index. `SQLITE_MAX_DOCUMENTS` defaults to 10,000 stored chunks (despite its historical name).

## Provider mode

```bash
python -m pip install -r requirements-providers.txt
```

| Selection | Required configuration |
| --- | --- |
| `VECTOR_DB_TYPE=qdrant` | `QDRANT_URL`, `QDRANT_COLLECTION_NAME`; `QDRANT_API_KEY` for authenticated services |
| `VECTOR_DB_TYPE=pgvector` | `DATABASE_URL` using `postgresql+asyncpg`, reachable PostgreSQL with pgvector |
| `VECTOR_DB_TYPE=pinecone` | `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`; compatible existing index |
| `EMBEDDING_PROVIDER=openai` | `OPENAI_API_KEY`, `EMBEDDING_MODEL`, compatible `EMBEDDING_DIMENSIONS` |
| `GENERATION_PROVIDER=anthropic` | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` supported by your account |

Storage, embedding and generation selection are independent. Local embeddings can be used with an external store for adapter experiments. Provider configuration is explicit; a missing dependency/key is an error. Provider calls incur their service's costs and data handling terms. Contract tests do not establish live connectivity or model availability.

Use the same embedding provider, model and dimensions for ingestion and query. Changing any of them requires a fresh compatible index and re-ingestion. Equal dimensions alone do not make two embedding spaces compatible. Do not mix local and OpenAI vectors in one collection. Provision provider index dimensions to match the selected embeddings. The pgvector reference schema currently requires 1536 dimensions.

## Retrieval and chunking

- `CHUNK_SIZE` and `CHUNK_OVERLAP` set token bounds; overlap must be smaller than chunk size.
- `RETRIEVAL_MIN_SCORE` gates weak evidence. Tune against representative positives and negatives; scores differ across embeddings and stores.
- `RETRIEVAL_CANDIDATE_MULTIPLIER` bounds candidate expansion relative to requested results.
- `MAX_CONTEXT_CHARS` bounds assembled answer context.
- `PII_MASKING_ENABLED=true` enables pattern-based masking. It does not guarantee anonymization.

## API access

In staging/production, set a secret `API_KEY` and send `X-API-Key` on ingestion and query requests. The demo reads `API_KEY` from its environment. Health remains unauthenticated. Development/test permit unauthenticated requests, so bind to `127.0.0.1` for local experiments.

`CORS_ALLOWED_ORIGINS` is a comma-separated allowlist of browser origins. CORS is not authentication. The shared key is not per-user authorization; implement document access enforcement before retrieval in a multi-user application.

## Dependencies and containers

`requirements.txt` installs the local runtime. `requirements-dev.txt` adds tests, linting and the advisory audit; `requirements-providers.txt` adds optional SDKs. Direct versions match `pyproject.toml`; requirements files use the tested transitive constraints in `requirements-lock.txt`. Refresh them together and run `pip check`, tests and `pip-audit` before proposing dependency updates. CI checks Python 3.11/3.12 with local and provider installations.

For a local container, run `docker build -t rag-reference .` then `docker run --rm -p 127.0.0.1:8000:8000 -v rag-data:/app/.data rag-reference`. The image defaults to local mode. Build optional SDKs with `--build-arg INSTALL_PROVIDERS=true`, then pass explicit provider configuration. Container builds have not been verified locally when Docker is unavailable; rely on your own image validation before deployment.

`docker compose up -d` starts optional development PostgreSQL/Qdrant services only. Their published ports bind to localhost; the credentials are development defaults. Set `VECTOR_DB_TYPE` to select them. They are not required for the SQLite quick start.
