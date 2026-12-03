# Changelog

## 0.2.0 — developer workflow upgrade

- Persistent SQLite development mode, deterministic lexical embeddings and explicitly labeled extractive answers, with a sample corpus and restart demo.
- Explicit OpenAI/Anthropic mode selection, configurable model/timeout, lazy provider imports and client cleanup.
- UUID chunk IDs compatible with Qdrant, Unicode-safe token windows, bounded retrieval and context, scope-preserving expansion and relevance abstention.
- Accurate partial ingestion counts; storage/model failures return generic dependency errors instead of empty evidence.
- Typed pgvector JSON equality without per-hit SQL queries; current Qdrant query API; Pinecone metadata normalization.
- Input/configuration validation, bounded upload reads, readiness/liveness probes, source masking and reduced content logging.
- Executable synthetic Recall@K/MRR evaluation, real adapter contracts, optional PostgreSQL service test, and pinned dependency checks in CI.

### Migration

The default store changes from Qdrant to SQLite. Existing deployments must explicitly set `VECTOR_DB_TYPE=qdrant`, `pgvector` or `pinecone` and install `requirements-providers.txt`. Keys no longer select models implicitly: set `EMBEDDING_PROVIDER=openai` and/or `GENERATION_PROVIDER=anthropic`.

Chunk IDs and chunk boundaries change. Re-ingest into a fresh index rather than mixing old and new chunks. Local random demo vectors are replaced with lexical vectors; previous mock indexes are not compatible. API routes remain; responses add `failed_chunks`, `generation_mode` and `abstained`. The response verifier remains a heuristic. No open-source license or production-readiness claim is added.
