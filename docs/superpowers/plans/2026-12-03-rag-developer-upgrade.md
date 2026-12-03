# RAG Developer Upgrade Implementation Plan

> **For agentic workers:** Use domain agents with disjoint file ownership, then independent whole-branch review. Steps use checkbox syntax for tracking.

**Goal:** Make the existing backend demonstrably useful from a clean clone, with trustworthy retrieval, explicit runtime modes and executable verification.
**Architecture:** Preserve API routes and adapter contracts. Add a persistent local SQLite store and lexical hashing embeddings, explicit provider selection, bounded retrieval and typed failures. Test through the real local API and SDK contract boundaries.
**Tech Stack:** Python 3.11+, FastAPI, Pydantic, SQLite, NumPy, tiktoken; optional Qdrant, pgvector, Pinecone, OpenAI, Anthropic.
**Spec:** ../specs/2026-12-03-rag-developer-upgrade-design.md (approved by owner).

## Global Constraints
- Work only in AcadifySolution/enterprise-rag-boilerplate on the existing codex branch.
- No hosted SaaS, user accounts, paid infrastructure, external campaign publication, compliance claims or fabricated adoption metrics.
- No license grant without an owner decision.
- Preserve existing API routes where possible; additions should be compatible.
- Provider model names are configurable; changing embedding models requires a fresh compatible index.
- Publish tested changes through a PR; do not bypass protections or self-approve.

## Review Focus
- Restart persistence and incompatible embedding dimensions: fail visibly rather than return irrelevant results.
- Oversized unpunctuated Unicode input: obey chunk bounds without losing text.
- Storage outage versus empty evidence: generic dependency error versus abstention.
- Metadata scope with sibling expansion: retain original candidates and never widen filters.
- Clean environment without provider SDKs: local API and demo still work.

### Task 1: Runtime contracts and retrieval
**Files:** app/services/chunkers/semantic_chunker.py, ingestor/async_ingestor.py, retriever/multi_stage_retriever.py, parsers/hierarchical_parser.py, rag_service.py, verifier/verifier.py; targeted new tests.
**Interfaces:** Preserve constructors and method signatures; optional injected dependencies permitted. Read settings added by controller: EMBEDDING_PROVIDER=local, GENERATION_PROVIDER=extractive, EMBEDDING_DIMENSIONS=1536, ANTHROPIC_MODEL, RETRIEVAL_MIN_SCORE=0.05, RETRIEVAL_CANDIDATE_MULTIPLIER=4, MAX_CONTEXT_CHARS=24000.
- [x] Write regressions and observe failure for chunk bounds/UUIDs, exact partial counts, expansion retention/scope and no-evidence abstention.
- [x] Implement fixes, remove content-bearing logs, mask source metadata, bound candidate/context work and isolate untrusted context from system instructions.
- [x] Run targeted tests, summarize evidence; controller commits integrated deliverable.

### Task 2: Provider adapter contracts
**Files:** app/services/vector_stores/qdrant.py, pgvector.py, pinecone.py; tests/test_adapter_contracts.py.
**Interfaces:** BaseVectorStore gets async close() default no-op. app.services.vector_stores.base.VectorStoreError signals backend failures. get_vector_store returns lifecycle-managed singleton; adapter code must not touch factory/config files owned by controller.
- [x] Write and observe regressions for Qdrant SDK local ingestion/query, pgvector typed equality filters and query construction, and propagated dependency outages.
- [x] Use supported SDK calls, normalize provider metadata, typed errors, close clients; avoid N+1 pgvector query.
- [x] Run targeted tests and report live-service limitations.

### Task 3: Local mode, API and dependency integration (controller)
**Files:** config/security/schemas/API/main, embeddings.py, vector_stores/base.py/factory.py/sqlite.py, manifests, Docker/Compose/CI, tests/conftest.py and new integration tests.
**Interfaces:** SQLiteVectorStore(path: str | None = None) implements existing BaseVectorStore. EmbeddingsService keeps embed_texts/embed_query async methods. get_vector_store singleton plus close_vector_store(). VectorStoreError maps to 503. Default VECTOR_DB_TYPE=sqlite, SQLITE_PATH=.data/rag.sqlite3. Explicit local/OpenAI embeddings and extractive/Anthropic generation. Embeddings dimension fixed consistently (1536 by default); validate positive values. Shared-key authentication stays unchanged in scope.
- [x] Test SQLite persistence/filter/delete/dimension checks, useful lexical ranking and explicit provider failure.
- [x] Implement local adapter using stdlib sqlite3 with bounded development dataset size; lazy SDK imports and client lifecycle.
- [x] Test configuration failure, whitespace/unsupported filters, auth, bounded upload/readiness and outage mapping before fixes.
- [x] Align dependencies using a core requirements file plus optional provider/development lists; resolve and freeze supported installation. Verify pip check and dependency audit.
- [x] Run baseline and new test suite, formatting, lint and clean installation. CI runs same checks and executable evaluation.

### Task 4: Developer first-success and adoption
**Files:** README.md, docs/configuration.md, docs/troubleshooting.md, examples/, scripts/demo.py, scripts/evaluate.py, RAG_EVALUATION.md, .agents/product-marketing.md, contribution/issue forms.
**Interfaces:** Existing API /api/ingestion/text, /api/query; additive response fields generation_mode and abstained. scripts/demo.py --base-url URL consumes running API. scripts/evaluate.py uses temporary SQLite with synthetic corpus via actual ingestor/retriever and returns nonzero on regression. Controller finalizes script integration if needed.
- [x] Add synthetic examples, working curl/Python commands and expected output; README mode/limits/support matrix.
- [x] Build evaluation runner with Recall@K/MRR, scope and abstention checks plus JSON output; explicitly scope results to synthetic lexical fixtures.
- [x] Add product context grounded in source and owner goal; document absent license without adding legal terms. No publication outside GitHub repo.
- [x] Execute demo/evaluation and check internal links against final implementation.

### Task 5: Final verification and publishing
- [ ] Independent whole-branch code/spec review; fix material findings with regressions.
- [ ] Run clean dependency install/pip check, pytest, Ruff, Black, compile, demo against real server, restart persistence and evaluation.
- [ ] Commit descriptive changes, recheck ownership/public visibility and branch state, publish same-repo codex branch through authorized GitHub connection if CLI cannot write.
- [ ] Verify remote Git tree equals tested local tree if API publishing, create PR, attach to chat, inspect CI and report review/merge requirements.
