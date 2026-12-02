# RAG developer upgrade

Status: approved by owner; implementation authorized. Date: 2026-12-03.

## Intent and constraints
Help developers run, understand, evaluate and extend the existing Python/FastAPI RAG backend. The owner chose an upgrade to the existing boilerplate. Work only in AcadifySolution/enterprise-rag-boilerplate, on a codex branch from current main, publishing a focused PR. Preserve existing API routes where possible; additions should be compatible. No hosted SaaS, user accounts, paid infrastructure, external campaign publication, compliance claims or fabricated adoption metrics. No license grant without an owner decision.

## Approaches
1. Documentation alone: low disruption, but leaves broken default ingestion and ineffective offline retrieval.
2. Developer-focused backend upgrade (selected by owner): repair core contracts, add a working local mode and executable evidence, improve documentation.
3. Full frontend and multi-user product: much broader deployment/auth scope; not selected.

## Proposed behavior
A developer can clone, install, start the API without provider keys, ingest supplied synthetic Markdown, query it, inspect source citations and repeat the query after a server restart. Local SQLite storage persists on disk; local embeddings use deterministic lexical feature hashing, and answers extract retrieved text. Documentation explicitly distinguishes this from semantic provider embeddings and model generation. Local mode is a development reference, not an internet-facing or large-scale vector service.

Quick-start flow: clone -> install -> start -> ingest sample -> query -> inspect sources -> run evaluation.
README order: purpose and fit -> runnable example -> modes and limitations -> architecture -> API -> evaluation -> contribution/security.

Provider mode keeps Qdrant, pgvector and Pinecone adapters. Explicit embedding/generation configuration selects local or provider behavior; requesting a missing dependency or key fails clearly. Dimensions are validated/configured consistently; changing an embedding model requires a fresh compatible index. Provider model names are configurable. No live provider calls without credentials; distinguish contract/local tests from live-service evidence.

## Runtime work
- Add persistent SQLite adapter behind the existing store interface and lazy provider imports so local installation does not require every vendor SDK. Manage shared stores/clients through application lifecycle where practical.
- Generate valid deterministic UUID chunk IDs; enforce token bounds even for long sentences and validate chunk overlap settings.
- Fix pgvector JSON filter expressions and avoid per-hit similarity queries. Preserve equality-filter types where supported; reject unsupported filter values consistently.
- Keep original retrieval hits during sibling expansion, preserve supplied scope filters and deduplicate results. Bound candidate work and assembled context. Add configurable relevance gating with explicit abstention on no evidence; do not label heuristic checks as factual guarantees.
- Correct partial-ingestion counts to reflect actual successful batches and expose failed chunks without reporting total success.
- Distinguish backend failure from healthy empty retrieval with generic 503 responses; avoid logging document/query contents and secrets. Validate whitespace-only inputs, uploaded data and relevant configuration.
- Strengthen generation instructions to treat sources as untrusted data, while documenting that prompts alone do not solve prompt injection.

## Adoption and maintenance
Add sample documents, copyable curl requests and a repeatable smoke/demo command. Add a synthetic retrieval evaluation command reporting Recall@K/MRR and an explicit failure exit status for regressions. Add meaningful adapter/API regressions without the global mock masking every integration. Align dependency manifests, local and provider setup, CI and Docker instructions. Create code-backed product marketing context and concise use-case/limitations documentation; no unsupported superiority, customer claims or compliance badges. Keep existing copyright/licensing terms and document the missing license as an adoption limitation.

## Acceptance and evidence
- Clean local installation and real API ingestion/query/restart persistence work without keys.
- Relevant synthetic sources outrank distractors; scope filters survive expansion; empty retrieval abstains and outages fail visibly.
- Chunk IDs pass Qdrant SDK validation/local integration; long-input chunk bounds and exact partial counts have regression tests.
- pgvector filter expressions compile correctly; live database/provider checks are reported separately if unavailable.
- Existing and new tests, Ruff, Black and compilation pass; CI exercises local first-success/evaluation and adapter contracts.
- README commands and internal links are checked. Publish tested tree to same repository branch, verify remote tree if Git API is used, open PR and report checks/review requirements. Do not self-approve or bypass protections.

## Builder decisions
Builder may choose module layout, dependency tooling consistent with the repo, exact sample corpus, hashing dimension, SQLite limits, test structure and compatible SDK versions after checking primary documentation. Reversible implementation details do not require more owner questions. Features that cannot be verified must be clearly qualified rather than claimed complete.
