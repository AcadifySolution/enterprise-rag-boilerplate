# RAG evaluation

## Executable local regression gate

```bash
python scripts/evaluate.py --top-k 3 --json /tmp/rag-evaluation.json
```

The runner forces SQLite, local lexical embeddings and extractive generation, uses a temporary database, ingests `examples/corpus/*.md` through `AsyncIngestor`, and queries `MultiStageRetriever` and `RAGService`. It does not start an HTTP server or open the application's configured database. Logs may accompany stdout; `--json` writes a standalone machine-readable report. Failures and exceptions return exit code 1.

The three synthetic query fixtures each identify one relevant source document. Recall@K is the fraction whose source appears in the first K results. MRR averages the reciprocal rank of that source (zero for a miss). The gate requires every expected source at rank 1, successful ingestion, positive scoped retrieval, no cross-source expansion, and abstention for missing scope and an unrelated query. `checks` records each outcome.

These are lexical fixtures with conspicuous product words. Passing them establishes a narrow regression baseline; it does not measure semantic retrieval, provider quality, hallucination prevention, latency, scaling or security. The source-level metric does not check whether every returned chunk supports a claim.

## API and persistence smoke check

Start the local API, run `python scripts/demo.py`, restart the API with the same SQLite path, then run `python scripts/demo.py --query-only`. This separately exercises HTTP ingestion/query, source filtering, citations and restart persistence. Repeated ingestion can add duplicate chunks.

## Build a representative evaluation

Version synthetic or consented documents alongside answerable questions, expected document/chunk identifiers, access scopes and unanswerable questions. Split development examples from a held-out set. Record embedding/model versions, dimensions, chunk settings, retrieval thresholds, corpus version and provider configuration with each report.

Evaluate retrieval separately from generation. Measure Recall@K and MRR against labeled evidence; check scope isolation even when documents share headings or parent IDs. Check answer claims against cited passages and measure unsupported claims, incorrect citations and abstention errors. Include paraphrases, contradictory/outdated documents, PII-like synthetic strings and indirect prompt-injection examples. Human review remains necessary for factual support.

The response verifier uses lexical/cosine heuristics. `groundedness_score` and `is_hallucinated` are implementation signals, not truth labels or a complete hallucination detector. A high score cannot establish answer correctness.

Provider contract tests and the local runner do not validate live OpenAI, Anthropic, PostgreSQL or hosted vector services. Report live-service tests separately, including unavailable credentials and untested adapters. Measure latency and cost on the intended workload before making performance claims.
