# Troubleshooting

## The server or demo cannot connect

Run `uvicorn app.main:app --host 127.0.0.1 --port 8000` from the repository root in the activated environment. Check `/api/health` and use `--base-url` if the port differs. For authenticated environments export `API_KEY` in the demo terminal without putting the value in an issue.

## A provider import or credential is missing

For a local experiment, explicitly select `VECTOR_DB_TYPE=sqlite`, `EMBEDDING_PROVIDER=local` and `GENERATION_PROVIDER=extractive`. For provider use, install `requirements-providers.txt` and configure the selected service. An installed SDK is not proof of live credentials or connectivity.

## The answer abstains or retrieves the wrong source

First run `python scripts/evaluate.py`. Inspect query `contexts`, source metadata and filters. Local feature hashing depends on shared words, so paraphrases can miss evidence and hash collisions can create weak matches. Tune the relevance threshold on a versioned dataset. Avoid lowering it solely to force an answer. A missing scope intentionally produces abstention.

## Data disappears after restart

Confirm the process working directory and `SQLITE_PATH`. A different relative path opens another database. Run `python scripts/demo.py --query-only` after restarting with the same configuration. Container filesystems need a persistent mount for durable data.

## Ingestion reports partial success

Inspect processed and failed chunk counts. Some batches may already have persisted. Retrying ingestion can add duplicates because IDs identify ingestion chunks rather than an idempotent document version. Choose a fresh development database when you need a clean corpus; do not delete a database that holds needed data.

## Incompatible dimensions or changed models

Create a fresh compatible SQLite database or provider index and re-ingest. Do not pad/truncate stored vectors or mix embedding models. Preserve the old data until the replacement is verified.

## An API call returns 503

A dependency may be unavailable. Check service connectivity and server logs without publishing keys, query text or private documents. Empty evidence should return a normal abstention response; it must not hide a storage outage.

## Filing a useful report

Include Python version, dependency installation command, selected provider names, a synthetic reproducer, HTTP status, and expected versus actual behavior. Redact credentials and confidential content. Report suspected vulnerabilities through [SECURITY.md](../SECURITY.md).
