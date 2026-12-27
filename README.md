# Enterprise RAG Boilerplate

Run document ingestion, filtered retrieval and cited answers on your laptop. This Python/FastAPI reference backend starts with SQLite, deterministic lexical embeddings and extractive answers. You can inspect the pipeline before adding external vector databases or model providers.

Built by Acadify Solution. The repository name describes its intended application area; this reference needs additional controls before deployment to an enterprise environment.

## Try the local pipeline

Use Python 3.11 or newer. Run these commands from the repository root:

```bash
git clone https://github.com/AcadifySolution/enterprise-rag-boilerplate.git
cd enterprise-rag-boilerplate
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, activate the same environment and run:

```bash
python scripts/demo.py --base-url http://127.0.0.1:8000
```

The demo ingests three [synthetic Markdown documents](examples/corpus/), asks how to restore Harbor, and prints the answer, source contexts and verification citations. It exits with an error if scoped evidence or citations are missing. It writes sample chunks to your configured API database; identical content and source names reuse deterministic chunk IDs. Changed documents create new chunks; document replacement/deletion is not exposed by this reference API.

SQLite stores data in `.data/rag.sqlite3` by default. Stop and restart the server, then check persistence without ingesting again:

```bash
python scripts/demo.py --query-only
```

Try the API directly:

```bash
curl --fail-with-body http://127.0.0.1:8000/api/ingestion/text \
  -H 'Content-Type: application/json' \
  -d '{"source_name":"quickstart.md","text":"# Harbor restore\nTo restore Harbor, stop the worker, restore the snapshot, then restart the worker."}'

curl --fail-with-body http://127.0.0.1:8000/api/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"How do I restore Harbor?","top_k":3,"filter_dict":{"source":"quickstart.md"}}'
```

Expect `status: "success"` and positive `processed_chunks` on ingestion. The default query response includes `generation_mode: "extractive"`, `abstained: false`, an answer copied from retrieved evidence, `contexts` and `verification.citations`. Chunk IDs and scores vary with content and configuration. Empty relevant retrieval returns `abstained: true`; a dependency outage returns an HTTP error instead.

Interactive API documentation is available at [localhost:8000/docs](http://localhost:8000/docs).

## Choose a mode

| Component | Local default | Optional provider mode |
| --- | --- | --- |
| Storage | SQLite on disk; exact scan for small development corpora | Qdrant, PostgreSQL/pgvector, Pinecone |
| Embeddings | Deterministic lexical feature hashing | OpenAI embeddings |
| Answers | Extracted source text | Anthropic generation |
| Credentials | None in development | Provider credentials and reachable services |

Local embeddings measure token overlap; they do not provide learned semantic understanding. Extractive answers demonstrate evidence flow and may include irrelevant lines. Relevance thresholds and the response verifier are heuristics, not factuality guarantees. SQLite performs an in-process scan and is intended for bounded development datasets.

Install `requirements-providers.txt` to use provider adapters, then select providers explicitly. Missing SDKs or keys fail visibly rather than silently selecting another mode. See [configuration](docs/configuration.md) for settings, index compatibility and authentication.

## Follow the code

```text
POST /api/ingestion/text or /file
  -> PII masking -> Markdown sections -> token-bounded chunks
  -> embeddings -> SQLite / Qdrant / pgvector / Pinecone

POST /api/query
  -> masked query -> embedding search with metadata equality filters
  -> relevance gate -> bounded sibling expansion -> lexical reranking
  -> extractive or Anthropic answer -> heuristic verification + citations
```

The API accepts UTF-8 text/Markdown uploads up to 2 MB. Queries support `top_k` from 1 to 20 and scalar equality filters in `filter_dict`. A source filter is a retrieval constraint; callers must enforce authorization independently. The shared API key does not establish tenant identity or document access rights.

## Measure before extending

```bash
python scripts/evaluate.py --json /tmp/rag-evaluation.json
python -m pip install -r requirements-dev.txt
pytest -q
ruff check .
black --check .
```

The evaluation uses a temporary SQLite database, the real ingestor and retriever, and the supplied synthetic corpus. It reports Recall@K, MRR, scope retention and abstention checks; regressions return a nonzero exit code. These fixtures catch pipeline mistakes, not real-world retrieval quality. See [evaluation methodology](RAG_EVALUATION.md) before evaluating your own documents.

### Check what the citation supports

Try a question whose answer depends on a policy date. Put an expired
policy and its replacement in the same test document. The expected
document can rank first while the answer still cites the expired clause.

Record the expected passage, the retrieved passage and the clause cited
in the answer. If the current clause was missing from the retrieved set,
inspect chunking and ranking. If both clauses were present, check how the
answer selected its evidence. Add this as a separate review alongside
the source-level regression checks.

[Acadify’s RAG benchmark design](https://acadifysolution.com/blogs/post/enterprise-rag-benchmark-retrieval-groundedness-latency-cost)
also covers latency and cost. It describes a measurement plan and
reports no measured results for this repository.

## Fit and limits

Use this backend to learn the ingestion/retrieval boundary, reproduce a retrieval regression, or prototype a document assistant with inspectable source chunks. Provider adapters offer extension points without changing API routes.

Before exposing a deployment, design user/tenant authorization, rate limits, secret handling, encryption, backup/recovery, monitoring and provider data policies. PII masking is pattern-based and can miss sensitive data. Retrieved documents are untrusted input; generation instructions alone do not prevent prompt injection. See [SECURITY.md](SECURITY.md), [troubleshooting](docs/troubleshooting.md) and [contribution guidance](CONTRIBUTING.md).

## License

This repository has no standalone LICENSE file. Public visibility does not grant an open-source license. Ask the owner to clarify permitted use and redistribution before adopting or distributing this code. This upgrade does not add a license grant.

Migrating an existing setup? Read the [0.2.0 migration notes](CHANGELOG.md).
