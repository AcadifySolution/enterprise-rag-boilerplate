# Contributing

Start with a focused issue or pull request that explains a reproducible problem. Use synthetic documents and remove credentials, private queries and customer content from examples.

## Local checks

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
pytest -q
ruff check .
black --check .
python scripts/evaluate.py
```

Use `requirements-providers.txt` for optional provider SDKs. Test provider changes with the relevant adapter contracts and identify which live services were actually exercised. A local mock or SDK-local test does not prove hosted connectivity.

## Change expectations

Keep ingestion, retrieval, generation and adapters separate. Preserve metadata scope during expansion, distinguish dependency errors from empty evidence, and add a regression for changed behavior. Update configuration and API documentation when behavior changes. Never weaken masking or treat retrieved text as trusted instructions to simplify a test.

For a retrieval change, report the synthetic evaluation result and explain its limits. For an embedding/model change, document fresh-index and re-ingestion requirements. For storage changes, check restart persistence. Avoid unrelated formatting or dependency churn.

## Pull requests

Describe the trigger, resulting behavior, validation commands and outcomes, remaining untested paths, and any configuration/migration requirements. Respect repository checks and review requirements. Report vulnerabilities through [SECURITY.md](SECURITY.md).

## Licensing limitation

No standalone LICENSE file is present. This contribution guide does not grant rights or establish contribution licensing terms. Ask the owner for clarification before submitting material whose licensing requires agreement.
