#!/usr/bin/env python3
"""Synthetic local retrieval regression gate; never opens the configured application database."""

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def evaluate(top_k):
    # Override before importing settings: even a provider-configured shell runs locally.
    import os

    with tempfile.TemporaryDirectory(prefix="rag-evaluation-") as directory:
        os.environ.update(
            VECTOR_DB_TYPE="sqlite",
            SQLITE_PATH=str(Path(directory) / "evaluation.sqlite3"),
            EMBEDDING_PROVIDER="local",
            GENERATION_PROVIDER="extractive",
            APP_ENV="test",
            EMBEDDING_DIMENSIONS="1536",
            CHUNK_SIZE="1000",
            CHUNK_OVERLAP="200",
            RETRIEVAL_MIN_SCORE="0.05",
            RETRIEVAL_CANDIDATE_MULTIPLIER="4",
            MAX_CONTEXT_CHARS="24000",
            SQLITE_MAX_DOCUMENTS="10000",
            PII_MASKING_ENABLED="true",
        )
        from app.core.config import settings
        from app.services.ingestor.async_ingestor import AsyncIngestor
        from app.services.rag_service import RAGService
        from app.services.retriever.multi_stage_retriever import MultiStageRetriever
        from app.services.vector_stores.factory import close_vector_store, get_vector_store

        await close_vector_store()
        settings.VECTOR_DB_TYPE = "sqlite"
        settings.SQLITE_PATH = str(Path(directory) / "evaluation.sqlite3")
        settings.EMBEDDING_PROVIDER = "local"
        settings.GENERATION_PROVIDER = "extractive"
        get_vector_store.cache_clear()
        checks = []
        ranks = []
        try:
            ingestor = AsyncIngestor()
            for path in sorted((ROOT / "examples/corpus").glob("*.md")):
                result = await ingestor.ingest_document(path.read_text(), path.name)
                checks.append(
                    {
                        "name": f"ingest:{path.name}",
                        "passed": result.get("status") == "success"
                        and result.get("processed_chunks", 0) > 0,
                    }
                )
            retriever = MultiStageRetriever()
            fixtures = [
                ("Harbor restore snapshot worker", "harbor-restore.md"),
                ("Cedar release migration rollback checkpoint", "cedar-release.md"),
                ("Orbit support amber billing queue", "orbit-support.md"),
            ]
            for query, expected in fixtures:
                hits = await retriever.retrieve(query, top_k=top_k)
                rank = next(
                    (
                        i
                        for i, hit in enumerate(hits, 1)
                        if hit["metadata"].get("source") == expected
                    ),
                    None,
                )
                ranks.append(rank)
                checks.append({"name": f"rank:{expected}", "passed": rank == 1, "rank": rank})
            scoped = await retriever.retrieve(
                "Harbor restore snapshot", top_k=top_k, filter_dict={"source": "cedar-release.md"}
            )
            checks.append(
                {
                    "name": "scope_with_expansion",
                    "passed": all(
                        h["metadata"].get("source") == "cedar-release.md" for h in scoped
                    ),
                }
            )
            # Positive scope must also return evidence, preventing a vacuous scope-only pass.
            positive = await retriever.retrieve(
                "Harbor restore snapshot", top_k=top_k, filter_dict={"source": "harbor-restore.md"}
            )
            checks.append({"name": "positive_scope", "passed": bool(positive)})
            service = RAGService()
            missing = await service.answer_query(
                "Harbor restore", filter_dict={"source": "missing-document.md"}
            )
            checks.append(
                {
                    "name": "empty_scope_abstention",
                    "passed": missing.get("abstained") is True and missing.get("contexts") == [],
                }
            )
            unrelated = await service.answer_query("xylophonic zephyrlattice quuxonium")
            checks.append(
                {
                    "name": "unrelated_query_abstention",
                    "passed": unrelated.get("abstained") is True
                    and unrelated.get("contexts") == [],
                }
            )
            return {
                "dataset": "synthetic-lexical-v1",
                "queries": len(fixtures),
                "top_k": top_k,
                "recall_at_k": sum(rank is not None for rank in ranks) / len(ranks),
                "mrr": sum(1 / rank if rank else 0 for rank in ranks) / len(ranks),
                "checks": checks,
                "passed": all(check["passed"] for check in checks),
            }
        finally:
            await close_vector_store()
            get_vector_store.cache_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, 21))
    parser.add_argument("--json", type=Path, help="Also save the JSON report")
    args = parser.parse_args()
    try:
        report = asyncio.run(evaluate(args.top_k))
    except Exception as exc:
        report = {"passed": False, "error": type(exc).__name__, "message": str(exc)}
    output = json.dumps(report, indent=2)
    print(output)
    if args.json:
        args.json.write_text(output + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
