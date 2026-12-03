import math
import re
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.services.embeddings import get_embeddings_service
from app.services.vector_stores.factory import get_vector_store


class MultiStageRetriever:
    """Bounded vector retrieval with scope-preserving sibling expansion."""

    def __init__(self):
        self.vector_store = get_vector_store()
        self.embeddings_service = get_embeddings_service()

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        enable_expansion: bool = True,
    ) -> List[Dict[str, Any]]:
        if not query.strip() or not 1 <= top_k <= 100:
            raise ValueError("Require a nonempty query and top_k between 1 and 100")
        query_vector = await self.embeddings_service.embed_query(query)
        limit = min(400, top_k * settings.RETRIEVAL_CANDIDATE_MULTIPLIER)
        candidates = await self.vector_store.query(
            vector=query_vector, top_k=limit, filter_dict=filter_dict
        )
        final_candidates = []
        seen_ids = set()

        def add(candidate):
            score = float(candidate.get("score", 0))
            metadata = candidate.get("metadata", {})
            if (
                candidate["id"] in seen_ids
                or not math.isfinite(score)
                or score < settings.RETRIEVAL_MIN_SCORE
                or any(
                    (type(metadata.get(key)) is not type(value) or metadata.get(key) != value)
                    for key, value in (filter_dict or {}).items()
                )
            ):
                return
            seen_ids.add(candidate["id"])
            final_candidates.append(dict(candidate))

        for candidate in candidates[:limit]:
            add(candidate)
        originals = list(final_candidates)
        if enable_expansion:
            parents = set()
            for candidate in originals:
                parent = candidate["metadata"].get("parent_chunk_id")
                if not parent or parent in parents:
                    continue
                parents.add(parent)
                sibling_filter = dict(filter_dict or {})
                if (
                    "parent_chunk_id" in sibling_filter
                    and sibling_filter["parent_chunk_id"] != parent
                ):
                    continue
                sibling_filter["parent_chunk_id"] = parent
                siblings = await self.vector_store.query(
                    vector=query_vector, top_k=min(10, limit), filter_dict=sibling_filter
                )
                for sibling in siblings[: min(10, limit)]:
                    if sibling.get("metadata", {}).get("parent_chunk_id") == parent:
                        add(sibling)
                if len(final_candidates) >= limit:
                    break

        query_terms = set(re.findall(r"\w+", query.lower()))
        for candidate in final_candidates:
            terms = set(re.findall(r"\w+", candidate["text"].lower()))
            candidate["rerank_score"] = candidate["score"] + 0.05 * len(query_terms & terms)
        final_candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
        results = []
        remaining = settings.MAX_CONTEXT_CHARS
        for candidate in final_candidates[:top_k]:
            if remaining <= 0:
                break
            candidate["text"] = candidate["text"][:remaining]
            remaining -= len(candidate["text"])
            results.append(candidate)
        return results
