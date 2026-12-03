import hashlib
import re
from functools import lru_cache

import numpy as np

from app.core.config import settings
from app.core.errors import ProviderError


class EmbeddingsService:
    """Explicit lexical demo or OpenAI embeddings; never silently fall back."""

    def __init__(self):
        self.dimensions = settings.EMBEDDING_DIMENSIONS
        self.provider = settings.EMBEDDING_PROVIDER
        self.client = None
        if self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                raise ValueError("OpenAI embeddings require OPENAI_API_KEY")
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:
                raise RuntimeError("Install requirements-providers.txt for OpenAI") from exc
            self.client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=settings.PROVIDER_TIMEOUT_SECONDS,
                max_retries=1,
            )

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.client is not None:
            from openai import APIError

            try:
                response = await self.client.embeddings.create(
                    input=texts, model=settings.EMBEDDING_MODEL, dimensions=self.dimensions
                )
            except APIError as exc:
                raise ProviderError("Embedding provider is unavailable") from exc
            vectors = [
                item.embedding for item in sorted(response.data, key=lambda item: item.index)
            ]
            if len(vectors) != len(texts) or any(len(v) != self.dimensions for v in vectors):
                raise ValueError("Provider embedding dimensions/count do not match configuration")
            return vectors
        results = []
        for text in texts:
            vector = np.zeros(self.dimensions, dtype=np.float64)
            # Stable feature hashing gives shared terms shared coordinates; no semantic claims.
            for term in re.findall(r"\w+", text.casefold()):
                digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
                vector[int.from_bytes(digest, "big") % self.dimensions] += 1.0
            norm = np.linalg.norm(vector)
            if norm:
                vector /= norm
            results.append(vector.tolist())
        return results

    async def embed_query(self, query: str) -> list[float]:
        return (await self.embed_texts([query]))[0]

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()


@lru_cache(maxsize=1)
def get_embeddings_service() -> EmbeddingsService:
    return EmbeddingsService()


async def close_embeddings_service() -> None:
    if get_embeddings_service.cache_info().currsize:
        await get_embeddings_service().close()
    get_embeddings_service.cache_clear()
