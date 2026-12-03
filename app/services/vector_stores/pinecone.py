import asyncio
import math
from typing import Any, Dict, List, Optional

from pinecone import Pinecone as PineconeClient

from app.core.config import settings
from app.services.vector_stores.base import BaseVectorStore, VectorStoreError


class PineconeVectorStore(BaseVectorStore):
    """
    Pinecone client wrapper implementing BaseVectorStore.
    """

    def __init__(self):
        api_key = settings.PINECONE_API_KEY
        index_name = settings.PINECONE_INDEX_NAME
        if not api_key or not index_name:
            raise ValueError("Pinecone requires an API key and index name")
        self.pc = PineconeClient(api_key=api_key)
        self.index_name = index_name
        self._index = None

    @property
    def index(self):
        if self._index is None:
            self._index = self.pc.Index(self.index_name)
        return self._index

    async def upsert(
        self,
        ids: List[str],
        vectors: List[List[float]],
        metadatas: List[Dict[str, Any]],
        texts: List[str],
    ) -> bool:
        try:
            records = []
            for idx, vec, meta, txt in zip(ids, vectors, metadatas, texts):
                pinecone_meta = {
                    key: value for key, value in (meta or {}).items() if value is not None
                }
                pinecone_meta["text"] = txt
                records.append((idx, vec, pinecone_meta))

            # Execute upsert in executor thread
            await asyncio.to_thread(self.index.upsert, vectors=records)
            return True
        except Exception as e:
            raise VectorStoreError("Pinecone upsert failed") from e

    async def query(
        self, vector: List[float], top_k: int = 5, filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if any(
            type(value) not in (str, bool, int, float) for value in (filter_dict or {}).values()
        ):
            raise ValueError("Metadata filters require string, boolean or numeric values")
        try:
            # Query in thread
            res = await asyncio.to_thread(
                self.index.query,
                vector=vector,
                top_k=top_k,
                include_metadata=True,
                filter=filter_dict,
            )

            results = []
            for match in res.matches:
                meta = dict(match.metadata or {})
                # Pinecone represents all numeric metadata as floating point.
                # Restore integral parser metadata for typed scope checks.
                meta = {
                    key: (
                        int(value)
                        if isinstance(value, float) and math.isfinite(value) and value.is_integer()
                        else value
                    )
                    for key, value in meta.items()
                }
                text = meta.pop("text", "")
                results.append(
                    {"id": match.id, "score": match.score, "text": text, "metadata": meta}
                )
            return results
        except Exception as e:
            raise VectorStoreError("Pinecone query failed") from e

    async def delete(self, ids: List[str]) -> bool:
        try:
            await asyncio.to_thread(self.index.delete, ids=ids)
            return True
        except Exception as e:
            raise VectorStoreError("Pinecone delete failed") from e

    async def clear(self) -> bool:
        try:
            await asyncio.to_thread(self.index.delete, delete_all=True)
            return True
        except Exception as e:
            raise VectorStoreError("Pinecone clear failed") from e

    async def verify_connectivity(self) -> bool:
        try:
            await asyncio.to_thread(self.pc.list_indexes)
            return True
        except Exception as e:
            raise VectorStoreError("Pinecone connection verification failed") from e

    async def close(self) -> None:
        if self._index is not None:
            await asyncio.to_thread(self._index.close)
        await asyncio.to_thread(self.pc.close)
