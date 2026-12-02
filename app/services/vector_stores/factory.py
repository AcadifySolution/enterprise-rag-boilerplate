from functools import lru_cache

from app.core.config import settings
from app.services.vector_stores.base import BaseVectorStore


@lru_cache(maxsize=1)
def get_vector_store() -> BaseVectorStore:
    """One store per worker; optional SDKs are imported only when selected."""
    db_type = settings.VECTOR_DB_TYPE.lower()
    if db_type == "sqlite":
        from app.services.vector_stores.sqlite import SQLiteVectorStore

        return SQLiteVectorStore()
    if db_type == "pinecone":
        from app.services.vector_stores.pinecone import PineconeVectorStore

        return PineconeVectorStore()
    if db_type == "qdrant":
        from app.services.vector_stores.qdrant import QdrantVectorStore

        return QdrantVectorStore()
    if db_type == "pgvector":
        from app.services.vector_stores.pgvector import PgVectorStore

        return PgVectorStore()
    raise ValueError(f"Unsupported vector database config: {db_type}")


async def close_vector_store() -> None:
    if get_vector_store.cache_info().currsize:
        await get_vector_store().close()
    get_vector_store.cache_clear()
