from typing import Any, Dict, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Column, String, Text, cast, delete, literal, select, text
from sqlalchemy.dialects.postgresql import JSONB

from app.core.config import settings
from app.core.logging import logger
from app.db.database import Base, async_session_maker, engine
from app.services.vector_stores.base import BaseVectorStore, VectorStoreError


class DocumentEmbedding(Base):
    """
    SQLAlchemy database model for pgvector document chunk storage.
    """

    __tablename__ = "document_embeddings"

    id = Column(String, primary_key=True, index=True)
    vector = Column(Vector(settings.EMBEDDING_DIMENSIONS), nullable=False)
    text = Column(Text, nullable=False)
    metadata_ = Column(JSON, nullable=False, default=dict)


class PgVectorStore(BaseVectorStore):
    """
    PgVector client wrapper implementing BaseVectorStore.
    """

    def __init__(self):
        self._db_initialized = False

    async def _init_db(self):
        """
        Registers pgvector extension and constructs database schema.
        """
        if self._db_initialized:
            return
        try:
            async with engine.begin() as conn:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
                await conn.run_sync(Base.metadata.create_all)
            self._db_initialized = True
            logger.info("Successfully initialized PostgreSQL database with pgvector support.")
        except Exception as e:
            raise VectorStoreError("Error initializing pgvector database tables") from e

    async def upsert(
        self,
        ids: List[str],
        vectors: List[List[float]],
        metadatas: List[Dict[str, Any]],
        texts: List[str],
    ) -> bool:
        await self._init_db()
        try:
            async with async_session_maker() as session:
                async with session.begin():
                    for idx, vec, meta, txt in zip(ids, vectors, metadatas, texts):
                        # Construct or update the DocumentEmbedding
                        doc = await session.get(DocumentEmbedding, idx)
                        if doc:
                            doc.vector = vec
                            doc.text = txt
                            doc.metadata_ = meta or {}
                        else:
                            doc = DocumentEmbedding(
                                id=idx, vector=vec, text=txt, metadata_=meta or {}
                            )
                            session.add(doc)
                await session.commit()
            return True
        except Exception as e:
            raise VectorStoreError("pgvector upsert failed") from e

    async def query(
        self, vector: List[float], top_k: int = 5, filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if any(
            type(value) not in (str, bool, int, float) for value in (filter_dict or {}).values()
        ):
            raise ValueError("Metadata filters require string, boolean or numeric values")
        await self._init_db()
        try:
            async with async_session_maker() as session:
                distance = DocumentEmbedding.vector.cosine_distance(vector).label("distance")
                stmt = select(DocumentEmbedding, distance).order_by(distance)
                for key, val in (filter_dict or {}).items():
                    # Compare JSON values without casting arbitrary document strings
                    # to numeric/boolean SQL types. Mixed metadata remains a non-match.
                    comparison = cast(DocumentEmbedding.metadata_[key], JSONB) == literal(
                        val, type_=JSONB
                    )
                    stmt = stmt.where(comparison)
                result = await session.execute(stmt.limit(top_k))
                results = [
                    {
                        "id": row.id,
                        "score": 1.0 - float(distance),
                        "text": row.text,
                        "metadata": dict(row.metadata_ or {}),
                    }
                    for row, distance in result.all()
                ]
                return results
        except Exception as e:
            raise VectorStoreError("pgvector query failed") from e

    async def delete(self, ids: List[str]) -> bool:
        await self._init_db()
        try:
            async with async_session_maker() as session:
                async with session.begin():
                    stmt = delete(DocumentEmbedding).where(DocumentEmbedding.id.in_(ids))
                    await session.execute(stmt)
                await session.commit()
            return True
        except Exception as e:
            raise VectorStoreError("pgvector delete failed") from e

    async def clear(self) -> bool:
        await self._init_db()
        try:
            async with async_session_maker() as session:
                async with session.begin():
                    stmt = delete(DocumentEmbedding)
                    await session.execute(stmt)
                await session.commit()
            return True
        except Exception as e:
            raise VectorStoreError("pgvector clear failed") from e

    async def verify_connectivity(self) -> bool:
        try:
            async with async_session_maker() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception as e:
            raise VectorStoreError("pgvector connection verification failed") from e

    async def close(self) -> None:
        await engine.dispose()
