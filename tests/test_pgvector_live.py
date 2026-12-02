"""Optional real PostgreSQL contract; CI uses a disposable service database."""

import os

import pytest

pytestmark = pytest.mark.asyncio


async def test_pgvector_live_roundtrip(monkeypatch):
    url = os.environ.get("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Set TEST_POSTGRES_URL to a disposable pgvector database")
    pytest.importorskip("asyncpg")
    from uuid import uuid4

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.core.config import settings
    from app.services.vector_stores import pgvector as module
    from app.services.vector_stores.pgvector import PgVectorStore

    engine = create_async_engine(url)
    monkeypatch.setattr(module, "engine", engine)
    monkeypatch.setattr(module, "async_session_maker", async_sessionmaker(engine))
    store = PgVectorStore()
    prefix = str(uuid4())
    ids = [prefix + "-one", prefix + "-two", prefix + "-draft", prefix + "-string"]
    vector = [1.0] + [0.0] * (settings.EMBEDDING_DIMENSIONS - 1)
    try:
        await store.upsert(
            ids,
            [vector] * 4,
            [
                {"source": prefix, "active": True, "version": 1},
                {"source": prefix, "active": False, "version": 2},
                {"source": prefix, "active": "draft", "version": "draft"},
                {"source": prefix, "active": "true", "version": "1"},
            ],
            ["one", "two", "draft", "string"],
        )
        rows = await store.query(
            vector, filter_dict={"source": prefix, "active": True, "version": 1}
        )
        assert [row["id"] for row in rows] == [ids[0]]
        assert rows[0]["score"] == pytest.approx(1.0)
        numeric = await store.query(vector, filter_dict={"source": prefix, "version": 1})
        assert [row["id"] for row in numeric] == [ids[0]]
        string = await store.query(vector, filter_dict={"source": prefix, "version": "1"})
        assert [row["id"] for row in string] == [ids[3]]
        boolean = await store.query(vector, filter_dict={"source": prefix, "active": True})
        assert [row["id"] for row in boolean] == [ids[0]]
        assert not await store.query(vector, filter_dict={"source": prefix, "version": 999})
        assert not await store.query(vector, filter_dict={"source": prefix, "absent": "value"})
    finally:
        await store.delete(ids)
        await store.close()
