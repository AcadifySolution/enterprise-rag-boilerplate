from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

AsyncQdrantClient = pytest.importorskip("qdrant_client").AsyncQdrantClient
pytest.importorskip("pgvector")
postgresql = pytest.importorskip("sqlalchemy.dialects.postgresql")

from app.services.vector_stores.base import VectorStoreError  # noqa: E402
from app.services.vector_stores.pgvector import PgVectorStore  # noqa: E402
from app.services.vector_stores.qdrant import QdrantVectorStore  # noqa: E402


@pytest.mark.asyncio
async def test_qdrant_real_local_round_trip(monkeypatch):
    client = AsyncQdrantClient(":memory:")
    monkeypatch.setattr("app.services.vector_stores.qdrant.AsyncQdrantClient", lambda **kw: client)
    store = QdrantVectorStore()
    identifier = str(uuid4())
    try:
        assert await store.upsert(
            [identifier], [[1.0, 0.0]], [{"scope": "alpha", "ratio": 0.5}], ["source"]
        )
        hits = await store.query([1.0, 0.0], filter_dict={"scope": "alpha", "ratio": 0.5})
        assert hits[0]["id"] == identifier
        assert hits[0]["text"] == "source"
        assert hits[0]["metadata"] == {"scope": "alpha", "ratio": 0.5}
        assert await store.query([1.0, 0.0], filter_dict={"scope": "beta"}) == []
        assert await store.delete([identifier])
        assert await store.query([1.0, 0.0]) == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_qdrant_outage_is_not_empty(monkeypatch):
    client = SimpleNamespace(collection_exists=AsyncMock(side_effect=RuntimeError("offline")))
    monkeypatch.setattr("app.services.vector_stores.qdrant.AsyncQdrantClient", lambda **kw: client)
    with pytest.raises(VectorStoreError, match="Qdrant query failed"):
        await QdrantVectorStore().query([1.0, 0.0])


@pytest.mark.asyncio
async def test_pgvector_typed_filters_and_single_query(monkeypatch):
    session = AsyncMock()
    row = SimpleNamespace(id="one", text="source", metadata_=None)
    result = SimpleNamespace(all=lambda: [(row, 0.25)])
    session.execute.return_value = result
    context = AsyncMock()
    context.__aenter__.return_value = session
    monkeypatch.setattr("app.services.vector_stores.pgvector.async_session_maker", lambda: context)
    store = PgVectorStore()
    store._db_initialized = True
    hits = await store.query(
        [1.0] * 1536, filter_dict={"name": "alpha", "count": 3, "active": True, "ratio": 0.5}
    )
    assert hits == [{"id": "one", "text": "source", "metadata": {}, "score": 0.75}]
    assert session.execute.await_count == 1
    compiled = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert "JSONB" in str(compiled)
    assert " AS INTEGER" not in str(compiled) and " AS BOOLEAN" not in str(compiled)
    json_values = [
        bind.value for bind in compiled.binds.values() if isinstance(bind.type, postgresql.JSONB)
    ]
    assert any(type(value) is bool and value is True for value in json_values)
    assert any(type(value) is int and value == 3 for value in json_values)
    assert any(type(value) is float and value == 0.5 for value in json_values)
    assert "alpha" in json_values


@pytest.mark.asyncio
async def test_pgvector_outage_propagates(monkeypatch):
    context = AsyncMock()
    context.__aenter__.side_effect = RuntimeError("offline")
    monkeypatch.setattr("app.services.vector_stores.pgvector.async_session_maker", lambda: context)
    store = PgVectorStore()
    store._db_initialized = True
    with pytest.raises(VectorStoreError, match="pgvector query failed"):
        await store.query([1.0] * 1536)


@pytest.mark.asyncio
async def test_pinecone_null_metadata_outage_and_close(monkeypatch):
    from unittest.mock import Mock

    from app.core.config import settings
    from app.services.vector_stores.pinecone import PineconeVectorStore

    monkeypatch.setattr(settings, "PINECONE_API_KEY", "test-key")
    monkeypatch.setattr(settings, "PINECONE_INDEX_NAME", "test-index")
    client = Mock()
    index = client.Index.return_value
    index.query.return_value = SimpleNamespace(
        matches=[SimpleNamespace(id="one", score=0.5, metadata=None)]
    )
    monkeypatch.setattr("app.services.vector_stores.pinecone.PineconeClient", lambda **kw: client)
    store = PineconeVectorStore()
    assert await store.query([1.0]) == [{"id": "one", "score": 0.5, "text": "", "metadata": {}}]
    assert await store.upsert(
        ["one"], [[1.0]], [{"parent_id": None, "level": 0, "active": False}], ["source"]
    )
    assert index.upsert.call_args.kwargs["vectors"] == [
        ("one", [1.0], {"level": 0, "active": False, "text": "source"})
    ]
    index.query.return_value = SimpleNamespace(
        matches=[
            SimpleNamespace(
                id="one",
                score=0.5,
                metadata={"heading_level": 1.0, "active": True, "ratio": 0.25, "label": "1"},
            )
        ]
    )
    metadata = (await store.query([1.0]))[0]["metadata"]
    assert type(metadata["heading_level"]) is int
    assert metadata == {"heading_level": 1, "active": True, "ratio": 0.25, "label": "1"}
    index.query.side_effect = RuntimeError("offline")
    with pytest.raises(VectorStoreError, match="Pinecone query failed"):
        await store.query([1.0])
    await store.close()
    index.close.assert_called_once()
    client.close.assert_called_once()
