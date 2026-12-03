import pytest

from app.services.embeddings import EmbeddingsService
from app.services.vector_stores.base import VectorStoreError
from app.services.vector_stores.sqlite import SQLiteVectorStore

pytestmark = [pytest.mark.asyncio, pytest.mark.real_store]


async def test_local_persistence_filter_and_dimensions(tmp_path):
    path = str(tmp_path / "documents.sqlite3")
    store = SQLiteVectorStore(path)
    await store.upsert(
        ["a", "b"],
        [[1.0, 0.0], [0.0, 1.0]],
        [{"source": "guide.md", "version": 1}, {"source": "other.md"}],
        ["rotate credentials", "gardening tips"],
    )
    await store.close()
    store = SQLiteVectorStore(path)
    rows = await store.query([1.0, 0.0], top_k=2, filter_dict={"version": 1})
    assert [row["id"] for row in rows] == ["a"]
    assert rows[0]["text"] == "rotate credentials"
    with pytest.raises(VectorStoreError):
        await store.query([1.0, 0.0, 0.0])
    with pytest.raises(VectorStoreError):
        await store.upsert(["c"], [[1.0]], [{}], ["incompatible"])
    await store.delete(["a"])
    assert not await store.query([1.0, 0.0], filter_dict={"version": 1})
    await store.clear()
    assert not await store.query([1.0, 0.0])
    await store.close()


async def test_local_embedding_ranks_shared_terms(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "local")
    service = EmbeddingsService()
    vectors = await service.embed_texts(["rotate database credentials", "garden flowers sunshine"])
    query = await service.embed_query("database credentials")
    import numpy as np

    assert np.dot(query, vectors[0]) > np.dot(query, vectors[1]) + 0.2
    assert vectors[0] == (await service.embed_texts(["rotate database credentials"]))[0]


async def test_local_store_rejects_inconsistent_batch(tmp_path):
    store = SQLiteVectorStore(str(tmp_path / "documents.sqlite3"))
    with pytest.raises(ValueError):
        await store.upsert(["a", "b"], [[1.0]], [{}], ["one"])
    assert not await store.query([1.0])
    await store.close()


async def test_embedding_mode_change_requires_fresh_index(monkeypatch, tmp_path):
    from app.core.config import settings

    path = str(tmp_path / "mode.sqlite3")
    store = SQLiteVectorStore(path)
    await store.upsert(["one"], [[1.0, 0.0]], [{}], ["source"])
    await store.close()
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "openai")
    store = SQLiteVectorStore(path)
    try:
        with pytest.raises(VectorStoreError):
            await store.query([1.0, 0.0])
    finally:
        await store.close()


async def test_openai_timeout_is_provider_error(monkeypatch):
    openai = pytest.importorskip("openai")
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import httpx

    from app.core.errors import ProviderError

    service = EmbeddingsService()
    service.client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=AsyncMock(
                side_effect=openai.APITimeoutError(
                    request=httpx.Request("POST", "https://example.test")
                )
            )
        )
    )
    with pytest.raises(ProviderError):
        await service.embed_texts(["text"])
