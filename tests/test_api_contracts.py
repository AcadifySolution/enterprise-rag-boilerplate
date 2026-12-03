import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.main import app
from app.models.schemas import IngestTextRequest, QueryRequest
from app.services.vector_stores.base import VectorStoreError


def test_settings_fail_fast():
    for values in [
        {"CHUNK_SIZE": 0},
        {"CHUNK_SIZE": 10, "CHUNK_OVERLAP": 10},
        {"VECTOR_DB_TYPE": "typo"},
        {"APP_ENV": "production", "API_KEY": ""},
        {"EMBEDDING_PROVIDER": "openai", "OPENAI_API_KEY": ""},
    ]:
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **values)


def test_whitespace_and_complex_filters_rejected():
    with pytest.raises(ValidationError):
        QueryRequest(query="   ")
    with pytest.raises(ValidationError):
        IngestTextRequest(text="\n ", source_name="test.md")
    with pytest.raises(ValidationError):
        QueryRequest(query="test", filter_dict={"source": {"$ne": "x"}})


def test_outage_is_503_and_empty_is_abstention(monkeypatch, mock_vector_store):
    client = TestClient(app)
    response = client.post("/api/query", json={"query": "not present"})
    assert response.status_code == 200
    assert response.json()["abstained"] is True
    assert response.json()["verification"]["groundedness_score"] == 0.0

    async def fail(*args, **kwargs):
        raise VectorStoreError("credential-sensitive-internal-detail")

    monkeypatch.setattr(mock_vector_store, "query", fail)
    response = client.post("/api/query", json={"query": "test"})
    assert response.status_code == 503
    assert "credential-sensitive" not in response.text


def test_readiness_distinct_from_liveness(monkeypatch, mock_vector_store):
    async def disconnected():
        return False

    monkeypatch.setattr(mock_vector_store, "verify_connectivity", disconnected)
    client = TestClient(app)
    assert client.get("/api/health/live").status_code == 200
    assert client.get("/api/health/ready").status_code == 503


@pytest.mark.parametrize(
    "route,kwargs",
    [
        ("/api/query", {"json": {"query": "test"}}),
        ("/api/ingestion/text", {"json": {"text": "sample", "source_name": "test.md"}}),
        ("/api/ingestion/file", {"files": {"file": ("test.md", b"sample", "text/markdown")}}),
    ],
)
def test_production_auth_covers_all_mutating_routes(monkeypatch, route, kwargs):
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "API_KEY", "test-secret")
    client = TestClient(app)
    assert client.post(route, **kwargs).status_code == 401
    assert client.post(route, headers={"X-API-Key": "test-secret"}, **kwargs).status_code == 200


@pytest.mark.asyncio
async def test_upload_reads_bounded_data_and_closes():
    from unittest.mock import AsyncMock

    from fastapi import HTTPException

    from app.api.ingestion_router import MAX_UPLOAD_BYTES, ingest_file

    file = type("Upload", (), {})()
    file.read = AsyncMock(return_value=b"x" * (MAX_UPLOAD_BYTES + 1))
    file.close = AsyncMock()
    with pytest.raises(HTTPException) as caught:
        await ingest_file(file)
    assert caught.value.status_code == 413
    file.read.assert_awaited_once_with(MAX_UPLOAD_BYTES + 1)
    file.close.assert_awaited_once()


def test_real_api_idempotent_ingestion_and_restart(monkeypatch, tmp_path):
    import asyncio

    from app.services.vector_stores.factory import close_vector_store

    monkeypatch.setattr(settings, "SQLITE_PATH", str(tmp_path / "api.sqlite3"))
    payload = {
        "text": "# Harbor\nRestore Harbor snapshot then restart worker.",
        "source_name": "harbor.md",
    }
    with TestClient(app) as client:
        assert client.post("/api/ingestion/text", json=payload).json()["processed_chunks"] > 0
        first = client.post("/api/query", json={"query": "Harbor snapshot"}).json()
        assert first["abstained"] is False
        assert client.post("/api/ingestion/text", json=payload).status_code == 200
        second = client.post("/api/query", json={"query": "Harbor snapshot"}).json()
        assert len(first["contexts"]) == len(second["contexts"])
        assert first["contexts"][0]["id"] == second["contexts"][0]["id"]
    asyncio.run(close_vector_store())
    with TestClient(app) as client:
        result = client.post("/api/query", json={"query": "Harbor snapshot"}).json()
        assert result["contexts"][0]["id"] == first["contexts"][0]["id"]
        assert result["verification"]["citations"]


def test_provider_outage_503(monkeypatch):
    from unittest.mock import AsyncMock

    from app.core.errors import ProviderError
    from app.services.rag_service import RAGService

    monkeypatch.setattr(RAGService, "answer_query", AsyncMock(side_effect=ProviderError("secret")))
    response = TestClient(app).post("/api/query", json={"query": "test"})
    assert response.status_code == 503
    assert "secret" not in response.text
