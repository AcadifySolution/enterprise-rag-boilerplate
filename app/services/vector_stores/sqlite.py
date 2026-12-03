"""Persistent, bounded local reference store; exhaustive cosine search, not an ANN service."""

import asyncio
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.services.vector_stores.base import BaseVectorStore, VectorStoreError


class SQLiteVectorStore(BaseVectorStore):
    def __init__(self, path: str | None = None):
        self.embedding_signature = json.dumps(
            [
                settings.EMBEDDING_PROVIDER,
                (
                    settings.EMBEDDING_MODEL
                    if settings.EMBEDDING_PROVIDER == "openai"
                    else "lexical-v1"
                ),
            ]
        )
        self.path = path or settings.SQLITE_PATH
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS chunks "
            "(id TEXT PRIMARY KEY, vector TEXT NOT NULL, "
            "metadata TEXT NOT NULL, body TEXT NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS index_config (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.connection.commit()
        # All synchronous work is offloaded and serialized, including calls from TestClient threads.
        import threading

        self.lock = threading.RLock()

    def _run_locked(self, operation):
        with self.lock:
            try:
                return operation()
            except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
                raise VectorStoreError("Local storage operation failed") from exc

    @staticmethod
    def _validate_vector(vector):
        if not vector or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector):
            raise ValueError("Vectors must contain finite numeric values")

    def _check_dimensions(self, dimensions: int, create: bool = False):
        row = self.connection.execute(
            "SELECT value FROM index_config WHERE key='dimensions'"
        ).fetchone()
        if row is not None and int(row[0]) != dimensions:
            raise VectorStoreError("Embedding dimensions changed; use a fresh index")
        signature = self.connection.execute(
            "SELECT value FROM index_config WHERE key='embedding_signature'"
        ).fetchone()
        if signature is not None and signature[0] != self.embedding_signature:
            raise VectorStoreError("Embedding mode/model changed; use a fresh index")
        if signature is None and create:
            self.connection.execute(
                "INSERT INTO index_config VALUES ('embedding_signature', ?)",
                (self.embedding_signature,),
            )
        if row is None and create:
            self.connection.execute(
                "INSERT INTO index_config VALUES ('dimensions', ?)", (str(dimensions),)
            )

    async def upsert(self, ids, vectors, metadatas, texts) -> bool:
        if not (len(ids) == len(vectors) == len(metadatas) == len(texts)):
            raise ValueError("Batch fields must have equal lengths")
        if not ids:
            return True
        for vector in vectors:
            self._validate_vector(vector)
        dimensions = len(vectors[0])
        if any(len(vector) != dimensions for vector in vectors):
            raise VectorStoreError("Inconsistent embedding dimensions")

        def write():
            with self.connection:
                self._check_dimensions(dimensions, create=True)
                existing = {row[0] for row in self.connection.execute("SELECT id FROM chunks")}
                if len(existing | set(ids)) > settings.SQLITE_MAX_DOCUMENTS:
                    raise VectorStoreError("Local store capacity reached; use a provider backend")
                self.connection.executemany(
                    "INSERT OR REPLACE INTO chunks VALUES (?, ?, ?, ?)",
                    [
                        (key, json.dumps(v), json.dumps(m), text)
                        for key, v, m, text in zip(ids, vectors, metadatas, texts)
                    ],
                )
            return True

        return await asyncio.to_thread(self._run_locked, write)

    async def query(self, vector, top_k=5, filter_dict=None) -> list[dict[str, Any]]:
        self._validate_vector(vector)

        def search():
            self._check_dimensions(len(vector))
            norm = math.sqrt(sum(value * value for value in vector))
            results = []
            for key, encoded, metadata, text in self.connection.execute("SELECT * FROM chunks"):
                meta = json.loads(metadata)
                if filter_dict and any(
                    k not in meta or type(meta[k]) is not type(value) or meta[k] != value
                    for k, value in filter_dict.items()
                ):
                    continue
                stored = json.loads(encoded)
                stored_norm = math.sqrt(sum(value * value for value in stored))
                score = (
                    sum(a * b for a, b in zip(vector, stored)) / (norm * stored_norm)
                    if norm and stored_norm
                    else 0.0
                )
                results.append({"id": key, "score": score, "text": text, "metadata": meta})
            return sorted(results, key=lambda row: (-row["score"], row["id"]))[:top_k]

        return await asyncio.to_thread(self._run_locked, search)

    async def delete(self, ids) -> bool:
        def remove():
            with self.connection:
                self.connection.executemany("DELETE FROM chunks WHERE id=?", [(i,) for i in ids])
            return True

        return await asyncio.to_thread(self._run_locked, remove)

    async def clear(self) -> bool:
        def erase():
            with self.connection:
                self.connection.execute("DELETE FROM chunks")
                self.connection.execute("DELETE FROM index_config")
            return True

        return await asyncio.to_thread(self._run_locked, erase)

    async def verify_connectivity(self) -> bool:
        try:
            await asyncio.to_thread(self._run_locked, lambda: self.connection.execute("SELECT 1"))
            return True
        except VectorStoreError:
            return False

    async def close(self) -> None:
        await asyncio.to_thread(self._run_locked, self.connection.close)
