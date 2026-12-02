import asyncio
from typing import Any, Dict, List

from app.core.logging import logger
from app.core.pii_masking import PIIMasker
from app.services.chunkers.semantic_chunker import SemanticChunker
from app.services.embeddings import get_embeddings_service
from app.services.parsers.hierarchical_parser import HierarchicalParser
from app.services.vector_stores.base import VectorStoreError
from app.services.vector_stores.factory import get_vector_store


class AsyncIngestor:
    """
    Manages end-to-end parallel document parsing, chunking, and database ingestion.
    """

    def __init__(self, batch_size: int = 16, max_concurrency: int = 4):
        if batch_size <= 0 or max_concurrency <= 0:
            raise ValueError("batch_size and max_concurrency must be positive")
        self.chunker = SemanticChunker()
        self.embeddings_service = get_embeddings_service()
        self.vector_store = get_vector_store()
        self.batch_size = batch_size
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def ingest_document(self, text: str, source_name: str) -> Dict[str, Any]:
        """
        Executes ingestion. Sanitizes text using PII masking, structures hierarchy,
        calculates embeddings in parallel, and uploads records to active vector store.
        """
        logger.info("Initiating ingestion chain")
        source_name = PIIMasker.mask_text(source_name)

        # 1. Hierarchical markdown parser
        nodes = HierarchicalParser.parse_markdown(text, source_name)
        logger.info(f"Hierarchical parser produced {len(nodes)} sections.")

        # 2. Apply PII sanitization and sub-chunk mapping
        chunks = []
        for node in nodes:
            # Mask PII in both text and header metadata to prevent database exposure
            node["text"] = PIIMasker.mask_text(node["text"])
            node["metadata"]["heading_title"] = PIIMasker.mask_text(
                node["metadata"]["heading_title"]
            )

            sub_chunks = self.chunker.chunk_node(node)
            chunks.extend(sub_chunks)

        logger.info(f"Chunker partitioned sections into {len(chunks)} total sub-chunks.")

        if not chunks:
            return {"status": "success", "processed_chunks": 0, "failed_chunks": 0}

        # 3. Create throttled parallel task batches
        tasks = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            tasks.append(self._process_batch(batch))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        failed_chunks = sum(
            len(chunks[index * self.batch_size : (index + 1) * self.batch_size])
            for index, result in enumerate(results)
            if isinstance(result, BaseException) or result is not True
        )
        if failed_chunks == len(chunks):
            raise VectorStoreError("Document ingestion failed")
        return {
            "status": "partial_success" if failed_chunks else "success",
            "processed_chunks": len(chunks) - failed_chunks,
            "failed_chunks": failed_chunks,
        }

    async def _process_batch(self, batch: List[Dict[str, Any]]) -> bool:
        """
        Processes and upserts a single batch under semaphore throttling.
        """
        async with self.semaphore:
            try:
                ids = [item["id"] for item in batch]
                texts = [item["text"] for item in batch]
                metadatas = [item["metadata"] for item in batch]

                # Fetch embeddings (using cached/mock/langchain calls)
                vectors = await self.embeddings_service.embed_texts(texts)

                # Store in target database
                success = await self.vector_store.upsert(
                    ids=ids, vectors=vectors, metadatas=metadatas, texts=texts
                )
                return success
            except Exception:
                logger.error("Batch processing failed")
                return False
