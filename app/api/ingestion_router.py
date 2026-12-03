from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.core.logging import logger
from app.core.security import require_api_key
from app.models.schemas import IngestResponse, IngestTextRequest
from app.services.ingestor.async_ingestor import AsyncIngestor
from app.services.vector_stores.base import VectorStoreError

router = APIRouter(prefix="/ingestion", tags=["ingestion"])
MAX_UPLOAD_BYTES = 2_000_000


@router.post("/text", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
async def ingest_text(payload: IngestTextRequest):
    """Ingest text through masking, parsing, chunking, embedding, and storage."""
    try:
        return await AsyncIngestor().ingest_document(payload.text, payload.source_name)
    except VectorStoreError:
        raise HTTPException(status_code=503, detail="Document storage is unavailable.") from None
    except Exception:
        logger.error("Text ingestion failed")
        raise HTTPException(status_code=500, detail="Internal server error") from None


@router.post("/file", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
async def ingest_file(file: UploadFile = File(...)):
    """Read bounded UTF-8 text/Markdown; also set a total request limit at the proxy."""
    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds the 2 MB limit.")
        text_content = content.decode("utf-8")
        if not text_content.strip():
            raise HTTPException(status_code=422, detail="File must contain non-whitespace text.")
        source_name = file.filename or "uploaded-document.txt"
        if len(source_name) > 512:
            raise HTTPException(status_code=422, detail="Filename exceeds 512 characters.")
        return await AsyncIngestor().ingest_document(text_content, source_name)
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400, detail="File must be UTF-8 text or Markdown."
        ) from None
    except HTTPException:
        raise
    except VectorStoreError:
        raise HTTPException(status_code=503, detail="Document storage is unavailable.") from None
    except Exception:
        logger.error("File ingestion failed")
        raise HTTPException(status_code=500, detail="Internal server error") from None
    finally:
        await file.close()
