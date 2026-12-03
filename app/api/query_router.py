from fastapi import APIRouter, Depends, HTTPException

from app.core.errors import ProviderError
from app.core.logging import logger
from app.core.security import require_api_key
from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag_service import RAGService
from app.services.vector_stores.base import VectorStoreError

router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
async def query_rag(payload: QueryRequest):
    """Retrieve sources and return an extractive or configured provider answer."""
    try:
        return await RAGService().answer_query(
            query=payload.query, filter_dict=payload.filter_dict, top_k=payload.top_k
        )
    except ProviderError:
        raise HTTPException(status_code=503, detail="Model provider is unavailable.") from None
    except VectorStoreError:
        raise HTTPException(status_code=503, detail="Document storage is unavailable.") from None
    except Exception:
        logger.error("Query processing failed")
        raise HTTPException(status_code=500, detail="Internal server error") from None
