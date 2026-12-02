from fastapi import APIRouter, Response

from app.core.config import settings
from app.services.vector_stores.factory import get_vector_store

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def liveness():
    return {"status": "alive"}


@router.get("/ready")
async def readiness(response: Response):
    result = await health_check()
    if not result["vector_db_connected"]:
        response.status_code = 503
    return result


@router.get("")
async def health_check():
    """Compatibility status endpoint; use /ready for dependency-sensitive probes."""
    try:
        db_connected = await get_vector_store().verify_connectivity()
    except Exception:
        db_connected = False
    return {
        "status": "healthy" if db_connected else "degraded",
        "vector_db_type": settings.VECTOR_DB_TYPE,
        "vector_db_connected": db_connected,
        "app_name": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "generation_provider": settings.GENERATION_PROVIDER,
    }
