from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health_router import router as health_router
from app.api.ingestion_router import router as ingestion_router
from app.api.query_router import router as query_router
from app.core.config import settings
from app.core.logging import logger, setup_logging
from app.services.embeddings import close_embeddings_service, get_embeddings_service
from app.services.vector_stores.factory import close_vector_store, get_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.APP_ENV)
    logger.info("Starting RAG API")
    get_embeddings_service()  # Requested provider must be available; no silent fallback.
    store = get_vector_store()
    if settings.VECTOR_DB_TYPE == "pgvector":
        await store._init_db()
    try:
        yield
    finally:
        await close_embeddings_service()
        await close_vector_store()


app = FastAPI(
    title=settings.APP_NAME,
    description="Document ingestion, source retrieval and explicit local/provider generation.",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip() for origin in settings.CORS_ALLOWED_ORIGINS.split(",") if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)
app.include_router(ingestion_router, prefix="/api")
app.include_router(query_router, prefix="/api")
app.include_router(health_router, prefix="/api")


@app.get("/")
async def root():
    return {"message": "Enterprise RAG Reference API", "documentation": "/docs"}
