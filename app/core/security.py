import secrets

from fastapi import Header, HTTPException, status

from app.core.config import settings


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Shared-key reference auth; metadata filters are not authorization."""
    if settings.APP_ENV in {"development", "test"}:
        return
    if not settings.API_KEY:
        raise HTTPException(status_code=503, detail="API authentication is not configured.")
    if not secrets.compare_digest((x_api_key or "").encode(), settings.API_KEY.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key."
        )
