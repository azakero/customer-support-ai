import secrets

from collections.abc import Generator
from fastapi import Header, HTTPException, status
from sqlalchemy.orm import Session
from app.core.config import settings
from app.database.session import SessionLocal


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Require ``X-API-Key`` when ``API_KEY`` is configured.

    Leaving ``API_KEY`` empty keeps local development frictionless. Production
    startup is rejected by :class:`Settings` if the key is missing.
    """
    if not settings.api_key:
        return

    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def get_db() -> Generator[Session, None, None]:
    """Yield one SQLAlchemy session per request and close it afterwards.

    Example usage in a route: ``db: Session = Depends(get_db)``. The caller
    never constructs or closes the session manually.
    """
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()