"""FastAPI application entry point.

Creates the app, enables CORS for the allowed frontend origins, registers the
feature routers (tickets, intent, sentiment, priority), and exposes simple
root/health endpoints. Example: ``GET /health`` -> ``{"status": "healthy"}``.
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.ai.errors import ModelUnavailableError
from app.core.config import settings
from app.api.routes.tickets import router as ticket_router
from app.api.routes.intent import router as intent_router
from app.api.routes.sentiment import router as sentiment_router
from app.api.routes.priority import router as priority_router

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ticket_router)
app.include_router(intent_router)
app.include_router(sentiment_router)
app.include_router(priority_router)


@app.exception_handler(ModelUnavailableError)
def model_unavailable_handler(
    request: Request,
    exc: ModelUnavailableError,
) -> JSONResponse:
    """Turn "optional transformer not installed" into a clean HTTP 503.

    Example response: ``{"detail": "Transformer models are not installed..."}``
    instead of an unhandled 500 traceback.
    """
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)},
    )


@app.get("/")
def root():
    """Small landing payload for browsers hitting the API root.

    Example: ``{"message": "Customer Support AI API", "version": "0.1.0",
    "docs": "/docs"}``.
    """
    return {
        "message": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """Liveness probe used by Docker, Render, and local smoke tests.

    Example response: ``{"status": "healthy"}``.
    """
    return {
        "status": "healthy",
    }