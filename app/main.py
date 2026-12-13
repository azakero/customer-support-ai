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
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)},
    )


@app.get("/")
def root():
    return {
        "message": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
    }