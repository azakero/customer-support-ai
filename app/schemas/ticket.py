from datetime import datetime
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.core.config import settings
from app.schemas.rag import RAGSource

TicketText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=5,
        max_length=2000,
    ),
]

SearchQuery = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=3,
        max_length=2000,
    ),
]

# The transformer option is local-only: the production image excludes PyTorch,
# so advertising it there would just produce validation errors. The enum is
# built at import time from APP_ENV, which also keeps it out of the OpenAPI docs.
AIModel = (
    Literal['svc', 'logistic', 'transformer']
    if settings.transformer_models_enabled
    else Literal['svc', 'logistic']
)
PriorityModel = Literal['svc', 'logistic']

class TicketCreate(BaseModel):
    """Request body for ``POST /tickets``.

    Example: ``{"text": "My card was stolen yesterday", "intent_model": "svc",
    "sentiment_model": "svc", "priority_model": "svc"}``.
    """

    text: TicketText

    intent_model    : AIModel = 'svc'
    sentiment_model : AIModel = 'svc'
    priority_model  : AIModel = 'svc'


class TicketResponse(BaseModel):
    """A stored ticket with its saved predictions.

    Example: ``{"id": 16, "text": "My card was stolen yesterday", "intent":
    "lost_or_stolen_card", "intent_confidence": 0.85, "sentiment": "negative",
    "sentiment_confidence": 0.78, "priority": "high", "priority_confidence":
    0.99, "created_at": "2026-12-19T17:00:00"}``.
    """

    id                      : int
    text                    : str

    intent                  : str | None
    intent_confidence       : float | None

    sentiment               : str | None
    sentiment_confidence    : float | None

    priority                : str | None
    priority_confidence     : float | None

    created_at              : datetime

    model_config = ConfigDict(from_attributes=True)

class TicketUpdate(BaseModel):
    """Request body for ``PUT /tickets/{id}``; replaces the ticket text.

    Example: ``{"text": "My card still hasn't arrived"}``.
    """

    text: TicketText

class TicketSearchRequest(BaseModel):
    """Request body for ``POST /tickets/search``.

    Example: ``{"query": "charged twice", "top_k": 3}``. ``top_k`` is 1..20.
    """

    query: SearchQuery

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

class TicketSearchResult(BaseModel):
    """One semantic-search match: a ticket plus its similarity score.

    Example: ``{"ticket_id": 8, "score": 0.632, "text": "Why was I charged
    twice...", "intent": "transaction_charged_twice", "sentiment": "neutral",
    "priority": "low"}``.
    """

    ticket_id: int
    score: float
    text: str
    intent: str | None
    sentiment: str | None
    priority: str | None

class TicketSearchResponse(BaseModel):
    """Response for ``POST /tickets/search``.

    Example: ``{"query": "charged twice", "results": [{"ticket_id": 8,
    "score": 0.632, ...}]}``; ``results`` can be empty when nothing passes the
    similarity threshold.
    """

    query: str
    results: list[TicketSearchResult]


class TopPrediction(BaseModel):
    """One ranked label alternative in an analysis result (label + confidence)."""

    label: str
    confidence: float


class TicketPrediction(BaseModel):
    """Prediction block used by ``POST /tickets/analyze``.

    Example: ``{"label": "lost_or_stolen_card", "confidence": 0.64,
    "top_predictions": [{"label": "lost_or_stolen_card", "confidence": 0.64},
    {"label": "lost_or_stolen_phone", "confidence": 0.27}]}``.
    """

    label: str
    confidence: float
    top_predictions: list[TopPrediction]


class TicketAnalysisRequest(BaseModel):
    """Request body for ``POST /tickets/analyze`` (stateless preview).

    Example: ``{"text": "My card was stolen while traveling", "top_k": 3,
    "intent_model": "svc", "sentiment_model": "svc", "priority_model": "svc"}``.
    """

    text: TicketText

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    intent_model    : AIModel = 'svc'
    sentiment_model : AIModel = 'svc'
    priority_model  : PriorityModel = 'svc'


class TicketAnalysisResponse(BaseModel):
    """Response for ``POST /tickets/analyze``: predictions, matches, and RAG.

    Example: ``{"text": "My card was stolen...", "intent": {"label":
    "lost_or_stolen_card", ...}, "sentiment": {...}, "priority": {...},
    "similar_tickets": [{"ticket_id": 16, "score": 0.458, ...}], "answer":
    "Contact support immediately...", "sources": [{"ticket_id": 16, "score":
    0.458}]}``. Nothing is saved to Postgres or Pinecone.
    """

    text        : str

    intent      : TicketPrediction
    sentiment   : TicketPrediction
    priority    : TicketPrediction

    similar_tickets : list[TicketSearchResult]

    answer      : str
    sources     : list[RAGSource]