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
    text: TicketText

    intent_model    : AIModel = 'svc'
    sentiment_model : AIModel = 'svc'
    priority_model  : AIModel = 'svc'


class TicketResponse(BaseModel):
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
    text: TicketText

class TicketSearchRequest(BaseModel):
    query: SearchQuery

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

class TicketSearchResult(BaseModel):
    ticket_id: int
    score: float
    text: str
    intent: str | None
    sentiment: str | None
    priority: str | None

class TicketSearchResponse(BaseModel):
    query: str
    results: list[TicketSearchResult]


class TopPrediction(BaseModel):
    label: str
    confidence: float


class TicketPrediction(BaseModel):
    label: str
    confidence: float
    top_predictions: list[TopPrediction]


class TicketAnalysisRequest(BaseModel):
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
    text        : str

    intent      : TicketPrediction
    sentiment   : TicketPrediction
    priority    : TicketPrediction

    similar_tickets : list[TicketSearchResult]

    answer      : str
    sources     : list[RAGSource]