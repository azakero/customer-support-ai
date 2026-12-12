from datetime import datetime
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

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

AIModel = Literal['svc', 'logistic', 'transformer']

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