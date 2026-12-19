from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

RAGQuery = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=3,
        max_length=2000,
    ),
]


class RAGRequest(BaseModel):
    """Request body for ``POST /tickets/ask``.

    Example: ``{"query": "How do I report a stolen card?", "top_k": 3}``.
    """

    query: RAGQuery

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class RAGSource(BaseModel):
    """A retrieved ticket used as context, with its similarity score.

    Example: ``{"ticket_id": 8, "score": 0.632}``.
    """

    ticket_id: int
    score: float


class RAGResponse(BaseModel):
    """Response for ``POST /tickets/ask``.

    Example: ``{"query": "I was charged twice...", "answer": "We're sorry you
    see a duplicate charge...", "sources": [{"ticket_id": 8, "score": 0.632}]}``.
    """

    query: str
    answer: str
    sources: list[RAGSource]
