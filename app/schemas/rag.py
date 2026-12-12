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
    query: RAGQuery

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class RAGSource(BaseModel):
    ticket_id: int
    score: float


class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: list[RAGSource]
