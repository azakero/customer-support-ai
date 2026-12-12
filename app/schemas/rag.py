from pydantic import BaseModel, Field

class RAGRequest(BaseModel):
    query: str = Field(
        strip_whitespace=True,
        min_length=3,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class RAGSource(BaseModel):
    ticket_id   : int
    score       : float


class RAGResponse(BaseModel):
    query       : str
    answer      : str
    sources     : list[RAGSource]