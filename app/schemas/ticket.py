from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field
from typing import Annotated

CustomerMessage = Annotated[
    str,
    Field(
        strip_whitespace=True,
        min_length=5,
        max_length=2000,
    ),
]

class TicketCreate(BaseModel):
    customer_message: CustomerMessage

class TicketResponse(BaseModel):
    id: int
    customer_message: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class TicketUpdate(BaseModel):
    customer_message: CustomerMessage