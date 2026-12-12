from datetime import UTC, datetime
from app.database.base import Base
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import DateTime, Float, Integer, String, Text

class Ticket(Base):
    __tablename__ = 'tickets'

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True,
    )

    text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    intent: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    intent_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    sentiment: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
    )

    sentiment_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    priority: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
    )

    priority_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(UTC).replace(tzinfo=None),
        nullable=False,
    )