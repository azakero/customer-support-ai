"""Ticket business logic: classify, persist, and keep Pinecone in sync.

Example: creating a ticket runs intent/sentiment/priority on the text, stores
the predictions in PostgreSQL, embeds the text with Pinecone's hosted model,
and upserts the vector under ``ticket-<id>`` so search can find it.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session
from app.core.config import settings
from fastapi import HTTPException, status
from app.schemas.ticket import TicketCreate, TicketUpdate
from app.database.models.ticket import Ticket
from app.ai.intent.predict import predict_intent
from app.ai.priority.predict import predict_priority
from app.ai.embeddings.model import generate_embedding
from app.ai.sentiment.predict import predict_sentiment
from app.services.vector_search import upsert_ticket, search_tickets


def _predict_all(
    text: str,
    intent_model: str = 'svc',
    sentiment_model: str = 'svc',
    priority_model: str = 'svc',
) -> tuple[dict, dict, dict]:
    """Run all three classifiers on one message.

    Example: ``_predict_all("My card was stolen")`` returns three dicts shaped
    like ``({"intent": "lost_or_stolen_card", "confidence": 0.64,
    "top_predictions": [...]}, {"sentiment": "negative", ...}, {"priority":
    "high", ...})``.
    """
    return (
        predict_intent(text, model=intent_model),
        predict_sentiment(text, model=sentiment_model),
        predict_priority(text, model=priority_model),
    )


def _apply_predictions(
    ticket: Ticket,
    intent_result: dict,
    sentiment_result: dict,
    priority_result: dict,
) -> None:
    """Copy classifier results onto a Ticket ORM object (no commit here).

    Example: sets ``ticket.intent = "lost_or_stolen_card"``,
    ``ticket.intent_confidence = 0.64``, and likewise for sentiment/priority.
    """
    ticket.intent = intent_result['intent']
    ticket.intent_confidence = intent_result['confidence']

    ticket.sentiment = sentiment_result['sentiment']
    ticket.sentiment_confidence = sentiment_result['confidence']

    ticket.priority = priority_result['priority']
    ticket.priority_confidence = priority_result['confidence']


def _index_ticket(ticket: Ticket) -> None:
    """Embed one saved ticket and upsert it into Pinecone as ``ticket-<id>``.

    Example: ``ticket-16`` with metadata ``{"ticket_id": 16, "text": "...",
    "intent": "...", "sentiment": "...", "priority": "..."}``. Returns None.
    """
    upsert_ticket(
        ticket_id=ticket.id,
        embedding=generate_embedding(ticket.text),
        text=ticket.text,
        intent=ticket.intent,
        sentiment=ticket.sentiment,
        priority=ticket.priority,
    )


def create_ticket(db: Session, ticket_data: TicketCreate) -> Ticket:
    """Create, classify, store, and index a new ticket.

    Example: ``create_ticket(db, TicketCreate(text="My card was stolen"))``
    returns a Ticket with ``id``, ``intent="lost_or_stolen_card"``,
    ``sentiment="negative"``, ``priority="high"``, confidences, and
    ``created_at``. The row is committed before the Pinecone upsert runs.
    """
    intent_result, sentiment_result, priority_result = _predict_all(
        ticket_data.text,
        intent_model=ticket_data.intent_model,
        sentiment_model=ticket_data.sentiment_model,
        priority_model=ticket_data.priority_model,
    )

    ticket = Ticket(
        text=ticket_data.text,
    )

    _apply_predictions(
        ticket,
        intent_result,
        sentiment_result,
        priority_result,
    )

    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    _index_ticket(ticket)

    return ticket


def update_ticket(db: Session, ticket: Ticket, ticket_data: TicketUpdate) -> Ticket:
    """Replace a ticket's text, re-run all classifiers, and re-index it.

    Example: updating ticket 16 to "My card still hasn't arrived" returns the
    same Ticket object with new intent/sentiment/priority and confidences;
    Pinecone's ``ticket-16`` vector is overwritten in place.
    """
    intent_result, sentiment_result, priority_result = _predict_all(
        ticket_data.text,
    )

    ticket.text = ticket_data.text

    _apply_predictions(
        ticket,
        intent_result,
        sentiment_result,
        priority_result,
    )

    db.commit()
    db.refresh(ticket)

    _index_ticket(ticket)

    return ticket

def get_all_tickets(db: Session) -> list[Ticket]:
    """Return every ticket ordered by creation time, newest first.

    Example: a list of 30 ``Ticket`` objects (or ``[]`` on an empty database).
    """
    statement = select(Ticket).order_by(Ticket.created_at.desc())

    result = db.execute(statement)

    return result.scalars().all()

def get_ticket(db: Session, ticket_id: int) -> Ticket | None:
    """Look up one ticket by primary key, returning None when absent.

    Example: ``get_ticket(db, 8)`` -> ``Ticket(id=8, text="Why was I charged
    twice...", ...)`` or ``None``.
    """
    statement = select(Ticket).where(Ticket.id == ticket_id)

    result = db.execute(statement)

    return result.scalar_one_or_none()

def get_ticket_or_404(db: Session, ticket_id: int) -> Ticket:
    """Return a ticket or raise HTTP 404 for the API layer.

    Example: missing id 999 raises ``HTTPException(404, "Ticket not found")``.
    """
    ticket = get_ticket(db, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code = status.HTTP_404_NOT_FOUND, 
            detail = 'Ticket not found'
        )

    return ticket

def search_similar_tickets(query: str, top_k: int):
    """Embed a search query and return Pinecone matches above the threshold.

    Example: ``search_similar_tickets("charged twice", 3)`` -> ``{"matches":
    [{"score": 0.632, "metadata": {"ticket_id": 8, "text": "...", ...}}]}``.
    The query is embedded with ``input_type="query"`` and only matches with
    ``score >= settings.pinecone_similarity_threshold`` survive.
    """
    embedding = generate_embedding(query, input_type='query')

    results = search_tickets(embedding = embedding, top_k = top_k)

    results['matches'] = [
        match
        for match in results['matches']
        if match['score'] >= settings.pinecone_similarity_threshold
    ]

    return results
