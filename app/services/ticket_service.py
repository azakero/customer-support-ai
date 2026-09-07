from sqlalchemy import select
from sqlalchemy.orm import Session
from app.core.config import settings
from fastapi import HTTPException, status
from app.schemas.ticket import TicketCreate
from app.database.models.ticket import Ticket
from app.ai.intent.predict import predict_intent
from app.ai.priority.predict import predict_priority
from app.ai.embeddings.model import generate_embedding
from app.ai.sentiment.predict import predict_sentiment
from app.ai.embeddings.model import generate_embedding
from app.services.vector_search import upsert_ticket, search_tickets

def create_ticket(db: Session, ticket_data: TicketCreate) -> Ticket:
    intent_result       = predict_intent(ticket_data.text, model=ticket_data.intent_model)
    sentiment_result    = predict_sentiment(ticket_data.text,model=ticket_data.sentiment_model)
    priority_result     = predict_priority(ticket_data.text, model=ticket_data.priority_model)

    ticket = Ticket(
        text                    = ticket_data.text,

        intent                  = intent_result['intent'],
        intent_confidence       = intent_result['confidence'],

        sentiment               = sentiment_result['sentiment'],
        sentiment_confidence    = sentiment_result['confidence'],

        priority                = priority_result['priority'],
        priority_confidence     = priority_result['confidence'],
    )

    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    embedding = generate_embedding(ticket.text)

    upsert_ticket(
        ticket_id=ticket.id,
        embedding=embedding,
        text=ticket.text,
        intent=ticket.intent,
        sentiment=ticket.sentiment,
        priority=ticket.priority,
    )

    return ticket

def get_all_tickets(db: Session) -> list[Ticket]:
    statement = select(Ticket).order_by(Ticket.created_at.desc())

    result = db.execute(statement)

    return result.scalars().all()

def get_ticket(db: Session, ticket_id: int) -> Ticket | None:
    statement = select(Ticket).where(Ticket.id == ticket_id)

    result = db.execute(statement)

    return result.scalar_one_or_none()

def get_ticket_or_404(db: Session, ticket_id: int) -> Ticket:
    ticket = get_ticket(db, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code = status.HTTP_404_NOT_FOUND, 
            detail = 'Ticket not found'
        )

    return ticket

def search_similar_tickets(query: str, top_k: int):
    embedding = generate_embedding(query)

    results = search_tickets(embedding = embedding, top_k = top_k)

    results['matches'] = [
        match
        for match in results['matches']
        if match['score'] >= settings.pinecone_similarity_threshold
    ]

    return results