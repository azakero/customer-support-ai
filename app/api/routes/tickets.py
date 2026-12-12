from sqlalchemy.orm import Session
from app.api.dependencies import get_db
from fastapi import APIRouter, Depends, status
from app.services.rag_service import answer_query
from app.schemas.rag import RAGRequest, RAGResponse
from app.services.vector_search import upsert_ticket
from app.services.vector_search import delete_ticket
from app.ai.embeddings.model import generate_embedding
from app.schemas.ticket import TicketCreate, TicketResponse, TicketUpdate, TicketSearchRequest, TicketSearchResponse
from app.services.ticket_service import create_ticket, get_all_tickets, get_ticket_or_404, search_similar_tickets

router = APIRouter(prefix = '/tickets', tags = ['Tickets'])

@router.post('', response_model = TicketResponse, status_code = status.HTTP_201_CREATED)
def create_new_ticket(ticket: TicketCreate, db: Session = Depends(get_db)):
    return create_ticket(db, ticket)

@router.get('', response_model = list[TicketResponse])
def get_tickets(db: Session = Depends(get_db)):
    return get_all_tickets(db)

@router.get('/{ticket_id}', response_model = TicketResponse)
def get_ticket_by_id(ticket_id: int, db: Session = Depends(get_db)):
    return get_ticket_or_404(db, ticket_id)

@router.delete('/{ticket_id}', status_code = status.HTTP_204_NO_CONTENT)
def delete_ticket_endpoint(ticket_id: int, db: Session = Depends(get_db)):
    ticket = get_ticket_or_404(db, ticket_id)

    db.delete(ticket)
    db.commit()

    delete_ticket(ticket_id)

@router.put('/{ticket_id}', response_model = TicketResponse)
def update_ticket(ticket_id: int, ticket_data: TicketUpdate, db: Session = Depends(get_db)):
    ticket = get_ticket_or_404(db, ticket_id)

    ticket.text = ticket_data.text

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

@router.post('/search', response_model = TicketSearchResponse)
def search_tickets_endpoint(search_data: TicketSearchRequest):
    results = search_similar_tickets(
        query = search_data.query,
        top_k = search_data.top_k,
    )

    formatted_results = []

    for match in results['matches']:
        metadata = match['metadata']

        formatted_results.append({
            'ticket_id' : metadata['ticket_id'],
            'score'     : match['score'],
            'text'      : metadata['text'],
            'intent'    : metadata.get('intent'),
            'sentiment' : metadata.get('sentiment'),
            'priority'  : metadata.get('priority'),
        })

    return {
        'query'     : search_data.query,
        'results'   : formatted_results,
    }

@router.post('/ask', response_model = RAGResponse)
def ask_question(request: RAGRequest):
    result = answer_query(query = request.query, top_k = request.top_k)

    return {
        'query'     : request.query,
        'answer'    : result['answer'],
        'sources'   : result['sources'],
    }
