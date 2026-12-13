from sqlalchemy.orm import Session
from app.api.dependencies import get_db, require_api_key
from fastapi import APIRouter, Depends, status
from app.services.rag_service import answer_query
from app.schemas.rag import RAGRequest, RAGResponse
from app.services.analysis_service import analyze_ticket
from app.services.vector_search import delete_ticket
from app.schemas.ticket import TicketAnalysisRequest, TicketAnalysisResponse, TicketCreate, TicketResponse, TicketUpdate, TicketSearchRequest, TicketSearchResponse
from app.services.ticket_service import create_ticket, get_all_tickets, get_ticket_or_404, search_similar_tickets, update_ticket

router = APIRouter(prefix = '/tickets', tags = ['Tickets'])

@router.post(
    '',
    response_model = TicketResponse,
    status_code = status.HTTP_201_CREATED,
    dependencies = [Depends(require_api_key)],
)
def create_new_ticket(ticket: TicketCreate, db: Session = Depends(get_db)):
    return create_ticket(db, ticket)

@router.get('', response_model = list[TicketResponse])
def get_tickets(db: Session = Depends(get_db)):
    return get_all_tickets(db)

@router.get('/{ticket_id}', response_model = TicketResponse)
def get_ticket_by_id(ticket_id: int, db: Session = Depends(get_db)):
    return get_ticket_or_404(db, ticket_id)

@router.delete(
    '/{ticket_id}',
    status_code = status.HTTP_204_NO_CONTENT,
    dependencies = [Depends(require_api_key)],
)
def delete_ticket_endpoint(ticket_id: int, db: Session = Depends(get_db)):
    ticket = get_ticket_or_404(db, ticket_id)

    db.delete(ticket)
    db.commit()

    delete_ticket(ticket_id)

@router.put(
    '/{ticket_id}',
    response_model = TicketResponse,
    dependencies = [Depends(require_api_key)],
)
def update_ticket_endpoint(ticket_id: int, ticket_data: TicketUpdate, db: Session = Depends(get_db)):
    ticket = get_ticket_or_404(db, ticket_id)

    return update_ticket(db, ticket, ticket_data)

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

@router.post('/analyze', response_model = TicketAnalysisResponse)
def analyze_ticket_endpoint(request: TicketAnalysisRequest):
    return analyze_ticket(
        text = request.text,
        top_k = request.top_k,
        intent_model = request.intent_model,
        sentiment_model = request.sentiment_model,
        priority_model = request.priority_model,
    )

@router.post('/ask', response_model = RAGResponse)
def ask_question(request: RAGRequest):
    result = answer_query(query = request.query, top_k = request.top_k)

    return {
        'query'     : request.query,
        'answer'    : result['answer'],
        'sources'   : result['sources'],
    }
