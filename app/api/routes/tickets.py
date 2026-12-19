"""Ticket CRUD, semantic search, RAG, and unified analysis endpoints.

All routes are mounted under ``/tickets``. Write routes (create, update,
delete) require ``X-API-Key`` when ``API_KEY`` is configured; read and AI
routes are public for the read-only demo frontend.
"""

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
    """Create a ticket: classify, save to Postgres, embed and upsert to Pinecone.

    Example body: ``{"text": "My card was stolen yesterday"}``.
    Example response (201): ``{"id": 16, "text": "...", "intent":
    "lost_or_stolen_card", "intent_confidence": 0.64, "sentiment": "negative",
    "sentiment_confidence": 0.72, "priority": "high", "priority_confidence":
    0.99, "created_at": "2026-12-19T17:00:00"}``.
    """
    return create_ticket(db, ticket)

@router.get('', response_model = list[TicketResponse])
def get_tickets(db: Session = Depends(get_db)):
    """List every stored ticket, newest first.

    Example response: ``[{"id": 33, "text": "...", "intent": "...",
    "intent_confidence": 0.9, ...}, ...]``. There is no pagination yet.
    """
    return get_all_tickets(db)

@router.get('/{ticket_id}', response_model = TicketResponse)
def get_ticket_by_id(ticket_id: int, db: Session = Depends(get_db)):
    """Fetch one stored ticket with its saved predictions.

    Example response: ``{"id": 8, "text": "Why was I charged twice...",
    "intent": "transaction_charged_twice", "sentiment": "neutral", ...}``.
    Returns 404 when the id does not exist.
    """
    return get_ticket_or_404(db, ticket_id)

@router.delete(
    '/{ticket_id}',
    status_code = status.HTTP_204_NO_CONTENT,
    dependencies = [Depends(require_api_key)],
)
def delete_ticket_endpoint(ticket_id: int, db: Session = Depends(get_db)):
    """Delete a ticket from Postgres and its vector from Pinecone.

    Example: ``DELETE /tickets/16`` -> HTTP 204 with an empty body; HTTP 404
    if the ticket is missing; HTTP 401 without a valid ``X-API-Key``.
    """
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
    """Replace a ticket's text, re-run the classifiers, and re-index it.

    Example body: ``{"text": "My card still hasn't arrived"}``.
    Example response: the updated ``TicketResponse`` with fresh intent,
    sentiment, and priority values and confidences.
    """
    ticket = get_ticket_or_404(db, ticket_id)

    return update_ticket(db, ticket, ticket_data)

@router.post('/search', response_model = TicketSearchResponse)
def search_tickets_endpoint(search_data: TicketSearchRequest):
    """Semantic search over indexed tickets (stateless, public).

    Example body: ``{"query": "charged twice", "top_k": 3}``.
    Example response: ``{"query": "charged twice", "results": [{"ticket_id":
    8, "score": 0.632, "text": "Why was I charged twice...", "intent":
    "transaction_charged_twice", "sentiment": "neutral", "priority": "low"}]}``.
    Only matches at or above ``PINECONE_SIMILARITY_THRESHOLD`` are returned.
    """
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
    """Analyze a message in one stateless request (nothing is saved).

    Runs the three classifiers, retrieves similar tickets once, and uses the
    same matches as context for RAG. Example body: ``{"text": "My card was
    stolen while traveling", "top_k": 3}``. Example response: ``{"text": "...",
    "intent": {"label": "lost_or_stolen_card", "confidence": 0.81, ...},
    "sentiment": {...}, "priority": {...}, "similar_tickets": [...],
    "answer": "...", "sources": [{"ticket_id": 16, "score": 0.458}]}``.
    """
    return analyze_ticket(
        text = request.text,
        top_k = request.top_k,
        intent_model = request.intent_model,
        sentiment_model = request.sentiment_model,
        priority_model = request.priority_model,
    )

@router.post('/ask', response_model = RAGResponse)
def ask_question(request: RAGRequest):
    """Answer a question from retrieved ticket context (stateless, public).

    Example body: ``{"query": "I was charged twice for one purchase",
    "top_k": 3}``. Example response: ``{"query": "...", "answer": "We're sorry
    you see a duplicate charge...", "sources": [{"ticket_id": 8, "score":
    0.632}, ...]}``. With no match above the threshold the answer is the
    fixed "I do not have enough information..." fallback and sources is [].
    """
    result = answer_query(query = request.query, top_k = request.top_k)

    return {
        'query'     : request.query,
        'answer'    : result['answer'],
        'sources'   : result['sources'],
    }
