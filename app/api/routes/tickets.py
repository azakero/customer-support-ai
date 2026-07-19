from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session
from app.api.dependencies import get_db
from app.schemas.ticket import TicketCreate, TicketResponse, TicketUpdate
from app.services.ticket_service import create_ticket, get_all_tickets, get_ticket_or_404 

router = APIRouter(
    prefix="/tickets",
    tags=["Tickets"],
)

@router.post('', response_model = TicketResponse, status_code = 201)
def create_new_ticket(ticket: TicketCreate, db: Session = Depends(get_db)):
    return create_ticket(db, ticket)

@router.get('', response_model = list[TicketResponse])
def get_tickets(db: Session = Depends(get_db)):
    return get_all_tickets(db)

@router.get('/{ticket_id}', response_model = TicketResponse)
def get_ticket_by_id(ticket_id: int, db: Session = Depends(get_db)):
    return get_ticket_or_404(db, ticket_id)

@router.delete('/{ticket_id}', status_code = status.HTTP_204_NO_CONTENT)
def delete_ticket(ticket_id: int, db: Session = Depends(get_db)):
    ticket = get_ticket_or_404(db, ticket_id)

    db.delete(ticket)
    db.commit()

@router.put('/{ticket_id}', response_model = TicketResponse)
def update_ticket(ticket_id: int, ticket_data: TicketUpdate, db: Session = Depends(get_db)):
    ticket = get_ticket_or_404(
        db,
        ticket_id,
    )

    ticket.customer_message = ticket_data.customer_message

    db.commit()
    db.refresh(ticket)

    return ticket