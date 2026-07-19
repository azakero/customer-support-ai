from sqlalchemy.orm import Session
from app.database.models.ticket import Ticket
from app.schemas.ticket import TicketCreate
from sqlalchemy import select
from fastapi import HTTPException, status

def create_ticket(db: Session, ticket_data: TicketCreate) -> Ticket:
    ticket = Ticket(customer_message=ticket_data.customer_message)

    db.add(ticket)
    db.commit()
    db.refresh(ticket)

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
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Ticket not found.')

    return ticket