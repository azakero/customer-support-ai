"""Backfill the Pinecone index from tickets stored in PostgreSQL.

Usage (from the project root):

    uv run python -m scripts.backfill_vectors

This is idempotent: each ticket is upserted with the stable ID
``ticket-<id>``, so running it again simply overwrites the same vectors.
Use it to rebuild the index after a fresh clone, a model change, or any
time the database and vector store drift apart.
"""

from sqlalchemy import select

from app.ai.embeddings.model import generate_embedding
from app.database.models.ticket import Ticket
from app.database.session import SessionLocal
from app.services.vector_search import upsert_ticket


def main() -> None:
    """Embed every Postgres ticket and upsert it into the active namespace.

    Example output: ``[1/30] ticket-4 indexed`` ... ``Done. indexed=30
    failed=0``. Per-ticket failures are reported and do not stop the run.
    """
    db = SessionLocal()

    try:
        tickets = db.scalars(select(Ticket).order_by(Ticket.id)).all()
        total = len(tickets)

        print(f"Found {total} ticket(s) in the database.")

        if total == 0:
            print("Nothing to index. Create a ticket first.")
            return

        indexed = 0
        failed = 0

        for ticket in tickets:
            try:
                upsert_ticket(
                    ticket_id=ticket.id,
                    embedding=generate_embedding(ticket.text),
                    text=ticket.text,
                    intent=ticket.intent,
                    sentiment=ticket.sentiment,
                    priority=ticket.priority,
                )
                indexed += 1
                print(f"[{indexed + failed}/{total}] ticket-{ticket.id} indexed")
            except Exception as exc:
                failed += 1
                print(
                    f"[{indexed + failed}/{total}] ticket-{ticket.id} FAILED: "
                    f"{type(exc).__name__}: {exc}"
                )

        print(f"\nDone. indexed={indexed} failed={failed}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
