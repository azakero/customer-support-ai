from app.services.pinecone import get_index

def upsert_ticket(
    ticket_id: int,
    embedding: list[float],
    text: str,
    intent: str | None,
    sentiment: str | None,
    priority: str | None,
):
    metadata = {
        'ticket_id' : ticket_id,
        'text'      : text,
    }

    if intent is not None:
        metadata['intent'] = intent

    if sentiment is not None:
        metadata['sentiment'] = sentiment

    if priority is not None:
        metadata['priority'] = priority

    get_index().upsert(
        vectors=[
            {
                'id'        : f'ticket-{ticket_id}',
                'values'    : embedding,
                'metadata'  : metadata,
            }
        ]
    )

def delete_ticket(ticket_id: int):
    get_index().delete(ids=[f'ticket-{ticket_id}'])

def search_tickets(embedding: list[float], top_k: int):
    return get_index().query(
        vector=embedding,
        top_k=top_k,
        include_metadata=True,
    )