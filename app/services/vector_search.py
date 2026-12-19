"""Low-level Pinecone operations for ticket vectors.

Vectors are stored under the id ``ticket-<ticket_id>`` with metadata
``ticket_id``, ``text``, and optional ``intent``/``sentiment``/``priority``.
Operations optionally target ``PINECONE_NAMESPACE`` (dev locally, default on
the hosted deployment) so local and production vectors stay separate.
"""

from app.core.config import settings
from app.services.pinecone import get_index


def namespace_kwargs() -> dict:
    """Pinecone namespace argument; an empty setting uses the default namespace.

    Example: ``PINECONE_NAMESPACE=dev`` -> ``{"namespace": "dev"}``; empty ->
    ``{}`` so the SDK uses the index's default namespace.
    """
    namespace = settings.pinecone_namespace.strip()
    return {'namespace': namespace} if namespace else {}


def upsert_ticket(
    ticket_id: int,
    embedding: list[float],
    text: str,
    intent: str | None,
    sentiment: str | None,
    priority: str | None,
):
    """Insert or overwrite one ticket vector in Pinecone.

    Example call: ``upsert_ticket(16, [0.01, ...384 floats], "My card was
    stolen", "lost_or_stolen_card", "negative", "high")`` stores id
    ``ticket-16``. Returns None; conflicting ids overwrite in place.
    """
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
        ],
        **namespace_kwargs(),
    )

def delete_ticket(ticket_id: int):
    """Delete one ticket vector (``ticket-<id>``) from Pinecone.

    Example: ``delete_ticket(16)`` removes id ``ticket-16`` from the active
    namespace. Deleting a missing id is a no-op.
    """
    get_index().delete(
        ids=[f'ticket-{ticket_id}'],
        **namespace_kwargs(),
    )

def search_tickets(embedding: list[float], top_k: int):
    """Return the ``top_k`` nearest vectors with metadata, before thresholding.

    Example: ``search_tickets([0.01, ...384 floats], 3)`` -> ``{"matches":
    [{"id": "ticket-8", "score": 0.632, "metadata": {"ticket_id": 8, "text":
    "..."}}]}``. Scores below ``PINECONE_SIMILARITY_THRESHOLD`` are filtered
    later by ``ticket_service.search_similar_tickets``.
    """
    return get_index().query(
        vector=embedding,
        top_k=top_k,
        include_metadata=True,
        **namespace_kwargs(),
    )
