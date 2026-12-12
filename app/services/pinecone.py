from functools import lru_cache

from pinecone import Pinecone

from app.core.config import settings


@lru_cache(maxsize=1)
def get_index():
    """Return the Pinecone index, creating the client on first use.

    Pinecone resolves an index's host with a network request when the
    client is created. Doing that at import time makes the whole API fail
    to start whenever Pinecone is unreachable; loading it lazily keeps
    startup independent of external services.
    """
    pinecone = Pinecone(
        api_key=settings.pinecone_api_key,
    )

    return pinecone.Index(
        settings.pinecone_index_name,
    )
