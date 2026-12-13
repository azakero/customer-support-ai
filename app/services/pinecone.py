from functools import lru_cache

from pinecone import Pinecone

from app.core.config import settings


@lru_cache(maxsize=1)
def get_client() -> Pinecone:
    """Return the Pinecone client, creating it on first use.

    Creating a client is cheap, but it belongs behind a cache so the
    embedding service and the index share one object.
    """
    return Pinecone(
        api_key=settings.pinecone_api_key,
    )


@lru_cache(maxsize=1)
def get_index():
    """Return the Pinecone index, creating it on first use.

    Pinecone resolves an index's host with a network request when the
    client is created. Doing that at import time makes the whole API fail
    to start whenever Pinecone is unreachable; loading it lazily keeps
    startup independent of external services.
    """
    return get_client().Index(
        settings.pinecone_index_name,
    )
