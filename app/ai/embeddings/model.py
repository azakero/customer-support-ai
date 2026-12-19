"""Generate text embeddings with Pinecone's hosted inference API.

The API is deployed on a 512 MB free instance, which cannot hold PyTorch, a
sentence-transformers model and the scikit-learn classifiers at the same time.
Pinecone's Starter plan includes a monthly embedding quota, so the model runs
remotely instead of in-process.

Indexing and searching must use the same model and dimension. Changing
``EMBEDDING_MODEL`` or ``EMBEDDING_DIMENSION`` requires re-indexing every
ticket, and the dimension must match the Pinecone index.
"""

from app.core.config import settings
from app.services.pinecone import get_client

VALID_INPUT_TYPES = {"passage", "query"}


def generate_embedding(text: str, input_type: str = "passage") -> list[float]:
    """Embed one piece of text.

    ``input_type="passage"`` is used when storing a ticket;
    ``input_type="query"`` is used when searching, because many hosted models
    embed the two sides asymmetrically.

    Example: ``generate_embedding("My card was stolen", input_type="query")``
    -> a list of 384 floats such as ``[0.0123, -0.0456, ...]``. The vector is
    only meaningful for cosine similarity against vectors from the same model.
    """
    if input_type not in VALID_INPUT_TYPES:
        raise ValueError(
            f"Unsupported input_type {input_type!r}. "
            f"Choose one of: {', '.join(sorted(VALID_INPUT_TYPES))}."
        )

    response = get_client().inference.embed(
        model=settings.embedding_model,
        inputs=[text],
        parameters={
            "input_type": input_type,
            "dimension": settings.embedding_dimension,
        },
    )

    return response.data[0].values
