"""Delete every vector from the configured Pinecone index.

Needed once whenever ``EMBEDDING_MODEL`` / ``EMBEDDING_DIMENSION`` changes:
old vectors are mathematically incompatible with new query embeddings. Then
re-index from Postgres with ``python -m scripts.backfill_vectors`` (or recreate
tickets through the API, which indexes them automatically).

Usage:

    uv run python -m scripts.reset_vector_index --yes
"""

import argparse

from app.core.config import settings
from app.services.pinecone import get_index
from app.services.vector_search import namespace_kwargs


def main() -> None:
    """Delete every vector in the configured namespace after ``--yes``.

    Example output: ``Deleted all vectors from customer-support-tickets
    (dev namespace).`` Without ``--yes`` it exits with an error and deletes
    nothing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="required confirmation; deleting vectors cannot be undone",
    )
    args = parser.parse_args()

    if not args.yes:
        raise SystemExit("Refusing to delete vectors without --yes.")

    index = get_index()
    index.delete(delete_all=True, **namespace_kwargs())
    namespace = settings.pinecone_namespace.strip() or "default"
    print(f"Deleted all vectors from {settings.pinecone_index_name} ({namespace} namespace).")


if __name__ == "__main__":
    main()
