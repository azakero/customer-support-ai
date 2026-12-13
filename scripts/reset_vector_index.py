"""Delete every vector from the configured Pinecone index.

Needed once whenever ``EMBEDDING_MODEL`` / ``EMBEDDING_DIMENSION`` changes:
old vectors are mathematically incompatible with new query embeddings. Then
re-index from Postgres with ``python -m scripts.backfill_vectors`` (or recreate
tickets through the API, which indexes them automatically).

Usage:

    uv run python -m scripts.reset_vector_index --yes
"""

import argparse

from app.services.pinecone import get_index


def main() -> None:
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
    index.delete(delete_all=True)
    print("Deleted all vectors from the configured Pinecone index.")


if __name__ == "__main__":
    main()
