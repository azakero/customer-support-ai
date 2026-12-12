from app.ai.embeddings.model import generate_embedding
from app.services.pinecone import get_index


queries = [
    "My new card still hasn't been delivered",
    "Someone is using my stolen card",
    "I don't recognize a withdrawal from my account",
]


for query in queries:
    query_embedding = generate_embedding(query)

    results = get_index().query(
        vector=query_embedding,
        top_k=3,
        include_metadata=True,
    )

    print("=" * 60)
    print(f"Query: {query}")
    print()

    for match in results["matches"]:
        print(f"ID: {match['id']}")
        print(f"Score: {match['score']:.4f}")
        print(f"Text: {match['metadata']['text']}")
        print()