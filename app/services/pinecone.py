from pinecone import Pinecone
from app.core.config import settings

pinecone = Pinecone(
    api_key=settings.pinecone_api_key,
)

index = pinecone.Index(
    settings.pinecone_index_name,
)