"""Shared pytest fixtures.

The tests are intentionally self-contained: they use an in-memory SQLite
database and mock every external dependency (Pinecone, Ollama, the ML
models), so `pytest` runs fast and needs no API keys or services.
"""

import os

# Force a hermetic test environment. These are assigned (not `setdefault`)
# because real environment variables and `.env` values would otherwise leak in
# and make tests depend on local configuration (for example, a local API_KEY
# would enable auth and break write-endpoint tests).
os.environ["APP_NAME"] = "Customer Support AI Test"
os.environ["APP_VERSION"] = "0.0.0-test"
os.environ["APP_ENV"] = "test"
os.environ["DEBUG"] = "False"
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["PINECONE_API_KEY"] = "test-pinecone-key"
os.environ["PINECONE_INDEX_NAME"] = "test-index"
os.environ["PINECONE_NAMESPACE"] = ""
os.environ["EMBEDDING_MODEL"] = "llama-text-embed-v2"
os.environ["EMBEDDING_DIMENSION"] = "384"
os.environ["API_KEY"] = ""
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["GROQ_API_KEY"] = ""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_db
from app.database.base import Base
from app.main import app


@pytest.fixture()
def db_session():
    """A fresh in-memory SQLite database for every test."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )
    session = TestingSession()

    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture()
def client(db_session):
    """FastAPI test client wired to the in-memory database."""

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture()
def make_prediction():
    """Build a prediction payload matching the service contract."""

    def _make(field, value, confidence=0.9, model="svc"):
        return {
            "model": model,
            field: value,
            "confidence": confidence,
            "top_predictions": [{field: value, "confidence": confidence}],
        }

    return _make
