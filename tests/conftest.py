"""Shared pytest fixtures.

The tests are intentionally self-contained: they use an in-memory SQLite
database and mock every external dependency (Pinecone, Ollama, the ML
models), so `pytest` runs fast and needs no API keys or services.
"""

import os

# Set safe defaults before importing the app so tests work even without .env.
os.environ.setdefault("APP_NAME", "Customer Support AI Test")
os.environ.setdefault("APP_VERSION", "0.0.0-test")
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("DEBUG", "False")
os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("PINECONE_API_KEY", "test-pinecone-key")
os.environ.setdefault("PINECONE_INDEX_NAME", "test-index")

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
