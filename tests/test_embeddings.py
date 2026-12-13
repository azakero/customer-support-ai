"""Embedding generation is delegated to Pinecone's hosted inference API."""

from types import SimpleNamespace

import pytest

from app.ai.embeddings import model as embedding_model
from app.core.config import settings
from app.services import ticket_service


class FakeInference:
    def __init__(self):
        self.calls = []

    def embed(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(values=[0.1, 0.2])])


def test_generate_embedding_uses_hosted_model(monkeypatch):
    fake = FakeInference()
    monkeypatch.setattr(
        embedding_model,
        "get_client",
        lambda: SimpleNamespace(inference=fake),
    )
    monkeypatch.setattr(settings, "embedding_model", "llama-text-embed-v2")
    monkeypatch.setattr(settings, "embedding_dimension", 384)

    result = embedding_model.generate_embedding("My card was stolen")

    assert result == [0.1, 0.2]
    assert fake.calls == [
        {
            "model": "llama-text-embed-v2",
            "inputs": ["My card was stolen"],
            "parameters": {"input_type": "passage", "dimension": 384},
        }
    ]


def test_generate_embedding_accepts_query_input_type(monkeypatch):
    fake = FakeInference()
    monkeypatch.setattr(
        embedding_model,
        "get_client",
        lambda: SimpleNamespace(inference=fake),
    )

    embedding_model.generate_embedding("stolen card", input_type="query")

    assert fake.calls[0]["parameters"]["input_type"] == "query"


def test_generate_embedding_rejects_unknown_input_type():
    with pytest.raises(ValueError, match="input_type"):
        embedding_model.generate_embedding("hello", input_type="document")


def test_search_similar_tickets_embeds_as_query(monkeypatch):
    calls = []

    def fake_generate(text, input_type="passage"):
        calls.append((text, input_type))
        return [0.1]

    monkeypatch.setattr(ticket_service, "generate_embedding", fake_generate)
    monkeypatch.setattr(
        ticket_service,
        "search_tickets",
        lambda embedding, top_k: {"matches": []},
    )

    ticket_service.search_similar_tickets("stolen card", top_k=3)

    assert calls == [("stolen card", "query")]
