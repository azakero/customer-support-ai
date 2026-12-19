"""Unit tests for the vector-search and RAG services.

These are mocked at the service boundary: no Pinecone calls, no Ollama calls.
"""

from types import SimpleNamespace

from app.core.config import settings
from app.services import rag_service, ticket_service, vector_search


class FakeIndex:
    def __init__(self):
        self.calls = {}

    def upsert(self, **kwargs):
        self.calls["upsert"] = kwargs

    def delete(self, **kwargs):
        self.calls["delete"] = kwargs

    def query(self, **kwargs):
        self.calls["query"] = kwargs
        return {"matches": []}


def test_upsert_ticket_builds_metadata_and_omits_none(monkeypatch):
    fake = FakeIndex()
    monkeypatch.setattr(vector_search, "get_index", lambda: fake)

    vector_search.upsert_ticket(
        ticket_id=1,
        embedding=[0.1, 0.2],
        text="My card was stolen",
        intent="lost_or_stolen_card",
        sentiment=None,
        priority=None,
    )

    vector = fake.calls["upsert"]["vectors"][0]
    assert vector["id"] == "ticket-1"
    assert vector["values"] == [0.1, 0.2]
    assert vector["metadata"] == {
        "ticket_id": 1,
        "text": "My card was stolen",
        "intent": "lost_or_stolen_card",
    }


def test_upsert_ticket_includes_optional_metadata(monkeypatch):
    fake = FakeIndex()
    monkeypatch.setattr(vector_search, "get_index", lambda: fake)

    vector_search.upsert_ticket(
        ticket_id=2,
        embedding=[0.3],
        text="Refund pending",
        intent="request_refund",
        sentiment="negative",
        priority="medium",
    )

    assert fake.calls["upsert"]["vectors"][0]["metadata"] == {
        "ticket_id": 2,
        "text": "Refund pending",
        "intent": "request_refund",
        "sentiment": "negative",
        "priority": "medium",
    }


def test_delete_ticket_uses_stable_id(monkeypatch):
    fake = FakeIndex()
    monkeypatch.setattr(vector_search, "get_index", lambda: fake)

    vector_search.delete_ticket(7)

    assert fake.calls["delete"] == {"ids": ["ticket-7"]}


def test_search_tickets_passes_query_options(monkeypatch):
    fake = FakeIndex()
    monkeypatch.setattr(vector_search, "get_index", lambda: fake)

    result = vector_search.search_tickets(embedding=[0.5], top_k=3)

    assert result == {"matches": []}
    assert fake.calls["query"] == {
        "vector": [0.5],
        "top_k": 3,
        "include_metadata": True,
    }


def test_vector_operations_pass_namespace_when_configured(monkeypatch):
    fake = FakeIndex()
    monkeypatch.setattr(vector_search, "get_index", lambda: fake)
    monkeypatch.setattr(settings, "pinecone_namespace", "dev")

    vector_search.upsert_ticket(
        ticket_id=5,
        embedding=[0.1],
        text="My card was stolen",
        intent=None,
        sentiment=None,
        priority=None,
    )
    vector_search.delete_ticket(5)
    vector_search.search_tickets(embedding=[0.2], top_k=2)

    assert fake.calls["upsert"]["namespace"] == "dev"
    assert fake.calls["delete"] == {"ids": ["ticket-5"], "namespace": "dev"}
    assert fake.calls["query"]["namespace"] == "dev"


def test_vector_operations_omit_namespace_when_blank(monkeypatch):
    fake = FakeIndex()
    monkeypatch.setattr(vector_search, "get_index", lambda: fake)
    monkeypatch.setattr(settings, "pinecone_namespace", "  ")

    vector_search.delete_ticket(3)
    vector_search.search_tickets(embedding=[0.2], top_k=2)

    assert "namespace" not in fake.calls["delete"]
    assert "namespace" not in fake.calls["query"]


def test_search_similar_tickets_filters_by_threshold(monkeypatch):
    monkeypatch.setattr(
        ticket_service,
        "generate_embedding",
        lambda query, input_type="passage": [0.1],
    )
    threshold = settings.pinecone_similarity_threshold
    monkeypatch.setattr(
        ticket_service,
        "search_tickets",
        lambda embedding, top_k: {
            "matches": [
                {"score": 0.9, "metadata": {"ticket_id": 1}},
                {"score": threshold - 0.01, "metadata": {"ticket_id": 2}},
                {"score": threshold, "metadata": {"ticket_id": 3}},
            ]
        },
    )

    result = ticket_service.search_similar_tickets("stolen card", top_k=3)

    assert [match["metadata"]["ticket_id"] for match in result["matches"]] == [1, 3]


def test_rag_build_context_formats_tickets(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "search_similar_tickets",
        lambda query, top_k: {
            "matches": [
                {"score": 0.9, "metadata": {"ticket_id": 1, "text": "Card stolen"}},
                {"score": 0.8, "metadata": {"ticket_id": 2, "text": "Refund pending"}},
            ]
        },
    )

    context, sources = rag_service.build_context("stolen card", top_k=2)

    assert context == "Ticket 1: Card stolen\nTicket 2: Refund pending"
    assert sources == [
        {"ticket_id": 1, "score": 0.9},
        {"ticket_id": 2, "score": 0.8},
    ]


def test_rag_answer_query_returns_fallback_without_sources(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "search_similar_tickets",
        lambda query, top_k: {"matches": []},
    )

    result = rag_service.answer_query("unknown question")

    assert result == {
        "answer": "I do not have enough information to answer that question.",
        "sources": [],
    }


def test_rag_answer_query_uses_retrieved_context(monkeypatch):
    sources = [{"ticket_id": 5, "score": 0.9}]
    monkeypatch.setattr(
        rag_service,
        "search_similar_tickets",
        lambda query, top_k: {
            "matches": [
                {"score": 0.9, "metadata": {"ticket_id": 5, "text": "Block your card"}},
            ]
        },
    )
    monkeypatch.setattr(
        rag_service,
        "generate_answer",
        lambda query, context: "Block your card and contact support.",
    )

    result = rag_service.answer_query("what should I do?", top_k=3)

    assert result == {
        "answer": "Block your card and contact support.",
        "sources": sources,
    }


def test_rag_generate_answer_calls_ollama(monkeypatch):
    captured = {}

    def fake_chat(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(content="Contact support to block your card.")
        )

    monkeypatch.setattr(rag_service, "chat", fake_chat)
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "qwen2.5:3b")

    answer = rag_service.generate_answer(
        query="what should I do?",
        context="Ticket 5: Block your card",
    )

    assert answer == "Contact support to block your card."
    assert captured["model"] == "qwen2.5:3b"
    assert "Customer question:" in captured["messages"][0]["content"]


def test_rag_generate_answer_calls_groq(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Block your card and contact support."
                        )
                    )
                ]
            )

    class FakeGroqClient:
        def __init__(self, api_key):
            captured["api_key"] = api_key
            self.chat = SimpleNamespace(completions=FakeCompletions())

    fake_groq_module = SimpleNamespace(Groq=FakeGroqClient)
    monkeypatch.setitem(__import__("sys").modules, "groq", fake_groq_module)
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "test-groq-key")
    monkeypatch.setattr(settings, "groq_model", "llama-3.1-8b-instant")

    answer = rag_service.generate_answer(
        query="what should I do?",
        context="Ticket 5: Block your card",
    )

    assert answer == "Block your card and contact support."
    assert captured["api_key"] == "test-groq-key"
    assert captured["model"] == "llama-3.1-8b-instant"
    assert "Customer question:" in captured["messages"][0]["content"]


def test_rag_generate_answer_rejects_unknown_provider(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "nope")

    try:
        rag_service.generate_answer(query="q", context="c")
    except ValueError as exc:
        assert "Unsupported LLM_PROVIDER" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unsupported provider")


def test_rag_generate_answer_requires_groq_key(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", None)

    try:
        rag_service.generate_answer(query="q", context="c")
    except ValueError as exc:
        assert "GROQ_API_KEY" in str(exc)
    else:
        raise AssertionError("Expected ValueError when GROQ_API_KEY is missing")
