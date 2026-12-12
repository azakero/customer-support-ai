"""API tests for the /tickets endpoints.

External services are mocked, so these tests exercise the real routing,
validation, schemas, service layer, and database logic without any network.
"""

from datetime import datetime

from app.database.models.ticket import Ticket


def make_ticket(db_session, **overrides):
    ticket = Ticket(
        text=overrides.get("text", "My card was stolen yesterday"),
        intent=overrides.get("intent", "lost_or_stolen_card"),
        intent_confidence=overrides.get("intent_confidence", 0.9),
        sentiment=overrides.get("sentiment", "negative"),
        sentiment_confidence=overrides.get("sentiment_confidence", 0.8),
        priority=overrides.get("priority", "high"),
        priority_confidence=overrides.get("priority_confidence", 0.7),
        created_at=overrides.get("created_at", datetime(2026, 1, 1, 12, 0, 0)),
    )
    db_session.add(ticket)
    db_session.commit()
    db_session.refresh(ticket)
    return ticket


def test_root_and_health(client):
    root = client.get("/")
    assert root.status_code == 200
    assert "docs" in root.json()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "healthy"}


def test_create_ticket_runs_predictions_and_indexes_vector(
    client,
    db_session,
    make_prediction,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.services.ticket_service.predict_intent",
        lambda text, model="svc": make_prediction("intent", "lost_or_stolen_card", model=model),
    )
    monkeypatch.setattr(
        "app.services.ticket_service.predict_sentiment",
        lambda text, model="svc": make_prediction("sentiment", "negative", model=model),
    )
    monkeypatch.setattr(
        "app.services.ticket_service.predict_priority",
        lambda text, model="svc": make_prediction("priority", "high", model=model),
    )
    monkeypatch.setattr(
        "app.services.ticket_service.generate_embedding",
        lambda text: [0.1] * 384,
    )

    indexed = []
    monkeypatch.setattr(
        "app.services.ticket_service.upsert_ticket",
        lambda **kwargs: indexed.append(kwargs),
    )

    payload = {"text": "My card was stolen yesterday"}
    response = client.post("/tickets", json=payload)

    assert response.status_code == 201
    body = response.json()
    assert body["text"] == payload["text"]
    assert body["intent"] == "lost_or_stolen_card"
    assert body["sentiment"] == "negative"
    assert body["priority"] == "high"
    assert body["intent_confidence"] == 0.9

    assert db_session.query(Ticket).count() == 1
    assert len(indexed) == 1
    assert indexed[0]["ticket_id"] == body["id"]
    assert indexed[0]["text"] == payload["text"]


def test_create_ticket_rejects_short_text(client):
    response = client.post("/tickets", json={"text": "hi"})

    assert response.status_code == 422


def test_list_and_get_tickets(client, db_session):
    older = make_ticket(
        db_session,
        text="My card was stolen yesterday",
        created_at=datetime(2026, 1, 1, 12, 0, 0),
    )
    newer = make_ticket(
        db_session,
        text="I cannot log in to my account",
        created_at=datetime(2026, 1, 2, 12, 0, 0),
    )

    response = client.get("/tickets")

    assert response.status_code == 200
    ids = [ticket["id"] for ticket in response.json()]
    assert ids == [newer.id, older.id]

    single = client.get(f"/tickets/{older.id}")
    assert single.status_code == 200
    assert single.json()["text"] == older.text


def test_get_missing_ticket_returns_404(client):
    response = client.get("/tickets/9999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Ticket not found"


def test_update_ticket_reruns_predictions_and_reindexes(
    client,
    db_session,
    make_prediction,
    monkeypatch,
):
    ticket = make_ticket(db_session)
    new_text = "My replacement card still has not arrived"

    monkeypatch.setattr(
        "app.services.ticket_service.predict_intent",
        lambda text, model="svc": make_prediction("intent", "card_arrival", model=model),
    )
    monkeypatch.setattr(
        "app.services.ticket_service.predict_sentiment",
        lambda text, model="svc": make_prediction("sentiment", "neutral", model=model),
    )
    monkeypatch.setattr(
        "app.services.ticket_service.predict_priority",
        lambda text, model="svc": make_prediction("priority", "medium", model=model),
    )

    embeddings = []
    monkeypatch.setattr(
        "app.services.ticket_service.generate_embedding",
        lambda text: embeddings.append(text) or [0.2] * 384,
    )

    indexed = []
    monkeypatch.setattr(
        "app.services.ticket_service.upsert_ticket",
        lambda **kwargs: indexed.append(kwargs),
    )

    response = client.put(f"/tickets/{ticket.id}", json={"text": new_text})

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == new_text
    assert body["intent"] == "card_arrival"
    assert body["sentiment"] == "neutral"
    assert body["priority"] == "medium"
    assert embeddings == [new_text]
    assert len(indexed) == 1
    assert indexed[0]["ticket_id"] == ticket.id

    db_session.expire_all()
    refreshed = db_session.get(Ticket, ticket.id)
    assert refreshed.text == new_text
    assert refreshed.intent == "card_arrival"
    assert refreshed.sentiment == "neutral"
    assert refreshed.priority == "medium"


def test_delete_ticket_removes_row_and_vector(client, db_session, monkeypatch):
    ticket = make_ticket(db_session)

    deleted = []
    monkeypatch.setattr(
        "app.api.routes.tickets.delete_ticket",
        lambda ticket_id: deleted.append(ticket_id),
    )

    response = client.delete(f"/tickets/{ticket.id}")

    assert response.status_code == 204
    assert deleted == [ticket.id]
    assert db_session.get(Ticket, ticket.id) is None


def test_search_tickets_formats_matches(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.tickets.search_similar_tickets",
        lambda query, top_k: {
            "matches": [
                {
                    "id": "ticket-1",
                    "score": 0.91,
                    "metadata": {
                        "ticket_id": 1,
                        "text": "Someone stole my card",
                        "intent": "lost_or_stolen_card",
                        "sentiment": "negative",
                        "priority": "high",
                    },
                }
            ]
        },
    )

    response = client.post(
        "/tickets/search",
        json={"query": "stolen card", "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "stolen card"
    assert body["results"] == [
        {
            "ticket_id": 1,
            "score": 0.91,
            "text": "Someone stole my card",
            "intent": "lost_or_stolen_card",
            "sentiment": "negative",
            "priority": "high",
        }
    ]


def test_search_tickets_validates_input(client):
    short_query = client.post("/tickets/search", json={"query": "hi", "top_k": 3})
    assert short_query.status_code == 422

    too_many = client.post("/tickets/search", json={"query": "stolen card", "top_k": 21})
    assert too_many.status_code == 422


def test_ask_tickets_returns_answer_and_sources(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.tickets.answer_query",
        lambda query, top_k: {
            "answer": "Contact support to block your card.",
            "sources": [{"ticket_id": 5, "score": 0.8}],
        },
    )

    response = client.post(
        "/tickets/ask",
        json={"query": "What should I do if my card was stolen?", "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Contact support to block your card."
    assert body["sources"] == [{"ticket_id": 5, "score": 0.8}]


def test_ask_tickets_validates_top_k(client):
    response = client.post(
        "/tickets/ask",
        json={"query": "What should I do?", "top_k": 0},
    )

    assert response.status_code == 422


def test_analyze_ticket_returns_unified_response(
    client,
    make_prediction,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.services.analysis_service.predict_intent",
        lambda text, model="svc": make_prediction("intent", "lost_or_stolen_card", model=model),
    )
    monkeypatch.setattr(
        "app.services.analysis_service.predict_sentiment",
        lambda text, model="svc": make_prediction("sentiment", "negative", model=model),
    )
    monkeypatch.setattr(
        "app.services.analysis_service.predict_priority",
        lambda text, model="svc": make_prediction("priority", "high", model=model),
    )

    retrieval_calls = []

    def fake_search(query, top_k):
        retrieval_calls.append({"query": query, "top_k": top_k})
        return {
            "matches": [
                {
                    "score": 0.88,
                    "metadata": {
                        "ticket_id": 3,
                        "text": "Someone stole my card",
                        "intent": "lost_or_stolen_card",
                        "sentiment": "negative",
                        "priority": "high",
                    },
                }
            ]
        }

    monkeypatch.setattr(
        "app.services.analysis_service.search_similar_tickets",
        fake_search,
    )
    monkeypatch.setattr(
        "app.services.analysis_service.answer_from_matches",
        lambda query, matches: {
            "answer": "Block your card and contact support.",
            "sources": [{"ticket_id": 3, "score": 0.88}],
        },
    )

    response = client.post(
        "/tickets/analyze",
        json={"text": "My card was stolen", "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()

    assert body["text"] == "My card was stolen"
    assert body["intent"] == {
        "label": "lost_or_stolen_card",
        "confidence": 0.9,
        "top_predictions": [
            {"label": "lost_or_stolen_card", "confidence": 0.9}
        ],
    }
    assert body["sentiment"]["label"] == "negative"
    assert body["priority"]["label"] == "high"
    assert body["similar_tickets"] == [
        {
            "ticket_id": 3,
            "score": 0.88,
            "text": "Someone stole my card",
            "intent": "lost_or_stolen_card",
            "sentiment": "negative",
            "priority": "high",
        }
    ]
    assert body["answer"] == "Block your card and contact support."
    assert body["sources"] == [{"ticket_id": 3, "score": 0.88}]

    # Retrieval happens once and is reused for both similar tickets and RAG.
    assert retrieval_calls == [{"query": "My card was stolen", "top_k": 3}]


def test_analyze_ticket_falls_back_without_matches(
    client,
    make_prediction,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.services.analysis_service.predict_intent",
        lambda text, model="svc": make_prediction("intent", "lost_or_stolen_card", model=model),
    )
    monkeypatch.setattr(
        "app.services.analysis_service.predict_sentiment",
        lambda text, model="svc": make_prediction("sentiment", "negative", model=model),
    )
    monkeypatch.setattr(
        "app.services.analysis_service.predict_priority",
        lambda text, model="svc": make_prediction("priority", "high", model=model),
    )
    monkeypatch.setattr(
        "app.services.analysis_service.search_similar_tickets",
        lambda query, top_k: {"matches": []},
    )

    response = client.post(
        "/tickets/analyze",
        json={"text": "What is your refund policy?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["similar_tickets"] == []
    assert body["sources"] == []
    assert body["answer"] == (
        "I do not have enough information to answer that question."
    )


def test_analyze_ticket_validates_input(client):
    short_text = client.post("/tickets/analyze", json={"text": "hi"})
    assert short_text.status_code == 422

    bad_priority_model = client.post(
        "/tickets/analyze",
        json={"text": "My card was stolen", "priority_model": "transformer"},
    )
    assert bad_priority_model.status_code == 422

    bad_top_k = client.post(
        "/tickets/analyze",
        json={"text": "My card was stolen", "top_k": 0},
    )
    assert bad_top_k.status_code == 422
