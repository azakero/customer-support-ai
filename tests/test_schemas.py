"""Validation tests for request schemas."""

import json
import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from app.schemas.rag import RAGRequest
from app.schemas.ticket import TicketCreate, TicketSearchRequest


def test_ticket_text_is_stripped():
    ticket = TicketCreate(text="   My card was stolen   ")

    assert ticket.text == "My card was stolen"


def test_ticket_text_min_length_is_applied_after_stripping():
    with pytest.raises(ValidationError):
        TicketCreate(text="     hi     ")


def test_search_query_is_stripped_and_bounded():
    request = TicketSearchRequest(query="  stolen card  ", top_k=3)

    assert request.query == "stolen card"

    with pytest.raises(ValidationError):
        TicketSearchRequest(query="hi")


def test_rag_query_is_stripped_and_bounded():
    request = RAGRequest(query="  what should I do?  ")

    assert request.query == "what should I do?"

    with pytest.raises(ValidationError):
        RAGRequest(query="hi")

    with pytest.raises(ValidationError):
        RAGRequest(query="valid query", top_k=0)


_SCHEMA_PROBE = """
import json
from typing import get_args

from app.schemas.intent import IntentModel
from app.schemas.sentiment import SentimentModel
from app.schemas.ticket import AIModel

print(json.dumps({
    "intent": sorted(model.value for model in IntentModel),
    "sentiment": sorted(model.value for model in SentimentModel),
    "ticket": sorted(get_args(AIModel)),
}))
"""


def ai_models_for(app_env):
    """Import the schemas in a fresh process, because APP_ENV is read on import."""
    completed = subprocess.run(
        [sys.executable, "-c", _SCHEMA_PROBE],
        capture_output=True,
        text=True,
        check=True,
        cwd=os.path.dirname(os.path.dirname(__file__)),
        env={**os.environ, "APP_ENV": app_env, "API_KEY": "test-key"},
    )
    return json.loads(completed.stdout)


def test_production_schemas_exclude_transformer():
    models = ai_models_for("production")

    assert models["intent"] == ["logistic", "svc"]
    assert models["sentiment"] == ["logistic", "svc"]
    assert models["ticket"] == ["logistic", "svc"]


def test_local_schemas_include_transformer():
    models = ai_models_for("development")

    assert models["intent"] == ["logistic", "svc", "transformer"]
    assert models["sentiment"] == ["logistic", "svc", "transformer"]
    assert models["ticket"] == ["logistic", "svc", "transformer"]
