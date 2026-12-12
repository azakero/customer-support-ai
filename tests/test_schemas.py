"""Validation tests for request schemas."""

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
