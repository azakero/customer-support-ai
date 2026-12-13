"""API-key protection for mutating ticket endpoints."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings


WRITE_REQUESTS = [
    ("post", "/tickets", {"text": "My card was stolen yesterday"}),
    ("put", "/tickets/1", {"text": "My card was stolen yesterday"}),
    ("delete", "/tickets/1", None),
]


def test_write_endpoints_require_key_when_configured(client, monkeypatch):
    monkeypatch.setattr(settings, "api_key", "secret-key")

    for method, path, payload in WRITE_REQUESTS:
        kwargs = {"json": payload} if payload is not None else {}
        response = getattr(client, method)(path, **kwargs)

        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid or missing API key"
        assert response.headers["www-authenticate"] == "ApiKey"

    wrong_key = client.delete("/tickets/1", headers={"X-API-Key": "wrong"})
    assert wrong_key.status_code == 401

    # A correct key passes auth and reaches the normal 404 for a missing ticket.
    allowed = client.delete("/tickets/1", headers={"X-API-Key": "secret-key"})
    assert allowed.status_code == 404


def test_read_endpoints_stay_public_when_key_configured(client, monkeypatch):
    monkeypatch.setattr(settings, "api_key", "secret-key")

    assert client.get("/tickets").status_code == 200
    assert client.get("/health").status_code == 200


def test_auth_disabled_when_key_empty(client, monkeypatch):
    monkeypatch.setattr(settings, "api_key", "")

    # Reaches request validation (422) instead of being rejected with 401.
    response = client.post("/tickets", json={"text": "hi"})
    assert response.status_code == 422


def make_settings(**overrides):
    values = {
        "app_name": "Test API",
        "app_version": "0.0.0",
        "app_env": "production",
        "debug": False,
        "database_url": "sqlite://",
        "pinecone_api_key": "test-key",
        "pinecone_index_name": "test-index",
    }
    values.update(overrides)
    return Settings(**values)


def test_production_requires_api_key():
    with pytest.raises(ValidationError, match="API_KEY"):
        make_settings()


def test_production_accepts_configured_api_key():
    configured = make_settings(api_key="secret-key")

    assert configured.api_key == "secret-key"


def test_development_allows_empty_api_key():
    development = make_settings(app_env="development")

    assert development.api_key == ""
