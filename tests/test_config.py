"""Settings behavior that matters for deployment.

The database URL normalization is what makes a copied Neon/Heroku connection
string work with SQLAlchemy + psycopg v3, so it is worth pinning down.
"""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def make_settings(**overrides):
    values = {
        "app_name": "Test API",
        "app_version": "0.0.0",
        "app_env": "development",
        "debug": False,
        "database_url": "sqlite://",
        "pinecone_api_key": "test-key",
        "pinecone_index_name": "test-index",
    }
    values.update(overrides)
    return Settings(**values)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "postgres://user:pass@host:5432/db",
            "postgresql+psycopg://user:pass@host:5432/db",
        ),
        (
            "postgresql://user:pass@host:5432/db",
            "postgresql+psycopg://user:pass@host:5432/db",
        ),
        (
            "postgresql+psycopg://user:pass@host:5432/db",
            "postgresql+psycopg://user:pass@host:5432/db",
        ),
        ("sqlite://", "sqlite://"),
    ],
)
def test_database_url_normalization(raw, expected):
    assert make_settings(database_url=raw).sqlalchemy_database_url == expected


def test_neon_url_keeps_query_parameters():
    raw = "postgresql://u:p@ep-cool-name-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require"
    normalized = make_settings(database_url=raw).sqlalchemy_database_url

    assert normalized.startswith("postgresql+psycopg://")
    assert normalized.endswith("?sslmode=require")


def test_cors_origins_are_trimmed_and_empties_dropped():
    configured = make_settings(
        cors_origins=" http://localhost:5173 , https://app.vercel.app ,, ",
    )

    assert configured.cors_origins_list == [
        "http://localhost:5173",
        "https://app.vercel.app",
    ]


def test_cors_origins_single_value():
    assert make_settings(cors_origins="https://app.vercel.app").cors_origins_list == [
        "https://app.vercel.app"
    ]


@pytest.mark.parametrize("env", ["production", "PROD", "Production"])
def test_production_requires_api_key(env):
    with pytest.raises(ValidationError, match="API_KEY"):
        make_settings(app_env=env)


def test_non_production_allows_empty_api_key():
    assert make_settings(app_env="test").api_key == ""


@pytest.mark.parametrize("env", ["development", "test", "staging"])
def test_transformer_models_enabled_outside_production(env):
    assert make_settings(app_env=env).transformer_models_enabled is True


@pytest.mark.parametrize("env", ["production", "PROD", "Production"])
def test_transformer_models_disabled_in_production(env):
    assert make_settings(app_env=env, api_key="key").transformer_models_enabled is False
