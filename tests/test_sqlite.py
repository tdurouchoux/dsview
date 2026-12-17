from datetime import date

import logfire
import numpy as np
import pytest
from pydantic import HttpUrl
from sqlalchemy import text
from sqlmodel import Session

import dsview.db
from dsview.config import (
    GithubVault,
    PostgresConfigurationError,
    load_config,
    load_obsidian_config,
    load_postgres_config,
    setup_logger,
)
from dsview.db.init_db import init_db
from dsview.db.query import query_utils
from dsview.db.schemas import ExtractionResult, ExtractionTopic, InputContent


@pytest.fixture
def sqlite_env(tmp_path, monkeypatch):
    """Environment of a development setup, resolved through config/storage.yaml."""
    for name in ("POSTGRES_HOST", "POSTGRES_USER", "POSTGRES_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SQLITE_DIR", str(tmp_path / "dev_db"))
    monkeypatch.setenv("VAULT_PATH", str(tmp_path / "dev_vault"))
    monkeypatch.setenv("VAULT_REPOSITORY", "")

    load_config.cache_clear()
    dsview.db.get_engine.cache_clear()
    yield tmp_path
    load_config.cache_clear()
    dsview.db.get_engine.cache_clear()


def make_extraction(content: InputContent, embedding: np.ndarray) -> ExtractionResult:
    return ExtractionResult(
        content_id=content.id,
        title="DuckDB",
        content_type="Repository",
        summary="An analytical database",
        embedding=embedding,
        topics=[
            ExtractionTopic(
                type="Tool", name="DuckDB", description="", embedding=embedding
            )
        ],
    )


def test_environment_configures_a_local_vault(sqlite_env):
    config = load_obsidian_config()

    assert config.vault_path == sqlite_env / "dev_vault"
    assert config.github_vault.repository is None


def test_empty_vault_repository_disables_git_sync():
    vault = GithubVault(repository="", username=None, email=None, token=None)
    assert vault.repository is None


def test_postgres_is_unavailable_with_sqlite(sqlite_env, monkeypatch):
    # backup / restore-db must not reach a Postgres that is still configured
    monkeypatch.setenv("POSTGRES_HOST", "production")

    with pytest.raises(PostgresConfigurationError, match="SQLITE_DIR"):
        load_postgres_config()


def test_missing_database_configuration(sqlite_env, monkeypatch):
    monkeypatch.delenv("SQLITE_DIR")

    with pytest.raises(PostgresConfigurationError, match="No database configured"):
        load_postgres_config()


def test_sqlite_database_round_trip_and_search(sqlite_env, monkeypatch):
    embedding = np.linspace(0, 0.01, 4)

    class FakeProvider:
        def embed(self, input: str) -> np.ndarray:
            return embedding

    monkeypatch.setattr(query_utils, "get_model_provider", lambda _: FakeProvider())

    init_db()
    init_db()  # idempotent

    with Session(dsview.db.engine) as session:
        content = InputContent(
            link=HttpUrl("https://example.com/a"), upload_date=date(2026, 1, 1)
        )
        session.add(content)
        session.commit()
        session.add(make_extraction(content, embedding))
        session.commit()

        session.expire_all()
        extraction = session.get(ExtractionResult, content.id)
        assert extraction.embedding == pytest.approx(embedding.tolist())

    # duckdb downloads its extensions on first use
    try:
        index = query_utils.DuckDBIndex(
            ExtractionTopic.__table__, ["name"], ["name"], embedding_size=4
        )
        index.build()
    except query_utils.duckdb.IOException as error:
        pytest.skip(f"duckdb extensions unavailable: {error}")

    assert index.query_with_rff("duckdb", limit=1)["name"].tolist() == ["DuckDB"]
    index.close()


def test_deleting_a_topic_cascades(session):
    content = InputContent(
        link=HttpUrl("https://example.com/a"), upload_date=date(2026, 1, 1)
    )
    session.add(content)
    session.commit()
    session.add(make_extraction(content, np.zeros(4)))
    session.commit()

    session.execute(text("DELETE FROM extraction.extractiontopic"))

    relations = text("SELECT count(*) FROM extraction.contenttopicrelation")
    assert session.scalar(relations) == 0


@pytest.mark.parametrize(
    "env_value,expected", [("false", None), ("", "if-token-present")]
)
def test_logfire_sending_can_be_disabled_from_environment(
    env_value, expected, monkeypatch
):
    configured = {}
    monkeypatch.setattr(logfire, "configure", configured.update)
    monkeypatch.setattr("logging.config.dictConfig", lambda _: None)
    monkeypatch.setattr("logging.Logger.addHandler", lambda *_: None)
    monkeypatch.delenv("PYTEST_VERSION")
    monkeypatch.setenv("LOGFIRE_SEND_TO_LOGFIRE", env_value)

    setup_logger(enable_logfire=True, service_name="test")

    # None defers to the LOGFIRE_SEND_TO_LOGFIRE variable
    assert configured["send_to_logfire"] == expected
