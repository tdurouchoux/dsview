import subprocess

import pytest
from sqlalchemy import ARRAY, event
from sqlalchemy.ext.compiler import compiles
from sqlmodel import Session, SQLModel, create_engine

import dsview.db
import dsview.db.schemas  # registers every table on SQLModel.metadata
from dsview.config import GithubVault, ObsidianConfig
from dsview.obsidian import obsidian_utils, sync_vault

POSTGRES_SCHEMAS = ("content", "extraction", "labels")


# Embedding columns are Postgres ARRAY(Float) and SQLite has no array binding,
# so the DDL just needs a renderable type; tests insert a NULL embedding.
@compiles(ARRAY, "sqlite")
def _compile_array_sqlite(element, compiler, **kw):
    return "JSON"


@pytest.fixture
def session():
    """Throwaway in-memory database with the full schema, for hermetic DB tests."""
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def attach_schemas(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        for schema in POSTGRES_SCHEMAS:
            cursor.execute(f"ATTACH DATABASE ':memory:' AS {schema}")
        cursor.close()

    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        yield session


@pytest.fixture
def vault(tmp_path, monkeypatch):
    """Throwaway Obsidian vault, for hermetic note-writing tests."""
    vault_path = tmp_path / "vault"
    (vault_path / "contents").mkdir(parents=True)
    (vault_path / "topics").mkdir(parents=True)

    config = ObsidianConfig(
        vault_path=vault_path,
        content_directory="contents",
        topic_directory="topics",
        # Not git-backed; `git_vault` swaps in a versioned config
        github_vault=GithubVault(
            repository=None, username=None, email=None, token=None
        ),
    )
    monkeypatch.setattr(obsidian_utils, "config", config)
    monkeypatch.setattr(sync_vault, "config", config)
    return vault_path


def git(repo, *args) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def git_vault(vault, session, tmp_path, monkeypatch):
    """`vault` as a git checkout pushing to a local bare remote, with commit
    recording pointed at the in-memory `session` database."""
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(remote))

    git(vault, "init", "-b", "main")
    git(vault, "config", "user.name", "test")
    git(vault, "config", "user.email", "test@example.com")
    git(vault, "remote", "add", "origin", str(remote))
    (vault / "README.md").write_text("vault")
    git(vault, "add", ".")
    git(vault, "commit", "-m", "init")
    git(vault, "push", "-u", "origin", "main")

    monkeypatch.setattr(
        sync_vault,
        "config",
        ObsidianConfig(
            vault_path=vault,
            github_vault=GithubVault(
                repository="example.com/vault",
                username=None,
                email=None,
                token="dummy",  # real value unused; `url` is monkeypatched below
            ),
        ),
    )
    monkeypatch.setattr(GithubVault, "url", property(lambda self: str(remote)))
    # Set in the module dict: setattr would first read the lazy `engine`
    # attribute (to restore it later), which builds the real Postgres engine.
    monkeypatch.setitem(vars(dsview.db), "engine", session.get_bind())

    return vault
