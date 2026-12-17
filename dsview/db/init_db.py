"""One-time database initialisation.

Creates the ``content`` / ``extraction`` / ``labels`` schemas and every
SQLModel table if they do not exist yet. Idempotent: re-running it leaves
existing objects untouched, so it is safe to call on every fresh database.

This exists because the application never creates its tables automatically -
the engine is built lazily on first use (see ``dsview/config.py``) and there
is no startup hook that runs ``create_all``. A fresh PostgreSQL instance
therefore needs this run once, before the first ingestion.

Must run as the ``postgres`` admin: the ``dsview`` user of the deployed services
has no DDL rights. See ``docs/deployment.md`` for the in-cluster command, or run
it locally via ``dsview init-db``.
"""

import logging

from sqlalchemy import text
from sqlmodel import SQLModel

# Importing the schemas package registers every table on SQLModel.metadata.
from dsview.db.schemas import SCHEMAS

logger = logging.getLogger(__name__)


def init_db() -> None:
    """Create the schemas and all tables if they do not exist yet."""
    # Deferred so importing this module never builds the engine (config is
    # lazy - see dsview/config.py). The engine is only created when init_db()
    # is actually called.
    from dsview.db import engine

    # SQLite has no schemas, its engine attaches one file per schema instead
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            for schema in SCHEMAS:
                conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))

    SQLModel.metadata.create_all(engine, checkfirst=True)

    logger.info("Database initialisation complete (schemas + tables up to date)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_db()
