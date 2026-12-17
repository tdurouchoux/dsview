import logging
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import logfire
import typer
from dotenv import load_dotenv
from sqlmodel import Session

from dsview import db
from dsview.config import MissingDirectory, load_postgres_config, setup_logger
from dsview.db import schemas
from dsview.db.init_db import init_db as init_database
from dsview.db.query import (
    get_content_list,
    get_failed_ingestions,
    get_last_vault_commit,
    get_topic_list,
)
from dsview.db.schemas.extraction_schema import ExtractionResult
from dsview.evaluation.cli import evaluate_app
from dsview.obsidian.sync_vault import config as vault_config
from dsview.obsidian.sync_vault import init_vault as init_obsidian_vault
from dsview.obsidian.sync_vault import run_cmd, synced_vault
from dsview.obsidian.write_notes import (
    write_content_note,
    write_topic_note,
)

load_dotenv()

logger = logging.getLogger(__name__)

app = typer.Typer(
    help="DSView CLI - A tool for content ingestion, processing, and knowledge base management"
)


@app.callback()
def cli_setup():
    # Runs before any command (but not for --help), so a bare `dsview --help`
    # works without CONF_DIR or database environment variables.
    try:
        setup_logger(enable_logfire=True, service_name="dsview_cli")
    except MissingDirectory as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1)


app.add_typer(evaluate_app, name="evaluate")


class MissingPostgresTool(Exception):
    """Exception raised when a PostgreSQL client tool is not installed."""

    def __init__(self, tool: str) -> None:
        super().__init__(
            f"'{tool}' not found on PATH. Install the postgresql-client package."
        )


def _require_pg_tool(tool: str) -> str:
    path = shutil.which(tool)
    if path is None:
        raise MissingPostgresTool(tool)
    return path


def _pg_connection_args() -> tuple[list[str], dict]:
    pg_config = load_postgres_config()
    args = [
        "-h",
        pg_config.host,
        "-p",
        str(pg_config.port),
        "-U",
        pg_config.user,
        "-d",
        pg_config.database,
    ]
    env = {**os.environ, "PGPASSWORD": pg_config.password}
    return args, env


@app.command(help="Backup the whole database to a pg_dump file in the backup directory")
def backup():
    """
    Dump the entire database (all schemas/tables) with pg_dump so the backup
    is exhaustive by construction and restore preserves ids/foreign keys.
    """
    pg_dump = _require_pg_tool("pg_dump")

    backup_path = Path("backup")
    backup_path.mkdir(exist_ok=True)

    output_file = backup_path / f"dsview_{datetime.now(UTC):%Y%m%d_%H%M%S}.dump"
    connection_args, env = _pg_connection_args()

    run_cmd(
        [pg_dump, "-Fc", "--no-owner", "--no-privileges"]
        + connection_args
        + ["-f", str(output_file)],
        "pg_dump backup",
        env=env,
    )

    logger.info("Backup written to %s", output_file)


@app.command(help="Create the database schemas and tables if they do not exist")
def init_db():
    """
    One-time (idempotent) database initialisation.

    Creates the content/extraction/labels schemas and every table if they are
    missing. Safe to re-run - existing objects are left untouched. Run this on
    a fresh database before the first ingestion.
    """
    init_database()


@app.command(help="Clone the Obsidian vault from GitHub, unless it already exists")
def init_vault():
    """
    Clone the GitHub vault repository to the configured vault path (and set the
    git identity used for commits). Does nothing if the vault path already exists.
    """
    if vault_config.vault_path.exists():
        logger.info("Vault already exists at %s", vault_config.vault_path.resolve())
        return

    if vault_config.github_vault.repository is None:
        typer.echo(
            "Error: no vault repository configured, set VAULT_REPOSITORY "
            "(and GITHUB_USERNAME, GITHUB_USER_EMAIL, GITHUB_TOKEN) to clone it.",
            err=True,
        )
        raise typer.Exit(code=1)

    init_obsidian_vault()
    logger.info("Vault cloned to %s", vault_config.vault_path.resolve())


@app.command(help="Ingest a single piece of content from a URL or link")
@logfire.instrument("Manual ingestion")
def ingest(
    link: str = typer.Argument(..., help="URL or link to the content to ingest"),
    already_read: bool = typer.Option(False, help="Mark content as already read"),
    upload_date: datetime = typer.Option(
        datetime.now(UTC), help="Date when content was uploaded"
    ),
    read_priority: int = typer.Option(
        0, help="Reading priority (higher numbers = higher priority)"
    ),
    relevance: int = typer.Option(0, help="Content relevance score"),
    source: str = typer.Option(None, help="Source identifier for the content"),
):
    """
    Ingest a single piece of content into the system.
    This will download, process, and extract information from the provided link.
    """
    from .ingest_source import IngestPipeline

    ingest_pipeline = IngestPipeline()

    content = schemas.InputContent(
        link=link,
        upload_date=upload_date.date(),
        already_read=already_read,
        read_priority=read_priority,
        relevance=relevance,
        source=source,
    )
    with synced_vault(f"Ingest {link}"), Session(db.engine) as session:
        ingest_pipeline.ingest_content(content, session)


@app.command(help="Retry processing of previously failed ingestions")
@logfire.instrument("Retrying failed ingestions")
def retry_failed(
    ignore: list[str] | None = None,
):
    """
    Retry ingestion of content that previously failed to process.
    This clears the failed ingestion records and attempts to process them again.
    """
    from .ingest_source import IngestPipeline

    logger.info("Retrying failed ingestions excluding : %s", ",".join(ignore))

    if ignore is None:
        ignore = ["WebRequestFailure"]

    with synced_vault("Retry failed ingestions"):
        with Session(db.engine) as session:
            ingest_pipeline = IngestPipeline(rebuild_mode=True)

            content_list = get_failed_ingestions(session, ignore_errors=ignore)

            n_failed_content = len(content_list)
            logfire.info(f"Found {n_failed_content} failed ingestions")

        schemas.drop_tables([schemas.FailedIngestion], db.engine, reset=True)

        with Session(db.engine) as session:
            ingest_pipeline.ingest_content_list(content_list, session)


@app.command(help="Rebuild content processing for a range of content IDs")
@logfire.instrument("Full knowledge base rebuild")
def rebuild(
    start: int = typer.Option(0, help="Starting content ID (inclusive)"),
    end: int = typer.Option(
        None, help="Ending content ID (inclusive, None for all remaining)"
    ),
):
    """
    Rebuild content processing for a specified range of content.
    This will reprocess existing content using the current extraction pipeline.
    """
    from .ingest_source import IngestPipeline

    ingest_pipeline = IngestPipeline(rebuild_mode=True)

    with (
        synced_vault(f"Rebuild content {start} to {end}"),
        Session(db.engine) as session,
    ):
        content_list = get_content_list(
            session,
            start_id=start,
            end_id=end,
        )

        n_content = len(content_list)
        logfire.info(f"Rebuilding extraction for {n_content} content")

        ingest_pipeline.ingest_content_list(content_list, session)


def regen_content_notes(content_list: list[schemas.InputContent], session: Session):
    """
    Regenerate Obsidian notes for a list of content items.

    Args:
        content_list: List of InputContent items to process
        session: Database session

    Returns:
        int: Number of content items with missing extractions
    """
    missing_extraction_count = 0

    for content in content_list:
        extraction = session.get(ExtractionResult, content.id)

        if extraction is None:
            missing_extraction_count += 1
            continue
        write_content_note(content, extraction)

    return missing_extraction_count


@app.command(help="Regenerate all Obsidian vault content notes and topic pages")
def regen_vault():
    """
    Regenerate the entire Obsidian vault from the database.
    This creates fresh notes for all content and topic pages.
    """
    with synced_vault("Regenerate vault"), Session(db.engine) as session:
        content_list = get_content_list(session)
        missing_extraction_count = regen_content_notes(content_list, session)

        logger.info(
            "Missing %s extraction out of %s input content",
            missing_extraction_count,
            len(content_list),
        )

        topic_list = get_topic_list(session)

        for topic in topic_list:
            write_topic_note(topic, session)


@app.command(
    help="Check coherence between the database and the Obsidian vault (read-only)"
)
def check_vault_sync(
    details: str = typer.Option(
        None,
        help="Print every discrepancy for a single category "
        "(missing_note, orphan_file, missing_edge, extra_edge, unreadable_note, "
        "stale_commit, uncommitted_changes)",
    ),
    kind: str = typer.Option(
        None,
        help="Restrict --details to one kind (content, topic, relation, git)",
    ),
    output: Path = typer.Option(
        None,
        help="Optional path to write the full itemized report to (not just the summary)",
    ),
):
    """
    Compare every content/topic note the database implies with what is actually on
    disk in the vault. The database is always assumed correct; this only reports
    discrepancies, it never modifies the database or the vault.
    """
    from rich.console import Console

    from dsview.obsidian.check_vault_sync import check_vault_sync as run_check
    from dsview.obsidian.check_vault_sync import (
        format_report,
        render_category_table,
        render_summary_table,
    )

    with Session(db.engine) as session:
        discrepancies, stats = run_check(session)

    console = Console()

    if stats.get("content_missing_extraction"):
        console.print(
            f"[dim]{stats['content_missing_extraction']} content row(s) have no "
            "extraction yet - no note is expected for them, not counted below.[/dim]"
        )

    console.print(render_summary_table(discrepancies))

    if details:
        matching = [
            d
            for d in discrepancies
            if d.category == details and (not kind or d.kind == kind)
        ]
        if not matching:
            console.print(f"No discrepancies found in category '{details}'.")
        else:
            console.print(render_category_table(discrepancies, kind, details))
    elif discrepancies:
        console.print(
            "[dim]Use --details <category> (optionally with --kind) to list "
            "individual discrepancies.[/dim]"
        )

    if output:
        output.write_text(format_report(discrepancies, stats))
        console.print(f"Full itemized report written to {output}")

    if discrepancies:
        raise typer.Exit(code=1)


@app.command(help="Reset database tables (with confirmation prompts)")
def reset_db():
    """
    Reset database tables by dropping extraction results and related data.
    User will be prompted to confirm deletion of extraction results.
    """

    tables_to_drop = [
        schemas.ExtractionResult,
        schemas.FailedIngestion,
        schemas.ExtractionTopic,
        schemas.ContentTopicRelation,
        schemas.ERComparison,
        schemas.ExtractionLink,
        schemas.ExtractionTag,
    ]

    logger.info(
        "This command will delete the following tables : %s",
        ", ".join([t.__tablename__ for t in tables_to_drop]),
    )

    delete_extraction = typer.confirm("Clear extraction results ? ")

    if delete_extraction:
        logger.info("Deleting extraction results")
        schemas.drop_tables(tables_to_drop, db.engine, reset=True)


@app.command(help="Clear the entire Obsidian vault (DESTRUCTIVE)")
def reset_vault():
    """
    Clear the entire Obsidian vault directory.
    WARNING: This is a destructive operation that cannot be undone.
    """
    from dsview.obsidian.obsidian_utils import clear_vault

    delete = typer.confirm(
        "This action will clear the entire obsidian vault. "
        "Are you sure you want to reset the vault ?"
    )
    if not delete:
        logger.info("Aborting reset")
        raise typer.Abort()

    logger.info("Launching reset")
    clear_vault()
    logger.info("Reset completed")


@app.command(help="Reset labelling data (content and extraction result labels)")
def reset_labelling():
    """
    Reset labelling data with separate confirmations for content and ER labelling.
    This allows selective clearing of different types of label data.
    """

    delete_content_labelling = typer.confirm("Clear content labelling ?")
    if delete_content_labelling:
        logger.info("Clearing content labels")
        schemas.drop_tables(
            [
                schemas.LabelledContent,
                schemas.TitleLabels,
                schemas.ContentTypeLabels,
                schemas.TagLabels,
                schemas.TopicsLabels,
                schemas.LinksLabels,
            ],
            db.engine,
        )

    delete_er_labelling = typer.confirm("Clear ER labelling ?")
    if delete_er_labelling:
        logger.info("Clearing ER labels")
        schemas.drop_tables([schemas.ERLabels], db.engine)


class MissingBackupDirectory(Exception):
    """Exception raised when backup directory is not found."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"No backup directory found at {path}")


class NoBackupFileFound(Exception):
    """Exception raised when no dump file is found in the backup directory."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"No '*.dump' file found in {path}")


def _latest_backup_file(backup_path: Path) -> Path:
    dump_files = sorted(backup_path.glob("*.dump"), key=lambda f: f.stat().st_mtime)
    if not dump_files:
        raise NoBackupFileFound(backup_path)
    return dump_files[-1]


# Idempotent scripts granting each role its access. Dumps carry no privileges, and
# restoring recreates the schemas without them.
ROLE_GRANT_SCRIPTS = {
    "dsview_ro": Path("kubernetes/create_readonly_user.sql"),
    "dsview": Path("kubernetes/create_dsview_user.sql"),
}


@app.command(help="Restore the database from a pg_dump backup file (DESTRUCTIVE)")
def restore_db(
    backup_file: str = typer.Option(
        None,
        help="Dump file to restore. Defaults to the most recent '*.dump' in --backup-dir",
    ),
    backup_dir: str = typer.Option("backup", help="Directory containing backup files"),
):
    """
    Restore the database from a pg_dump backup file.
    WARNING: this drops existing objects (pg_restore --clean) before recreating them.

    Runs in a single transaction: on error, the database is left as it was.
    """
    backup_path = Path(backup_dir)
    if not backup_path.exists():
        raise MissingBackupDirectory(backup_path)

    dump_file = Path(backup_file) if backup_file else _latest_backup_file(backup_path)

    delete = typer.confirm(
        f"This will drop and recreate existing database objects from {dump_file}. "
        "Are you sure you want to restore ?"
    )
    if not delete:
        logger.info("Aborting restore")
        raise typer.Abort()

    pg_restore = _require_pg_tool("pg_restore")
    connection_args, env = _pg_connection_args()
    psql = [_require_pg_tool("psql"), "-X", "-q", *connection_args]

    roles = run_cmd(
        [*psql, "-At", "-c", "SELECT rolname FROM pg_roles"], "list roles", env=env
    ).split()

    with tempfile.TemporaryDirectory() as tmp_dir:
        restore_sql = Path(tmp_dir) / "restore.sql"
        run_cmd(
            [pg_restore, "--clean", "--if-exists", "--no-owner", "--no-privileges"]
            + ["-f", str(restore_sql), str(dump_file)],
            "pg_restore to sql",
        )
        # Emitted by pg_restore >= 17, rejected by older servers
        restore_sql.write_bytes(
            restore_sql.read_bytes().replace(
                b"\nSET transaction_timeout = 0;\n", b"\n", 1
            )
        )

        scripts = [restore_sql]
        for role, grant_script in ROLE_GRANT_SCRIPTS.items():
            if role in roles:
                scripts.append(grant_script)

        run_cmd(
            [*psql, "--single-transaction", "-v", "ON_ERROR_STOP=1"]
            + [arg for script in scripts for arg in ("-f", str(script))],
            "restore database",
            env=env,
        )

    logger.info("Database restored from %s", dump_file)

    with Session(db.engine) as session:
        vault_commit = get_last_vault_commit(session)

    # The vault is rebuilt from the DB, the recorded commit is only a reference
    logger.info(
        "Last vault commit pushed from this backup : %s. Run regen-vault to "
        "rebuild the vault from the restored database.",
        vault_commit.sha if vault_commit is not None else "none recorded",
    )


@app.command(help="Export extraction results as a graph")
def export_graph(
    output_file: str = typer.Option("dsview_graph.graphml", help="Output file path"),
):
    from dsview.graph.build_graph import build_graph

    with Session(db.engine) as session:
        graph = build_graph(session)

    graph.write_graphml(output_file)

    logger.info(f"Graph exported to {output_file}")


@app.command(
    help="Generate the weekly digest email, sending it unless --no-send is set"
)
@logfire.instrument("Weekly digest")
def digest(
    send: bool = typer.Option(
        True, help="Send the generated digest by email (--no-send to only render it)"
    ),
    output: Path = typer.Option(
        None, help="Write the rendered digest HTML to this file"
    ),
):
    """
    Build the digest (week selection, content fetching, summarization, rendering
    all happen in dsview.notification), then send it unless told not to.
    """
    from dsview.notification.digest_pipeline import build_digest
    from dsview.notification.email_sender import send_email

    with Session(db.engine) as session:
        subject, html_body = build_digest(session)

    if output:
        output.write_text(html_body)
        logger.info("Digest written to %s", output)

    if not send:
        logger.info("Weekly digest generated (not sent, --no-send): %s", subject)
        return

    send_email(subject, html_body)
    logger.info("Weekly digest sent: %s", subject)


def main():
    app()


if __name__ == "__main__":
    main()
