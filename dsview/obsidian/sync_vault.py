import asyncio
import logging
import subprocess
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session

from dsview import db
from dsview.config import lazy, load_obsidian_config
from dsview.db.query import get_last_vault_commit
from dsview.db.schemas import VaultCommit

config = lazy(load_obsidian_config)
logger = logging.getLogger(__name__)

# Serializes git pull/add/commit/push against config.vault_path so a background
# ingest completion and an overlapping /ingest or /relevance call can't interleave
# git operations on the same working-copy checkout.
vault_lock = asyncio.Lock()


class CommandFailed(Exception):
    def __init__(self, cmd_label: str, stdout: str, stderr: str):
        super().__init__(
            f"Command {cmd_label} failed with stdout : '{stdout}' and stderr '{stderr}'"
        )


def run_cmd(
    cmd: list[str], cmd_label: str, ignore_error: bool = False, **cmd_kwargs
) -> str | None:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,  # Captures both stdout and stderr
            text=True,  # Decodes to str instead of bytes
            check=True,  # Raises CalledProcessError if non-zero exit code
            **cmd_kwargs,
        )
        logger.info("Command '%s' ran successfully", cmd_label)
        logger.debug("with stdout : %s", result.stdout)
        return result.stdout

    except subprocess.CalledProcessError as e:
        logger.error("Failed to run command '%s' with stderr : %s", cmd_label, e.stderr)

        if not ignore_error:
            raise CommandFailed(cmd_label, e.stdout, e.stderr)


def clone_vault():
    logger.info("Github vault enabled, cloning repository ...")

    run_cmd(["git", "clone", config.github_vault.url, config.vault_path], "clone vault")

    run_cmd(
        ["git", "config", "user.name", config.github_vault.username],
        "git username configuration",
        cwd=Path(config.vault_path).resolve(),
    )
    run_cmd(
        ["git", "config", "user.email", config.github_vault.email],
        "git user email configuration",
        cwd=Path(config.vault_path).resolve(),
    )


def init_vault():

    if config.vault_path.exists():
        logger.info("Vault already exists")
        return

    if config.github_vault.repository is not None:
        clone_vault()
    else:
        config.vault_path.mkdir()

    (config.vault_path / config.content_directory).mkdir(exist_ok=True)
    (config.vault_path / config.topic_directory).mkdir(exist_ok=True)


def pull_changes():
    run_cmd(["git", "pull"], "Pull vault", cwd=config.vault_path)


def get_vault_head() -> str:
    return run_cmd(
        ["git", "rev-parse", "HEAD"], "Get vault HEAD", cwd=config.vault_path
    ).strip()


def get_vault_changes() -> list[str]:
    """Uncommitted changes in the vault working tree, one porcelain line per file."""
    status = run_cmd(
        ["git", "status", "--porcelain"], "Vault status", cwd=config.vault_path
    )
    return status.splitlines()


def has_unpushed_commits() -> bool:
    """True if the vault has local commits not yet on its upstream."""
    count = run_cmd(
        ["git", "rev-list", "--count", "@{u}..HEAD"],
        "Count unpushed commits",
        cwd=config.vault_path,
    ).strip()
    return count != "0"


def upload_changes(commit_message: str):
    # Committing a clean tree makes git exit non-zero, so only commit actual changes
    if get_vault_changes():
        run_cmd(["git", "add", "."], "Adding changes", cwd=config.vault_path)
        run_cmd(
            ["git", "commit", "-m", commit_message],
            "Commit changes",
            cwd=config.vault_path,
        )

    # Push whenever we're ahead of the remote, so a previously failed push is
    # retried (and its error raised) even when the tree is clean
    if has_unpushed_commits():
        run_cmd(
            ["git", "push", config.github_vault.url, "main"],
            "Push changes",
            cwd=config.vault_path,
        )

    record_vault_commit(get_vault_head())


def record_vault_commit(sha: str):
    """Record `sha` as the last vault commit pushed from the DB, unless it already is.

    Bookkeeping only (the DB stays the source of truth), so a failure is logged
    rather than failing the push or the request behind it.
    """
    try:
        with Session(db.engine) as session:
            last_commit = get_last_vault_commit(session)

            if last_commit is None or last_commit.sha != sha:
                session.add(VaultCommit(sha=sha))
                session.commit()
    except SQLAlchemyError:
        logger.exception("Failed to record vault commit %s", sha)


@contextmanager
def synced_vault(commit_message: str):
    """Pull before and push (recording the commit) after a block writing the vault.

    The push is skipped when the block raises, like `api_sync_vault`.
    """
    if config.github_vault.repository is None:
        yield
        return

    pull_changes()
    yield
    upload_changes(commit_message)


async def async_pull_changes():
    async with vault_lock:
        await asyncio.to_thread(pull_changes)


async def async_upload_changes(commit_message: str):
    async with vault_lock:
        await asyncio.to_thread(upload_changes, commit_message)


def api_sync_vault(function: callable) -> callable:
    @wraps(function)
    async def function_with_sync(*args, **kwargs):
        if config.github_vault.repository is None:
            return await function(*args, **kwargs)

        await async_pull_changes()

        await function(*args, **kwargs)

        await async_upload_changes("Adding content")

    return function_with_sync
