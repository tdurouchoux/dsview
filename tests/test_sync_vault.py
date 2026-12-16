import asyncio
import time

import pytest
import typer
from conftest import git
from sqlalchemy.exc import OperationalError
from sqlmodel import select

from dsview import cli
from dsview.config import GithubVault, ObsidianConfig
from dsview.db.schemas import VaultCommit
from dsview.obsidian import sync_vault


def test_async_pull_and_upload_never_interleave(monkeypatch):
    order = []

    def fake_pull():
        order.append("pull-start")
        time.sleep(0.05)
        order.append("pull-end")

    def fake_upload(commit_message):
        order.append("upload-start")
        time.sleep(0.05)
        order.append("upload-end")

    monkeypatch.setattr(sync_vault, "pull_changes", fake_pull)
    monkeypatch.setattr(sync_vault, "upload_changes", fake_upload)

    async def run_both():
        await asyncio.gather(
            sync_vault.async_pull_changes(),
            sync_vault.async_upload_changes("msg"),
        )

    asyncio.run(run_both())

    assert order in (
        ["pull-start", "pull-end", "upload-start", "upload-end"],
        ["upload-start", "upload-end", "pull-start", "pull-end"],
    )


# --- upload_changes / synced_vault (real git, local bare remote) ---------------


def _recorded_shas(session) -> list[str]:
    session.expire_all()
    return [c.sha for c in session.exec(select(VaultCommit).order_by(VaultCommit.id))]


def _remote_head(vault) -> str:
    return git(vault, "ls-remote", "origin", "main").split()[0]


def test_upload_changes_pushes_and_records_commit(git_vault, session):
    (git_vault / "note.md").write_text("new note")

    sync_vault.upload_changes("Add note")

    head = sync_vault.get_vault_head()
    assert git(git_vault, "log", "-1", "--format=%s").strip() == "Add note"
    assert _remote_head(git_vault) == head
    assert _recorded_shas(session) == [head]


def test_upload_changes_without_changes_records_head_once(git_vault, session):
    head = sync_vault.get_vault_head()

    sync_vault.upload_changes("Nothing changed")
    sync_vault.upload_changes("Still nothing")

    assert sync_vault.get_vault_head() == head  # no empty commit was attempted
    assert _recorded_shas(session) == [head]


def test_upload_changes_pushes_unpushed_commits_on_clean_tree(git_vault, session):
    """A clean tree that's ahead of the remote must still be pushed (e.g. after a
    previously failed push), instead of silently doing nothing."""
    git(git_vault, "commit", "--allow-empty", "-m", "stuck commit")
    head = sync_vault.get_vault_head()

    sync_vault.upload_changes("nothing new")

    assert _remote_head(git_vault) == head
    assert _recorded_shas(session) == [head]


def test_upload_changes_raises_when_push_fails_on_clean_tree(git_vault, monkeypatch):
    """A failing push must raise even when the tree is clean, so the error is visible."""
    git(git_vault, "commit", "--allow-empty", "-m", "stuck commit")
    monkeypatch.setattr(
        GithubVault,
        "url",
        property(lambda self: "https://user:token@127.0.0.1:1/nope.git"),
    )

    with pytest.raises(sync_vault.CommandFailed):
        sync_vault.upload_changes("nothing new")


def test_upload_changes_records_head_moved_outside_dsview(git_vault, session):
    sync_vault.upload_changes("first")
    first_head = sync_vault.get_vault_head()

    (git_vault / "manual.md").write_text("edited in obsidian")
    git(git_vault, "add", ".")
    git(git_vault, "commit", "-m", "manual edit")

    sync_vault.upload_changes("second")

    assert _recorded_shas(session) == [first_head, sync_vault.get_vault_head()]


def test_synced_vault_does_not_upload_when_block_raises(git_vault, session):
    with pytest.raises(RuntimeError), sync_vault.synced_vault("failed"):
        (git_vault / "partial.md").write_text("partial write")
        raise RuntimeError

    assert sync_vault.get_vault_changes()  # left uncommitted
    assert _recorded_shas(session) == []


def test_synced_vault_is_noop_without_repository(vault, monkeypatch):
    calls = []
    monkeypatch.setattr(
        sync_vault,
        "config",
        ObsidianConfig(
            vault_path=vault,
            github_vault=GithubVault(
                repository=None, username=None, email=None, token=None
            ),
        ),
    )
    monkeypatch.setattr(sync_vault, "pull_changes", lambda: calls.append("pull"))
    monkeypatch.setattr(sync_vault, "upload_changes", lambda m: calls.append("upload"))

    with sync_vault.synced_vault("msg"):
        pass

    assert calls == []


# --- dsview init-vault ----------------------------------------------------------


def _vault_config(vault_path, repository, monkeypatch):
    config = ObsidianConfig(
        vault_path=vault_path,
        github_vault=GithubVault(
            repository=repository,
            username="me",
            email="me@example.com",
            token="dummy" if repository is not None else None,
        ),
    )
    monkeypatch.setattr(sync_vault, "config", config)
    monkeypatch.setattr(cli, "vault_config", config)


def test_init_vault_clones_missing_vault(git_vault, tmp_path, monkeypatch):
    clone_path = tmp_path / "cloned_vault"
    _vault_config(clone_path, "example.com/vault", monkeypatch)

    cli.init_vault()

    assert (clone_path / "README.md").read_text() == "vault"
    assert git(clone_path, "config", "user.email").strip() == "me@example.com"


def test_init_vault_leaves_existing_vault_alone(vault, monkeypatch):
    _vault_config(vault, "example.com/vault", monkeypatch)
    monkeypatch.setattr(sync_vault, "clone_vault", lambda: pytest.fail("cloned"))

    cli.init_vault()


def test_init_vault_without_repository_fails(tmp_path, monkeypatch):
    _vault_config(tmp_path / "vault", None, monkeypatch)

    with pytest.raises(typer.Exit):
        cli.init_vault()

    assert not (tmp_path / "vault").exists()


def test_failed_recording_does_not_fail_the_push(git_vault, session, monkeypatch):
    def broken_query(session):
        raise OperationalError("SELECT", {}, Exception("no such table"))

    monkeypatch.setattr(sync_vault, "get_last_vault_commit", broken_query)
    (git_vault / "note.md").write_text("new note")

    sync_vault.upload_changes("Add note")

    assert _remote_head(git_vault) == sync_vault.get_vault_head()
