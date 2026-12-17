import os
from dataclasses import dataclass
from pathlib import Path

import pytest
import typer

import dsview.db
from dsview import cli
from dsview.db.schemas import VaultCommit
from dsview.obsidian.sync_vault import CommandFailed


@dataclass
class FakePostgresConfig:
    host: str = "localhost"
    port: int = 5432
    database: str = "test_db"
    user: str = "test_user"
    password: str = "test_password"


@pytest.fixture
def fake_pg_config(monkeypatch):
    monkeypatch.setattr(cli, "load_postgres_config", lambda: FakePostgresConfig())


@pytest.fixture
def fake_pg_tools(monkeypatch):
    monkeypatch.setattr(
        cli.shutil,
        "which",
        lambda tool: f"/usr/bin/{tool}",
    )


@pytest.fixture
def captured_run_cmd(monkeypatch):
    calls = []

    def fake_run_cmd(cmd, label, **kwargs):
        calls.append((cmd, label, kwargs))

    monkeypatch.setattr(cli, "run_cmd", fake_run_cmd)
    return calls


def test_backup_invokes_pg_dump_with_timestamped_output(
    tmp_path, monkeypatch, fake_pg_config, fake_pg_tools, captured_run_cmd
):
    monkeypatch.chdir(tmp_path)

    cli.backup()

    assert len(captured_run_cmd) == 1
    cmd, label, kwargs = captured_run_cmd[0]

    assert label == "pg_dump backup"
    assert cmd[0] == "/usr/bin/pg_dump"
    assert "-Fc" in cmd
    assert "--no-owner" in cmd
    assert "--no-privileges" in cmd
    assert cmd[cmd.index("-h") + 1] == "localhost"
    assert cmd[cmd.index("-p") + 1] == "5432"
    assert cmd[cmd.index("-U") + 1] == "test_user"
    assert cmd[cmd.index("-d") + 1] == "test_db"

    output_file = Path(cmd[cmd.index("-f") + 1])
    assert output_file.resolve().parent == tmp_path / "backup"
    assert output_file.resolve().parent.exists()
    assert output_file.name.startswith("dsview_")
    assert output_file.suffix == ".dump"

    assert "test_password" not in cmd
    assert kwargs["env"]["PGPASSWORD"] == "test_password"


def test_backup_raises_when_pg_dump_missing(
    tmp_path, monkeypatch, fake_pg_config, captured_run_cmd
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda tool: None)

    with pytest.raises(cli.MissingPostgresTool):
        cli.backup()

    assert captured_run_cmd == []


def test_backup_propagates_command_failure(
    tmp_path, monkeypatch, fake_pg_config, fake_pg_tools
):
    monkeypatch.chdir(tmp_path)

    def failing_run_cmd(cmd, label, **kwargs):
        raise CommandFailed(label, "", "pg_dump: error")

    monkeypatch.setattr(cli, "run_cmd", failing_run_cmd)

    with pytest.raises(CommandFailed):
        cli.backup()


@pytest.fixture
def captured_restore(monkeypatch):
    """Fake PostgreSQL client for a server with a `dsview_ro` but no `dsview` role.
    Captures the restore command and the SQL it was given."""
    captured = {}

    def fake_run_cmd(cmd, label, **kwargs):
        if label == "list roles":
            return "postgres\ndsview_ro\n"
        if label == "pg_restore to sql":
            captured["pg_restore"] = cmd
            Path(cmd[cmd.index("-f") + 1]).write_text(
                "SET lock_timeout = 0;\nSET transaction_timeout = 0;\nSELECT 1;\n"
            )
        else:
            scripts = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-f"]
            captured.update(
                cmd=cmd,
                env=kwargs["env"],
                sql=Path(scripts[0]).read_text(),
                grant_scripts=scripts[1:],
            )

    monkeypatch.setattr(cli, "run_cmd", fake_run_cmd)
    return captured


@pytest.fixture
def restored_db(session, monkeypatch):
    """In-memory database standing in for the one pg_restore just restored."""
    monkeypatch.setitem(vars(dsview.db), "engine", session.get_bind())
    return session


def test_restore_db_picks_newest_dump_and_confirms(
    tmp_path, monkeypatch, fake_pg_config, fake_pg_tools, captured_restore, restored_db
):
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()

    older = backup_dir / "dsview_20260101_000000.dump"
    newer = backup_dir / "dsview_20260810_000000.dump"
    older.write_bytes(b"old")
    newer.write_bytes(b"new")

    now = 1_700_000_000
    os.utime(older, (now, now))
    os.utime(newer, (now + 100, now + 100))

    monkeypatch.setattr(typer, "confirm", lambda *a, **k: True)

    cli.restore_db(backup_file=None, backup_dir=str(backup_dir))

    pg_restore = captured_restore["pg_restore"]
    assert pg_restore[0] == "/usr/bin/pg_restore"
    assert "--clean" in pg_restore
    assert "--if-exists" in pg_restore
    assert str(newer) in pg_restore
    assert str(older) not in pg_restore

    assert captured_restore["cmd"][0] == "/usr/bin/psql"
    assert "--single-transaction" in captured_restore["cmd"]
    assert "ON_ERROR_STOP=1" in captured_restore["cmd"]
    assert captured_restore["env"]["PGPASSWORD"] == "test_password"


def test_restore_db_drops_unsupported_setting_and_regrants_existing_roles(
    tmp_path, monkeypatch, fake_pg_config, fake_pg_tools, captured_restore, restored_db
):
    dump_file = tmp_path / "dsview.dump"
    dump_file.write_bytes(b"data")
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: True)

    cli.restore_db(backup_file=str(dump_file), backup_dir=str(tmp_path))

    assert captured_restore["sql"] == "SET lock_timeout = 0;\nSELECT 1;\n"
    assert captured_restore["grant_scripts"] == [
        str(cli.ROLE_GRANT_SCRIPTS["dsview_ro"])
    ]


def test_restore_db_logs_recorded_vault_commit(
    tmp_path,
    monkeypatch,
    fake_pg_config,
    fake_pg_tools,
    captured_restore,
    restored_db,
    caplog,
):
    dump_file = tmp_path / "dsview.dump"
    dump_file.write_bytes(b"data")
    restored_db.add(VaultCommit(sha="a" * 40))
    restored_db.commit()
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: True)

    with caplog.at_level("INFO", logger=cli.logger.name):
        cli.restore_db(backup_file=str(dump_file), backup_dir=str(tmp_path))

    assert "Last vault commit pushed from this backup : " + "a" * 40 in caplog.text


def test_restore_db_aborts_when_not_confirmed(
    tmp_path, monkeypatch, fake_pg_config, fake_pg_tools, captured_run_cmd
):
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()
    (backup_dir / "dsview_20260810_000000.dump").write_bytes(b"data")

    monkeypatch.setattr(typer, "confirm", lambda *a, **k: False)

    with pytest.raises(typer.Abort):
        cli.restore_db(backup_file=None, backup_dir=str(backup_dir))

    assert captured_run_cmd == []


def test_restore_db_raises_when_no_dump_files(tmp_path, fake_pg_config):
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()

    with pytest.raises(cli.NoBackupFileFound):
        cli.restore_db(backup_file=None, backup_dir=str(backup_dir))


def test_restore_db_raises_when_backup_dir_missing(tmp_path, fake_pg_config):
    with pytest.raises(cli.MissingBackupDirectory):
        cli.restore_db(backup_file=None, backup_dir=str(tmp_path / "does_not_exist"))
