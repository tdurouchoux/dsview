# Development environment

A development environment runs DSView without touching production: a local SQLite database
instead of PostgreSQL, a plain directory instead of the GitHub vault, and Logfire traces tagged
apart from the production ones. It is configured only through environment variables.

## 1. Set the variables

```bash
# Storage
SQLITE_DIR=./dev_db                  # used instead of PostgreSQL
VAULT_PATH=./dsview_vault_dev        # never point it at your real vault
VAULT_REPOSITORY=                    # must be empty: no git pull / push

# Logfire (mandatory)
LOGFIRE_TOKEN=...
LOGFIRE_ENVIRONMENT=development      # never `production`

# LLM provider declared in config/model.yaml
MISTRAL_API_KEY=...
OPENROUTER_API_KEY=...               # only to evaluate OpenRouter models
```

Set them in your shell (or your Onyxia service configuration), or in a `.env` file at the
repository root. **The shell takes precedence over `.env`**: if your shell already defines
`VAULT_REPOSITORY`, emptying it in `.env` has no effect.

| Variable | If it is missing |
|---|---|
| `SQLITE_DIR` | DSView connects to the PostgreSQL database set by `POSTGRES_*`, possibly production. When it is set, `POSTGRES_*` is ignored. |
| `VAULT_PATH` | Notes are written to `dsview_vault`. |
| `VAULT_REPOSITORY` | Nothing is pulled or pushed, as when it is empty. When it has a value, every ingestion pushes to that repository. |
| `LOGFIRE_TOKEN` | Nothing is sent to Logfire, without any error. |
| `LOGFIRE_ENVIRONMENT` | Traces are sent without an environment and can't be filtered from the others. |

## 2. Logfire and `LOGFIRE_ENVIRONMENT`

Logfire must be enabled in development too: it is how the pipeline steps, LLM calls and token
usage of an ingestion are inspected.

**Always set `LOGFIRE_ENVIRONMENT=development`.** Development and production can share the same
Logfire project, and this variable is what tells their traces apart. The Kubernetes manifests set
it to `production`. In the Logfire UI, select the `development` environment to see only your own
runs.

Don't set `LOGFIRE_SEND_TO_LOGFIRE=false`: it disables the sending even when a token is defined.

## 3. Install and populate

```bash
uv sync --group api              # the api group is needed to ingest PDFs
./scripts/populate_dev_db.sh
```

The script creates the tables and ingests a few example URLs, one or more per content loader (web
page, GitHub, arXiv, YouTube, PDF). It makes real LLM calls and takes a few minutes. It refuses to
run when `SQLITE_DIR` is not set or `VAULT_REPOSITORY` is not empty.

- Some contents cover the same subject, to exercise topic entity resolution.
- The last URL is a 404, to get a failed ingestion.
- It can be re-run: contents already ingested are skipped, including the failed ones. Retry those
  with `uv run dsview retry-failed --ignore none`.

To add an example, edit the `URLS` list in the script.

## 4. Use it

Every command uses the development database and vault as long as the variables are set:

```bash
uv run dsview ingest https://example.com/some-article
uv run dsview check-vault-sync
uv run fastapi dev dsview/api.py
```

To start over, delete the database and the vault, then run the script again:

```bash
rm -r ./dev_db ./dsview_vault_dev
```

## Limitations of SQLite

- Only one write at a time: ingest one content at a time through the API, or it fails with
  `database is locked`.
- `dsview backup` and `dsview restore-db` only work with PostgreSQL, and refuse to run when
  `SQLITE_DIR` is set.
- The embedding dashboard and the random sampling of the entity resolution labelling page don't
  work.
- It doesn't catch PostgreSQL-specific issues: check schema and raw SQL changes on PostgreSQL too.
