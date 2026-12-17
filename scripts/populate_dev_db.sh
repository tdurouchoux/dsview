#!/usr/bin/env bash
# Populate a development environment by ingesting a few example URLs.
#
# Makes real LLM calls. Safe to re-run: content already ingested is skipped.
# See docs/development.md for the variables to set.
set -euo pipefail

cd "$(dirname "$0")/.."

URLS=(
    # GitHub loader, then a web page about the same topic (entity resolution)
    "https://github.com/duckdb/duckdb"
    "https://duckdb.org/2021/05/14/sql-on-pandas.html"
    # arXiv loader, then a web page about the same topic (entity resolution)
    "https://arxiv.org/abs/1706.03762"
    "https://jalammar.github.io/illustrated-transformer/"
    # YouTube transcript
    "https://www.youtube.com/watch?v=aircAruvnKk"
    # PDF, needs `uv sync --group api`
    "https://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf"
    # 404, to get a failed ingestion
    "https://duckdb.org/this-page-does-not-exist"
)

# Read the resolved configuration rather than the shell variables: some of them
# may come from .env.
uv run python - <<'PYTHON'
import sys

from dsview.config import load_storage_config

config = load_storage_config()

if config.sqlite_dir is None:
    sys.exit("Error: SQLITE_DIR is not set, refusing to write to the Postgres database.")
if config.obsidian.github_vault.repository is not None:
    sys.exit("Error: VAULT_REPOSITORY is set, refusing to push to the GitHub vault.")

print(f"Populating {config.sqlite_dir} and {config.obsidian.vault_path}")
PYTHON

uv run dsview init-db

for url in "${URLS[@]}"; do
    uv run dsview ingest "$url" --source populate_dev_db ||
        echo "Skipped $url (already ingested, or see the error above)"
done
