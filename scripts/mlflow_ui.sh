#!/usr/bin/env bash
# Launch the MLflow UI backed by the local sqlite tracking database.
#
# Usage:
#   bash scripts/mlflow_ui.sh [port]
#
# The database is created by training at `logs/mlflow.db`. The UI is read-only;
# use `mlflow server` instead if you later need remote or concurrent access.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs

PORT="${1:-5000}"

exec uv run mlflow ui \
  --backend-store-uri "sqlite:///logs/mlflow.db" \
  --host 127.0.0.1 \
  --port "${PORT}"
