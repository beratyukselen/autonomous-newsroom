#!/usr/bin/env bash
set -euo pipefail

# Ensure output media subdirectories exist inside mounted volume
mkdir -p /app/output/daily /app/output/generated /app/output/regenerated /app/output/live_ai

if [ "${RUN_MIGRATIONS:-false}" = "true" ]; then
  echo "[entrypoint] Applying Alembic database migrations..."
  uv run alembic upgrade head
fi

exec "$@"
