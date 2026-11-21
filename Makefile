.PHONY: install lint format typecheck check test up down logs migrate revision api worker beat bot ingest dedup run-live clean

install:
	uv sync --all-groups

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src

check: lint typecheck test

test:
	uv run pytest

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

migrate:
	uv run alembic upgrade head

revision:
	uv run alembic revision --autogenerate -m "$(msg)"

api:
	uv run uvicorn newsroom.api.main:app --reload --host 0.0.0.0 --port 8000

worker:
	uv run celery -A newsroom.workers.celery_app worker --loglevel=info

beat:
	uv run celery -A newsroom.workers.celery_app beat --loglevel=info

bot:
	uv run python scripts/run_telegram_bot.py

ingest:
	uv run python -c "import asyncio; from newsroom.workers.tasks import _run_news_ingestion; print(asyncio.run(_run_news_ingestion()))"

dedup:
	uv run python -c "import asyncio; from newsroom.workers.tasks import _run_semantic_deduplication; print(asyncio.run(_run_semantic_deduplication()))"

run-live:
	uv run python scripts/run_live_newsroom.py

clean:
	rm -rf .venv .mypy_cache .pytest_cache .ruff_cache dist build
