.PHONY: install lint format typecheck check test up down logs prod-up prod-tunnel-up prod-down prod-logs migrate revision api worker beat bot ingest dedup editorial-slot run-live clean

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

prod-up:
	docker compose -f docker-compose.prod.yml up -d --build

prod-tunnel-up:
	docker compose -f docker-compose.prod.yml --profile tunnel up -d --build

prod-down:
	docker compose -f docker-compose.prod.yml --profile tunnel down

prod-logs:
	docker compose -f docker-compose.prod.yml logs -f api worker beat telegram-bot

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

editorial-slot:
	uv run python -c "import asyncio; from newsroom.workers.tasks import _run_editorial_slot; print(asyncio.run(_run_editorial_slot()))"

run-live:
	uv run python scripts/run_live_newsroom.py

clean:
	rm -rf .venv .mypy_cache .pytest_cache .ruff_cache dist build
