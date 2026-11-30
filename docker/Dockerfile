# ============================================================================
# Autonomous Newsroom — Production Container Image
# Python 3.12 + uv + Playwright Chromium + Turkish Fonts + OpenCV Headless
# Shared by: FastAPI (/media), Celery Worker, Celery Beat, and Telegram Bot
# ============================================================================
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    TZ=Europe/Istanbul

# Install system dependencies for Chromium rendering, OpenCV headless, and Turkish fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    fonts-dejavu-core \
    fonts-liberation \
    fonts-noto-core \
    libgl1 \
    libglib2.0-0 \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

# Install uv binary cleanly from official Astral image
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /usr/local/bin/

WORKDIR /app

# Copy dependency lockfiles first for optimal Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Install Playwright Chromium + OS runtime libraries into shared path
RUN uv run playwright install --with-deps chromium

# Copy application source, templates, configs, migrations, and scripts
COPY src ./src
COPY templates ./templates
COPY configs ./configs
COPY migrations ./migrations
COPY alembic.ini ./
COPY scripts ./scripts
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

RUN uv sync --frozen --no-dev \
    && chmod +x /usr/local/bin/entrypoint.sh \
    && mkdir -p /app/output \
    && useradd --create-home --shell /bin/bash newsroom \
    && chown -R newsroom:newsroom /app /ms-playwright

USER newsroom

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["uv", "run", "uvicorn", "newsroom.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
