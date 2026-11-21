"""FastAPI application entrypoint and lifespan configuration."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from newsroom import __version__
from newsroom.api.routes.health import router as health_router
from newsroom.core.config import get_settings
from newsroom.core.logging import configure_logging

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize logging and validate tenant profile at startup."""
    settings = get_settings()
    configure_logging(
        log_level=settings.log_level,
        json_logs=settings.app_env == "production",
    )
    logger.info(
        "newsroom.startup",
        version=__version__,
        environment=settings.app_env,
        active_profile=settings.active_profile,
    )
    yield
    logger.info("newsroom.shutdown")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title="Autonomous Newsroom API",
        description=(
            "Multi-Agent AI News Intelligence & Programmatic Media Engine (@sahinbeysondakika)"
        ),
        version=__version__,
        lifespan=lifespan,
    )
    application.include_router(health_router)
    application.mount(
        "/media",
        StaticFiles(directory="output", check_dir=False),
        name="media",
    )
    return application


app = create_app()
