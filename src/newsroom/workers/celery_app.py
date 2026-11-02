"""Celery application configuration for background scraping and rendering tasks."""

from celery import Celery

from newsroom.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "newsroom",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Europe/Istanbul",
    enable_utc=True,
    task_track_started=True,
)
